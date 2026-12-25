import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .camera_stream import ESP32CameraStream
from .config import (
    BASE_DIR,
    CAMERA_HEIGHT_M,
    CAMERA_HFOV_DEG,
    CAMERA_PITCH_DEG,
    DEFAULT_OBJECT_HEIGHT_M,
    DEPTH_GRID_H,
    DEPTH_GRID_W,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    JPEG_QUALITY,
    KNOWN_OBJECT_HEIGHTS_M,
    MAX_DISTANCE_M,
    MIN_DISTANCE_M,
    YOLO_CONF_THRESHOLD,
    YOLO_ENABLED,
    YOLO_IMG_SIZE,
    YOLO_IOU_THRESHOLD,
    YOLO_MODEL_PATH,
    YOLO_SEG_MODEL_PATH,
)
from .depth_engine import DepthEngine

logger = logging.getLogger("vision_cockpit.detector")

# 语义分组（用于 3D 着色器分层发光）
# 1=行人(珊瑚红金), 2=桌面容器(冰青), 3=数码电子(霓虹紫蓝), 4=家具/其他(翡翠绿)
SEM_GROUP_MAP = {
    "person": 1,
    "cup": 2,
    "bottle": 2,
    "wine glass": 2,
    "bowl": 2,
    "cell phone": 3,
    "laptop": 3,
    "keyboard": 3,
    "mouse": 3,
    "tv": 3,
    "remote": 3,
}

CLASS_COLOR_MAP = {
    1: (90, 105, 255),   # 珊瑚红
    2: (255, 210, 75),   # 冰青
    3: (245, 130, 255),  # 紫光
    4: (130, 235, 165),  # 翡翠绿
}


def _sem_group_for_label(label: str) -> int:
    return SEM_GROUP_MAP.get(label, 4)


class VisionDetector:
    """
    高精度双模型感知线程：
    - Depth Anything V2 Metric Indoor Base (CUDA FP16) + 50Hz 去波纹 + 双边滤波
    - YOLOv8n-seg 像素级实例分割（精确把人/杯子/手机/椅子抠成 240x180 语义掩码）
    - 输出 FSD5 GPU 零拷贝纹理包供前端 GLSL 着色器 60fps 电影级实时渲染
    """

    def __init__(self, camera: ESP32CameraStream) -> None:
        self.camera = camera
        self.depth_engine = DepthEngine()

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._model = None
        self._is_seg_model: bool = False
        self._device: str = "cpu"
        self._latest_jpeg: bytes = b""
        self._latest_raw_jpeg: bytes = b""
        self._latest_depth_jpeg: bytes = b""
        self._latest_clean_frame: Optional[np.ndarray] = None
        self._clean_frame_seq: int = 0
        self._latest_clean_jpeg: bytes = b""
        self._clean_jpeg_seq: int = -1
        self._latest_binary_3d: bytes = b""
        self._binary_seq: int = 0
        self._latest_targets: List[Dict[str, Any]] = []
        self._center_min_z: float = MAX_DISTANCE_M
        self._fps: float = 0.0
        self._camera_connected: bool = False
        self._last_processed_seq: int = -1

        self._fx = (FRAME_WIDTH / 2.0) / math.tan(math.radians(CAMERA_HFOV_DEG / 2.0))
        self._fy = self._fx
        self._cx = FRAME_WIDTH / 2.0
        self._cy = FRAME_HEIGHT / 2.0

    @property
    def device(self) -> str:
        return self._device

    def set_calibration(
        self,
        pitch_deg: Optional[float] = None,
        depth_scale: Optional[float] = None,
        cam_height_m: Optional[float] = None,
        floor_thresh_m: Optional[float] = None,
        deband_strength: Optional[float] = None,
        temporal_smooth: Optional[float] = None,
        edge_only: Optional[bool] = None,
        reset_occ: bool = False,
    ) -> None:
        if pitch_deg is not None:
            self.depth_engine.pitch_deg = max(-35.0, min(35.0, float(pitch_deg)))
        if depth_scale is not None:
            self.depth_engine.depth_scale = max(0.35, min(2.5, float(depth_scale)))
        if cam_height_m is not None:
            self.depth_engine.cam_height_m = max(0.05, min(1.2, float(cam_height_m)))
        if floor_thresh_m is not None:
            self.depth_engine.floor_thresh_m = max(0.0, min(0.8, float(floor_thresh_m)))
        if deband_strength is not None:
            self.depth_engine.deband_strength = max(0.0, min(1.2, float(deband_strength)))
        if temporal_smooth is not None:
            self.depth_engine.temporal_smooth = max(0.0, min(0.92, float(temporal_smooth)))
        if edge_only is not None:
            self.depth_engine.edge_only = bool(edge_only)
        if reset_occ:
            self.depth_engine.reset_temporal_state()

    def start(self) -> None:
        self._load_models()
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._inference_loop,
            name="FSD-Perception-Worker",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "视觉感知后台线程已启动 (YOLO=%s seg=%s, Depth=%s)",
            self._device,
            self._is_seg_model,
            self.depth_engine.model_name if self.depth_engine.is_ready else "OFF",
        )

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        logger.info("视觉感知后台线程已停止")

    def _load_models(self) -> None:
        if not YOLO_ENABLED:
            logger.info("YOLO_ENABLED=0，跳过 YOLO 模型加载（轻量化模式）")
            self._model = None
            self.depth_engine.load(preferred_device="cpu")
            return

        import os
        import torch
        from ultralytics import YOLO

        env_model = os.getenv("YOLO_MODEL_PATH", "").strip()
        seg_path = Path(YOLO_SEG_MODEL_PATH)
        det_path = BASE_DIR / "yolov8n.pt"
        if env_model:
            model_path = env_model
            self._is_seg_model = "seg" in Path(env_model).name.lower()
        elif seg_path.exists() and seg_path.stat().st_size > 1_000_000:
            model_path = str(seg_path)
            self._is_seg_model = True
        else:
            model_path = str(det_path)
            self._is_seg_model = False

        logger.info("正在加载 YOLO 模型: %s (seg=%s)", model_path, self._is_seg_model)
        self._model = YOLO(model_path)

        if torch.cuda.is_available():
            try:
                gpu_name = torch.cuda.get_device_name(0)
                dummy = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
                self._model.predict(
                    source=dummy,
                    imgsz=YOLO_IMG_SIZE,
                    conf=YOLO_CONF_THRESHOLD,
                    device="cuda:0",
                    verbose=False,
                )
                self._device = "cuda:0"
                logger.info("YOLO CUDA 预热成功: %s", gpu_name)
            except Exception as exc:
                logger.warning("YOLO CUDA 预热失败 (%s)，降级 CPU", exc)
                self._device = "cpu"
        else:
            self._device = "cpu"

        self.depth_engine.load(preferred_device=self._device)

    def get_latest_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_jpeg

    def get_latest_raw_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_raw_jpeg

    def get_latest_depth_jpeg(self) -> bytes:
        with self._lock:
            return self._latest_depth_jpeg

    def get_latest_clean_jpeg(self) -> bytes:
        """按需编码去波纹纯净画面（无 OpenCV 调试方框，专供钢铁侠 HUD 矢量叠加）。"""
        with self._lock:
            if self._clean_jpeg_seq == self._clean_frame_seq and self._latest_clean_jpeg:
                return self._latest_clean_jpeg
            frame = self._latest_clean_frame
            seq = self._clean_frame_seq
        if frame is None:
            return self.get_latest_jpeg()
        ok, enc = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            return b""
        data = enc.tobytes()
        with self._lock:
            self._latest_clean_jpeg = data
            self._clean_jpeg_seq = seq
        return data

    def get_latest_clean_frame(self) -> Tuple[Optional[np.ndarray], int, bool]:
        with self._lock:
            return self._latest_clean_frame, self._clean_frame_seq, self._camera_connected

    def get_latest_binary_3d(self) -> Tuple[bytes, int]:
        with self._lock:
            return self._latest_binary_3d, self._binary_seq

    def get_perception_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "fps": round(self._fps, 1),
                "camera_connected": self._camera_connected,
                "device": self._device,
                "depth_ready": self.depth_engine.is_ready,
                "seg_ready": self._is_seg_model,
                "center_min_z": round(self._center_min_z, 2),
                "targets": list(self._latest_targets),
            }

    def _estimate_3d_with_depth(
        self,
        label: str,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        img_w: int,
        img_h: int,
        depth_grid_m: Optional[np.ndarray],
        inst_mask_grid: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float, float]:
        box_w = max(x2 - x1, 4.0)
        box_h = max(y2 - y1, 4.0)
        box_cx = 0.5 * (x1 + x2)
        box_cy = 0.5 * (y1 + y2)

        if depth_grid_m is not None:
            if inst_mask_grid is not None and np.any(inst_mask_grid):
                z = float(np.median(depth_grid_m[inst_mask_grid])) * self.depth_engine.depth_scale
            else:
                gh, gw = depth_grid_m.shape
                gx1 = int(np.clip((x1 + 0.25 * box_w) / img_w * gw, 0, gw - 1))
                gx2 = int(np.clip((x2 - 0.25 * box_w) / img_w * gw, gx1 + 1, gw))
                gy1 = int(np.clip((y1 + 0.25 * box_h) / img_h * gh, 0, gh - 1))
                gy2 = int(np.clip((y2 - 0.25 * box_h) / img_h * gh, gy1 + 1, gh))
                roi = depth_grid_m[gy1:gy2, gx1:gx2]
                z = float(np.median(roi)) * self.depth_engine.depth_scale if roi.size > 0 else 1.5
        else:
            ref_h = KNOWN_OBJECT_HEIGHTS_M.get(label, DEFAULT_OBJECT_HEIGHT_M)
            z = (ref_h * self._fy) / box_h

        z = max(MIN_DISTANCE_M, min(MAX_DISTANCE_M, z))
        x = ((box_cx - self._cx) / self._fx) * z
        y = -((box_cy - self._cy) / self._fy) * z
        x = max(-4.5, min(4.5, x))
        est_width = max(0.08, min(1.8, (box_w / self._fx) * z))
        est_height = max(0.08, min(2.1, (box_h / self._fy) * z))
        return round(x, 3), round(y, 3), round(z, 3), round(est_width, 3), round(est_height, 3)

    def _inference_loop(self) -> None:
        ema_fps = 0.0
        while not self._stop_event.is_set():
            t0 = time.perf_counter()
            frame, seq, connected = self.camera.get_latest_frame()

            if connected and seq == self._last_processed_seq:
                time.sleep(0.005)
                continue

            targets: List[Dict[str, Any]] = []
            binary_3d = b""
            clean_frame_for_hud = frame
            center_min_z = MAX_DISTANCE_M

            if connected and self._model is not None:
                self._last_processed_seq = seq
                depth_input_frame, display_frame = self.depth_engine.remove_horizontal_banding(frame)
                clean_frame_for_hud = display_frame
                annotated = display_frame.copy()
                depth_vis_bgr = display_frame.copy()

                img_h, img_w = depth_input_frame.shape[:2]
                depth_grid_m: Optional[np.ndarray] = None
                sem_mask = np.zeros((DEPTH_GRID_H, DEPTH_GRID_W), dtype=np.uint8)

                # 1) Metric Indoor Base 真实米制深度推理（使用未做空间拉平的原汁光影帧，凹凸判断 100% 准确）
                if self.depth_engine.is_ready:
                    try:
                        depth_grid_m, vis = self.depth_engine.infer_metric_grid(depth_input_frame)
                        if vis is not None:
                            depth_vis_bgr = vis
                        if depth_grid_m is not None:
                            gh, gw = depth_grid_m.shape
                            roi_c = depth_grid_m[
                                int(gh * 0.30) : int(gh * 0.72),
                                int(gw * 0.32) : int(gw * 0.68),
                            ]
                            if roi_c.size > 0:
                                center_min_z = float(
                                    np.clip(
                                        np.percentile(roi_c, 12) * self.depth_engine.depth_scale,
                                        MIN_DISTANCE_M,
                                        MAX_DISTANCE_M,
                                    )
                                )
                    except Exception as exc:
                        logger.debug("深度单帧推理异常: %s", exc)

                # 2) YOLOv8n-seg 像素级实例分割 + 语义掩码渲染
                try:
                    results = self._model.predict(
                        source=depth_input_frame,
                        imgsz=YOLO_IMG_SIZE,
                        conf=YOLO_CONF_THRESHOLD,
                        iou=YOLO_IOU_THRESHOLD,
                        device=self._device,
                        verbose=False,
                    )
                    if results:
                        res = results[0]
                        names = res.names
                        masks_data = (
                            res.masks.data.cpu().numpy()
                            if (res.masks is not None and res.masks.data is not None)
                            else None
                        )

                        if res.boxes is not None and len(res.boxes) > 0:
                            xyxy_list = res.boxes.xyxy.cpu().numpy()
                            conf_list = res.boxes.conf.cpu().numpy()
                            cls_list = res.boxes.cls.cpu().numpy().astype(int)

                            overlay = annotated.copy()
                            has_overlay = False

                            for idx, (box, conf, cls_id) in enumerate(
                                zip(xyxy_list, conf_list, cls_list)
                            ):
                                x1, y1, x2, y2 = [float(v) for v in box]
                                label = str(names.get(cls_id, cls_id))
                                sem_gid = _sem_group_for_label(label)
                                color = CLASS_COLOR_MAP.get(sem_gid, (255, 200, 90))

                                inst_mask_grid = None
                                mask_cx = 0.5 * (x1 + x2)
                                mask_cy = 0.5 * (y1 + y2)
                                # 斜俯视接触桌面底边质心（减轻有高度物体的透视视差）
                                base_cx = 0.5 * (x1 + x2)
                                base_cy = y1 + 0.82 * (y2 - y1)
                                if masks_data is not None and idx < len(masks_data):
                                    m_raw = masks_data[idx]
                                    m_grid = cv2.resize(
                                        m_raw,
                                        (DEPTH_GRID_W, DEPTH_GRID_H),
                                        interpolation=cv2.INTER_NEAREST,
                                    ) > 0.5
                                    inst_mask_grid = m_grid
                                    # 写入精确像素级语义掩码（行人优先权最高）
                                    if sem_gid == 1:
                                        sem_mask[m_grid] = 1
                                    else:
                                        sem_mask[m_grid & (sem_mask == 0)] = sem_gid

                                    # 在 2D 预览画面上叠加柔和半透明分割色块
                                    m_vis = cv2.resize(
                                        m_raw, (img_w, img_h), interpolation=cv2.INTER_NEAREST
                                    ) > 0.5
                                    ys, xs = np.nonzero(m_vis)
                                    if xs.size > 0:
                                        mask_cx = float(xs.mean())
                                        mask_cy = float(ys.mean())
                                        y_cut = float(np.percentile(ys, 75))
                                        bot = ys >= y_cut
                                        if np.any(bot):
                                            base_cx = float(xs[bot].mean())
                                            base_cy = float(ys[bot].mean())
                                    overlay[m_vis] = color
                                    has_overlay = True
                                else:
                                    sx1 = int(np.clip(x1 / img_w * DEPTH_GRID_W, 0, DEPTH_GRID_W - 1))
                                    sx2 = int(np.clip(x2 / img_w * DEPTH_GRID_W, sx1 + 1, DEPTH_GRID_W))
                                    sy1 = int(np.clip(y1 / img_h * DEPTH_GRID_H, 0, DEPTH_GRID_H - 1))
                                    sy2 = int(np.clip(y2 / img_h * DEPTH_GRID_H, sy1 + 1, DEPTH_GRID_H))
                                    sem_mask[sy1:sy2, sx1:sx2] = np.where(
                                        sem_mask[sy1:sy2, sx1:sx2] == 0,
                                        sem_gid,
                                        sem_mask[sy1:sy2, sx1:sx2],
                                    )

                                x_m, y_m, z_m, w_m, h_m = self._estimate_3d_with_depth(
                                    label, x1, y1, x2, y2, img_w, img_h, depth_grid_m, inst_mask_grid
                                )
                                targets.append(
                                    {
                                        "id": f"{label}_{idx}",
                                        "label": label,
                                        "sem": sem_gid,
                                        "conf": round(float(conf), 2),
                                        "x": x_m,
                                        "y": y_m,
                                        "z": z_m,
                                        "width": w_m,
                                        "height": h_m,
                                        "cx_px": round(mask_cx, 1),
                                        "cy_px": round(mask_cy, 1),
                                        "base_cx_px": round(base_cx, 1),
                                        "base_cy_px": round(base_cy, 1),
                                        "bbox": [
                                            round(max(0.0, min(1.0, x1 / img_w)), 4),
                                            round(max(0.0, min(1.0, y1 / img_h)), 4),
                                            round(max(0.0, min(1.0, x2 / img_w)), 4),
                                            round(max(0.0, min(1.0, y2 / img_h)), 4),
                                        ],
                                    }
                                )

                                p1 = (int(x1), int(y1))
                                p2 = (int(x2), int(y2))
                                cv2.rectangle(annotated, p1, p2, color, 2)
                                text = f"{label} {conf:.2f} | {z_m:.2f}m"
                                (tw, th), baseline = cv2.getTextSize(
                                    text, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
                                )
                                ty = max(p1[1] - 6, th + 6)
                                cv2.rectangle(
                                    annotated,
                                    (p1[0], ty - th - 6),
                                    (p1[0] + tw + 8, ty + baseline),
                                    color,
                                    -1,
                                )
                                cv2.putText(
                                    annotated,
                                    text,
                                    (p1[0] + 4, ty - 2),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.48,
                                    (14, 16, 22),
                                    1,
                                    cv2.LINE_AA,
                                )

                            if has_overlay:
                                annotated = cv2.addWeighted(overlay, 0.28, annotated, 0.72, 0)
                except Exception as exc:
                    logger.exception("YOLO 单帧推理异常: %s", exc)

                # 3) 打包 240x180 GPU 直传纹理包 FSD5（原色用干净展示帧，深度用原汁光影帧算出）
                if depth_grid_m is not None:
                    binary_3d = self.depth_engine.build_gpu_texture_packet_fsd5(
                        display_frame, depth_grid_m, sem_mask
                    )
            else:
                annotated = frame.copy()
                depth_vis_bgr = frame.copy()
                time.sleep(0.07)

            dt = max(time.perf_counter() - t0, 1e-4)
            inst_fps = 1.0 / dt
            ema_fps = inst_fps if ema_fps == 0.0 else (0.8 * ema_fps + 0.2 * inst_fps)

            m_tag = "BASE" if "base" in self.depth_engine.model_name else "SMALL"
            seg_tag = "SEG" if self._is_seg_model else "DET"
            badge = f"FSD5 {m_tag}+{seg_tag} | {ema_fps:.1f} FPS"
            cv2.rectangle(annotated, (8, 8), (300, 32), (14, 16, 24), -1)
            cv2.putText(
                annotated,
                badge,
                (14, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 200, 80) if connected else (130, 175, 255),
                1,
                cv2.LINE_AA,
            )

            ok0, enc_raw = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            )
            ok1, enc_rgb = cv2.imencode(
                ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            )
            ok2, enc_depth = cv2.imencode(
                ".jpg", depth_vis_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 70]
            )
            with self._lock:
                if ok0:
                    self._latest_raw_jpeg = enc_raw.tobytes()
                if ok1:
                    self._latest_jpeg = enc_rgb.tobytes()
                if ok2:
                    self._latest_depth_jpeg = enc_depth.tobytes()
                self._latest_clean_frame = clean_frame_for_hud
                self._clean_frame_seq += 1
                if binary_3d:
                    self._latest_binary_3d = binary_3d
                    self._binary_seq += 1
                self._latest_targets = targets
                self._center_min_z = center_min_z
                self._fps = ema_fps if connected else 0.0
                self._camera_connected = connected
