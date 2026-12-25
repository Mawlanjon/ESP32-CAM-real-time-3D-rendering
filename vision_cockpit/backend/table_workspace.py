import json
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import BASE_DIR, JPEG_QUALITY

logger = logging.getLogger("vision_cockpit.table_workspace")

CALIB_DIR = BASE_DIR / "calib"
TABLE_CONFIG_PATH = CALIB_DIR / "table_workspace.json"

# ArUco 4x4_50 字典：块大、抗模糊，640x480 远距离也能稳定识别
ARUCO_DICT_ID = cv2.aruco.DICT_4X4_50

# 默认 A4 横向打印垫尺寸（单位：mm）
# 4 个 ArUco 标记中心构成一个 220mm x 140mm 的矩形，A4 纸 (297x210mm) 100% 实际大小直接可打
DEFAULT_WIDTH_MM = 220.0
DEFAULT_HEIGHT_MM = 140.0
DEFAULT_MARKER_SIZE_MM = 45.0
DEFAULT_GRID_STEP_MM = 20.0


def _create_aruco_detector():
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 30
    params.cornerRefinementMinAccuracy = 0.05
    detector = cv2.aruco.ArucoDetector(dictionary, params)
    return dictionary, detector


def generate_printable_mat_png(
    width_mm: float = DEFAULT_WIDTH_MM,
    height_mm: float = DEFAULT_HEIGHT_MM,
    marker_size_mm: float = DEFAULT_MARKER_SIZE_MM,
    dpi: int = 200,
) -> bytes:
    """
    生成可直接按 100% 实际大小打印的 A4 横向 (297x210mm) ArUco 桌面标定垫 PNG。
    坐标系约定（右手系，俯视桌面）：
      - ID 0: (0, 0)         左下原点
      - ID 1: (W, 0)         右下 (+X 轴)
      - ID 2: (W, H)         右上 (+X, +Y)
      - ID 3: (0, H)         左上 (+Y 轴)
    """
    a4_w_mm, a4_h_mm = 297.0, 210.0
    # 若用户设置的工作区超过 A4 纸，自动扩展画布并保留边距
    page_w_mm = max(a4_w_mm, width_mm + marker_size_mm + 24.0)
    page_h_mm = max(a4_h_mm, height_mm + marker_size_mm + 24.0)

    px_per_mm = dpi / 25.4
    img_w = int(round(page_w_mm * px_per_mm))
    img_h = int(round(page_h_mm * px_per_mm))
    canvas = np.full((img_h, img_w, 3), 255, dtype=np.uint8)

    # 标定矩形居中排版
    origin_x_mm = (page_w_mm - width_mm) * 0.5
    origin_y_mm = (page_h_mm - height_mm) * 0.5  # 距底边距离

    def mm_to_px(x_mm: float, y_mm: float) -> Tuple[int, int]:
        u = int(round((origin_x_mm + x_mm) * px_per_mm))
        v = int(round((page_h_mm - (origin_y_mm + y_mm)) * px_per_mm))
        return u, v

    # 1) 绘制浅灰 20mm 辅助校验网格
    step = 20.0
    x_val = 0.0
    while x_val <= width_mm + 1e-6:
        p1 = mm_to_px(x_val, 0.0)
        p2 = mm_to_px(x_val, height_mm)
        color = (205, 205, 205) if abs(x_val % 40.0) > 1e-3 else (175, 175, 175)
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
        x_val += step
    y_val = 0.0
    while y_val <= height_mm + 1e-6:
        p1 = mm_to_px(0.0, y_val)
        p2 = mm_to_px(width_mm, y_val)
        color = (205, 205, 205) if abs(y_val % 40.0) > 1e-3 else (175, 175, 175)
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)
        y_val += step

    # 工作区外框
    cv2.rectangle(
        canvas,
        mm_to_px(0.0, height_mm),
        mm_to_px(width_mm, 0.0),
        (110, 110, 110),
        2,
    )

    # 2) 绘制 4 个 ArUco 标记 (DICT_4X4_50: ID 0, 1, 2, 3)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT_ID)
    marker_px = max(32, int(round(marker_size_mm * px_per_mm)))
    centers = {
        0: (0.0, 0.0),
        1: (width_mm, 0.0),
        2: (width_mm, height_mm),
        3: (0.0, height_mm),
    }

    for marker_id, (cx_mm, cy_mm) in centers.items():
        marker_gray = cv2.aruco.generateImageMarker(dictionary, marker_id, marker_px)
        marker_bgr = cv2.cvtColor(marker_gray, cv2.COLOR_GRAY2BGR)
        cu, cv_y = mm_to_px(cx_mm, cy_mm)
        x0 = cu - marker_px // 2
        y0 = cv_y - marker_px // 2
        # 白色安全静区
        pad = max(6, int(round(4.0 * px_per_mm)))
        cv2.rectangle(
            canvas,
            (max(0, x0 - pad), max(0, y0 - pad)),
            (min(img_w - 1, x0 + marker_px + pad), min(img_h - 1, y0 + marker_px + pad)),
            (255, 255, 255),
            -1,
        )
        if 0 <= x0 and 0 <= y0 and x0 + marker_px <= img_w and y0 + marker_px <= img_h:
            canvas[y0 : y0 + marker_px, x0 : x0 + marker_px] = marker_bgr

        # 标记 ID 与坐标文字（放在标记外侧，不侵入静区）
        label = f"ID {marker_id} ({int(cx_mm)},{int(cy_mm)})"
        txt_y = y0 + marker_px + pad + int(round(5.0 * px_per_mm)) if cy_mm == 0.0 else y0 - pad - int(round(2.0 * px_per_mm))
        cv2.putText(
            canvas,
            label,
            (max(8, x0), max(24, min(img_h - 12, txt_y))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55 * (dpi / 150.0),
            (40, 40, 40),
            2,
            cv2.LINE_AA,
        )

    # 3) 中央校验十字靶心与 100mm 比例尺（打印后拿尺子量一下即可验证 100% 缩放）
    mid_x, mid_y = width_mm * 0.5, height_mm * 0.5
    mu, mv = mm_to_px(mid_x, mid_y)
    r_px = int(round(6.0 * px_per_mm))
    cv2.line(canvas, (mu - r_px, mv), (mu + r_px, mv), (0, 120, 220), 2, cv2.LINE_AA)
    cv2.line(canvas, (mu, mv - r_px), (mu, mv + r_px), (0, 120, 220), 2, cv2.LINE_AA)
    cv2.circle(canvas, (mu, mv), int(round(3.0 * px_per_mm)), (0, 120, 220), 2, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"CENTER ({mid_x:.0f}, {mid_y:.0f}) mm",
        (mu - int(round(28.0 * px_per_mm)), mv - int(round(8.0 * px_per_mm))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55 * (dpi / 150.0),
        (0, 100, 200),
        2,
        cv2.LINE_AA,
    )

    # 100mm 实测比例尺
    bar_len_mm = min(100.0, width_mm * 0.5)
    b1 = mm_to_px(mid_x - bar_len_mm * 0.5, mid_y - 22.0)
    b2 = mm_to_px(mid_x + bar_len_mm * 0.5, mid_y - 22.0)
    tick = int(round(3.0 * px_per_mm))
    cv2.line(canvas, b1, b2, (40, 40, 40), 2)
    cv2.line(canvas, (b1[0], b1[1] - tick), (b1[0], b1[1] + tick), (40, 40, 40), 2)
    cv2.line(canvas, (b2[0], b2[1] - tick), (b2[0], b2[1] + tick), (40, 40, 40), 2)
    cv2.putText(
        canvas,
        f"SCALE CHECK: {bar_len_mm:.0f} mm (Print at 100% / Actual Size)",
        (b1[0] - int(round(12.0 * px_per_mm)), b1[1] + int(round(8.0 * px_per_mm))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5 * (dpi / 150.0),
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )

    # 坐标轴方向提示（+X / +Y）
    ax_o = mm_to_px(mid_x - 18.0, mid_y + 22.0)
    ax_x = mm_to_px(mid_x + 10.0, mid_y + 22.0)
    ax_y = mm_to_px(mid_x - 18.0, mid_y + 42.0)
    cv2.arrowedLine(canvas, ax_o, ax_x, (0, 0, 210), 2, tipLength=0.25)
    cv2.arrowedLine(canvas, ax_o, ax_y, (0, 150, 0), 2, tipLength=0.25)
    cv2.putText(canvas, "+X", (ax_x[0] + 6, ax_x[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * (dpi / 150.0), (0, 0, 210), 2)
    cv2.putText(canvas, "+Y", (ax_y[0] - 10, ax_y[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.55 * (dpi / 150.0), (0, 150, 0), 2)

    # 顶部标题
    title = f"AUBO Eye-to-Hand L1 Mat | DICT_4X4_50 | W={width_mm:.0f}mm H={height_mm:.0f}mm Marker={marker_size_mm:.0f}mm"
    cv2.putText(
        canvas,
        title,
        (int(round(12.0 * px_per_mm)), int(round(9.0 * px_per_mm))),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52 * (dpi / 150.0),
        (80, 80, 80),
        1,
        cv2.LINE_AA,
    )

    ok, enc = cv2.imencode(".png", canvas)
    return enc.tobytes() if ok else b""


class TableWorkspace:
    """
    L1 桌面视觉标定与坐标映射引擎：
    - 实时检测桌面 4 个 ArUco 标记 (ID 0, 1, 2, 3)
    - 计算 像素 <-> 桌面 (X, Y) mm 的单应矩阵 H
    - 支持两种标定模式：
        * use_corners=True（默认，打印垫模式）：使用每个标记的 4 个角点（最多 16 点），
          只要看到 >= 2 个标记即可解算，且提供真实的毫米级重投影误差；
        * use_corners=False（手工贴纸模式）：仅使用 4 个标记中心点，不受单个贴纸旋转影响。
    - 支持一键锁定 H（锁定后遮挡标记不影响定位，并持续检测可见标记以防相机被碰歪）
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._dictionary, self._detector = _create_aruco_detector()

        self._width_mm: float = DEFAULT_WIDTH_MM
        self._height_mm: float = DEFAULT_HEIGHT_MM
        self._marker_size_mm: float = DEFAULT_MARKER_SIZE_MM
        self._grid_step_mm: float = DEFAULT_GRID_STEP_MM
        self._use_corners: bool = True

        self._H_px_to_mm: Optional[np.ndarray] = None
        self._H_mm_to_px: Optional[np.ndarray] = None
        self._locked: bool = False

        self._detected_ids: List[int] = []
        self._reproj_err_mm: Optional[float] = None
        self._drift_mm: Optional[float] = None
        self._camera_bumped: bool = False
        self._frame_w: int = 640
        self._frame_h: int = 480
        self._last_update_ts: float = 0.0
        self._latest_overlay_jpeg: bytes = b""
        self._last_frame_seq: int = -1

        self._load_config()

    def _marker_centers_mm(self) -> Dict[int, Tuple[float, float]]:
        return {
            0: (0.0, 0.0),
            1: (self._width_mm, 0.0),
            2: (self._width_mm, self._height_mm),
            3: (0.0, self._height_mm),
        }

    def _marker_corners_mm(self, marker_id: int) -> np.ndarray:
        """返回标记在桌面坐标系中的 [TL, TR, BR, BL] 四个角点 (mm)。"""
        cx, cy = self._marker_centers_mm()[marker_id]
        half = self._marker_size_mm * 0.5
        return np.array(
            [
                [cx - half, cy + half],  # TL
                [cx + half, cy + half],  # TR
                [cx + half, cy - half],  # BR
                [cx - half, cy - half],  # BL
            ],
            dtype=np.float64,
        )

    def _load_config(self) -> None:
        if not TABLE_CONFIG_PATH.exists():
            return
        try:
            data = json.loads(TABLE_CONFIG_PATH.read_text(encoding="utf-8"))
            self._width_mm = float(data.get("width_mm", DEFAULT_WIDTH_MM))
            self._height_mm = float(data.get("height_mm", DEFAULT_HEIGHT_MM))
            self._marker_size_mm = float(data.get("marker_size_mm", DEFAULT_MARKER_SIZE_MM))
            self._grid_step_mm = float(data.get("grid_step_mm", DEFAULT_GRID_STEP_MM))
            self._use_corners = bool(data.get("use_corners", True))
            self._locked = bool(data.get("locked", False))
            h_list = data.get("H_px_to_mm")
            if self._locked and isinstance(h_list, list) and len(h_list) == 3:
                h_mat = np.array(h_list, dtype=np.float64)
                if h_mat.shape == (3, 3) and abs(np.linalg.det(h_mat)) > 1e-12:
                    self._H_px_to_mm = h_mat
                    self._H_mm_to_px = np.linalg.inv(h_mat)
            logger.info(
                "已加载桌面标定配置: W=%.1fmm H=%.1fmm marker=%.1fmm locked=%s",
                self._width_mm,
                self._height_mm,
                self._marker_size_mm,
                self._locked,
            )
        except Exception as exc:
            logger.warning("加载桌面标定配置失败，使用默认值: %s", exc)

    def _save_config_unlocked(self) -> None:
        try:
            CALIB_DIR.mkdir(parents=True, exist_ok=True)
            payload: Dict[str, Any] = {
                "width_mm": self._width_mm,
                "height_mm": self._height_mm,
                "marker_size_mm": self._marker_size_mm,
                "grid_step_mm": self._grid_step_mm,
                "use_corners": self._use_corners,
                "locked": self._locked,
                "H_px_to_mm": self._H_px_to_mm.tolist() if (self._locked and self._H_px_to_mm is not None) else None,
            }
            TABLE_CONFIG_PATH.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("保存桌面标定配置失败: %s", exc)

    def update_config(
        self,
        width_mm: Optional[float] = None,
        height_mm: Optional[float] = None,
        marker_size_mm: Optional[float] = None,
        grid_step_mm: Optional[float] = None,
        use_corners: Optional[bool] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            changed_geom = False
            if width_mm is not None:
                self._width_mm = max(50.0, min(1500.0, float(width_mm)))
                changed_geom = True
            if height_mm is not None:
                self._height_mm = max(50.0, min(1500.0, float(height_mm)))
                changed_geom = True
            if marker_size_mm is not None:
                self._marker_size_mm = max(15.0, min(200.0, float(marker_size_mm)))
                changed_geom = True
            if grid_step_mm is not None:
                self._grid_step_mm = max(5.0, min(200.0, float(grid_step_mm)))
            if use_corners is not None:
                self._use_corners = bool(use_corners)
                changed_geom = True
            if changed_geom:
                # 几何参数变更后自动解除旧锁定，防止用错单应矩阵
                self._locked = False
                self._H_px_to_mm = None
                self._H_mm_to_px = None
                self._drift_mm = None
                self._camera_bumped = False
            self._save_config_unlocked()
            return self._status_unlocked()

    def set_locked(self, locked: bool) -> Dict[str, Any]:
        with self._lock:
            if locked:
                if self._H_px_to_mm is None:
                    return {**self._status_unlocked(), "error": "尚未检测到有效标定，无法锁定"}
                self._locked = True
                self._drift_mm = 0.0
                self._camera_bumped = False
            else:
                self._locked = False
                self._drift_mm = None
                self._camera_bumped = False
            self._save_config_unlocked()
            return self._status_unlocked()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return self._status_unlocked()

    def _status_unlocked(self) -> Dict[str, Any]:
        return {
            "calibrated": self._H_px_to_mm is not None,
            "locked": self._locked,
            "detected_ids": list(self._detected_ids),
            "detected_count": len(self._detected_ids),
            "reproj_err_mm": round(self._reproj_err_mm, 2) if self._reproj_err_mm is not None else None,
            "drift_mm": round(self._drift_mm, 2) if self._drift_mm is not None else None,
            "camera_bumped": self._camera_bumped,
            "width_mm": self._width_mm,
            "height_mm": self._height_mm,
            "marker_size_mm": self._marker_size_mm,
            "grid_step_mm": self._grid_step_mm,
            "use_corners": self._use_corners,
            "frame_w": self._frame_w,
            "frame_h": self._frame_h,
            "last_update_ts": round(self._last_update_ts, 3),
            "H_px_to_mm": self._H_px_to_mm.tolist() if self._H_px_to_mm is not None else None,
        }

    def pixel_to_table(self, u: float, v: float) -> Optional[Tuple[float, float]]:
        with self._lock:
            H = self._H_px_to_mm
        if H is None:
            return None
        pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, H)[0, 0]
        if not (math.isfinite(out[0]) and math.isfinite(out[1])):
            return None
        return float(out[0]), float(out[1])

    def table_to_pixel(self, x_mm: float, y_mm: float) -> Optional[Tuple[float, float]]:
        with self._lock:
            H_inv = self._H_mm_to_px
        if H_inv is None:
            return None
        pt = np.array([[[float(x_mm), float(y_mm)]]], dtype=np.float64)
        out = cv2.perspectiveTransform(pt, H_inv)[0, 0]
        if not (math.isfinite(out[0]) and math.isfinite(out[1])):
            return None
        return float(out[0]), float(out[1])

    def process_frame(self, frame_bgr: np.ndarray, draw_overlay: bool = True) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        对单帧图像执行 ArUco 检测、单应矩阵更新（未锁定时）或漂移检查（锁定时），
        并返回叠加了桌面网格与标记框的画面。
        """
        h, w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        corners_list, ids, _ = self._detector.detectMarkers(gray)

        found_markers: Dict[int, np.ndarray] = {}
        if ids is not None and len(ids) > 0:
            for c, mid_val in zip(corners_list, np.asarray(ids).reshape(-1)):
                mid = int(mid_val)
                if mid in (0, 1, 2, 3):
                    found_markers[mid] = np.asarray(c, dtype=np.float64).reshape(4, 2)

        with self._lock:
            self._frame_w = w
            self._frame_h = h
            self._detected_ids = sorted(found_markers.keys())
            use_corners = self._use_corners
            locked = self._locked
            centers_mm = self._marker_centers_mm()

            # 组装像素点 <-> 桌面 mm 点对应关系
            src_pts: List[np.ndarray] = []
            dst_pts: List[np.ndarray] = []
            if use_corners:
                for mid in self._detected_ids:
                    src_pts.append(found_markers[mid])
                    dst_pts.append(self._marker_corners_mm(mid))
                min_markers_needed = 2  # 2 个标记已有 8 个非共线角点；4 个标记提供 16 点超定求解
            else:
                for mid in self._detected_ids:
                    src_pts.append(found_markers[mid].mean(axis=0, keepdims=True))
                    dst_pts.append(np.array([centers_mm[mid]], dtype=np.float64))
                min_markers_needed = 4

            if len(self._detected_ids) >= min_markers_needed:
                src_arr = np.vstack(src_pts)  # (N, 2)
                dst_arr = np.vstack(dst_pts)  # (N, 2)

                if not locked:
                    method = cv2.RANSAC if len(src_arr) >= 8 else 0
                    H_new, _ = cv2.findHomography(src_arr, dst_arr, method, 2.5)
                    if H_new is not None and abs(np.linalg.det(H_new)) > 1e-12:
                        # 计算重投影误差 (mm)
                        proj = cv2.perspectiveTransform(src_arr.reshape(-1, 1, 2), H_new).reshape(-1, 2)
                        err_mm = float(np.mean(np.linalg.norm(proj - dst_arr, axis=1)))
                        if err_mm < 15.0:
                            # 轻微指数平滑，抑制单帧亚像素抖动（若大幅移动则直接跟随）
                            if self._H_px_to_mm is not None:
                                prev_proj = cv2.perspectiveTransform(
                                    src_arr.reshape(-1, 1, 2), self._H_px_to_mm
                                ).reshape(-1, 2)
                                delta_mm = float(np.mean(np.linalg.norm(prev_proj - dst_arr, axis=1)))
                                if delta_mm < 5.0:
                                    H_blend = 0.65 * self._H_px_to_mm + 0.35 * H_new
                                    H_new = H_blend / H_blend[2, 2]
                            self._H_px_to_mm = H_new
                            self._H_mm_to_px = np.linalg.inv(H_new)
                            self._reproj_err_mm = err_mm
                            self._last_update_ts = time.time()
                elif self._H_px_to_mm is not None:
                    # 锁定状态下用可见标记检查相机是否被碰歪
                    proj = cv2.perspectiveTransform(src_arr.reshape(-1, 1, 2), self._H_px_to_mm).reshape(-1, 2)
                    drift = float(np.mean(np.linalg.norm(proj - dst_arr, axis=1)))
                    self._drift_mm = drift
                    self._camera_bumped = drift > 3.5

            H_inv = self._H_mm_to_px.copy() if self._H_mm_to_px is not None else None
            width_mm = self._width_mm
            height_mm = self._height_mm
            grid_step = self._grid_step_mm
            status = self._status_unlocked()

        if not draw_overlay:
            return frame_bgr, status

        vis = frame_bgr.copy()

        # 1) 叠加桌面毫米网格与坐标轴
        if H_inv is not None:
            def proj_pt(xm: float, ym: float) -> Tuple[int, int]:
                p = cv2.perspectiveTransform(np.array([[[xm, ym]]], dtype=np.float64), H_inv)[0, 0]
                return int(round(p[0])), int(round(p[1]))

            # 网格线
            overlay = vis.copy()
            xv = 0.0
            while xv <= width_mm + 1e-6:
                cv2.line(overlay, proj_pt(xv, 0.0), proj_pt(xv, height_mm), (180, 220, 90), 1, cv2.LINE_AA)
                xv += grid_step
            yv = 0.0
            while yv <= height_mm + 1e-6:
                cv2.line(overlay, proj_pt(0.0, yv), proj_pt(width_mm, yv), (180, 220, 90), 1, cv2.LINE_AA)
                yv += grid_step
            vis = cv2.addWeighted(overlay, 0.42, vis, 0.58, 0)

            # 工作区边界框
            border_pts = np.array(
                [
                    proj_pt(0.0, 0.0),
                    proj_pt(width_mm, 0.0),
                    proj_pt(width_mm, height_mm),
                    proj_pt(0.0, height_mm),
                ],
                dtype=np.int32,
            )
            border_color = (0, 220, 255) if status["locked"] else (80, 255, 160)
            cv2.polylines(vis, [border_pts], True, border_color, 2, cv2.LINE_AA)

            # +X (红) / +Y (绿) 坐标轴箭头
            o_pt = proj_pt(0.0, 0.0)
            x_pt = proj_pt(min(60.0, width_mm * 0.4), 0.0)
            y_pt = proj_pt(0.0, min(60.0, height_mm * 0.4))
            cv2.arrowedLine(vis, o_pt, x_pt, (70, 90, 255), 2, cv2.LINE_AA, tipLength=0.22)
            cv2.arrowedLine(vis, o_pt, y_pt, (80, 240, 120), 2, cv2.LINE_AA, tipLength=0.22)
            cv2.putText(vis, "+X", (x_pt[0] + 4, x_pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (70, 90, 255), 2, cv2.LINE_AA)
            cv2.putText(vis, "+Y", (y_pt[0] + 4, y_pt[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 240, 120), 2, cv2.LINE_AA)

        # 2) 标出检测到的 ArUco 标记
        for mid, pts in found_markers.items():
            poly = pts.astype(np.int32)
            cv2.polylines(vis, [poly], True, (255, 190, 40), 2, cv2.LINE_AA)
            c_px = poly.mean(axis=0).astype(int)
            cv2.circle(vis, (int(c_px[0]), int(c_px[1])), 3, (0, 230, 255), -1)
            cv2.putText(
                vis,
                f"ID{mid}",
                (int(c_px[0]) - 14, int(c_px[1]) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 230, 255),
                1,
                cv2.LINE_AA,
            )

        # 3) 左上角状态条
        if status["camera_bumped"]:
            badge = f"WARNING: CAMERA MOVED ({status['drift_mm']:.1f}mm)!"
            badge_color = (60, 80, 255)
        elif status["calibrated"]:
            lock_tag = "LOCKED" if status["locked"] else "LIVE"
            err_str = f"{status['reproj_err_mm']:.2f}mm" if status["reproj_err_mm"] is not None else "--"
            badge = f"L1 TABLE {lock_tag} | IDs:{status['detected_ids']} | err:{err_str}"
            badge_color = (80, 245, 165) if not status["locked"] else (80, 215, 255)
        else:
            badge = f"WAITING ARUCO (0,1,2,3) | FOUND: {status['detected_ids']}"
            badge_color = (90, 195, 255)

        cv2.rectangle(vis, (8, 8), (430, 32), (14, 18, 28), -1)
        cv2.putText(vis, badge, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.46, badge_color, 1, cv2.LINE_AA)

        return vis, status

    def render_jpeg_for_frame(self, frame_bgr: np.ndarray, seq: int, post_draw=None) -> bytes:
        """带帧号缓存的渲染，避免多个浏览器标签重复算 ArUco；可选 post_draw 叠加 L4 检测框。"""
        with self._lock:
            if seq >= 0 and seq == self._last_frame_seq and self._latest_overlay_jpeg:
                return self._latest_overlay_jpeg
        vis, status = self.process_frame(frame_bgr, draw_overlay=True)
        if post_draw is not None:
            try:
                post_draw(frame_bgr, vis, status)
            except Exception as exc:
                logger.debug("post_draw 异常: %s", exc)
        ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if not ok:
            return b""
        data = enc.tobytes()
        with self._lock:
            self._latest_overlay_jpeg = data
            self._last_frame_seq = seq
        return data
