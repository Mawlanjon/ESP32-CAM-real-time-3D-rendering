import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .table_workspace import TableWorkspace

logger = logging.getLogger("vision_cockpit.table_objects")

# HSV 颜色阈值 (OpenCV H: 0..179, S: 0..255, V: 0..255)
COLOR_HSV_RANGES: Dict[str, List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = {
    "red": [((0, 90, 55), (10, 255, 255)), ((168, 90, 55), (179, 255, 255))],
    "yellow": [((16, 85, 70), (36, 255, 255))],
    "green": [((38, 70, 50), (88, 255, 255))],
    "blue": [((92, 80, 50), (132, 255, 255))],
    # 任意彩色物体（在白纸标定垫上非常干净，自动避开黑白 ArUco 标记）
    "any": [((0, 75, 45), (179, 255, 255))],
}

COLOR_LABELS_ZH: Dict[str, str] = {
    "red": "红色物体",
    "yellow": "黄色物体",
    "green": "绿色物体",
    "blue": "蓝色物体",
    "any": "彩色物体",
}

# L4 桌面 YOLO 物体白名单：只保留可能出现在桌面上的小物件，彻底屏蔽 airplane / dining table / person 等误报
YOLO_TABLETOP_WHITELIST = {
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "carrot",
    "donut",
    "cake",
    "mouse",
    "remote",
    "cell phone",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "toothbrush",
    "sports ball",
    "potted plant",
}
YOLO_TABLETOP_MIN_CONF = 0.45
YOLO_TABLETOP_MAX_AREA_RATIO = 0.45  # 超过画面 45% 的大框（如整张 A4 纸）直接忽略


class TableObjectDetector:
    """
    L4 桌面目标识别引擎：
    - mode="color": 基于 HSV 颜色分割，只在已标定的桌面工作区内检测物体，并自动遮蔽 4 个 ArUco 标记区域。
    - mode="yolo":  复用 VisionDetector 的 YOLOv8-seg 检测结果，筛选落在桌面工作区内的目标并换算为桌面 (X, Y) mm。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._enabled: bool = False
        self._mode: str = "color"  # "color" | "yolo"
        self._color: str = "any"   # "any" | "red" | "green" | "blue" | "yellow"
        self._min_area_px: int = 160
        self._latest_objects: List[Dict[str, Any]] = []
        self._last_ts: float = 0.0

    def update_config(
        self,
        enabled: Optional[bool] = None,
        mode: Optional[str] = None,
        color: Optional[str] = None,
        min_area_px: Optional[int] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if enabled is not None:
                self._enabled = bool(enabled)
            if mode in ("color", "yolo"):
                self._mode = mode
            if color in COLOR_HSV_RANGES:
                self._color = color
            if min_area_px is not None:
                self._min_area_px = max(40, min(20000, int(min_area_px)))
            if not self._enabled:
                self._latest_objects = []
            return self._status_unlocked()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return self._status_unlocked()

    def _status_unlocked(self) -> Dict[str, Any]:
        return {
            "enabled": self._enabled,
            "mode": self._mode,
            "color": self._color,
            "min_area_px": self._min_area_px,
            "objects": list(self._latest_objects),
            "count": len(self._latest_objects),
            "ts": round(self._last_ts, 3),
        }

    @staticmethod
    def _build_workspace_roi_mask(
        img_shape: Tuple[int, int],
        workspace: TableWorkspace,
        status: Dict[str, Any],
    ) -> Optional[np.ndarray]:
        """构建工作区有效像素掩码：包含工作区矩形内部，并挖空 4 个 ArUco 标记区域。"""
        if not status.get("calibrated"):
            return None
        h, w = img_shape
        w_mm = float(status["width_mm"])
        h_mm = float(status["height_mm"])
        m_half = float(status["marker_size_mm"]) * 0.5 + 5.0  # 留 5mm 安全边距避开标记边框

        def proj(xm: float, ym: float) -> Optional[Tuple[int, int]]:
            p = workspace.table_to_pixel(xm, ym)
            if p is None:
                return None
            return int(round(p[0])), int(round(p[1]))

        corners_mm = [(0.0, 0.0), (w_mm, 0.0), (w_mm, h_mm), (0.0, h_mm)]
        poly = [proj(x, y) for x, y in corners_mm]
        if any(p is None for p in poly):
            return None

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.array(poly, dtype=np.int32), 255)

        # 挖空 4 个 ArUco 标记区域，防止标定图案被当成目标
        for cx, cy in corners_mm:
            m_poly = [
                proj(cx - m_half, cy - m_half),
                proj(cx + m_half, cy - m_half),
                proj(cx + m_half, cy + m_half),
                proj(cx - m_half, cy + m_half),
            ]
            if all(p is not None for p in m_poly):
                cv2.fillConvexPoly(mask, np.array(m_poly, dtype=np.int32), 0)

        return mask

    def _detect_color_blobs(
        self,
        frame_bgr: np.ndarray,
        workspace: TableWorkspace,
        ws_status: Dict[str, Any],
        color_key: str,
        min_area_px: int,
    ) -> List[Dict[str, Any]]:
        h, w = frame_bgr.shape[:2]
        roi_mask = self._build_workspace_roi_mask((h, w), workspace, ws_status)
        if roi_mask is None:
            return []

        blurred = cv2.GaussianBlur(frame_bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        ranges = COLOR_HSV_RANGES.get(color_key, COLOR_HSV_RANGES["any"])
        color_mask = np.zeros((h, w), dtype=np.uint8)
        for lo, hi in ranges:
            part = cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
            color_mask = cv2.bitwise_or(color_mask, part)

        color_mask = cv2.bitwise_and(color_mask, roi_mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        w_mm = float(ws_status["width_mm"])
        h_mm = float(ws_status["height_mm"])
        results: List[Dict[str, Any]] = []

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area_px:
                continue
            M = cv2.moments(cnt)
            if M["m00"] <= 1e-6:
                continue
            cu = float(M["m10"] / M["m00"])
            cv_y = float(M["m01"] / M["m00"])
            tbl = workspace.pixel_to_table(cu, cv_y)
            if tbl is None:
                continue
            xm, ym = tbl
            if not (-5.0 <= xm <= w_mm + 5.0 and -5.0 <= ym <= h_mm + 5.0):
                continue

            rect = cv2.minAreaRect(cnt)
            box_pts = cv2.boxPoints(rect).astype(int).tolist()
            angle = float(rect[2])
            if rect[1][0] < rect[1][1]:
                angle += 90.0

            results.append(
                {
                    "source": "color",
                    "label": COLOR_LABELS_ZH.get(color_key, color_key),
                    "conf": 1.0,
                    "u": round(cu, 1),
                    "v": round(cv_y, 1),
                    "x_mm": round(xm, 1),
                    "y_mm": round(ym, 1),
                    "angle_deg": round(angle, 1),
                    "area_px": int(round(area)),
                    "box_pts": box_pts,
                }
            )

        results.sort(key=lambda o: o["area_px"], reverse=True)
        for idx, obj in enumerate(results[:8], start=1):
            obj["id"] = f"obj_{idx}"
            obj["rank"] = idx
        return results[:8]

    def _detect_from_yolo(
        self,
        workspace: TableWorkspace,
        ws_status: Dict[str, Any],
        yolo_targets: List[Dict[str, Any]],
        frame_w: int,
        frame_h: int,
    ) -> List[Dict[str, Any]]:
        if not ws_status.get("calibrated") or not yolo_targets:
            return []

        w_mm = float(ws_status["width_mm"])
        h_mm = float(ws_status["height_mm"])
        results: List[Dict[str, Any]] = []

        for t in yolo_targets:
            label = str(t.get("label", "object"))
            conf = float(t.get("conf", 0.0))
            if label not in YOLO_TABLETOP_WHITELIST:
                continue
            if conf < YOLO_TABLETOP_MIN_CONF:
                continue

            bbox = t.get("bbox")
            if bbox and len(bbox) == 4:
                area_ratio = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                if area_ratio > YOLO_TABLETOP_MAX_AREA_RATIO:
                    continue

            if "base_cx_px" in t and "base_cy_px" in t:
                # 优先使用分割 mask 底部接触桌面的质心，大幅降低斜俯视高度视差
                cu, cv_y = float(t["base_cx_px"]), float(t["base_cy_px"])
            elif "cx_px" in t and "cy_px" in t:
                cu, cv_y = float(t["cx_px"]), float(t["cy_px"])
            elif bbox and len(bbox) == 4:
                x1, y1, x2, y2 = bbox
                cu = 0.5 * (x1 + x2) * frame_w
                cv_y = (y1 + 0.82 * (y2 - y1)) * frame_h
            else:
                continue

            tbl = workspace.pixel_to_table(cu, cv_y)
            if tbl is None:
                continue
            xm, ym = tbl
            if not (-10.0 <= xm <= w_mm + 10.0 and -10.0 <= ym <= h_mm + 10.0):
                continue

            box_pts = None
            if bbox and len(bbox) == 4:
                x1, y1, x2, y2 = [
                    int(round(bbox[0] * frame_w)),
                    int(round(bbox[1] * frame_h)),
                    int(round(bbox[2] * frame_w)),
                    int(round(bbox[3] * frame_h)),
                ]
                box_pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

            results.append(
                {
                    "source": "yolo",
                    "label": label,
                    "conf": round(float(t.get("conf", 0.0)), 2),
                    "u": round(cu, 1),
                    "v": round(cv_y, 1),
                    "x_mm": round(xm, 1),
                    "y_mm": round(ym, 1),
                    "angle_deg": 0.0,
                    "area_px": 0,
                    "box_pts": box_pts,
                }
            )

        results.sort(key=lambda o: o["conf"], reverse=True)
        for idx, obj in enumerate(results[:8], start=1):
            obj["id"] = f"yolo_{idx}"
            obj["rank"] = idx
        return results[:8]

    def process_and_draw(
        self,
        raw_frame_bgr: np.ndarray,
        vis_frame_bgr: np.ndarray,
        workspace: TableWorkspace,
        ws_status: Dict[str, Any],
        yolo_targets: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """在 raw 帧上做 L4 检测，并把目标框、编号与毫米坐标叠加绘制到 vis 帧上。"""
        with self._lock:
            enabled = self._enabled
            mode = self._mode
            color_key = self._color
            min_area = self._min_area_px

        if not enabled or not ws_status.get("calibrated"):
            with self._lock:
                self._latest_objects = []
            return []

        h, w = raw_frame_bgr.shape[:2]
        if mode == "yolo":
            objs = self._detect_from_yolo(workspace, ws_status, yolo_targets or [], w, h)
        else:
            objs = self._detect_color_blobs(raw_frame_bgr, workspace, ws_status, color_key, min_area)

        # 绘制目标轮廓、中心十字与编号
        for obj in objs:
            pts = obj.get("box_pts")
            if pts:
                cv2.polylines(vis_frame_bgr, [np.array(pts, dtype=np.int32)], True, (40, 220, 255), 2, cv2.LINE_AA)
            cu, cv_y = int(round(obj["u"])), int(round(obj["v"]))
            cv2.circle(vis_frame_bgr, (cu, cv_y), 4, (50, 255, 130), -1)
            cv2.line(vis_frame_bgr, (cu - 9, cv_y), (cu + 9, cv_y), (50, 255, 130), 1, cv2.LINE_AA)
            cv2.line(vis_frame_bgr, (cu, cv_y - 9), (cu, cv_y + 9), (50, 255, 130), 1, cv2.LINE_AA)

            tag = f"#{obj['rank']} ({obj['x_mm']:.0f},{obj['y_mm']:.0f})mm"
            cv2.rectangle(vis_frame_bgr, (cu + 6, cv_y - 18), (cu + 6 + len(tag) * 7 + 8, cv_y + 2), (14, 18, 28), -1)
            cv2.putText(
                vis_frame_bgr,
                tag,
                (cu + 10, cv_y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (80, 255, 175),
                1,
                cv2.LINE_AA,
            )

        with self._lock:
            self._latest_objects = objs
            self._last_ts = time.time()
        return objs
