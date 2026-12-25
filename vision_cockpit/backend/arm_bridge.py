import json
import logging
import math
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import ARM_BRIDGE_URL, BASE_DIR

logger = logging.getLogger("vision_cockpit.arm_bridge")

CALIB_DIR = BASE_DIR / "calib"
TABLE_TO_BASE_PATH = CALIB_DIR / "table_to_base.json"
ARM_HISTORY_PATH = CALIB_DIR / "arm_history.json"
MAX_HISTORY_ITEMS = 50

# L3 点哪指哪默认最低安全悬停高度（桌面以上至少 10mm，防止撞桌）
MIN_SAFE_Z_OFFSET_MM = 10.0
MAX_SAFE_Z_OFFSET_MM = 350.0


class ArmBridge:
    """
    Windows 侧机械臂桥接客户端 + L2 三点桌面→基座标定管理器：
    - 直接通过局域网 HTTP 与 Ubuntu 虚拟机终端 4 (arm_http_bridge.py) 通信
    - 显式绕过系统代理/TUN，防止 192.168.1.60 被代理劫持
    - 管理 L2 三点对齐（ID0 原点、ID1 +X、ID3 +Y），将桌面 (x_mm, y_mm, z_offset_mm) 映射为基座 6D 位姿
    """

    def __init__(self, bridge_url: str = ARM_BRIDGE_URL) -> None:
        self._lock = threading.Lock()
        self._bridge_url: str = self._normalize_url(bridge_url)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        # L2 三点对齐数据（单位：米，存储在基座坐标系）
        self._p0: Optional[np.ndarray] = None  # ID0 (0, 0)
        self._p1: Optional[np.ndarray] = None  # ID1 (W, 0)
        self._p2: Optional[np.ndarray] = None  # ID3 (0, H)
        self._ref_quat: Optional[Tuple[float, float, float, float]] = None  # (qx, qy, qz, qw)
        self._expected_w_mm: float = 220.0
        self._expected_h_mm: float = 140.0

        # 求解后的正交基向量
        self._ex: Optional[np.ndarray] = None
        self._ey: Optional[np.ndarray] = None
        self._ez: Optional[np.ndarray] = None
        self._metrics: Optional[Dict[str, float]] = None

        # 运行记录（持久化到 calib/arm_history.json）
        self._history: List[Dict[str, Any]] = []

        self._load_alignment()
        self._load_history()

    @staticmethod
    def _normalize_url(url: str) -> str:
        u = (url or "").strip().rstrip("/")
        if not u:
            return "http://192.168.1.60:8088"
        if not u.startswith(("http://", "https://")):
            u = "http://" + u
        return u

    @property
    def bridge_url(self) -> str:
        with self._lock:
            return self._bridge_url

    def set_bridge_url(self, new_url: str) -> str:
        norm = self._normalize_url(new_url)
        with self._lock:
            self._bridge_url = norm
        logger.info("已切换机械臂 VM 桥接地址: %s", norm)
        return norm

    # ===================== HTTP 通信（绕过系统代理） =====================

    def _request_json(
        self,
        method: str,
        path: str,
        payload: Optional[Dict[str, Any]] = None,
        timeout: float = 3.0,
    ) -> Dict[str, Any]:
        url = self.bridge_url + path
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw)
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                err_obj = json.loads(raw)
                if isinstance(err_obj, dict):
                    err_obj.setdefault("ok", False)
                    return err_obj
            except Exception:
                pass
            return {"ok": False, "error": f"HTTP {exc.code}: {raw[:160]}"}
        except Exception as exc:
            return {"ok": False, "connected": False, "error": f"无法连接 VM 桥接 ({url}): {exc}"}

    def get_status(self) -> Dict[str, Any]:
        res = self._request_json("GET", "/state", timeout=1.5)
        connected = bool(res.get("ok"))
        return {
            "connected": connected,
            "bridge_url": self.bridge_url,
            "state": res if connected else None,
            "error": None if connected else res.get("error"),
            "alignment": self.get_alignment_status(),
            "history": self.get_history(20),
        }

    # ===================== 运行记录 =====================

    def _load_history(self) -> None:
        if not ARM_HISTORY_PATH.exists():
            return
        try:
            data = json.loads(ARM_HISTORY_PATH.read_text(encoding="utf-8"))
            if isinstance(data, list):
                self._history = data[-MAX_HISTORY_ITEMS:]
        except Exception as exc:
            logger.warning("加载机械臂运行记录失败: %s", exc)

    def _save_history_unlocked(self) -> None:
        try:
            CALIB_DIR.mkdir(parents=True, exist_ok=True)
            ARM_HISTORY_PATH.write_text(
                json.dumps(self._history[-MAX_HISTORY_ITEMS:], ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception as exc:
            logger.warning("保存机械臂运行记录失败: %s", exc)

    def append_history(self, event: str, ok: bool, detail: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        entry: Dict[str, Any] = {
            "ts": time.strftime("%H:%M:%S"),
            "event": event,
            "ok": bool(ok),
            "detail": detail,
        }
        if extra:
            entry.update(extra)
        with self._lock:
            self._history.append(entry)
            if len(self._history) > MAX_HISTORY_ITEMS:
                self._history = self._history[-MAX_HISTORY_ITEMS:]
            self._save_history_unlocked()
        return entry

    def get_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            return list(reversed(self._history[-limit:]))

    def clear_history(self) -> None:
        with self._lock:
            self._history = []
            self._save_history_unlocked()

    def plan_pose(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request_json("POST", "/plan", payload=payload, timeout=8.0)

    def plan_path(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return self._request_json("POST", "/plan_path", payload=payload, timeout=12.0)

    def execute_plan(self, plan_id: str) -> Dict[str, Any]:
        return self._request_json("POST", "/execute", payload={"plan_id": plan_id}, timeout=90.0)

    def stop(self) -> Dict[str, Any]:
        return self._request_json("POST", "/stop", payload={}, timeout=3.0)

    # ===================== L2 三点桌面 → 基座标定 =====================

    def _solve_alignment_unlocked(self) -> None:
        self._ex = None
        self._ey = None
        self._ez = None
        self._metrics = None

        if self._p0 is None or self._p1 is None or self._p2 is None:
            return

        vx = self._p1 - self._p0
        vy_raw = self._p2 - self._p0
        len_x = float(np.linalg.norm(vx))
        len_y = float(np.linalg.norm(vy_raw))
        if len_x < 0.02 or len_y < 0.02:
            return

        ex = vx / len_x
        ey_unit_raw = vy_raw / len_y
        cos_ang = float(np.clip(np.dot(ex, ey_unit_raw), -1.0, 1.0))
        angle_deg = math.degrees(math.acos(cos_ang))

        ez_raw = np.cross(ex, ey_unit_raw)
        ez_norm = float(np.linalg.norm(ez_raw))
        if ez_norm < 0.2:
            return
        ez = ez_raw / ez_norm
        # 严格正交化的 +Y 轴
        ey = np.cross(ez, ex)

        self._ex = ex
        self._ey = ey
        self._ez = ez
        self._metrics = {
            "measured_w_mm": round(len_x * 1000.0, 1),
            "measured_h_mm": round(len_y * 1000.0, 1),
            "err_w_mm": round(len_x * 1000.0 - self._expected_w_mm, 1),
            "err_h_mm": round(len_y * 1000.0 - self._expected_h_mm, 1),
            "angle_deg": round(angle_deg, 2),
            "z_up": bool(ez[2] > 0.0),
        }

    def _save_alignment_unlocked(self) -> None:
        try:
            CALIB_DIR.mkdir(parents=True, exist_ok=True)
            data = {
                "p0": self._p0.tolist() if self._p0 is not None else None,
                "p1": self._p1.tolist() if self._p1 is not None else None,
                "p2": self._p2.tolist() if self._p2 is not None else None,
                "ref_quat": list(self._ref_quat) if self._ref_quat is not None else None,
                "expected_w_mm": self._expected_w_mm,
                "expected_h_mm": self._expected_h_mm,
            }
            TABLE_TO_BASE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            logger.warning("保存 L2 三点标定失败: %s", exc)

    def _load_alignment(self) -> None:
        if not TABLE_TO_BASE_PATH.exists():
            return
        try:
            data = json.loads(TABLE_TO_BASE_PATH.read_text(encoding="utf-8"))
            self._p0 = np.array(data["p0"], dtype=np.float64) if data.get("p0") else None
            self._p1 = np.array(data["p1"], dtype=np.float64) if data.get("p1") else None
            self._p2 = np.array(data["p2"], dtype=np.float64) if data.get("p2") else None
            rq = data.get("ref_quat")
            self._ref_quat = tuple(float(v) for v in rq) if rq and len(rq) == 4 else None
            self._expected_w_mm = float(data.get("expected_w_mm", 220.0))
            self._expected_h_mm = float(data.get("expected_h_mm", 140.0))
            self._solve_alignment_unlocked()
            logger.info("已加载 L2 三点桌面标定 (ready=%s)", self._ex is not None)
        except Exception as exc:
            logger.warning("加载 L2 三点标定失败: %s", exc)

    def record_point(
        self,
        slot: str,
        pose: Dict[str, float],
        expected_w_mm: float = 220.0,
        expected_h_mm: float = 140.0,
    ) -> Dict[str, Any]:
        """记录当前末端位置作为 L2 标定点：slot in {'p0', 'p1', 'p2'}。"""
        if slot not in ("p0", "p1", "p2"):
            return {"ok": False, "error": "slot 必须是 p0 / p1 / p2"}
        pt = np.array([float(pose["x"]), float(pose["y"]), float(pose["z"])], dtype=np.float64)
        quat = (
            float(pose["qx"]),
            float(pose["qy"]),
            float(pose["qz"]),
            float(pose["qw"]),
        )
        with self._lock:
            self._expected_w_mm = float(expected_w_mm)
            self._expected_h_mm = float(expected_h_mm)
            if slot == "p0":
                self._p0 = pt
                self._ref_quat = quat
            elif slot == "p1":
                self._p1 = pt
                if self._ref_quat is None:
                    self._ref_quat = quat
            else:
                self._p2 = pt
                if self._ref_quat is None:
                    self._ref_quat = quat
            self._solve_alignment_unlocked()
            self._save_alignment_unlocked()
            return {"ok": True, "alignment": self._alignment_status_unlocked()}

    def clear_alignment(self) -> Dict[str, Any]:
        with self._lock:
            self._p0 = None
            self._p1 = None
            self._p2 = None
            self._ref_quat = None
            self._ex = None
            self._ey = None
            self._ez = None
            self._metrics = None
            self._save_alignment_unlocked()
            return {"ok": True, "alignment": self._alignment_status_unlocked()}

    def get_alignment_status(self) -> Dict[str, Any]:
        with self._lock:
            return self._alignment_status_unlocked()

    def _alignment_status_unlocked(self) -> Dict[str, Any]:
        return {
            "ready": self._ex is not None,
            "has_p0": self._p0 is not None,
            "has_p1": self._p1 is not None,
            "has_p2": self._p2 is not None,
            "p0_mm": [round(v * 1000.0, 1) for v in self._p0.tolist()] if self._p0 is not None else None,
            "p1_mm": [round(v * 1000.0, 1) for v in self._p1.tolist()] if self._p1 is not None else None,
            "p2_mm": [round(v * 1000.0, 1) for v in self._p2.tolist()] if self._p2 is not None else None,
            "metrics": self._metrics,
        }

    def table_to_base_pose(
        self,
        x_mm: float,
        y_mm: float,
        z_offset_mm: float = 30.0,
    ) -> Tuple[Optional[Dict[str, float]], Optional[str]]:
        """把桌面坐标 (x_mm, y_mm) + 桌面上方悬停高度 z_offset_mm 转为基座 6D 位姿（米 + 四元数）。"""
        z_off = float(z_offset_mm)
        if z_off < MIN_SAFE_Z_OFFSET_MM or z_off > MAX_SAFE_Z_OFFSET_MM:
            return (
                None,
                f"安全悬停高度 z_offset_mm={z_off:.1f} 超出允许范围 [{MIN_SAFE_Z_OFFSET_MM:.0f}, {MAX_SAFE_Z_OFFSET_MM:.0f}] mm",
            )
        with self._lock:
            if self._p0 is None or self._ex is None or self._ey is None or self._ez is None:
                return None, "尚未完成 L2 三点桌面标定（请先依次记录 ID0 / ID1 / ID3）"
            pos = (
                self._p0
                + (float(x_mm) / 1000.0) * self._ex
                + (float(y_mm) / 1000.0) * self._ey
                + (z_off / 1000.0) * self._ez
            )
            quat = self._ref_quat

        pose: Dict[str, float] = {
            "x": round(float(pos[0]), 5),
            "y": round(float(pos[1]), 5),
            "z": round(float(pos[2]), 5),
        }
        if quat is not None:
            pose.update({"qx": quat[0], "qy": quat[1], "qz": quat[2], "qw": quat[3]})
        return pose, None
