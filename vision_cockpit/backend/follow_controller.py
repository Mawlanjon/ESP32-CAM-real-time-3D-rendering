import logging
import math
import threading
import time
from typing import Any, Dict, Optional, Tuple

from .arm_bridge import ArmBridge
from .table_objects import TableObjectDetector
from .table_workspace import TableWorkspace

logger = logging.getLogger("vision_cockpit.follow")


class FollowController:
    """
    L5「猫捉老鼠」看-停-动（Look-then-Move）自动跟随状态机：
    - 状态流转：OFF -> WATCHING -> STABILIZING (物体静止 >= settle_sec) -> MOVING -> COOLDOWN -> WATCHING
    - 安全保障：
      1. 只有当目标位置相对上次落点移动超过 deadband_mm（默认 15mm）且静止稳定 >= 1.5s 才触发移动
      2. 每次规划与执行依然严格经过 VM 端四重防甩臂安全锁（笛卡尔防翻转/摆幅/角速度/起点复检）
      3. 一旦检测到相机偏移（camera_bumped）或按急停（STOP），立刻自动停止 L5 跟随
    """

    def __init__(
        self,
        table_workspace: TableWorkspace,
        table_objects: TableObjectDetector,
        arm_bridge: ArmBridge,
    ) -> None:
        self._ws = table_workspace
        self._objs = table_objects
        self._arm = arm_bridge

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._enabled: bool = False
        self._state: str = "OFF"  # OFF | WATCHING | STABILIZING | MOVING | COOLDOWN
        self._message: str = "未开启"

        # 可调参数
        self._hover_z_mm: float = 50.0
        self._speed_scale: float = 0.05
        self._settle_sec: float = 1.5
        self._deadband_mm: float = 15.0
        self._settle_jitter_mm: float = 8.0
        self._cooldown_sec: float = 1.5

        # 运行时状态
        self._cand_pos: Optional[Tuple[float, float]] = None
        self._cand_label: str = ""
        self._stable_since: float = 0.0
        self._last_cmd_pos: Optional[Tuple[float, float]] = None
        self._cooldown_until: float = 0.0
        self._follow_count: int = 0

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="L5-Follow-Worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self.set_enabled(False, reason="已停止")
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def set_enabled(self, enabled: bool, reason: str = "") -> Dict[str, Any]:
        with self._lock:
            self._enabled = bool(enabled)
            self._cand_pos = None
            self._stable_since = 0.0
            self._cooldown_until = 0.0
            if self._enabled:
                self._state = "WATCHING"
                self._message = "已开启，正在观察桌面目标..."
            else:
                self._state = "OFF"
                self._message = reason or "未开启"
            return self._status_unlocked()

    def update_config(
        self,
        enabled: Optional[bool] = None,
        hover_z_mm: Optional[float] = None,
        speed_scale: Optional[float] = None,
        settle_sec: Optional[float] = None,
        deadband_mm: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if hover_z_mm is not None:
                self._hover_z_mm = max(15.0, min(300.0, float(hover_z_mm)))
            if speed_scale is not None:
                self._speed_scale = max(0.01, min(0.15, float(speed_scale)))
            if settle_sec is not None:
                self._settle_sec = max(0.5, min(5.0, float(settle_sec)))
            if deadband_mm is not None:
                self._deadband_mm = max(5.0, min(100.0, float(deadband_mm)))

        if enabled is not None:
            if enabled:
                # 开启 L5 前确认前置条件就绪
                ws_st = self._ws.get_status()
                al_st = self._arm.get_alignment_status()
                if not ws_st.get("calibrated"):
                    return {**self.get_status(), "error": "请先完成 L1 桌面 ArUco 标定"}
                if not al_st.get("ready"):
                    return {**self.get_status(), "error": "请先完成 L2 三点桌面→基座标定"}
                # 自动打开 L4 识别，省去手动多点一次
                if not self._objs.get_status().get("enabled"):
                    self._objs.update_config(enabled=True)
            return self.set_enabled(enabled)

        return self.get_status()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return self._status_unlocked()

    def _status_unlocked(self) -> Dict[str, Any]:
        now = time.time()
        stable_progress = 0.0
        if self._state == "STABILIZING" and self._stable_since > 0.0 and self._settle_sec > 0.0:
            stable_progress = min(1.0, max(0.0, (now - self._stable_since) / self._settle_sec))
        return {
            "enabled": self._enabled,
            "state": self._state,
            "message": self._message,
            "hover_z_mm": self._hover_z_mm,
            "speed_scale": self._speed_scale,
            "settle_sec": self._settle_sec,
            "deadband_mm": self._deadband_mm,
            "stable_progress": round(stable_progress, 2),
            "follow_count": self._follow_count,
            "last_cmd_mm": [round(self._last_cmd_pos[0], 1), round(self._last_cmd_pos[1], 1)]
            if self._last_cmd_pos is not None
            else None,
            "cand_mm": [round(self._cand_pos[0], 1), round(self._cand_pos[1], 1)]
            if self._cand_pos is not None
            else None,
            "cand_label": self._cand_label,
        }

    def step_once(self) -> None:
        """单步状态机推进（拆出此函数方便单元测试直接验证状态流转）。"""
        now = time.time()
        with self._lock:
            if not self._enabled:
                return
            state = self._state
            hover_z = self._hover_z_mm
            speed = self._speed_scale
            settle_sec = self._settle_sec
            deadband = self._deadband_mm
            jitter = self._settle_jitter_mm
            cooldown_until = self._cooldown_until
            last_cmd = self._last_cmd_pos

        # 安全检查：若相机被碰歪，立即自动暂停 L5
        ws_st = self._ws.get_status()
        if ws_st.get("camera_bumped"):
            self.set_enabled(False, reason="检测到相机偏移，L5 已自动暂停！")
            return
        if not ws_st.get("calibrated"):
            with self._lock:
                self._state = "WATCHING"
                self._cand_pos = None
                self._message = "等待 L1 桌面标定..."
            return

        if state == "COOLDOWN":
            if now < cooldown_until:
                return
            with self._lock:
                self._state = "WATCHING"
                self._message = "冷却结束，继续观察目标..."
            return

        if state == "MOVING":
            return

        # 读取 L4 识别到的首要目标 (#1)
        l4_st = self._objs.get_status()
        objs = l4_st.get("objects") or []
        if not l4_st.get("enabled") or not objs:
            with self._lock:
                self._state = "WATCHING"
                self._cand_pos = None
                self._stable_since = 0.0
                self._message = "未检测到桌面目标，等待放置物体..."
            return

        top = objs[0]
        tx, ty = float(top["x_mm"]), float(top["y_mm"])
        label = str(top.get("label", "目标"))

        # 死区检查：若目标仍在当前已对准位置附近，不重复运动
        if last_cmd is not None and math.hypot(tx - last_cmd[0], ty - last_cmd[1]) < deadband:
            with self._lock:
                self._state = "WATCHING"
                self._cand_pos = None
                self._stable_since = 0.0
                self._message = f"已对准 [{label}] ({tx:.1f}, {ty:.1f}) mm，等待挪动..."
            return

        # 静止防抖（等待手撤走、物体停稳）
        should_move = False
        with self._lock:
            if self._cand_pos is None or math.hypot(tx - self._cand_pos[0], ty - self._cand_pos[1]) > jitter:
                self._cand_pos = (tx, ty)
                self._cand_label = label
                self._stable_since = now
                self._state = "STABILIZING"
                self._message = f"发现 [{label}] ({tx:.1f}, {ty:.1f}) mm，等待静止..."
            else:
                # 微小移动平滑更新候选中心
                self._cand_pos = (0.7 * self._cand_pos[0] + 0.3 * tx, 0.7 * self._cand_pos[1] + 0.3 * ty)
                self._cand_label = label
                elapsed = now - self._stable_since
                if elapsed >= settle_sec:
                    self._state = "MOVING"
                    self._message = f"目标已静止，正在规划并跟随 [{label}]..."
                    target_xy = self._cand_pos
                    should_move = True
                else:
                    self._state = "STABILIZING"
                    self._message = f"等待 [{label}] 静止 ({elapsed:.1f}/{settle_sec:.1f}s)..."

        if not should_move:
            return

        # 执行规划 -> 校验 -> 移动
        cx, cy = target_xy
        pose, err = self._arm.table_to_base_pose(cx, cy, hover_z)
        if err or pose is None:
            self._arm.append_history("L5 跟随", False, err or "坐标变换失败")
            with self._lock:
                self._state = "COOLDOWN"
                self._cooldown_until = time.time() + 2.5
                self._cand_pos = None
                self._message = f"跳过：{err}"
            return

        pose["speed_scale"] = speed
        plan_res = self._arm.plan_pose(pose)
        if not plan_res.get("ok"):
            p_err = str(plan_res.get("error") or "规划失败")
            self._arm.append_history("L5 跟随", False, f"桌面 ({cx:.1f}, {cy:.1f}) 规划拦截: {p_err}")
            with self._lock:
                self._state = "COOLDOWN"
                self._cooldown_until = time.time() + 2.5
                self._cand_pos = None
                self._message = f"规划未通过（已安全跳过）：{p_err}"
            return

        # 执行前再确认 L5 没有被用户暂停/急停
        with self._lock:
            if not self._enabled:
                return

        plan_id = str(plan_res["plan_id"])
        exec_res = self._arm.execute_plan(plan_id)
        if exec_res.get("ok"):
            self._arm.append_history(
                "L5 跟随",
                True,
                f"自动跟随 [{label}] 桌面 ({cx:.1f}, {cy:.1f}) +{hover_z:.0f}mm | 位移 {plan_res.get('distance_mm', '--')} mm",
                {"plan_id": plan_id},
            )
            with self._lock:
                self._last_cmd_pos = (cx, cy)
                self._follow_count += 1
                self._cand_pos = None
                if self._enabled:
                    self._state = "COOLDOWN"
                    self._cooldown_until = time.time() + self._cooldown_sec
                    self._message = f"已跟上 [{label}] ({cx:.1f}, {cy:.1f}) mm！"
        else:
            e_err = str(exec_res.get("error") or "执行失败")
            self._arm.append_history("L5 跟随", False, f"执行失败 ({plan_id}): {e_err}", {"plan_id": plan_id})
            # 执行失败时自动暂停 L5，防止连续失败重试触发底层异常
            self.set_enabled(False, reason=f"执行失败已自动暂停：{e_err}")

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.step_once()
            except Exception as exc:
                logger.exception("L5 跟随循环异常: %s", exc)
                self.set_enabled(False, reason=f"内部异常已自动暂停: {exc}")
            time.sleep(0.15)
