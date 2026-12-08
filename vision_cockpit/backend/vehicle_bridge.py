import logging
import socket
import struct
import threading
import time
from typing import Any, Dict, Optional

from .config import (
    STM32_SERIAL_BAUDRATE,
    STM32_SERIAL_ENABLED,
    STM32_SERIAL_PORT,
    STM32_UDP_ENABLED,
    STM32_UDP_HOST,
    STM32_UDP_PORT,
)

logger = logging.getLogger("vision_cockpit.vehicle")


class VehicleBridge:
    """
    控车指令桥接模块：
    - 统一接收来自 WebSocket 的手动摇杆 (vx, wz) 和 3D 地面导航目标点 (target_x, target_z)。
    - 当前阶段在终端打印格式化日志并维护车辆状态/模式。
    - 已预留 STM32 串口（PySerial）与 UDP 转发接口函数，后续接上底盘只需开启配置即可。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._mode: str = "STANDBY"  # STANDBY | MANUAL | NAVIGATING
        self._vx: float = 0.0
        self._wz: float = 0.0
        self._target: Optional[Dict[str, float]] = None
        self._last_cmd_ts: float = 0.0
        self._last_log_ts: float = 0.0

        self._serial = None
        self._udp_sock: Optional[socket.socket] = None

    def start(self) -> None:
        if STM32_SERIAL_ENABLED:
            self._init_serial()
        if STM32_UDP_ENABLED:
            self._init_udp()
        logger.info(
            "VehicleBridge 已就绪 (Serial=%s, UDP=%s, 当前模式=日志模拟转发)",
            STM32_SERIAL_ENABLED,
            STM32_UDP_ENABLED,
        )

    def stop(self) -> None:
        self.emergency_stop()
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except Exception:
                pass
            self._udp_sock = None

    def handle_joystick(self, vx: float, wz: float) -> Dict[str, Any]:
        """处理前端虚拟摇杆下发的线速度 vx [-1, 1] 和角速度 wz [-1, 1]。"""
        vx = max(-1.0, min(1.0, float(vx)))
        wz = max(-1.0, min(1.0, float(wz)))
        is_idle = abs(vx) < 0.02 and abs(wz) < 0.02

        now = time.time()
        with self._lock:
            self._vx = 0.0 if is_idle else round(vx, 3)
            self._wz = 0.0 if is_idle else round(wz, 3)
            self._last_cmd_ts = now

            if not is_idle:
                # 手动接管具有最高优先级，自动覆盖巡航目标
                self._mode = "MANUAL"
                self._target = None
            elif self._mode == "MANUAL":
                self._mode = "STANDBY"

            should_log = (now - self._last_log_ts) >= 0.25 or is_idle
            if should_log:
                self._last_log_ts = now

            state = self._snapshot_unlocked()

        if should_log:
            logger.info("[CMD][JOYSTICK] vx=%+.2f, wz=%+.2f | mode=%s", self._vx, self._wz, state["mode"])

        # 预留转发至 STM32 底盘
        self.send_velocity_to_stm32(self._vx, self._wz)
        return state

    def handle_navigate_target(self, target_x: float, target_z: float) -> Dict[str, Any]:
        """处理前端点击 3D 地面生成的局部目标点 (单位: 米)。"""
        tx = round(max(-8.0, min(8.0, float(target_x))), 3)
        tz = round(max(0.2, min(12.0, float(target_z))), 3)

        with self._lock:
            self._target = {"x": tx, "z": tz}
            self._vx = 0.0
            self._wz = 0.0
            self._mode = "NAVIGATING"
            self._last_cmd_ts = time.time()
            state = self._snapshot_unlocked()

        logger.info("[CMD][WAYPOINT] target_x=%+.2fm, target_z=%.2fm | mode=%s", tx, tz, state["mode"])
        self.send_waypoint_to_stm32(tx, tz)
        return state

    def cancel_navigation(self) -> Dict[str, Any]:
        with self._lock:
            self._target = None
            self._vx = 0.0
            self._wz = 0.0
            self._mode = "STANDBY"
            state = self._snapshot_unlocked()
        logger.info("[CMD][CANCEL_NAV] 已取消导航目标，切回巡航待命")
        self.send_velocity_to_stm32(0.0, 0.0)
        return state

    def emergency_stop(self) -> Dict[str, Any]:
        with self._lock:
            self._vx = 0.0
            self._wz = 0.0
            self._target = None
            self._mode = "STANDBY"
            state = self._snapshot_unlocked()
        logger.warning("[CMD][E-STOP] 触发急停指令 vx=0.00, wz=0.00")
        self.send_velocity_to_stm32(0.0, 0.0)
        return state

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            # 手动指令超 1.5s 无更新时自动回到待命，防止客户端异常断开导致小车失控
            if self._mode == "MANUAL" and (time.time() - self._last_cmd_ts) > 1.5:
                self._vx = 0.0
                self._wz = 0.0
                self._mode = "STANDBY"
            return self._snapshot_unlocked()

    def _snapshot_unlocked(self) -> Dict[str, Any]:
        return {
            "mode": self._mode,
            "vx": self._vx,
            "wz": self._wz,
            "target": self._target,
        }

    # =========================================================================
    # 以下为预留的 STM32 硬件转发接口（串口 / UDP）
    # 协议示例: [0xAA, 0x55, cmd_type(1B), float1(4B), float2(4B), checksum(1B)]
    # =========================================================================

    def _init_serial(self) -> None:
        try:
            import serial  # type: ignore

            self._serial = serial.Serial(
                port=STM32_SERIAL_PORT,
                baudrate=STM32_SERIAL_BAUDRATE,
                timeout=0.1,
            )
            logger.info("STM32 串口已打开: %s @ %d", STM32_SERIAL_PORT, STM32_SERIAL_BAUDRATE)
        except Exception as exc:
            logger.error("打开 STM32 串口失败 (%s): %s", STM32_SERIAL_PORT, exc)
            self._serial = None

    def _init_udp(self) -> None:
        self._udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        logger.info("STM32 UDP 转发已就绪 -> %s:%d", STM32_UDP_HOST, STM32_UDP_PORT)

    @staticmethod
    def _pack_stm32_frame(cmd_type: int, val1: float, val2: float) -> bytes:
        payload = struct.pack("<BBff", 0xAA, cmd_type, float(val1), float(val2))
        checksum = sum(payload) & 0xFF
        return b"\x55" + payload + bytes([checksum])

    def _dispatch_raw(self, packet: bytes) -> None:
        if self._serial is not None:
            try:
                self._serial.write(packet)
            except Exception as exc:
                logger.error("STM32 串口发送失败: %s", exc)
        if self._udp_sock is not None:
            try:
                self._udp_sock.sendto(packet, (STM32_UDP_HOST, STM32_UDP_PORT))
            except Exception as exc:
                logger.error("STM32 UDP 发送失败: %s", exc)

    def send_velocity_to_stm32(self, vx: float, wz: float) -> None:
        """预留接口：下发底盘速度控制帧 (cmd_type=0x01)。"""
        if not (STM32_SERIAL_ENABLED or STM32_UDP_ENABLED):
            return
        packet = self._pack_stm32_frame(0x01, vx, wz)
        self._dispatch_raw(packet)

    def send_waypoint_to_stm32(self, target_x: float, target_z: float) -> None:
        """预留接口：下发局部导航目标点帧 (cmd_type=0x02)。"""
        if not (STM32_SERIAL_ENABLED or STM32_UDP_ENABLED):
            return
        packet = self._pack_stm32_frame(0x02, target_x, target_z)
        self._dispatch_raw(packet)
