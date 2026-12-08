import logging
import math
import threading
import time
import urllib.request
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import (
    ESP32_CONNECT_TIMEOUT,
    ESP32_RECONNECT_INTERVAL,
    ESP32_STREAM_URL,
    FRAME_HEIGHT,
    FRAME_WIDTH,
)

logger = logging.getLogger("vision_cockpit.camera")


class ESP32CameraStream:
    """
    低延迟 ESP32-S3 MJPEG 单连接拉流线程。
    - 直接解析 HTTP MJPEG 字节流中的 JPEG 帧，避免 OpenCV/FFmpeg 内部缓存导致的延迟积压。
    - 只保留最新一帧，旧帧自动丢弃。
    - 断连时自动重连，并生成动态模拟占位画面，保证后端与前端不崩溃。
    """

    def __init__(self, stream_url: str = ESP32_STREAM_URL) -> None:
        self.stream_url = stream_url
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._connected: bool = False
        self._last_error: str = "等待连接..."
        self._last_frame_ts: float = 0.0
        self._url_version: int = 0
        self._active_resp = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="ESP32-Camera-Reader",
            daemon=True,
        )
        self._thread.start()
        logger.info("ESP32 拉流后台线程已启动，目标地址: %s", self.stream_url)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        logger.info("ESP32 拉流后台线程已停止")

    def set_stream_url(self, new_url: str) -> str:
        """支持在运行期动态切换 ESP32 图传地址（自动补全 http:// 和 /stream）。"""
        url = (new_url or "").strip()
        if not url:
            return self.stream_url
        if not url.startswith(("http://", "https://")):
            url = "http://" + url
        # 若只输入了 IP 或域名（无路径），自动补上 /stream
        after_scheme = url.split("://", 1)[1]
        if "/" not in after_scheme:
            url = url.rstrip("/") + "/stream"

        with self._lock:
            self.stream_url = url
            self._url_version += 1
            self._connected = False
            self._last_error = "正在切换图传源..."
            resp = self._active_resp
        if resp is not None:
            try:
                resp.close()
            except Exception:
                pass
        logger.info("已动态切换 ESP32 图传地址为: %s", url)
        return url

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def get_latest_frame(self) -> Tuple[np.ndarray, int, bool]:
        """
        返回 (frame_bgr, frame_seq, is_connected)。
        如果 ESP32 暂未连接或超时无帧，返回动态生成的模拟占位画面。
        """
        with self._lock:
            connected = self._connected
            frame = self._latest_frame
            seq = self._frame_seq
            err = self._last_error
            last_ts = self._last_frame_ts

        if connected and frame is not None and (time.time() - last_ts) < 4.0:
            return frame.copy(), seq, True

        placeholder = self._render_placeholder_frame(err)
        return placeholder, seq, False

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._consume_mjpeg_stream()
            except Exception as exc:
                msg = f"{type(exc).__name__}: {exc}"
                with self._lock:
                    if self._connected or self._last_error != msg:
                        logger.warning("ESP32 图传断连 (%s)，%.1fs 后重连...", msg, ESP32_RECONNECT_INTERVAL)
                    self._connected = False
                    self._last_error = msg

            # 可中断的等待重连
            self._stop_event.wait(ESP32_RECONNECT_INTERVAL)

    def _consume_mjpeg_stream(self) -> None:
        with self._lock:
            target_url = self.stream_url
            my_ver = self._url_version

        req = urllib.request.Request(
            target_url,
            headers={"User-Agent": "VisionCockpit/1.0", "Connection": "keep-alive"},
        )
        # 显式绕过系统代理，确保局域网 IP / .local 域名直连不被代理劫持
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=ESP32_CONNECT_TIMEOUT) as resp:
            if resp.status != 200:
                raise ConnectionError(f"HTTP {resp.status}")

            logger.info("已成功连接 ESP32-S3 视频流: %s", target_url)
            with self._lock:
                self._active_resp = resp
                self._connected = True
                self._last_error = ""

            buffer = bytearray()
            read_fn = getattr(resp, "read1", resp.read)
            try:
                while not self._stop_event.is_set():
                    with self._lock:
                        if self._url_version != my_ver:
                            break
                    # 使用 read1 避免等满 16KB 缓冲才返回，收到完整帧立即解码出图
                    chunk = read_fn(4096)
                    if not chunk:
                        raise ConnectionError("远端关闭了 MJPEG 流")
                    buffer.extend(chunk)

                    # 防御性限流：如果缓冲异常膨胀，只保留尾部最新数据，彻底杜绝延迟积压
                    if len(buffer) > 512 * 1024:
                        del buffer[:-128 * 1024]

                    # 提取缓冲区内最新的一张完整 JPEG（直接跳过积压旧帧）
                    latest_jpeg = None
                    while True:
                        start = buffer.find(b"\xff\xd8")
                        if start == -1:
                            if len(buffer) > 4096:
                                buffer.clear()
                            break
                        end = buffer.find(b"\xff\xd9", start + 2)
                        if end == -1:
                            if start > 0:
                                del buffer[:start]
                            break
                        latest_jpeg = bytes(buffer[start : end + 2])
                        del buffer[: end + 2]

                    if latest_jpeg is not None:
                        arr = np.frombuffer(latest_jpeg, dtype=np.uint8)
                        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if frame is not None:
                            if frame.shape[1] != FRAME_WIDTH or frame.shape[0] != FRAME_HEIGHT:
                                frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
                            with self._lock:
                                self._latest_frame = frame
                                self._frame_seq += 1
                                self._last_frame_ts = time.time()
                                self._connected = True
            finally:
                with self._lock:
                    if self._active_resp is resp:
                        self._active_resp = None

    def _render_placeholder_frame(self, error_text: str) -> np.ndarray:
        """生成带 GTA 复古琥珀/青色雷达氛围的模拟占位画面。"""
        frame = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
        # 温暖暗色渐变背景 (BGR)
        y_grad = np.linspace(24, 46, FRAME_HEIGHT, dtype=np.uint8)[:, None]
        frame[:, :, 0] = np.clip(y_grad - 8, 12, 50)
        frame[:, :, 1] = np.clip(y_grad, 18, 52)
        frame[:, :, 2] = np.clip(y_grad + 14, 24, 68)

        # 透视网格线
        grid_color = (55, 80, 110)
        for x in range(0, FRAME_WIDTH, 40):
            cv2.line(frame, (x, 0), (x, FRAME_HEIGHT), grid_color, 1)
        for y in range(0, FRAME_HEIGHT, 40):
            cv2.line(frame, (0, y), (FRAME_WIDTH, y), grid_color, 1)

        # 动态雷达扫描线
        t = time.time()
        scan_y = int(((t * 110) % FRAME_HEIGHT))
        cv2.line(frame, (0, scan_y), (FRAME_WIDTH, scan_y), (60, 195, 255), 2)

        # 中心准星圆环
        cx, cy = FRAME_WIDTH // 2, FRAME_HEIGHT // 2
        radius = int(52 + 8 * math.sin(t * 3.0))
        cv2.circle(frame, (cx, cy), radius, (60, 195, 255), 2)
        cv2.circle(frame, (cx, cy), 6, (60, 195, 255), -1)

        # 提示文本
        cv2.rectangle(frame, (24, 24), (FRAME_WIDTH - 24, 126), (18, 22, 32), -1)
        cv2.rectangle(frame, (24, 24), (FRAME_WIDTH - 24, 126), (70, 180, 245), 2)
        cv2.putText(
            frame,
            "ESP32-S3 CAM SIGNAL LOST - STANDBY MODE",
            (40, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (80, 210, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"TARGET: {self.stream_url}",
            (40, 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (200, 220, 235),
            1,
            cv2.LINE_AA,
        )
        short_err = (error_text or "Reconnecting...")[:58]
        cv2.putText(
            frame,
            f"STATUS: {short_err}",
            (40, 114),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (130, 175, 255),
            1,
            cv2.LINE_AA,
        )

        # 底部时间码
        ts_str = time.strftime("%H:%M:%S")
        cv2.putText(
            frame,
            f"SIMULATED FEED | AUTO-RECONNECT ACTIVE | {ts_str}",
            (30, FRAME_HEIGHT - 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (160, 195, 215),
            1,
            cv2.LINE_AA,
        )
        return frame
