import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .camera_stream import ESP32CameraStream
from .config import (
    ESP32_STREAM_URL,
    FRONTEND_DIR,
    VIDEO_STREAM_FPS,
    WS_PUSH_HZ,
)
from .detector import VisionDetector
from .vehicle_bridge import VehicleBridge

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("vision_cockpit.app")

camera_stream = ESP32CameraStream(ESP32_STREAM_URL)
vision_detector = VisionDetector(camera_stream)
vehicle_bridge = VehicleBridge()


@asynccontextmanager
async def lifespan(app: FastAPI):
    camera_stream.start()
    vision_detector.start()
    vehicle_bridge.start()
    try:
        yield
    finally:
        vehicle_bridge.stop()
        vision_detector.stop()
        camera_stream.stop()


app = FastAPI(title="ESP32-S3 FSD 实时 3D 视觉感知中控", lifespan=lifespan)

# 挂载本地静态资源（如 Three.js，避免 iPad 局域网访问外网 CDN 卡顿）
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/ironman")
async def ironman_visor() -> FileResponse:
    """MARK-85 J.A.R.V.I.S. 钢铁侠战甲面甲 & 第三人称走路头盔模式。"""
    return FileResponse(str(FRONTEND_DIR / "ironman.html"))


@app.get("/api/status")
async def api_status() -> JSONResponse:
    perception = vision_detector.get_perception_snapshot()
    vehicle = vehicle_bridge.get_state()
    _, bin_seq = vision_detector.get_latest_binary_3d()
    return JSONResponse(
        {
            "status": "ok",
            "esp32_url": camera_stream.stream_url,
            "camera_connected": perception["camera_connected"],
            "device": perception["device"],
            "depth_ready": perception["depth_ready"],
            "depth_frames": bin_seq,
            "fps": perception["fps"],
            "targets_count": len(perception["targets"]),
            "vehicle": vehicle,
        }
    )


async def _mjpeg_generator(mode: str = "rgb") -> AsyncGenerator[bytes, None]:
    interval = 1.0 / max(1.0, VIDEO_STREAM_FPS)
    while True:
        if mode == "depth":
            jpeg = vision_detector.get_latest_depth_jpeg()
        elif mode == "raw":
            jpeg = vision_detector.get_latest_raw_jpeg()
        elif mode == "clean":
            jpeg = vision_detector.get_latest_clean_jpeg()
        else:
            jpeg = vision_detector.get_latest_jpeg()
        if jpeg:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(jpeg)).encode("ascii") + b"\r\n\r\n"
                + jpeg
                + b"\r\n"
            )
        await asyncio.sleep(interval)


@app.get("/video_feed")
async def video_feed() -> StreamingResponse:
    """转发去波纹 + YOLOv8 检测框的 MJPEG 流。"""
    return StreamingResponse(
        _mjpeg_generator(mode="rgb"),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.get("/raw_feed")
async def raw_feed() -> StreamingResponse:
    """转发 ESP32-S3 原始画面 MJPEG 流（用于对比去波纹效果）。"""
    return StreamingResponse(
        _mjpeg_generator(mode="raw"),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.get("/clean_feed")
async def clean_feed() -> StreamingResponse:
    """转发去波纹纯净 RGB 流（无调试方框，专供钢铁侠 HUD 矢量叠加）。"""
    return StreamingResponse(
        _mjpeg_generator(mode="clean"),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.get("/depth_feed")
async def depth_feed() -> StreamingResponse:
    """转发 Depth Anything V2 实时伪彩色深度图 MJPEG 流。"""
    return StreamingResponse(
        _mjpeg_generator(mode="depth"),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Access-Control-Allow-Origin": "*",
        },
    )


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await ws.accept()
    client_host = ws.client.host if ws.client else "unknown"
    logger.info("WebSocket 客户端已连接: %s", client_host)

    push_interval = 1.0 / max(5.0, WS_PUSH_HZ)

    async def sender_loop() -> None:
        last_sent_bin_seq = -1
        while True:
            perception = vision_detector.get_perception_snapshot()
            vehicle = vehicle_bridge.get_state()
            payload = {
                "type": "perception",
                "ts": round(time.time(), 3),
                "fps": perception["fps"],
                "camera_connected": perception["camera_connected"],
                "esp32_url": camera_stream.stream_url,
                "device": perception["device"],
                "depth_ready": perception["depth_ready"],
                "center_min_z": perception["center_min_z"],
                "mode": vehicle["mode"],
                "vehicle": vehicle,
                "targets": perception["targets"],
            }
            await ws.send_text(json.dumps(payload, ensure_ascii=False))

            # 若有新的 80x60 稠密深度 3D 帧，紧接着以原生二进制帧零拷贝推送
            bin_data, bin_seq = vision_detector.get_latest_binary_3d()
            if bin_data and bin_seq != last_sent_bin_seq:
                await ws.send_bytes(bin_data)
                last_sent_bin_seq = bin_seq

            await asyncio.sleep(push_interval)

    async def receiver_loop() -> None:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            msg_type = msg.get("type")
            if msg_type == "joystick":
                vehicle_bridge.handle_joystick(
                    vx=float(msg.get("vx", 0.0)),
                    wz=float(msg.get("wz", 0.0)),
                )
            elif msg_type == "navigate":
                if "target_x" in msg and "target_z" in msg:
                    vehicle_bridge.handle_navigate_target(
                        target_x=float(msg["target_x"]),
                        target_z=float(msg["target_z"]),
                    )
            elif msg_type == "cancel_nav":
                vehicle_bridge.cancel_navigation()
            elif msg_type == "stop":
                vehicle_bridge.emergency_stop()
            elif msg_type == "calibrate":
                vision_detector.set_calibration(
                    pitch_deg=msg.get("pitch_deg"),
                    depth_scale=msg.get("depth_scale"),
                    cam_height_m=msg.get("cam_height_m"),
                    floor_thresh_m=msg.get("floor_thresh_m"),
                    deband_strength=msg.get("deband_strength"),
                    temporal_smooth=msg.get("temporal_smooth"),
                    edge_only=msg.get("edge_only"),
                    reset_occ=bool(msg.get("reset_occ", False)),
                )
            elif msg_type == "set_camera_url":
                new_url = msg.get("url", "")
                if isinstance(new_url, str) and new_url.strip():
                    camera_stream.set_stream_url(new_url)

    sender_task = asyncio.create_task(sender_loop())
    receiver_task = asyncio.create_task(receiver_loop())
    try:
        done, pending = await asyncio.wait(
            {sender_task, receiver_task},
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in done:
            exc = task.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, asyncio.CancelledError)):
                logger.debug("WebSocket 任务结束异常: %s", exc)
    except WebSocketDisconnect:
        pass
    finally:
        sender_task.cancel()
        receiver_task.cancel()
        if vehicle_bridge.get_state().get("mode") == "MANUAL":
            vehicle_bridge.handle_joystick(0.0, 0.0)
        logger.info("WebSocket 客户端已断开: %s", client_host)
