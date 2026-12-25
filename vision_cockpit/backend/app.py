import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .arm_bridge import ArmBridge
from .camera_stream import ESP32CameraStream
from .config import (
    ARM_BRIDGE_URL,
    ESP32_STREAM_URL,
    FRONTEND_DIR,
    VIDEO_STREAM_FPS,
    WS_PUSH_HZ,
)
from .detector import VisionDetector
from .follow_controller import FollowController
from .table_objects import TableObjectDetector
from .table_workspace import TableWorkspace, generate_printable_mat_png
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
table_workspace = TableWorkspace()
table_objects = TableObjectDetector()
arm_bridge = ArmBridge(ARM_BRIDGE_URL)
follow_controller = FollowController(table_workspace, table_objects, arm_bridge)


class TableConfigRequest(BaseModel):
    width_mm: float | None = None
    height_mm: float | None = None
    marker_size_mm: float | None = None
    grid_step_mm: float | None = None
    use_corners: bool | None = None


class TableLockRequest(BaseModel):
    locked: bool


class CameraUrlRequest(BaseModel):
    url: str


class ArmUrlRequest(BaseModel):
    url: str


class ArmPlanRequest(BaseModel):
    x: float | None = None
    y: float | None = None
    z: float | None = None
    dx: float | None = None
    dy: float | None = None
    dz: float | None = None
    qx: float | None = None
    qy: float | None = None
    qz: float | None = None
    qw: float | None = None
    speed_scale: float = 0.05


class ArmPlanTableRequest(BaseModel):
    x_mm: float
    y_mm: float
    z_offset_mm: float = 30.0
    speed_scale: float = 0.05


class TablePoint2D(BaseModel):
    x_mm: float
    y_mm: float
    z_offset_mm: float | None = None


class ArmPlanTablePathRequest(BaseModel):
    points: list[TablePoint2D]
    z_offset_mm: float = 40.0
    speed_scale: float = 0.05
    name: str = "自由画线"


class ArmExecuteRequest(BaseModel):
    plan_id: str


class ArmCalibRecordRequest(BaseModel):
    slot: str  # "p0" | "p1" | "p2"


class L4ConfigRequest(BaseModel):
    enabled: bool | None = None
    mode: str | None = None        # "color" | "yolo"
    color: str | None = None       # "any" | "red" | "green" | "blue" | "yellow"
    min_area_px: int | None = None


class L5ConfigRequest(BaseModel):
    enabled: bool | None = None
    hover_z_mm: float | None = None
    speed_scale: float | None = None
    settle_sec: float | None = None
    deadband_mm: float | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    camera_stream.start()
    vision_detector.start()
    vehicle_bridge.start()
    follow_controller.start()
    try:
        yield
    finally:
        follow_controller.stop()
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


@app.get("/arm")
async def arm_workbench() -> FileResponse:
    """L1 外置固定相机桌面标定与机械臂视觉工作台。"""
    return FileResponse(str(FRONTEND_DIR / "arm.html"))


@app.get("/api/table/status")
async def api_table_status() -> JSONResponse:
    status = table_workspace.get_status()
    status["camera_connected"] = camera_stream.is_connected
    status["esp32_url"] = camera_stream.stream_url
    return JSONResponse(status)


@app.post("/api/table/config")
async def api_table_config(req: TableConfigRequest) -> JSONResponse:
    status = table_workspace.update_config(
        width_mm=req.width_mm,
        height_mm=req.height_mm,
        marker_size_mm=req.marker_size_mm,
        grid_step_mm=req.grid_step_mm,
        use_corners=req.use_corners,
    )
    return JSONResponse(status)


@app.post("/api/table/lock")
async def api_table_lock(req: TableLockRequest) -> JSONResponse:
    status = table_workspace.set_locked(req.locked)
    return JSONResponse(status)


@app.post("/api/camera/url")
async def api_camera_url(req: CameraUrlRequest) -> JSONResponse:
    url = camera_stream.set_stream_url(req.url)
    return JSONResponse({"status": "ok", "esp32_url": url})


# ===================== L0 / L2 / L3 机械臂控制与标定 API =====================

@app.get("/api/arm/status")
async def api_arm_status() -> JSONResponse:
    data = await asyncio.to_thread(arm_bridge.get_status)
    return JSONResponse(data)


@app.post("/api/arm/url")
async def api_arm_url(req: ArmUrlRequest) -> JSONResponse:
    url = arm_bridge.set_bridge_url(req.url)
    return JSONResponse({"ok": True, "bridge_url": url})


@app.post("/api/arm/plan")
async def api_arm_plan(req: ArmPlanRequest) -> JSONResponse:
    payload = {k: v for k, v in req.model_dump().items() if v is not None}
    res = await asyncio.to_thread(arm_bridge.plan_pose, payload)
    ok = bool(res.get("ok"))
    if ok:
        tp = res.get("target_pose") or {}
        detail = (
            f"基座 ({tp.get('x', 0)*1000:.1f}, {tp.get('y', 0)*1000:.1f}, {tp.get('z', 0)*1000:.1f}) mm"
            f" | 位移 {res.get('distance_mm', '--')} mm | 限速 {res.get('speed_scale', '--')}"
        )
    else:
        detail = str(res.get("error") or "规划失败")
    arm_bridge.append_history("点动规划", ok, detail, {"plan_id": res.get("plan_id")})
    return JSONResponse(res, status_code=200 if ok else 400)


@app.post("/api/arm/plan_table")
async def api_arm_plan_table(req: ArmPlanTableRequest) -> JSONResponse:
    st_tbl = table_workspace.get_status()
    # 安全范围检查：目标点需在标定桌面附近（允许轻微外扩 30mm）
    margin = 30.0
    if not (-margin <= req.x_mm <= st_tbl["width_mm"] + margin and -margin <= req.y_mm <= st_tbl["height_mm"] + margin):
        err_msg = f"桌面坐标 ({req.x_mm:.1f}, {req.y_mm:.1f})mm 超出安全工作区范围"
        arm_bridge.append_history("L3 规划", False, err_msg)
        return JSONResponse({"ok": False, "error": err_msg}, status_code=400)
    pose, err = arm_bridge.table_to_base_pose(req.x_mm, req.y_mm, req.z_offset_mm)
    if err or pose is None:
        arm_bridge.append_history("L3 规划", False, err or "坐标变换失败")
        return JSONResponse({"ok": False, "error": err or "坐标变换失败"}, status_code=400)
    pose["speed_scale"] = req.speed_scale
    res = await asyncio.to_thread(arm_bridge.plan_pose, pose)
    res["table_target_mm"] = {"x_mm": round(req.x_mm, 1), "y_mm": round(req.y_mm, 1), "z_offset_mm": round(req.z_offset_mm, 1)}
    ok = bool(res.get("ok"))
    if ok:
        tp = res.get("target_pose") or {}
        detail = (
            f"桌面 ({req.x_mm:.1f}, {req.y_mm:.1f}) +{req.z_offset_mm:.0f}mm → "
            f"基座 ({tp.get('x', 0)*1000:.1f}, {tp.get('y', 0)*1000:.1f}, {tp.get('z', 0)*1000:.1f}) mm"
            f" | 位移 {res.get('distance_mm', '--')} mm"
        )
    else:
        detail = f"桌面 ({req.x_mm:.1f}, {req.y_mm:.1f}) mm 失败: {res.get('error')}"
    arm_bridge.append_history("L3 规划", ok, detail, {"plan_id": res.get("plan_id")})
    return JSONResponse(res, status_code=200 if ok else 400)


@app.post("/api/arm/plan_table_path")
async def api_arm_plan_table_path(req: ArmPlanTablePathRequest) -> JSONResponse:
    if len(req.points) < 2:
        return JSONResponse({"ok": False, "error": "请至少画 2 个点"}, status_code=400)

    st_tbl = table_workspace.get_status()
    margin = 25.0
    # 抽稀：保留 3D 间距 >= 8mm 的路点，最多 45 个点
    def _pt_z(p: TablePoint2D) -> float:
        return p.z_offset_mm if p.z_offset_mm is not None else req.z_offset_mm

    filtered: list[TablePoint2D] = [req.points[0]]
    for pt in req.points[1:]:
        prev = filtered[-1]
        d3 = (
            (pt.x_mm - prev.x_mm) ** 2
            + (pt.y_mm - prev.y_mm) ** 2
            + (_pt_z(pt) - _pt_z(prev)) ** 2
        ) ** 0.5
        if d3 >= 8.0:
            filtered.append(pt)
    if filtered[-1] != req.points[-1]:
        filtered.append(req.points[-1])
    if len(filtered) > 45:
        idxs = [int(round(i * (len(filtered) - 1) / 44)) for i in range(45)]
        filtered = [filtered[i] for i in idxs]

    waypoints = []
    for pt in filtered:
        if not (-margin <= pt.x_mm <= st_tbl["width_mm"] + margin and -margin <= pt.y_mm <= st_tbl["height_mm"] + margin):
            err_msg = f"路径点 ({pt.x_mm:.1f}, {pt.y_mm:.1f})mm 超出安全工作区范围"
            arm_bridge.append_history("画线规划", False, err_msg)
            return JSONResponse({"ok": False, "error": err_msg}, status_code=400)
        pose, err = arm_bridge.table_to_base_pose(pt.x_mm, pt.y_mm, _pt_z(pt))
        if err or pose is None:
            arm_bridge.append_history("画线规划", False, err or "坐标变换失败")
            return JSONResponse({"ok": False, "error": err or "坐标变换失败"}, status_code=400)
        waypoints.append(pose)

    res = await asyncio.to_thread(
        arm_bridge.plan_path,
        {"waypoints": waypoints, "speed_scale": req.speed_scale},
    )
    ok = bool(res.get("ok"))
    if ok:
        detail = (
            f"[{req.name}] {len(waypoints)} 路点 (+{req.z_offset_mm:.0f}mm) | "
            f"总长 {res.get('distance_mm', '--')} mm | 限速 {res.get('speed_scale', '--')}"
        )
    else:
        detail = f"[{req.name}] 失败: {res.get('error')}"
    arm_bridge.append_history("画线规划", ok, detail, {"plan_id": res.get("plan_id")})
    return JSONResponse(res, status_code=200 if ok else 400)


@app.post("/api/arm/execute")
async def api_arm_execute(req: ArmExecuteRequest) -> JSONResponse:
    res = await asyncio.to_thread(arm_bridge.execute_plan, req.plan_id)
    ok = bool(res.get("ok"))
    detail = f"plan={req.plan_id}"
    if ok:
        # 执行完成后读一次实际落点位姿，写入运行记录方便核对精度
        st = await asyncio.to_thread(arm_bridge.get_status)
        pose = (st.get("state") or {}).get("pose") if st.get("connected") else None
        if pose:
            detail = (
                f"落点基座 ({pose['x']*1000:.1f}, {pose['y']*1000:.1f}, {pose['z']*1000:.1f}) mm"
                f" (plan={req.plan_id})"
            )
            res["landed_pose"] = pose
    else:
        detail = f"执行失败 ({req.plan_id}): {res.get('error')}"
    arm_bridge.append_history("执行", ok, detail, {"plan_id": req.plan_id})
    return JSONResponse(res, status_code=200 if ok else 400)


@app.post("/api/arm/stop")
async def api_arm_stop() -> JSONResponse:
    follow_controller.set_enabled(False, reason="触发急停，已暂停 L5 跟随")
    res = await asyncio.to_thread(arm_bridge.stop)
    arm_bridge.append_history("急停", True, "触发 STOP 急停指令")
    return JSONResponse(res)


@app.post("/api/arm/history/clear")
async def api_arm_history_clear() -> JSONResponse:
    arm_bridge.clear_history()
    return JSONResponse({"ok": True})


@app.post("/api/arm/calib/record")
async def api_arm_calib_record(req: ArmCalibRecordRequest) -> JSONResponse:
    st = await asyncio.to_thread(arm_bridge.get_status)
    if not st.get("connected") or not st.get("state") or not st["state"].get("pose"):
        return JSONResponse({"ok": False, "error": "机械臂 VM 桥接未连接，无法读取当前位姿"}, status_code=400)
    if not st["state"].get("joint_states_fresh"):
        return JSONResponse({"ok": False, "error": "/joint_states 未刷新，拒绝采集标定点"}, status_code=400)
    tbl = table_workspace.get_status()
    res = arm_bridge.record_point(
        slot=req.slot,
        pose=st["state"]["pose"],
        expected_w_mm=tbl["width_mm"],
        expected_h_mm=tbl["height_mm"],
    )
    return JSONResponse(res, status_code=200 if res.get("ok") else 400)


@app.post("/api/arm/calib/clear")
async def api_arm_calib_clear() -> JSONResponse:
    res = arm_bridge.clear_alignment()
    return JSONResponse(res)


# ===================== L4 桌面物体识别 API =====================

@app.get("/api/l4/status")
async def api_l4_status() -> JSONResponse:
    st = table_objects.get_status()
    st["yolo_ready"] = vision_detector._model is not None
    return JSONResponse(st)


@app.post("/api/l4/config")
async def api_l4_config(req: L4ConfigRequest) -> JSONResponse:
    st = table_objects.update_config(
        enabled=req.enabled,
        mode=req.mode,
        color=req.color,
        min_area_px=req.min_area_px,
    )
    st["yolo_ready"] = vision_detector._model is not None
    return JSONResponse(st)


# ===================== L5「猫捉老鼠」自动跟随 API =====================

@app.get("/api/l5/status")
async def api_l5_status() -> JSONResponse:
    return JSONResponse(follow_controller.get_status())


@app.post("/api/l5/config")
async def api_l5_config(req: L5ConfigRequest) -> JSONResponse:
    st = follow_controller.update_config(
        enabled=req.enabled,
        hover_z_mm=req.hover_z_mm,
        speed_scale=req.speed_scale,
        settle_sec=req.settle_sec,
        deadband_mm=req.deadband_mm,
    )
    return JSONResponse(st, status_code=400 if st.get("error") else 200)


@app.get("/api/table/pixel_to_mm")
async def api_table_pixel_to_mm(
    u: float = Query(..., description="图像像素 X (0 ~ frame_w)"),
    v: float = Query(..., description="图像像素 Y (0 ~ frame_h)"),
) -> JSONResponse:
    res = table_workspace.pixel_to_table(u, v)
    if res is None:
        return JSONResponse({"calibrated": False, "x_mm": None, "y_mm": None})
    x_mm, y_mm = res
    st = table_workspace.get_status()
    inside = 0.0 <= x_mm <= st["width_mm"] and 0.0 <= y_mm <= st["height_mm"]
    return JSONResponse(
        {
            "calibrated": True,
            "x_mm": round(x_mm, 1),
            "y_mm": round(y_mm, 1),
            "inside": inside,
        }
    )


@app.get("/api/table/mat.png")
async def api_table_mat_png(
    width_mm: float | None = Query(default=None),
    height_mm: float | None = Query(default=None),
    marker_size_mm: float | None = Query(default=None),
    dpi: int = Query(default=200, ge=100, le=300),
) -> Response:
    """下载可直接按 100% 实际大小打印的 A4 ArUco 标定垫 PNG。"""
    st = table_workspace.get_status()
    w_mm = width_mm if width_mm is not None else st["width_mm"]
    h_mm = height_mm if height_mm is not None else st["height_mm"]
    m_mm = marker_size_mm if marker_size_mm is not None else st["marker_size_mm"]
    png_bytes = generate_printable_mat_png(w_mm, h_mm, m_mm, dpi=dpi)
    filename = f"aruco_table_mat_{int(w_mm)}x{int(h_mm)}mm.png"
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "Content-Disposition": f'inline; filename="{filename}"',
            "Cache-Control": "no-store",
        },
    )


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
        elif mode == "table":
            def _post_draw_l4(raw_bgr, vis_bgr, ws_status):
                yolo_t = vision_detector.get_perception_snapshot().get("targets", [])
                table_objects.process_and_draw(raw_bgr, vis_bgr, table_workspace, ws_status, yolo_t)

            clean_frame, clean_seq, clean_conn = vision_detector.get_latest_clean_frame()
            if clean_frame is not None and clean_conn:
                jpeg = table_workspace.render_jpeg_for_frame(clean_frame, clean_seq, post_draw=_post_draw_l4)
            else:
                raw_frame, raw_seq, raw_conn = camera_stream.get_latest_frame()
                jpeg = table_workspace.render_jpeg_for_frame(
                    raw_frame, raw_seq if raw_conn else -1, post_draw=_post_draw_l4
                )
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


@app.get("/table_feed")
async def table_feed() -> StreamingResponse:
    """转发 L1 桌面 ArUco 标定与毫米网格叠加 MJPEG 流。"""
    return StreamingResponse(
        _mjpeg_generator(mode="table"),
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
