from pathlib import Path
import os

# 路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODELS_DIR = BASE_DIR / "models"

# ESP32-S3 图传地址（默认 mDNS，启动时可用环境变量或网页“换 IP”热切换）
ESP32_STREAM_URL = os.getenv("ESP32_STREAM_URL", "http://esp32cam.local/stream")
ESP32_CONNECT_TIMEOUT = float(os.getenv("ESP32_CONNECT_TIMEOUT", "3.0"))
ESP32_RECONNECT_INTERVAL = float(os.getenv("ESP32_RECONNECT_INTERVAL", "2.0"))

# 期望图像分辨率（ESP32-S3 VGA 640x480）
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

# YOLOv8 推理配置（优先使用像素级实例分割模型 yolov8n-seg.pt，自动回退 yolov8n.pt）
YOLO_ENABLED = os.getenv("YOLO_ENABLED", "1") == "1"
YOLO_SEG_MODEL_PATH = BASE_DIR / "yolov8n-seg.pt"
YOLO_MODEL_PATH = os.getenv(
    "YOLO_MODEL_PATH",
    str(YOLO_SEG_MODEL_PATH if YOLO_SEG_MODEL_PATH.exists() else (BASE_DIR / "yolov8n.pt")),
)
YOLO_CONF_THRESHOLD = float(os.getenv("YOLO_CONF_THRESHOLD", "0.35"))
YOLO_IOU_THRESHOLD = float(os.getenv("YOLO_IOU_THRESHOLD", "0.45"))
YOLO_IMG_SIZE = int(os.getenv("YOLO_IMG_SIZE", "480"))

# 优先加载通用高精度 Depth Anything V2 Base（6200万真实图训练，正面人脸/近物绝不反凹）
DEPTH_ENABLED = os.getenv("DEPTH_ENABLED", "1") == "1"
DEPTH_MODEL_CANDIDATES = [
    MODELS_DIR / "depth-anything-v2-base",
    MODELS_DIR / "depth-anything-v2-small",
    MODELS_DIR / "depth-anything-v2-metric-indoor-base",
    MODELS_DIR / "depth-anything-v2-metric-indoor-small",
]
DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Base-hf"

# 高精 GPU 着色器深度纹理分辨率 (240x180 = 43,200 顶点；RGB 纹理为半分辨率 120x90)
DEPTH_GRID_W = 240
DEPTH_GRID_H = 180
DEPTH_NEAR_M = 0.18
DEPTH_FAR_M = 4.50

# 视频转发与 WebSocket 推送频率
VIDEO_STREAM_FPS = float(os.getenv("VIDEO_STREAM_FPS", "30.0"))
JPEG_QUALITY = int(os.getenv("JPEG_QUALITY", "75"))
WS_PUSH_HZ = float(os.getenv("WS_PUSH_HZ", "25.0"))

# 相机几何参数
CAMERA_HFOV_DEG = 65.0
CAMERA_HEIGHT_M = 0.55
CAMERA_PITCH_DEG = 0.0
MIN_DISTANCE_M = DEPTH_NEAR_M
MAX_DISTANCE_M = DEPTH_FAR_M

KNOWN_OBJECT_HEIGHTS_M = {
    "person": 1.65,
    "chair": 0.85,
    "bottle": 0.22,
    "cup": 0.11,
    "wine glass": 0.18,
    "bowl": 0.08,
    "cell phone": 0.15,
    "laptop": 0.25,
    "mouse": 0.04,
    "keyboard": 0.04,
    "book": 0.22,
    "backpack": 0.45,
    "handbag": 0.32,
    "potted plant": 0.35,
    "tv": 0.55,
    "cat": 0.28,
    "dog": 0.45,
    "sports ball": 0.22,
    "scissors": 0.16,
    "teddy bear": 0.30,
    "car": 1.45,
}
DEFAULT_OBJECT_HEIGHT_M = 0.24

# 服务监听配置
SERVER_HOST = os.getenv("SERVER_HOST", "0.0.0.0")
SERVER_PORT = int(os.getenv("SERVER_PORT", "8000"))

# STM32 控车通信预留开关
STM32_SERIAL_ENABLED = False
STM32_SERIAL_PORT = os.getenv("STM32_SERIAL_PORT", "COM3")
STM32_SERIAL_BAUDRATE = int(os.getenv("STM32_SERIAL_BAUDRATE", "115200"))

STM32_UDP_ENABLED = False
STM32_UDP_HOST = os.getenv("STM32_UDP_HOST", "192.168.1.20")
STM32_UDP_PORT = int(os.getenv("STM32_UDP_PORT", "9000"))

# Ubuntu 虚拟机 ROS MoveIt HTTP 桥接地址 (终端 4)
ARM_BRIDGE_URL = os.getenv("ARM_BRIDGE_URL", "http://192.168.1.60:8088")
