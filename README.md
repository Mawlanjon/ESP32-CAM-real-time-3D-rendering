# ESP32-CAM Real-Time 3D Rendering & MARK-85 Vision Cockpit

基于 **ESP32-S3-N16R8-CAM + PC GPU（CUDA FP16）+ WebGL 自定义 GLSL 着色器** 的实时单目 3D 重建、语义感知与 **MARK-85 钢铁侠全息面甲 / 第三人称头盔** 系统。

```
ESP32-S3-CAM (OV2640 640×480 MJPEG)
        │  2.4G Wi-Fi / LAN
        ▼
PC FastAPI + CUDA FP16 推理管线 (Vision Cockpit)
  ├─ 1.2ms GPU 双路解耦去频闪（消除室内 50Hz/PWM 滚动条纹且保留真实凹凸光影）
  ├─ Depth-Anything-V2-Base (CUDA FP16, 392×518) 单目深度估计 + 物理反比例深度还原 + 双边保边滤波
  ├─ YOLOv8n-seg 像素级实例分割 + 3D 距离估算 + 前方防撞测距 (center_min_z)
  └─ 打包 FSD5 GPU 零拷贝二进制纹理流 (240×180×4 RGBA 深度语义 + 120×90×4 原色)
        │  WebSocket + HTTP MJPEG Proxy（保护 ESP32 单客户端硬件上限）
        ▼
PC / iPad / 手机浏览器 (WebGL Three.js + 60fps Canvas)
  ├─ `/`        FSD5 实时 3D 视觉感知与调参中控台（43.2K 顶点全 GPU GLSL 渲染）
  └─ `/ironman` MARK-85 J.A.R.V.I.S. 钢铁侠面甲 & 第三人称纸箱走路模式（含 VR 双眼分屏）
```

---

## 核心功能亮点

1. **全 GPU 自定义 GLSL 3D 表面重建（FSD5 协议）**
   - 240×180（43,200 顶点）零 CPU 循环直传 GPU `DataTexture`。
   - 像素级深度断层 `discard` 防拉丝切割、GPU 实时法线、Fresnel 菲涅尔边缘高光、曲率凹槽 AO、`fwidth()` 矢量等深/等高线、周期性 LiDAR 激光扫波。
   - 内置 3 套电影级渲染模式：**FSD 曜石轮廓** / **全息激光雷达** / **3D 实景光影**，支持白昼/暗夜主题与 6 项实时滑杆调参。
2. **双路解耦 GPU 去频闪**
   - 仅 1.2 ms（RTX 5060 CUDA）消除室内灯光 50Hz/PWM 横向滚动波纹；喂给深度模型的通道保留原始明暗结构，避免正面人脸/物体凹凸反转。
3. **MARK-85 钢铁侠全息面甲 & 第三人称走路模式 (`/ironman`)**
   - 支持 **AR 战甲 / 3D 全息 / 混合透视** 三种视野，内置右下角实时 3D FSD5 迷你雷达。
   - **Cardboard VR 双眼分屏（SBS）**、画面一键 **旋转（0°/90°/180°/270°）**、**镜像**、**缩放**、**手机陀螺仪地平线/罗盘**、**全屏防熄屏（Wake Lock）** 与 **无操作自动隐藏控制条**。
   - 实时 YOLOv8 矢量目标锁定框 + **前方障碍物防撞距离仪**（距离 `< 0.58m` 触发红框脉冲与 Web Audio 合成蜂鸣预警）。
4. **ESP32-S3 多 Wi-Fi 自动漫游固件**
   - 支持 `WiFiMulti` 多热点自动切换 + `mDNS` (`http://esp32cam.local/stream`)，网页端支持随时点击 **换 IP** 热切换图传源。

---

## 目录结构

```text
.
├── platformio.ini                 # ESP32-S3-N16R8 (QIO Flash + OPI PSRAM) PlatformIO 配置
├── include/
│   ├── secrets.example.h          # Wi-Fi 账号密码配置模板
│   └── secrets.h                  # 本地私有 Wi-Fi 配置（已被 .gitignore 忽略）
├── src/
│   └── main.cpp                   # ESP32-S3 OV2640 高清 VGA MJPEG 图传固件
└── vision_cockpit/
    ├── requirements.txt           # PC 端 Python 依赖清单
    ├── run.py                     # 一键启动脚本（自动打印局域网访问地址）
    ├── backend/
    │   ├── config.py              # 模型路径、分辨率、帧率与相机几何参数
    │   ├── camera_stream.py       # 单连接低延迟原始 HTTP MJPEG 拉流线程（绕过系统代理）
    │   ├── depth_engine.py        # GPU 双路去频闪 + Depth-Anything-V2 + FSD5 纹理打包
    │   ├── detector.py            # Depth + YOLOv8n-seg 双模型推理与防撞测距线程
    │   ├── vehicle_bridge.py      # 预留小车 STM32 串口/UDP 控车桥接层
    │   └── app.py                 # FastAPI 路由（/、/ironman、/video_feed、/clean_feed、/ws）
    └── frontend/
        ├── index.html             # FSD5 GPU 3D 视觉感知与调参中控台
        ├── ironman.html           # MARK-85 钢铁侠全息面甲 & 第三人称头盔页面
        └── vendor/three.min.js    # 本地 Three.js r128（局域网离线直出不卡顿）
```

---

## 快速复现与部署

### 1. 烧录 ESP32-S3-N16R8-CAM 固件

1. 复制 `include/secrets.example.h` 为 `include/secrets.h`，填入你的 **2.4GHz Wi-Fi** 名称与密码（ESP32 不支持 5GHz）。
2. 使用 PlatformIO 编译并烧录（默认端口示例 `COM3`）：
   ```powershell
   pio run -t upload --upload-port COM3
   ```
3. 上电后通过串口监视器（`115200`）查看分配到的局域网 IP（例如 `http://192.168.1.14/stream`）或使用 `http://esp32cam.local/stream`。

### 2. 配置 PC 后端环境（推荐 NVIDIA GPU）

```powershell
cd vision_cockpit
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# RTX 50 系列 (Blackwell) 安装 CUDA 12.8 版 PyTorch：
pip install torch torchvision --index-url https://mirrors.nju.edu.cn/pytorch/whl/cu128

# 安装其余依赖
pip install -r requirements.txt
```

### 3. 准备 AI 模型权重（未随仓库上传）

- **YOLOv8n-seg**：首次运行会自动下载 `yolov8n-seg.pt` 到 `vision_cockpit/` 目录。
- **Depth-Anything-V2-Base**：将 HuggingFace / ModelScope 的 `depth-anything/Depth-Anything-V2-Base-hf` 下载至 `vision_cockpit/models/depth-anything-v2-base/`（包含 `config.json`、`model.safetensors`、`preprocessor_config.json`）。若未提前放置，程序也会在启动时通过 `HF_ENDPOINT=https://hf-mirror.com` 自动拉取。

### 4. 启动服务

```powershell
# 指定 ESP32 实际 IP（或在网页中随时点击“换 IP”热切换）
$env:ESP32_STREAM_URL="http://192.168.1.14/stream"
.\.venv\Scripts\python.exe run.py
```

启动后浏览器访问：
- **3D 感知中控台**：`http://127.0.0.1:8000/`（局域网手机/iPad 替换为 PC 的局域网 IP）
- **钢铁侠全息面甲 / 第三人称走路模式**：`http://127.0.0.1:8000/ironman`

---

## 硬件与调试备忘

- **开发板**：双 Type-C ESP32-S3-N16R8-CAM（OV2640，16MB QIO Flash + 8MB OPI PSRAM，CH343 串口）。请务必使用支持数据传输且供电稳定的 Type-C 线，避免劣质充电线引发频繁掉线。
- **单客户端限制**：ESP32-S3 的 `/stream` 一次只允许一个连接，切勿用浏览器直接打开 ESP32 的 `/stream`，所有画面均由 PC 后端统一代理转发。
- **代理/Clash 提示**：如果本机开启了 TUN / Fake-IP 代理导致 `esp32cam.local` 无法直连，请将 `*.local` 加入代理的 `fake-ip-filter`，或直接通过 ESP32 局域网 IP 连接。
