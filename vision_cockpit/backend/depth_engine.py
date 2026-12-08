import logging
import os
import struct
from typing import Optional, Tuple

import cv2
import numpy as np

from .config import (
    CAMERA_PITCH_DEG,
    DEPTH_ENABLED,
    DEPTH_FAR_M,
    DEPTH_GRID_H,
    DEPTH_GRID_W,
    DEPTH_MODEL_CANDIDATES,
    DEPTH_MODEL_ID,
    DEPTH_NEAR_M,
)

logger = logging.getLogger("vision_cockpit.depth")


class DepthEngine:
    """
    240x180 高精度 16-bit GPU 纹理直传深度引擎 (FSD5)：
    1. 50Hz 室内灯光去波纹 + 运动自适应稳帧。
    2. Depth-Anything-V2-Metric-Indoor-Base (ViT-B, CUDA FP16) 真实米制深度估计。
    3. 保边双边滤波：表面如雕塑般丝滑，同时保住细线、手指与边缘。
    4. 直接打包 GPU 零拷贝纹理二进制流 FSD5：
       - Header (20B): <4sHHfff = ('FSD5', w=240, h=180, z_near, z_far, pitch_deg)
       - Tex1 (w*h*4 B = 172,800 B): RGBA 深度与语义图
           R = depth_u16 高 8 位, G = depth_u16 低 8 位,
           B = sem_mask (0=静物, 1=人, 2=容器, 3=电子设备, 4=其他; bit7=语义外轮廓),
           A = 图像灰度亮度（用于微表面纹理增强）
       - Tex2 ((w/2)*(h/2)*4 B = 43,200 B): 120x90 RGBA 原色图（GPU 硬件双线性采样）
    """

    def __init__(self) -> None:
        self._processor = None
        self._model = None
        self._model_name: str = "OFF"
        self._device: str = "cpu"
        self._use_fp16: bool = False
        self._is_metric: bool = True
        self._ready: bool = False

        self._prev_clean_bgr: Optional[np.ndarray] = None
        self._ref_bgr: Optional[np.ndarray] = None
        self._prev_clean_t = None
        self._ref_t = None
        self._last_depth_input_t = None
        self._gauss5_t = None
        self._gauss37_t = None
        self._prev_depth_grid: Optional[np.ndarray] = None
        self._ema_disp_far: Optional[float] = None
        self._ema_disp_near: Optional[float] = None
        self._mean_t = None
        self._std_t = None

        self.pitch_deg: float = CAMERA_PITCH_DEG
        self.depth_scale: float = 1.0
        self.cam_height_m: float = 0.55
        self.floor_thresh_m: float = 0.00
        self.deband_strength: float = 1.00
        self.temporal_smooth: float = 0.65
        self.edge_only: bool = False

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def device(self) -> str:
        return self._device

    @property
    def model_name(self) -> str:
        return self._model_name

    def load(self, preferred_device: str = "cuda:0") -> bool:
        if not DEPTH_ENABLED:
            logger.info("深度引擎已通过配置关闭")
            return False

        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation

            source = DEPTH_MODEL_ID
            local_only = False
            for cand in DEPTH_MODEL_CANDIDATES:
                if (cand / "model.safetensors").exists() and (cand / "config.json").exists():
                    source = str(cand)
                    local_only = True
                    self._model_name = cand.name
                    break

            logger.info("正在加载深度模型: %s", source)
            self._processor = AutoImageProcessor.from_pretrained(
                source, local_files_only=local_only
            )
            model = AutoModelForDepthEstimation.from_pretrained(
                source, local_files_only=local_only
            )
            self._is_metric = getattr(model.config, "depth_estimation_type", "") == "metric"

            if preferred_device.startswith("cuda") and torch.cuda.is_available():
                try:
                    self._model = model.to("cuda:0").half().eval()
                    self._device = "cuda:0"
                    self._use_fp16 = True
                    self._mean_t = torch.tensor(
                        [0.485, 0.456, 0.406], device="cuda:0", dtype=torch.float16
                    ).view(1, 3, 1, 1)
                    self._std_t = torch.tensor(
                        [0.229, 0.224, 0.225], device="cuda:0", dtype=torch.float16
                    ).view(1, 3, 1, 1)
                    g5 = cv2.getGaussianKernel(5, 0).astype(np.float32).reshape(1, 1, 5)
                    g37 = cv2.getGaussianKernel(37, 0).astype(np.float32).reshape(1, 1, 37)
                    self._gauss5_t = torch.from_numpy(np.repeat(g5, 3, axis=0)).to("cuda:0")
                    self._gauss37_t = torch.from_numpy(np.repeat(g37, 3, axis=0)).to("cuda:0")
                    dummy = np.zeros((240, 320, 3), dtype=np.uint8)
                    self.infer_metric_grid(dummy)
                    self.reset_temporal_state()
                    self._ready = True
                    logger.info(
                        "深度模型 [%s] 已启用 CUDA FP16 极速管线 (metric=%s)",
                        self._model_name,
                        self._is_metric,
                    )
                    return True
                except Exception as exc:
                    logger.warning("深度模型 CUDA 预热失败 (%s)，回退到 CPU", exc)

            self._model = model.to("cpu").eval()
            self._device = "cpu"
            self._use_fp16 = False
            self._mean_t = torch.tensor(
                [0.485, 0.456, 0.406], device="cpu", dtype=torch.float32
            ).view(1, 3, 1, 1)
            self._std_t = torch.tensor(
                [0.229, 0.224, 0.225], device="cpu", dtype=torch.float32
            ).view(1, 3, 1, 1)
            self._ready = True
            logger.info("深度模型 [%s] 已在 CPU 上就绪", self._model_name)
            return True
        except Exception as exc:
            logger.warning("加载深度模型失败 (%s)，将仅使用 YOLO 模式", exc)
            self._ready = False
            return False

    def reset_temporal_state(self) -> None:
        self._prev_clean_bgr = None
        self._ref_bgr = None
        self._prev_clean_t = None
        self._ref_t = None
        self._last_depth_input_t = None
        self._prev_depth_grid = None
        self._ema_disp_far = None
        self._ema_disp_near = None

    def _blur_1d_gpu(self, row_vec, kernel):
        """对 (H, 3) 的行均值曲线沿 H 方向做 1D 反射边界高斯平滑（GPU 零同步）。"""
        import torch.nn.functional as F

        pad = kernel.shape[-1] // 2
        x = row_vec.t().unsqueeze(0)  # (1, 3, H)
        x = F.pad(x, (pad, pad), mode="reflect")
        out = F.conv1d(x, kernel, groups=3)
        return out.squeeze(0).t()  # (H, 3)

    def remove_horizontal_banding(
        self, frame_bgr: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        双路解耦去频闪（CUDA GPU 极速版 <1.5ms，CPU 自动回退）：
        返回 (depth_input_bgr, display_bgr)：
        1) depth_input_bgr：仅做时序帧间比值消滚动频闪（静止真实光影/阴影增益=1.0，绝不反转凹凸！）；
        2) display_bgr：在 1) 基础上叠加温和窄核空间去细纹 (37px, 限幅 ±18%) 与运动自适应稳帧，
           让左侧预览画面干净清爽、同时不发灰不失真。
        """
        strength = max(0.0, min(1.2, float(self.deband_strength)))
        smooth = max(0.0, min(0.92, float(self.temporal_smooth)))

        # GPU 极速分支：避免 CPU 上每帧分配 ~10 份 480x640x3 float32 数组（34ms -> ~1.5ms）
        if self._device.startswith("cuda") and self._gauss5_t is not None:
            import torch

            with torch.no_grad():
                img = torch.from_numpy(frame_bgr).to(
                    self._device, dtype=torch.float32, non_blocking=True
                )

                # --- 第 1 步：纯时序行比值消滚动频闪 ---
                if (
                    strength > 0.01
                    and self._ref_t is not None
                    and self._ref_t.shape == img.shape
                ):
                    sub_img = img[:, ::8, :]
                    sub_ref = torch.clamp(self._ref_t[:, ::8, :], min=18.0)
                    row_ratio = torch.median(sub_img / sub_ref, dim=1).values
                    row_ratio = self._blur_1d_gpu(row_ratio, self._gauss5_t)
                    row_ratio = torch.clamp(row_ratio, 0.65, 1.55)
                    gain_t = 1.0 / (1.0 + min(1.0, strength) * (row_ratio - 1.0))
                    img_temporal = torch.clamp(img * gain_t.unsqueeze(1), 0.0, 255.0)
                else:
                    img_temporal = img

                if self._ref_t is None or self._ref_t.shape != img_temporal.shape:
                    self._ref_t = img_temporal.clone()
                else:
                    frame_diff = torch.mean(
                        torch.abs(img_temporal[::4, ::4] - self._ref_t[::4, ::4])
                    )
                    ref_alpha = torch.where(frame_diff > 26.0, 0.40, 0.12)
                    self._ref_t = ref_alpha * img_temporal + (1.0 - ref_alpha) * self._ref_t

                # 缓存 GPU 上的原汁光影帧，供紧随其后的深度模型零拷贝复用！
                self._last_depth_input_t = img_temporal

                # --- 第 2 步：温和窄核空间去残留 26px 细纹（仅用于展示画面，严格限幅 ±18%） ---
                if strength > 0.01:
                    row_prof = torch.median(img_temporal[:, ::8, :], dim=1).values
                    row_trend = self._blur_1d_gpu(row_prof, self._gauss37_t)
                    safe_prof = torch.clamp(row_prof, min=18.0)
                    spat_ratio = torch.clamp(row_trend / safe_prof, 0.82, 1.22)
                    spat_blend = min(0.65, strength * 0.50)
                    gain_s = 1.0 + spat_blend * (spat_ratio - 1.0)
                    disp = torch.clamp(img_temporal * gain_s.unsqueeze(1), 0.0, 255.0)
                else:
                    disp = img_temporal

                # --- 第 3 步：运动自适应轻度稳帧 ---
                if (
                    smooth > 0.01
                    and self._prev_clean_t is not None
                    and self._prev_clean_t.shape == disp.shape
                ):
                    diff = torch.max(
                        torch.abs(disp - self._prev_clean_t), dim=2, keepdim=True
                    ).values
                    min_alpha = max(0.22, 1.0 - smooth * 0.78)
                    alpha = torch.clamp((diff - 7.0) / 18.0, min_alpha, 0.96)
                    disp = alpha * disp + (1.0 - alpha) * self._prev_clean_t

                self._prev_clean_t = disp
                # 合并为一次紧凑 uint8 PCIe 回传
                packed = torch.stack(
                    (
                        torch.clamp(img_temporal, 0.0, 255.0).to(torch.uint8),
                        torch.clamp(disp, 0.0, 255.0).to(torch.uint8),
                    ),
                    dim=0,
                ).cpu().numpy()
                return packed[0], packed[1]

        # CPU 回退分支
        self._last_depth_input_t = None
        img = frame_bgr.astype(np.float32)

        if strength > 0.01 and self._ref_bgr is not None and self._ref_bgr.shape == img.shape:
            sub_img = img[:, ::8, :]
            sub_ref = np.maximum(self._ref_bgr[:, ::8, :], 18.0)
            row_ratio = np.median(sub_img / sub_ref, axis=1)  # (H, 3)
            row_ratio = cv2.GaussianBlur(row_ratio, (1, 5), 0)
            row_ratio = np.clip(row_ratio, 0.65, 1.55)
            gain_t = 1.0 / (1.0 + min(1.0, strength) * (row_ratio - 1.0))
            img_temporal = np.clip(img * gain_t[:, None, :], 0.0, 255.0)
        else:
            img_temporal = img

        if self._ref_bgr is None or self._ref_bgr.shape != img_temporal.shape:
            self._ref_bgr = img_temporal.copy()
        else:
            frame_diff = float(np.mean(np.abs(img_temporal[::4, ::4] - self._ref_bgr[::4, ::4])))
            ref_alpha = 0.40 if frame_diff > 26.0 else 0.12
            self._ref_bgr = ref_alpha * img_temporal + (1.0 - ref_alpha) * self._ref_bgr

        depth_input_bgr = np.clip(img_temporal, 0, 255).astype(np.uint8)

        disp = img_temporal.copy()
        if strength > 0.01:
            row_prof = np.median(disp[:, ::8, :], axis=1)
            row_trend = cv2.GaussianBlur(row_prof, (1, 37), 0)
            safe_prof = np.maximum(row_prof, 18.0)
            spat_ratio = np.clip(row_trend / safe_prof, 0.82, 1.22)
            spat_blend = min(0.65, strength * 0.50)
            gain_s = 1.0 + spat_blend * (spat_ratio - 1.0)
            disp = np.clip(disp * gain_s[:, None, :], 0.0, 255.0)

        if (
            smooth > 0.01
            and self._prev_clean_bgr is not None
            and self._prev_clean_bgr.shape == disp.shape
        ):
            diff = np.max(np.abs(disp - self._prev_clean_bgr), axis=2, keepdims=True)
            min_alpha = max(0.22, 1.0 - smooth * 0.78)
            alpha = np.clip((diff - 7.0) / 18.0, min_alpha, 0.96)
            disp = alpha * disp + (1.0 - alpha) * self._prev_clean_bgr

        self._prev_clean_bgr = disp
        display_bgr = np.clip(disp, 0, 255).astype(np.uint8)
        return depth_input_bgr, display_bgr

    def infer_metric_grid(
        self, clean_bgr: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """输出 240x180 保边平滑后的高精度米制深度图（float32）与深度热力图。"""
        if self._model is None:
            return None, None

        import torch
        import torch.nn.functional as F

        # 全 GPU 极速预处理（直接复用 GPU 去频闪缓存，336x448 = 24x32 patches 保持精确 4:3）
        with torch.no_grad():
            if (
                self._last_depth_input_t is not None
                and self._last_depth_input_t.shape[0] == clean_bgr.shape[0]
                and self._last_depth_input_t.shape[1] == clean_bgr.shape[1]
            ):
                # BGR -> RGB on GPU directly, zero CPU copy!
                t = self._last_depth_input_t.flip(-1).permute(2, 0, 1).unsqueeze(0)
                t = (t.half() if self._use_fp16 else t) / 255.0
            else:
                rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)
                t = torch.from_numpy(rgb).to(self._device, non_blocking=True)
                t = t.permute(2, 0, 1).unsqueeze(0)
                t = (t.half() if self._use_fp16 else t.float()) / 255.0

            t = F.interpolate(t, size=(392, 518), mode="bilinear", align_corners=False)
            pixel_values = (t - self._mean_t) / self._std_t
            pred = self._model(pixel_values=pixel_values).predicted_depth

        raw = pred.squeeze().float().cpu().numpy()
        grid = cv2.resize(raw, (DEPTH_GRID_W, DEPTH_GRID_H), interpolation=cv2.INTER_AREA)

        if self._is_metric:
            depth_m = np.clip(grid, DEPTH_NEAR_M, DEPTH_FAR_M).astype(np.float32)
        else:
            # 通用版 Depth-Anything-V2 输出相对视差 disp ∝ 1/z（值越大越近！）
            # 用慢速 EMA 锚定参考远近范围，再按真实物理反比例 z = 1 / inv_z 还原：
            # 1) 平面墙保持笔直、人脸/物体凹凸比例自然真实，绝不反凹；
            # 2) 慢速锚定 (alpha=0.04) 抑制手/物体进出画面时的整体拉伸抖动。
            p_far = float(np.percentile(grid, 5))
            p_near = float(np.percentile(grid, 98))
            if self._ema_disp_far is None or self._ema_disp_near is None:
                self._ema_disp_far = p_far
                self._ema_disp_near = p_near
            else:
                self._ema_disp_far = 0.96 * self._ema_disp_far + 0.04 * p_far
                self._ema_disp_near = 0.96 * self._ema_disp_near + 0.04 * p_near

            span = max(self._ema_disp_near - self._ema_disp_far, 2.2)
            inv_z_far = 1.0 / 2.25   # 远景参考 ~2.25m
            inv_z_near = 1.0 / 0.62  # 近景参考 ~0.62m
            slope = (inv_z_near - inv_z_far) / span
            inv_z = inv_z_far + slope * np.maximum(grid - self._ema_disp_far, -0.35 * span)
            depth_m = np.clip(1.0 / np.maximum(inv_z, 0.22), DEPTH_NEAR_M, DEPTH_FAR_M).astype(
                np.float32
            )

        # 保边双边滤波：抹平面内高频毛刺，保住物体轮廓和细线边界
        depth_m = cv2.bilateralFilter(depth_m, d=5, sigmaColor=0.07, sigmaSpace=2.5)

        smooth = max(0.0, min(0.92, float(self.temporal_smooth)))
        if smooth > 0.01 and self._prev_depth_grid is not None:
            delta = np.abs(depth_m - self._prev_depth_grid)
            min_alpha = max(0.10, (1.0 - smooth) * 0.45)
            alpha = np.clip((delta - 0.05) / 0.18, min_alpha, 0.88).astype(np.float32)
            depth_m = alpha * depth_m + (1.0 - alpha) * self._prev_depth_grid

        self._prev_depth_grid = depth_m

        vis_norm = np.clip(
            1.0 - (depth_m - DEPTH_NEAR_M) / (DEPTH_FAR_M - DEPTH_NEAR_M), 0.0, 1.0
        )
        vis_u8 = (vis_norm * 255.0).astype(np.uint8)
        vis_u8 = cv2.resize(
            vis_u8,
            (clean_bgr.shape[1], clean_bgr.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
        depth_vis_bgr = cv2.applyColorMap(vis_u8, cv2.COLORMAP_INFERNO)
        return depth_m, depth_vis_bgr

    def build_gpu_texture_packet_fsd5(
        self,
        clean_bgr: np.ndarray,
        depth_grid_m: np.ndarray,
        sem_mask: np.ndarray,
    ) -> bytes:
        """
        打包 GPU 零拷贝纹理包 FSD5 (240x180 深度语义 RGBA + 120x90 原色 RGBA)。
        前端无需任何 CPU 循环，直接丢进 Three.js DataTexture 由 GLSL 着色器 60fps 渲染！
        """
        h, w = depth_grid_m.shape
        z_scaled = np.clip(depth_grid_m * float(self.depth_scale), DEPTH_NEAR_M, DEPTH_FAR_M)
        z_norm = (z_scaled - DEPTH_NEAR_M) / max(DEPTH_FAR_M - DEPTH_NEAR_M, 1e-4)
        depth_u16 = np.clip(np.round(z_norm * 65534.0) + 1.0, 1, 65535).astype(np.uint16)

        gray_full = cv2.cvtColor(
            cv2.resize(clean_bgr, (w, h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )

        # 计算语义掩码外轮廓（像素级发光描边）
        sem_bin = (sem_mask > 0).astype(np.uint8)
        if np.any(sem_bin):
            kernel = np.ones((3, 3), np.uint8)
            eroded = cv2.erode(sem_bin, kernel, iterations=1)
            sem_border = (sem_bin - eroded) > 0
            sem_packed = (sem_mask & 0x0F).astype(np.uint8)
            sem_packed[sem_border] |= 0x80
        else:
            sem_packed = np.zeros((h, w), dtype=np.uint8)

        # Tex1: 240x180 RGBA [depth_hi, depth_lo, sem_packed, luma]
        tex1 = np.empty((h, w, 4), dtype=np.uint8)
        tex1[:, :, 0] = (depth_u16 >> 8).astype(np.uint8)
        tex1[:, :, 1] = (depth_u16 & 0xFF).astype(np.uint8)
        tex1[:, :, 2] = sem_packed
        tex1[:, :, 3] = gray_full

        # Tex2: 120x90 RGBA 原色图（硬件双线性插值）
        rgb_half = cv2.cvtColor(
            cv2.resize(clean_bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2RGBA,
        )

        header = struct.pack(
            "<4sHHfff",
            b"FSD5",
            w,
            h,
            float(DEPTH_NEAR_M),
            float(DEPTH_FAR_M),
            float(self.pitch_deg),
        )
        return header + tex1.tobytes() + rgb_half.tobytes()
