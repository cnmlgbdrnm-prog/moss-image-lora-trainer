"""MOSS-Image 预览采样 — 官方 V2 最近网格时间表 + Euler + CFG。

职责：训练中定期用当前 LoRA 生成预览图。复用官方 `MOSSImageScheduler` 的
时间步语义（`num_train_timesteps=1000`、`shift=5.0`、`training_shift=1.0`，
推理 sigma 吸附到训练网格），latent 初始噪声在 fp32 采样，CFG 在 fp32 合成，
VAE 只在解码时上卡再回 CPU。文本嵌入来自缓存，调用前编码器已释放。
同一模块还提供采样提示词的行内参数解析（`parse_moss_sample_prompts`）：
`#` 注释与空行跳过，支持 kohya 风格的 `--w/--h/--s/--d/--g/--l/--n`。
输入输出：DiT + VAE + 正/负文本嵌入 → PIL 图像列表；提示词行文本 →
`MossSamplePrompt` 列表。可选 `should_stop` 回调让训练停止请求在去噪步之间
生效，抛 `SamplingInterrupted` 由调用方跳过保存。
依赖：diffusers 的 `FlowMatchEulerDiscreteScheduler`；`lib.moss_cache` 的
latent 解码（BN 反归一化 + 2×2 unpatch）。
副作用：短暂占用 DiT 与 VAE 显存；结束后清空缓存但不改变模型常驻状态。
提示词解析对非法选项打印 `[WARN]`，不抛异常、不中断训练。
"""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass

import torch
from diffusers.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from diffusers.configuration_utils import register_to_config
from PIL import Image

from lib.moss_cache import decode_dit_latents_to_pixels
from lib.moss_support import MOSS_ALIGN

# 设计文档的采样默认：负分支跳过 block 22（来源见设计 :143）。
# 低层 `sample_moss` 保持可注入，由训练入口在未显式配置时套用该默认。
MOSS_DEFAULT_UNCOND_SKIP_LAYERS = (22,)


class SamplingInterrupted(RuntimeError):
    """采样被训练停止请求中断；调用方应跳过本次预览保存。"""


@dataclass(frozen=True)
class MossSamplePrompt:
    """一行采样提示词及其覆盖参数；None 表示沿用训练配置的默认值。"""

    prompt: str
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    seed: int | None = None
    guidance_scale: float | None = None
    negative_prompt: str | None = None


_PROMPT_OPTIONS = frozenset({"w", "h", "s", "d", "g", "l", "n"})


def _warn_prompt(line_number: int, message: str) -> None:
    print(f"[WARN] 采样提示词第 {line_number} 行 {message}", flush=True)


def _parse_prompt_int(option: str, raw: str, line_number: int) -> int | None:
    try:
        return int(raw)
    except ValueError:
        _warn_prompt(line_number, f"--{option} 取值非法（{raw!r}），已忽略")
        return None


def parse_moss_sample_prompt(line: str, line_number: int = 1) -> MossSamplePrompt | None:
    """解析一行 kohya 风格提示词；`#` 注释、空行与无提示词内容返回 None。

    选项语义与 sd-scripts 的 `parse_prompt_line` 一致：`--w/--h` 分辨率、
    `--s` 步数、`--d` 种子、`--g/--l` CFG、`--n` 负向提示词。非法取值只打印
    告警并忽略该项，其余内容照常生效，避免预览配置错误中断训练启动。
    """
    text = line.strip()
    if not text or text.startswith("#"):
        return None
    # 以选项开头的行没有提示词内容：补前导空格让拆分得到空 prompt 段。
    if text.startswith("--"):
        text = " " + text
    parts = text.split(" --")
    prompt = parts[0].strip()
    width = height = steps = seed = guidance_scale = negative_prompt = None
    for part in parts[1:]:
        if not part.strip():
            continue
        option_parts = part.split(" ", 1)
        option = option_parts[0].strip()
        raw = option_parts[1].strip() if len(option_parts) > 1 else ""
        if option in ("w", "h"):
            value = _parse_prompt_int(option, raw, line_number)
            if value is None:
                continue
            if value <= 0 or value % MOSS_ALIGN:
                _warn_prompt(line_number, f"--{option} 必须是 {MOSS_ALIGN} 的正倍数（收到 {value}），已忽略")
                continue
            if option == "w":
                width = value
            else:
                height = value
        elif option == "s":
            value = _parse_prompt_int(option, raw, line_number)
            if value is None:
                continue
            if value < 1:
                _warn_prompt(line_number, f"--s 必须为正整数（收到 {value}），已忽略")
                continue
            steps = value
        elif option == "d":
            seed = _parse_prompt_int(option, raw, line_number)
        elif option in ("g", "l"):
            try:
                value = float(raw)
            except ValueError:
                _warn_prompt(line_number, f"--{option} 取值非法（{raw!r}），已忽略")
                continue
            if not math.isfinite(value) or value < 0:
                _warn_prompt(line_number, f"--{option} 必须是非负有限数（收到 {raw!r}），已忽略")
                continue
            guidance_scale = value
        elif option == "n":
            negative_prompt = raw
    if not prompt:
        _warn_prompt(line_number, "没有提示词内容，已跳过")
        return None
    return MossSamplePrompt(
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        seed=seed,
        guidance_scale=guidance_scale,
        negative_prompt=negative_prompt,
    )


def parse_moss_sample_prompts(lines, label: str = "sample_prompts") -> list[MossSamplePrompt]:
    """把提示词行列表解析为采样条目；不支持的选项只汇总告警一次。"""
    entries: list[MossSamplePrompt] = []
    unsupported: list[str] = []
    for line_number, line in enumerate(lines, start=1):
        text = str(line).strip()
        entry = parse_moss_sample_prompt(text, line_number)
        if entry is None:
            continue
        for part in text.split(" --")[1:]:
            option = part.split(" ", 1)[0].strip()
            if option and option not in _PROMPT_OPTIONS and option not in unsupported:
                unsupported.append(option)
        entries.append(entry)
    if unsupported:
        names = ", ".join(f"--{option}" for option in unsupported)
        print(f"[WARN] {label}: 以下选项 MOSS 预览不支持，已忽略: {names}", flush=True)
    return entries


class MOSSImageScheduler(FlowMatchEulerDiscreteScheduler):
    """官方推理时间表：V2 最近网格吸附，避免二次 shift。"""

    @register_to_config
    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0, training_shift: float = 1.0):
        super().__init__(num_train_timesteps=num_train_timesteps, shift=1.0)
        self.register_to_config(shift=shift, training_shift=training_shift)

    def set_timesteps(self, num_inference_steps: int = 50, device=None):
        if num_inference_steps < 1 or self.config.shift <= 0 or self.config.training_shift <= 0:
            raise ValueError("Steps and shifts must be positive.")
        total = self.config.num_train_timesteps

        def grid(count: int, shift: float) -> torch.Tensor:
            lower = shift / (total + shift - 1)
            values = torch.linspace(1, lower, count)
            return shift * values / (1 + (shift - 1) * values)

        sigmas = grid(num_inference_steps, self.config.shift)
        training = grid(total, self.config.training_shift).flip(0)
        upper = torch.searchsorted(training, sigmas).clamp(max=total - 1)
        lower = (upper - 1).clamp(min=0)
        nearest = torch.where(
            (sigmas - training[lower]).abs() <= (training[upper] - sigmas).abs(), lower, upper
        )
        sigmas = torch.unique_consecutive(training[nearest])
        # 已 shift 并吸附的 sigma 不再二次 shift。
        self._shift = 1.0
        super().set_timesteps(device=device, sigmas=sigmas.tolist())


def _validate_skip_layers(layers, depth: int) -> frozenset[int]:
    layers = () if layers is None else tuple(layers)
    if any(type(index) is not int or not 0 <= index < depth for index in layers):
        raise ValueError(f"skip_layers 必须包含 [0, {depth}) 内的整数，收到 {layers}")
    return frozenset(layers)


def sample_moss(
    model,
    vae,
    positive_embeds: torch.Tensor,
    positive_mask: torch.Tensor,
    *,
    negative_embeds: torch.Tensor | None = None,
    negative_mask: torch.Tensor | None = None,
    width: int = 512,
    height: int = 512,
    steps: int = 20,
    guidance_scale: float = 3.0,
    seed: int = 0,
    device="cuda",
    dtype: torch.dtype = torch.bfloat16,
    uncond_skip_layers=(),
    should_stop=None,
) -> list[Image.Image]:
    """生成预览图；CFG 在 fp32 合成，VAE 解码后立即回到 CPU。

    `should_stop` 每个去噪步调用一次；返回 True 时抛 `SamplingInterrupted`，
    不会解码或保存半成品。
    """
    if width <= 0 or height <= 0 or width % MOSS_ALIGN or height % MOSS_ALIGN:
        raise ValueError(f"预览分辨率必须是 {MOSS_ALIGN} 的正倍数，收到 {width}x{height}")
    if steps < 1:
        raise ValueError(f"预览步数必须为正数，收到 {steps}")
    if not math.isfinite(guidance_scale) or guidance_scale < 0:
        raise ValueError(f"guidance_scale 非法: {guidance_scale}")
    if should_stop is not None and should_stop():
        raise SamplingInterrupted("采样开始前已收到停止请求")
    depth = len(model.layers)
    skip_layers = _validate_skip_layers(uncond_skip_layers, depth)
    device = torch.device(device)
    batch = positive_embeds.shape[0]
    if positive_mask.shape != positive_embeds.shape[:2]:
        raise ValueError("positive_mask 形状必须与 embeds 的 [B,S] 一致")

    positive = positive_embeds.to(device=device, dtype=dtype)
    positive_mask = positive_mask.to(device=device, dtype=torch.bool)
    negative = None
    negative_mask_tensor = None
    do_cfg = guidance_scale != 1.0 and negative_embeds is not None
    if do_cfg:
        assert negative_embeds is not None
        if negative_mask is None:
            raise ValueError("启用 CFG 时必须提供 negative_mask")
        negative = negative_embeds.to(device=device, dtype=dtype)
        negative_mask_tensor = negative_mask.to(device=device, dtype=torch.bool)

    latent_channels = int(model.config.latent_channels)
    shape = (batch, latent_channels, height // MOSS_ALIGN, width // MOSS_ALIGN)
    generator = torch.Generator(device=device).manual_seed(int(seed))
    latents = torch.randn(shape, generator=generator, device=device, dtype=torch.float32)

    scheduler = MOSSImageScheduler()
    scheduler.set_timesteps(steps, device=device)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for timestep in scheduler.timesteps:
                if should_stop is not None and should_stop():
                    raise SamplingInterrupted("采样过程中收到停止请求")
                prediction = model(
                    latents, timestep, positive, positive_mask, return_dict=True
                ).sample.float()
                if do_cfg:
                    assert negative is not None and negative_mask_tensor is not None
                    uncond = model(
                        latents,
                        timestep,
                        negative,
                        negative_mask_tensor,
                        return_dict=True,
                        skip_layers=skip_layers,
                    ).sample.float()
                    prediction = uncond + guidance_scale * (prediction - uncond)
                latents = scheduler.step(prediction, timestep, latents, return_dict=False)[0]
            vae.to(device)
            pixels = decode_dit_latents_to_pixels(vae, latents)
            pixels = pixels.clamp(-1, 1)
            pixels = ((pixels + 1.0) * 127.5).to(torch.uint8)
            pixels = pixels.permute(0, 2, 3, 1).cpu().numpy()
    finally:
        vae.to("cpu")
        if was_training:
            model.train()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return [Image.fromarray(frame) for frame in pixels]
