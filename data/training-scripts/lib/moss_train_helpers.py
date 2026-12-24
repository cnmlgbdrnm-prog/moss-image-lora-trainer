"""MOSS 训练入口纯辅助函数。

职责：承载 moss_train_network 中与训练进程状态解耦的逻辑：混合精度/dtype 与
      LoRA 精度、缓存目标、实时采样参数解析、非有限守卫与单次归约梯度裁剪、
      LoRA safetensors 原子保存与元数据、caption 收集、训练模式切换、epoch/
      训练计划解析、前向模式归一、block swap 断言、显存预算解析与配置降级、
      可续训状态保存实现。
输入输出：配置字典、张量/参数、网络与优化器实例 → 纯值、文件路径、格式化日志、
          预算结果数据类或保存结果。
依赖：torch、lib.anima_network_support、lib.dataset、lib.moss_support、
      lib.moss_vram_guard、lib.saver。
副作用：`_save_lora` 写 safetensors 文件（.tmp + 原子替换）；`_save_checkpoint_state_impl`
      调用注入的保存函数写训练状态；预算解析在配置非法或显存不足时退出进程；
      日志打印到 stdout。
"""

from __future__ import annotations

import math
import os
import random
import sys
from dataclasses import dataclass

import torch

from lib.dataset import ImageCaptionDataset, _find_caption
from lib.moss_support import align_resolution, moss_blocks_to_swap
from lib.moss_vram_guard import (
    DEFAULT_REDLINE_MIB,
    DEFAULT_START_FREE_MIB,
    DEFAULT_TARGET_MIB,
    StepVramMonitor,
    TrainingPlan,
    VramGuardError,
    describe_plan,
    resolve_guard_thresholds,
)
from lib.saver import sanitize_output_name

# 连续多少次更新检测到非有限数值后终止；单次非有限只跳过该次更新。
NON_FINITE_UPDATE_LIMIT = 10


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _dtype_of(name: str) -> torch.dtype:
    mapping = {"fp16": torch.float16, "bf16": torch.bfloat16, "no": torch.float32, "fp32": torch.float32}
    return mapping.get(str(name).lower(), torch.bfloat16)


def _normalize_mixed_precision(value) -> tuple[str, bool]:
    """MOSS 混合精度：fp16 保留并启用 fp32_residual，fp8 归一为 bf16。

    fp16 的 residual 流交给 fp32_residual 修复；fp8 没有对应的残差修复路径，
    静默降为 bf16。fp32/no 保留。
    """
    name = str(value or "bf16").strip().lower()
    if name in {"no", "fp32"}:
        return "no", False
    if name == "fp8":
        return "bf16", True
    if name == "fp16":
        return "fp16", False
    return "bf16", False


def _lora_dtype(dtype: torch.dtype) -> torch.dtype:
    """LoRA 主权重与梯度固定 fp32。

    bf16 在权重 0.2 附近的 ULP 约 1e-3，与 7e-4 学习率同阶，bf16 主权重会丢更新；
    fp16 主权重则需要 GradScaler 缩放。两种混精都保留 fp32 适配器。
    """
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def _cache_targets(cache_only: bool, cache_target: str) -> tuple[bool, bool]:
    """返回 (文本缓存, latent 缓存) 是否执行；训练路径两种缓存都必须齐全。"""
    target = str(cache_target).lower()
    if target not in {"text", "latent", "both"}:
        raise ValueError(f"未知缓存目标: {cache_target!r}（支持 text / latent / both）")
    if not cache_only:
        return True, True
    return target in {"text", "both"}, target in {"latent", "both"}


def _runtime_int(runtime_cfg, key: str, fallback: int, minimum: int = 0) -> int:
    """从实时采样配置读取整数；缺失、布尔、非法或越界都回退启动固化值。"""
    if not runtime_cfg:
        return fallback
    value = runtime_cfg.get(key)
    if value is None or isinstance(value, bool):
        return fallback
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return fallback
    return parsed if parsed >= minimum else fallback


def _runtime_float(runtime_cfg, key: str, fallback: float, minimum: float = 0.0) -> float:
    """从实时采样配置读取有限浮点数；缺失、布尔、非法或越界都回退启动固化值。"""
    if not runtime_cfg:
        return fallback
    value = runtime_cfg.get(key)
    if value is None or isinstance(value, bool):
        return fallback
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return fallback
    return parsed if math.isfinite(parsed) and parsed >= minimum else fallback


def _resolve_sample_seed(runtime_seed: int, index: int) -> int:
    """预览种子：-1 表示每次采样随机，其余值按提示词序号递增（与旧行为一致）。"""
    if runtime_seed < 0:
        return random.randint(0, 2**32 - 1)
    return runtime_seed + index


def _next_non_finite_streak(streak: int, action: str, limit: int = NON_FINITE_UPDATE_LIMIT) -> int:
    """累计连续非有限更新次数；成功更新清零，达到上限则终止训练。"""
    if action != "skip_update":
        return 0
    streak += 1
    if streak >= limit:
        raise FloatingPointError(f"连续 {streak} 次更新检测到非有限数值（loss 或梯度），已终止训练")
    return streak


def _is_finite_number(value) -> bool:
    """loss / grad_norm 必须是有限实数；bool、字符串与 NaN/Inf 都视为不可用。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _should_skip_optimizer_step(non_finite_group: bool, grad_norm) -> bool:
    """同组任一 micro-batch 非有限，或本组梯度范数非有限，都必须跳过更新。"""
    return bool(non_finite_group) or not _is_finite_number(grad_norm)


def _compute_grad_norm_and_clip(params: list[torch.nn.Parameter], max_grad_norm: float) -> float:
    """一次归约计算梯度总范数，并在有限且超过阈值时用同一范数裁剪。

    逐参数 .item() 会让每个 LoRA 张量触发一次 device 同步，随后 clip_grad_norm_
    又会重算总范数；这里优先走 PyTorch 的 foreach 归约和预计算范数裁剪，
    非有限范数不裁剪，交由调用方跳过更新。
    """
    grads = [param.grad for param in params if param.grad is not None]
    if not grads:
        return 0.0
    get_total_norm = getattr(torch.nn.utils, "get_total_norm", None)
    clip_with_norm = getattr(torch.nn.utils, "clip_grads_with_norm_", None)
    if callable(get_total_norm) and callable(clip_with_norm):
        total_norm = get_total_norm(grads, norm_type=2.0, foreach=True)
        if isinstance(total_norm, torch.Tensor):
            norm_value = float(total_norm.detach().item())
            if math.isfinite(norm_value) and max_grad_norm > 0:
                clip_with_norm(params, max_grad_norm, total_norm, foreach=True)
            return norm_value
    # 旧版 PyTorch 没有公开的预计算范数 API 时保留等价回退路径。
    squared = 0.0
    for grad in grads:
        squared += float(grad.detach().norm(2).item()) ** 2
    norm_value = math.sqrt(squared)
    if math.isfinite(norm_value) and max_grad_norm > 0:
        torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    return norm_value


def _format_batch_samples(items: list[dict], limit: int = 4) -> str:
    """把 batch 的图片文件名压成一行，便于定位触发非有限的样本。"""
    labels = []
    for item in items[:limit]:
        path = item.get("path") if isinstance(item, dict) else None
        # 数据路径是 Windows 形态，日志/测试也可能在其它平台跑，两种分隔符都拆。
        labels.append(os.path.basename(str(path).replace("\\", "/")) if path else "<unknown>")
    if len(items) > limit:
        labels.append(f"...(+{len(items) - limit})")
    return ", ".join(labels) or "<empty>"


def _warn_runtime_unsupported(runtime_cfg, startup_prompt_lines, warned: set[str]) -> None:
    """MOSS 无法实时生效的采样字段只告警一次。

    提示词需要文本编码器重新编码，采样器与 LoRA 强度固定走官方推理路径；
    UI 仍会写这些键，训练侧必须让「改了没作用」可见而不是静默忽略。
    """
    if not runtime_cfg:
        return
    runtime_prompts = runtime_cfg.get("sample_prompts")
    startup_prompts = "\n".join(startup_prompt_lines).strip()
    if isinstance(runtime_prompts, str) and runtime_prompts.strip() and runtime_prompts.strip() != startup_prompts and "prompts" not in warned:
        warned.add("prompts")
        print("[WARN] 训练中修改采样提示词不会生效（文本编码器已释放），请在下次训练前修改", flush=True)
    if "sample_sampler" in runtime_cfg and "sampler" not in warned:
        warned.add("sampler")
        print("[WARN] MOSS 预览固定使用官方 Euler 时间表，采样器变更不生效", flush=True)
    if "sample_lora_strength" in runtime_cfg and "lora_strength" not in warned:
        warned.add("lora_strength")
        print("[WARN] MOSS 预览始终使用当前训练中的 LoRA（强度 1.0），该变更不生效", flush=True)


def _resolution_pair(value) -> tuple[int, int]:
    """把 TOML 分辨率解析成 (宽, 高)：UI 传什么就训练什么，不按最大边强制方形。"""
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        return (align_resolution(value[0]), align_resolution(value[1]))
    aligned = align_resolution(value)
    return (aligned, aligned)


def _text_encoder_dtype(bf16_supported: bool | None = None) -> torch.dtype:
    """冻结文本编码器的推理精度，与训练混合精度解耦；优先 bf16，旧卡回落 fp16。

    文本编码器只做一次前向并写入缓存，精度不需要跟随训练 dtype；若跟随 fp32，
    9B 编码器的权重与激活会把 8 GiB 显存挤爆，卡在文本预缓存而进不了训练。
    """
    if bf16_supported is None:
        bf16_supported = bool(torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    return torch.bfloat16 if bf16_supported else torch.float16


def _save_lora(state_dict: dict, output_dir: str, name: str, metadata: dict, save_dtype: str) -> str:
    """保存 kohya 兼容 safetensors；metadata 值统一转字符串。

    先写 .tmp 再原子替换：中途崩溃或磁盘写满时不会留下被 UI 当成 checkpoint
    的半截 .safetensors；失败路径会清理临时文件。
    """
    from safetensors.torch import save_file

    os.makedirs(output_dir, exist_ok=True)
    clean_name = sanitize_output_name(name)
    target_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}.get(str(save_dtype).lower(), torch.bfloat16)
    # alpha 与 dora_scale 是缩放/幅度元数据，不随权重精度降低，避免 BF16 舍入破坏续训校验与推理缩放。
    payload = {key: value.to(torch.float32 if key.endswith((".alpha", ".dora_scale")) else target_dtype) for key, value in state_dict.items()}
    path = os.path.join(output_dir, f"{clean_name}.safetensors")
    tmp_path = path + ".tmp"
    try:
        save_file(payload, tmp_path, metadata={str(k): str(v) for k, v in metadata.items()})
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    print(f"[INFO] LoRA 已保存: {path}", flush=True)
    return path


def _lora_metadata(network, config: dict, step: int, epoch: int) -> dict:
    network_cfg = config.get("network", {}) if isinstance(config.get("network"), dict) else {}
    backend = str(getattr(network, "backend", "peft"))
    algo = str(getattr(network, "algo", "lora"))
    dora = bool(getattr(network, "dora", False))
    network_args = f"moss_include_root={network.include_root}"
    if algo != "lora":
        network_args += f" algo={algo}"
    if dora:
        network_args += " dora_wd=true"
    label = f"{algo}{' + DoRA' if dora else ''}"
    quant = str(config.get("model", {}).get("moss_quant", "nf4") if isinstance(config.get("model"), dict) else "nf4").lower()
    comment = f"MOSS-Image {label}" + (" (NF4 low-VRAM)" if backend == "peft" and quant == "nf4" else "")
    return {
        "ss_network_module": "networks.lora" if backend == "peft" else "lycoris.kohya",
        "ss_network_dim": int(network.network_dim),
        "ss_network_alpha": float(network.network_alpha),
        "ss_network_args": network_args,
        "ss_steps": int(step),
        "ss_epoch": int(epoch),
        "ss_training_comment": comment,
        "ss_scheduler": str(config.get("lr_scheduler", {}).get("type", "cosine")),
        "ss_optimizer": str(config.get("optimizer", {}).get("type", "adamw8bit")),
        "ss_network_dropout": float(network.dropout),
        "ss_num_train_images": int(network_cfg.get("_dataset_size", 0) or 0),
    }


def _dataset_captions(base: ImageCaptionDataset) -> list[str]:
    """收集所有可能的 caption（不含 shuffle/dropout 的随机变体）。"""
    captions: set[str] = set()
    for sample in base.samples:
        caption = _find_caption(sample.image_path, sample.source.caption_extension)
        if not caption:
            caption = sample.source.class_tokens
        if sample.source.caption_prefix:
            separator = "" if sample.source.caption_prefix[-1].isspace() else " "
            caption = f"{sample.source.caption_prefix}{separator}{caption}" if caption else sample.source.caption_prefix
        if base.trigger_word and base.legacy_mode and caption:
            tags = [tag.strip() for tag in caption.split(",") if tag.strip()]
            tags = [tag for tag in tags if tag != base.trigger_word]
            tags.insert(0, base.trigger_word)
            caption = ", ".join(tags)
        captions.add(caption)
    return sorted(captions)


def activate_training_mode(network: torch.nn.Module) -> None:
    """训练前把模型切到 train；梯度检查点只在 train 模式生效。"""
    network.train()


def _identity_collate(batch):
    """保留逐样本字典；训练循环按样本自行 stack，caption 保持 str。"""
    return list(batch)


def resolve_final_epoch(current_epoch: int) -> int:
    """最终保存的 epoch 是最后实际进入的轮次；步数截停时不能报 max_epochs。"""
    return int(current_epoch) + 1


def resolve_max_epochs(max_train_steps: int, max_epochs: int, batches_per_epoch: int, gradient_accum_steps: int) -> int:
    """解析 epoch 上界；只给步数时必须展开出非空循环，否则一步也不会跑。"""
    if max_epochs > 0:
        return max_epochs
    if max_train_steps <= 0:
        return 10
    batches = max(1, int(batches_per_epoch))
    accum = max(1, int(gradient_accum_steps))
    return max(1, math.ceil(max_train_steps * accum / batches) + 1)


def _build_training_plan(
    config: dict,
    *,
    resolution: int,
    rank: int,
    alpha: int,
    max_text_length: int,
    quant: str,
    blocks_to_swap: int,
    batch_size: int = 1,
    include_root: bool = False,
    resolution_h: int | None = None,
) -> TrainingPlan:
    optimizer_cfg = config.get("optimizer", {}) if isinstance(config.get("optimizer"), dict) else {}
    return TrainingPlan(
        resolution=resolution,
        resolution_h=resolution_h,
        rank=rank,
        alpha=alpha,
        optimizer=str(optimizer_cfg.get("type", "adamw8bit")),
        max_text_length=max_text_length,
        nf4=quant == "nf4",
        blocks_to_swap=blocks_to_swap,
        batch_size=batch_size,
        include_root=include_root,
    )


def _resolve_moss_forward_mode(training_cfg: dict, blocks_to_swap: int, batch_size: int) -> tuple[str, list[str]]:
    """归一 moss_forward_mode；swap 激活且 batch>1 时把不兼容的 sequential 自动升级为 batched。"""
    raw = training_cfg.get("moss_forward_mode", "sequential")
    mode = str(raw if raw is not None else "sequential").strip().lower()
    warnings_out: list[str] = []
    if mode not in ("sequential", "batched"):
        warnings_out.append(f"[WARN] moss_forward_mode 非法值 {raw!r}，回退 sequential")
        mode = "sequential"
    if mode == "sequential" and blocks_to_swap > 0 and batch_size > 1:
        warnings_out.append(f"[WARN] MOSS block swap ({blocks_to_swap}) 与 batch_size={batch_size} 不兼容 sequential，自动切换 batched")
        mode = "batched"
    return mode, warnings_out


def _network_device_placement(blocks_to_swap: int) -> list[bool]:
    """accelerator.prepare 的 device placement：swap 激活时 network 不得搬设备。"""
    return [int(blocks_to_swap) <= 0, True, True, True]


def _assert_swap_blocks_on_cpu(dit: torch.nn.Module) -> None:
    """block swap 激活后，最后一个主 block 的非 LoRA 权重必须仍在 CPU。

    `accelerator.prepare` 默认会把整个 network（含 DiT）搬到 GPU；留一个事后
    断言，防止 device placement 变化把 swap 静默废掉。
    """
    layers = getattr(dit, "layers", None)
    if not layers:
        raise RuntimeError("block swap 断言失败：DiT 没有主 block")
    non_lora = [(name, parameter) for name, parameter in layers[-1].named_parameters() if "lora" not in name]
    if not any(parameter.device.type == "cpu" for _, parameter in non_lora):
        devices = sorted({str(parameter.device) for _, parameter in non_lora})
        raise RuntimeError(f"block swap 未生效：swap 块权重在 {devices or ['未知设备']}，应为 cpu")


@dataclass
class MossTrainingBudget:
    quant: str
    text_quant: str
    blocks_to_swap: int
    rank: int
    alpha: float
    include_root: bool
    max_text_length: int
    dataset_resolution: tuple[int, int]
    base_resolution: int
    guard_enabled: bool
    target_mib: int
    redline_mib: int
    monitor: StepVramMonitor
    dataset_cfg: dict
    optimizer_cfg: dict


def resolve_moss_training_budget(config, *, model_cfg, dataset_cfg, training_cfg, optimizer_cfg, net_args, probe_vram_fn, fit_plan_fn) -> MossTrainingBudget:
    """解析量化/网络/分辨率参数并在权重加载前按显存预算降级配置。"""
    quant = str(model_cfg.get("moss_quant", "nf4") or "nf4").lower()
    text_quant = str(model_cfg.get("moss_text_encoder_quant", "nf4") or "nf4").lower()
    blocks_to_swap = moss_blocks_to_swap(net_args)
    network_cfg = config.get("network", {}) if isinstance(config.get("network"), dict) else {}
    rank = int(network_cfg.get("rank", 8) or 8)
    alpha = float(network_cfg.get("alpha", rank) or rank)
    include_root = _as_bool(net_args.get("moss_lora_include_root", network_cfg.get("moss_lora_include_root", False)))
    max_text_length = int(training_cfg.get("max_text_length", 512) or 512)
    if max_text_length <= 0:
        print(f"[ERROR] max_text_length 必须为正整数，收到 {max_text_length}", flush=True)
        sys.exit(1)
    if dataset_cfg.get("shuffle_caption", False):
        print("[ERROR] MOSS 文本预缓存与 shuffle_caption 不兼容：会为每个排列单独编码", flush=True)
        sys.exit(1)
    if dataset_cfg.get("random_crop", False):
        print("[ERROR] MOSS latent 缓存与 random_crop 不兼容：缓存只保存一次裁剪结果，训练期不会重新随机裁剪；请关闭 random_crop", flush=True)
        sys.exit(1)

    reso_cfg = dataset_cfg.get("resolution", [512, 512])
    dataset_resolution = _resolution_pair(reso_cfg)
    # 贪心显存估算按方形建模；用长边作为基准，非方形画布不会低估峰值。
    base_resolution = max(dataset_resolution)

    # ── 显存预算（在任何权重加载之前）──
    guard_enabled = _as_bool(training_cfg.get("vram_guard_enabled", True))
    target_override = training_cfg.get("vram_target_mib")
    redline_override = training_cfg.get("vram_redline_mib")
    start_override = training_cfg.get("vram_start_free_mib")
    target_mib = int(target_override) if target_override is not None else DEFAULT_TARGET_MIB
    redline_mib = int(redline_override) if redline_override is not None else DEFAULT_REDLINE_MIB
    start_free_mib = int(start_override) if start_override is not None else DEFAULT_START_FREE_MIB
    if guard_enabled:
        if not torch.cuda.is_available():
            print("[WARN] 显存守卫已启用但 CUDA 不可用，跳过预算检查", flush=True)
        else:
            total_mib, free_mib = probe_vram_fn()
            scaled_target, scaled_redline, scaled_start = resolve_guard_thresholds(total_mib)
            if target_override is None:
                target_mib = scaled_target
            if redline_override is None:
                redline_mib = scaled_redline
            if start_override is None:
                start_free_mib = scaled_start
            requested = _build_training_plan(
                config,
                resolution=dataset_resolution[0],
                resolution_h=dataset_resolution[1],
                rank=rank,
                alpha=int(round(alpha)),
                max_text_length=max_text_length,
                quant=quant,
                blocks_to_swap=blocks_to_swap,
                batch_size=int(dataset_cfg.get("batch_size", 1) or 1),
                include_root=include_root,
            )
            try:
                fitted = fit_plan_fn(requested, free_mib=free_mib, target_mib=target_mib, start_free_mib=start_free_mib, total_mib=total_mib)
            except VramGuardError as error:
                print(f"[ERROR] {error}", flush=True)
                sys.exit(1)
            print(f"[INFO] 显存预算: 总量 {total_mib} MiB, 空闲 {free_mib} MiB；{describe_plan(fitted)}", flush=True)
            if fitted != requested:
                quant = "nf4" if fitted.nf4 else quant
                blocks_to_swap = fitted.blocks_to_swap
                rank = fitted.rank
                alpha = float(fitted.alpha)
                max_text_length = fitted.max_text_length
                fitted_resolution = (fitted.resolution, fitted.resolution_h if fitted.resolution_h is not None else fitted.resolution)
                if fitted_resolution != dataset_resolution:
                    # 只有分辨率真的被降级时才退回方形画布；仅降 batch/rank 时保留 UI 宽高比。
                    dataset_resolution = fitted_resolution
                base_resolution = max(dataset_resolution)
                if fitted.batch_size != int(dataset_cfg.get("batch_size", 1) or 1):
                    dataset_cfg = dict(dataset_cfg)
                    dataset_cfg["batch_size"] = fitted.batch_size
                optimizer_cfg = dict(optimizer_cfg)
                optimizer_cfg["type"] = fitted.optimizer
                print("[WARN] 已按显存预算降级训练配置", flush=True)
    monitor = StepVramMonitor(target_mib=target_mib, redline_mib=redline_mib, enabled=guard_enabled and torch.cuda.is_available())

    print(f"[INFO] 训练分辨率: {dataset_resolution[0]}x{dataset_resolution[1]}", flush=True)
    return MossTrainingBudget(
        quant=quant,
        text_quant=text_quant,
        blocks_to_swap=blocks_to_swap,
        rank=rank,
        alpha=alpha,
        include_root=include_root,
        max_text_length=max_text_length,
        dataset_resolution=dataset_resolution,
        base_resolution=base_resolution,
        guard_enabled=guard_enabled,
        target_mib=target_mib,
        redline_mib=redline_mib,
        monitor=monitor,
        dataset_cfg=dataset_cfg,
        optimizer_cfg=optimizer_cfg,
    )


def _save_checkpoint_state_impl(
    save_state,
    optimizer,
    scheduler,
    output_dir: str,
    base_name: str,
    *,
    step: int,
    epoch: int,
    resume_cursor,
    training_layout,
    sampler_state: dict,
    epoch_batch_count: int,
    include_step_epoch: bool = True,
) -> str:
    """保存可续训状态的实现；save_state 由入口注入，保持测试对 save_training_state 的补丁生效。"""
    return save_state(
        optimizer.state_dict(),
        scheduler.state_dict(),
        output_dir,
        base_name,
        step=step,
        epoch=epoch,
        resume_cursor=resume_cursor,
        training_layout=training_layout,
        sampler_state=sampler_state,
        epoch_batch_count=epoch_batch_count,
        include_step_epoch=include_step_epoch,
    )
