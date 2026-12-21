"""MOSS-Image LoRA 训练入口 — 8 GiB 显存优先的 NF4 流程。

职责：解析 CLI/TOML，按固定顺序编排预检、显存预算、VAE latent 缓存、
Qwen3.5 文本缓存（编码后立即释放）、NF4 DiT 流式加载、LoRA 注入（42 槽分层
规格解析与逐层 rank/alpha/lr 乘数，逐层 rank 覆盖值以守卫后的全局 rank 为上限，
alpha 按同比例缩放）、block swap、
梯度检查点、注意力后端（SDPA/cuDNN/flash-attn/xformers）、优化器/调度器、
断点续训（PEFT 校验键与 alpha，按参数组倍率恢复学习率）、流匹配训练循环
（可按进度启用 Clean-end 低噪声占比调度与分桶日志）、预览采样与中断清理；
训练速度排除保存和采样耗时，保留恢复后的真实训练间隔。
数据链路：配置 → 数据集与两套缓存 → NF4 DiT + LoRA → 逐步训练、指标、
checkpoint、预览图；任何阶段失败都给出可诊断错误而不是静默降级。
数值边界：bf16 是默认精度；fp16 走 fp32_residual 修复（residual 流全程 fp32，
Linear 仍用 fp16），fp8 自动降为 bf16；梯度累积由 Accelerate 缩放一次；非有限 loss 不做 backward，非有限梯度
跳过更新，连续 10 次才终止训练。
依赖：accelerate、PyTorch、diffusers（仅 FLUX.2 VAE）、transformers、safetensors、
bitsandbytes（NF4）以及 `data/training-scripts/lib` 下的 MOSS/Krea2 共享模块。
副作用：注册进程信号；读取配置/模型/数据/缓存；执行 GPU 训练；写入 LoRA 权重、
训练状态、日志、预览图与磁盘缓存；结束时移除停止标志。不删除可复用缓存。
"""

import argparse
import gc
import math
import os
import random
import signal
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.utils.data import DataLoader

from lib.anima_network_support import (
    _cleanup_old_checkpoints,
    _load_checkpoint_weights,
    _optimizer_eval_mode,
    _translate_error,
    compute_loss_weighting,
    conditional_loss,
    get_huber_threshold,
    parse_network_args,
    resolve_flow_loss_settings,
)
from lib.config import load_config, load_sample_runtime_config
from lib.dataset import BucketBatchSampler, EpochShuffleSampler, ImageCaptionDataset, _find_caption
from lib.dataset_manifest import load_dataset_sources
from lib.metrics import SpeedTracker, collect_muon_effective_lr, collect_optimizer_lr_groups, log_metrics
from lib.moss_cache import MossLatentCache, MossLatentDataset, MossTextCache, precache_latents
from lib.moss_encoder import MossTextEncoderConfig, load_moss_text_encoder, release_text_encoder, resolve_tokenizer_path
from lib.moss_lora import assert_resume_group_names, create_moss_network, log_moss_lora_scan, sync_resume_lr
from lib.moss_offload import (
    block_swap_active,
    enable_block_swap,
    move_to_device_except_swap_blocks,
    prepare_block_swap_before_forward,
    switch_block_swap_for_inference,
    switch_block_swap_for_training,
)
from lib.moss_nf4 import load_moss_transformer_bf16, load_moss_transformer_nf4
from lib.moss_sampling import MOSS_DEFAULT_UNCOND_SKIP_LAYERS, SamplingInterrupted, parse_moss_sample_prompts, sample_moss
from lib.moss_residual_telemetry import MossResidualTelemetry, parse_moss_residual_config
from lib.moss_sigma_schedule import (
    MOSS_NATIVE_CLEAN_END_SHARE,
    MossAdaptiveCleanEndState,
    MossCleanEndTracker,
    format_moss_adaptive_window_log,
    format_moss_sigma_log,
    parse_moss_sigma_schedule_config,
    resolve_step_clean_end,
    sample_moss_sigmas,
)
from lib.moss_support import (
    MossSupportError,
    align_resolution,
    build_moss_flow_batch,
    moss_blocks_to_swap,
    moss_preflight_diagnostics,
    parse_moss_layered_spec,
    resolve_activation_offload,
    resolve_empty_cache_interval,
    scan_moss_modules,
    verify_moss_cudnn,
    verify_moss_flash,
    verify_moss_sdpa,
)
from lib.moss_vram_guard import (
    DEFAULT_REDLINE_MIB,
    DEFAULT_START_FREE_MIB,
    DEFAULT_TARGET_MIB,
    StepVramMonitor,
    TrainingPlan,
    VramGuardError,
    describe_plan,
    fit_plan,
    probe_vram,
    resolve_guard_thresholds,
)
from lib.optimizer import create_optimizer, create_scheduler, paged_optimizer_state_requires_reset, repair_bnb_second_moment, step_scheduler
from lib.resume import ResumeCursor, ResumeStateError, build_training_layout, normalize_resume_cursor, resolve_resume_cursor
from lib.saver import find_training_state_path, load_training_state, restore_training_random_state, sanitize_output_name, save_training_state

try:
    from accelerate import Accelerator
except ImportError:
    print("[ERROR] 需要 accelerate: pip install accelerate", flush=True)
    sys.exit(1)


# ── 信号处理 ──
_interrupted = False
_stop_file_path = None


def _setup_signal_handlers():
    """注册终止信号：第一次请求在当前 step 后保存，第二次强制退出。"""

    def _handler(signum, frame):
        global _interrupted
        if _interrupted:
            print("\n[ERROR] 强制退出", flush=True)
            sys.exit(1)
        _interrupted = True
        print("\n[WARN] 收到终止信号，将在当前 step 结束后保存 checkpoint...", flush=True)

    signal.signal(signal.SIGTERM, _handler)
    signal.signal(signal.SIGINT, _handler)


def _check_stop_file():
    """Windows 下由主进程写停止标志文件通知子进程；已中断后静默返回。"""
    global _interrupted
    if _interrupted:
        return
    if _stop_file_path and os.path.exists(_stop_file_path):
        print("[INFO] 检测到停止标志文件，正在停止训练...", flush=True)
        _interrupted = True


def _stop_requested() -> bool:
    """采样期间轮询停止标志：每个去噪步检查一次，避免长时间采样拖过主进程等待预算。"""
    _check_stop_file()
    return _interrupted


from typing import NoReturn


def _fail_unsafe_resume(message: str) -> NoReturn:
    print(f"[ERROR] Unsafe resume blocked: {message}", flush=True)
    sys.exit(1)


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


# 连续多少次更新检测到非有限数值后终止；单次非有限只跳过该次更新。
NON_FINITE_UPDATE_LIMIT = 10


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
    # alpha 是缩放元数据，不随权重精度降低，避免 BF16 舍入破坏续训校验与推理缩放。
    payload = {key: value.to(torch.float32 if key.endswith(".alpha") else target_dtype) for key, value in state_dict.items()}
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
    label = algo if backend == "peft" else f"{algo}{' + DoRA' if dora else ''}"
    return {
        "ss_network_module": "networks.lora" if backend == "peft" else "lycoris.kohya",
        "ss_network_dim": int(network.network_dim),
        "ss_network_alpha": float(network.network_alpha),
        "ss_network_args": network_args,
        "ss_steps": int(step),
        "ss_epoch": int(epoch),
        "ss_training_comment": f"MOSS-Image {label} (NF4 low-VRAM)" if backend == "peft" else f"MOSS-Image {label}",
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


def _save_checkpoint_state(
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
    """保存可续训状态；base_name 必须是未带 step/epoch 的输出名。

    `save_training_state` 默认自行追加 `_stepN_epochM_state.pt`，而权重由
    `_save_lora` 以 `f"{base_name}_step{step}_epoch{epoch}"` 保存；先拼后缀
    会让状态文件与权重配对失败（扫描器只认 `<权重名>_state.pt`）。
    最终保存传 `include_step_epoch=False`，得到 `{base_name}_state.pt`，
    与 `{base_name}.safetensors` 严格配对。
    """
    return save_training_state(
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


def train(config: dict, resume_path: str | None = None, *, cache_only: bool = False, cache_target: str = "both") -> None:
    if cache_only and resume_path:
        raise ValueError("--cache-only 不能与 --resume 同时使用")
    build_text_cache, build_latent_cache = _cache_targets(cache_only, cache_target)
    model_cfg = config.get("model", {}) if isinstance(config.get("model"), dict) else {}
    dataset_cfg = config.get("dataset", {}) if isinstance(config.get("dataset"), dict) else {}
    training_cfg = config.get("training", {}) if isinstance(config.get("training"), dict) else {}
    optimizer_cfg = config.get("optimizer", {}) if isinstance(config.get("optimizer"), dict) else {}
    lr_sched_cfg = config.get("lr_scheduler", {}) if isinstance(config.get("lr_scheduler"), dict) else {}
    network_cfg = config.get("network", {}) if isinstance(config.get("network"), dict) else {}
    net_args = parse_network_args(network_cfg.get("network_args", []))

    diagnostics = moss_preflight_diagnostics(config)
    for line in diagnostics:
        print(line, flush=True)
    if any(line.startswith("[ERROR]") for line in diagnostics):
        sys.exit(1)

    # ── 量化与网络参数 ──
    quant = str(model_cfg.get("moss_quant", "nf4") or "nf4").lower()
    text_quant = str(model_cfg.get("moss_text_encoder_quant", "nf4") or "nf4").lower()
    blocks_to_swap = moss_blocks_to_swap(net_args)
    rank = int(network_cfg.get("rank", 8) or 8)
    alpha = float(network_cfg.get("alpha", rank) or rank)
    include_root = _as_bool(net_args.get("moss_lora_include_root", network_cfg.get("moss_lora_include_root", False)))
    if _as_bool(net_args.get("dora_wd", False)) and quant != "bf16":
        print("[ERROR] DoRA 需要 BF16 底模：NF4 下 LyCORIS 会强制 bypass，幅度分解不生效", flush=True)
        sys.exit(1)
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
            total_mib, free_mib = probe_vram()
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
                fitted = fit_plan(requested, free_mib=free_mib, target_mib=target_mib, start_free_mib=start_free_mib, total_mib=total_mib)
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

    # ── Accelerator 与设备 ──
    mixed_precision, precision_coerced = _normalize_mixed_precision(training_cfg.get("mixed_precision", "bf16"))
    residual_cfg = parse_moss_residual_config(training_cfg)
    for warning in residual_cfg.warnings:
        print(warning, flush=True)
    if precision_coerced:
        print("[WARN] MOSS 计算精度不支持 fp8，已改用 bf16", flush=True)
    dtype = _dtype_of(mixed_precision)
    # 文本编码器只做一次前向，其精度固定下来，不随训练 dtype 变成 fp32。
    text_dtype = _text_encoder_dtype()
    gradient_accum_steps = max(1, int(training_cfg.get("gradient_accumulation_steps", 1) or 1))
    accelerator = Accelerator(gradient_accumulation_steps=gradient_accum_steps, mixed_precision=mixed_precision)
    device = accelerator.device
    print(f"[INFO] 设备={device}, dtype={dtype}, 文本编码器精度={text_dtype}, grad_accum={gradient_accum_steps}", flush=True)

    # ── VAE 与数据集 ──
    vae_path = str(model_cfg.get("moss_vae", "") or "")
    from diffusers import AutoencoderKLFlux2

    vae = AutoencoderKLFlux2.from_pretrained(vae_path, torch_dtype=torch.float32, local_files_only=True)
    vae.eval()
    vae.requires_grad_(False)

    dataset_manifest = dataset_cfg.get("dataset_manifest") or training_cfg.get("dataset_manifest")
    train_data_dir = dataset_cfg.get("train_data_dir") or training_cfg.get("train_data_dir")
    dataset_sources = load_dataset_sources(
        dataset_manifest,
        data_dir=train_data_dir,
        repeats=dataset_cfg.get("repeats", 1),
        caption_extension=dataset_cfg.get("caption_extension", ".txt"),
        class_tokens=dataset_cfg.get("trigger_word", ""),
    )
    resolution_tuple = dataset_resolution
    base_dataset = ImageCaptionDataset(
        data_dir=train_data_dir or "",
        sources=dataset_sources if dataset_manifest is not None else None,
        caption_ext=dataset_cfg.get("caption_extension", ".txt"),
        resolution=resolution_tuple,
        enable_bucket=bool(dataset_cfg.get("enable_bucket", True)),
        min_bucket_reso=int(dataset_cfg.get("min_bucket_reso", 256)),
        max_bucket_reso=int(dataset_cfg.get("max_bucket_reso", 768)),
        bucket_reso_steps=int(dataset_cfg.get("bucket_reso_steps", 16)),
        flip_aug=bool(dataset_cfg.get("flip_aug", False)),
        random_crop=bool(dataset_cfg.get("random_crop", False)),
        shuffle_caption=False,
        keep_tokens=int(dataset_cfg.get("keep_tokens", 0)),
        caption_dropout_rate=float(dataset_cfg.get("caption_dropout_rate", 0) or 0),
        max_token_length=max_text_length,
        repeats=int(dataset_cfg.get("repeats", 1)),
        cache_latents=False,
        trigger_word=dataset_cfg.get("trigger_word", ""),
        masked_loss=False,
    )

    # ── 缓存目录与指纹 ──
    output_dir = str(training_cfg.get("output_dir", "output") or "output")
    output_name = sanitize_output_name(str(training_cfg.get("output_name", "moss_lora") or "moss_lora"))
    os.makedirs(output_dir, exist_ok=True)
    text_cache_dir = str(model_cfg.get("moss_text_cache_dir") or os.path.join(output_dir, "moss_text_cache"))
    latent_cache_dir = str(model_cfg.get("moss_latent_cache_dir") or os.path.join(output_dir, "moss_latent_cache"))
    text_encoder_path = str(model_cfg.get("moss_text_encoder", "") or "")
    tokenizer_path = resolve_tokenizer_path(str(model_cfg.get("moss_tokenizer", "") or ""), text_encoder_path)
    enable_thinking = _as_bool(training_cfg.get("moss_enable_thinking", True))
    text_fingerprint = MossTextCache.build_fingerprint(text_encoder_path, tokenizer_path, max_text_length, text_dtype, text_quant, enable_thinking)
    text_cache = MossTextCache(text_cache_dir, text_fingerprint)
    latent_cache = MossLatentCache(latent_cache_dir, MossLatentCache.build_fingerprint(vae_path, torch.float32))

    # ── 文本预缓存（编码器只在此阶段驻留）──
    sample_prompt_lines = [str(prompt) for prompt in (training_cfg.get("sample_prompts") or []) if str(prompt).strip()]
    sample_entries = parse_moss_sample_prompts(sample_prompt_lines)
    sample_prompts = [entry.prompt for entry in sample_entries]
    sample_negative_overrides = [entry.negative_prompt for entry in sample_entries if entry.negative_prompt]
    negative_prompt = str(training_cfg.get("sample_negative_prompt", "") or "")
    if build_text_cache:
        captions = _dataset_captions(base_dataset)
        captions.extend(sample_prompts)
        captions.extend(sample_negative_overrides)
        captions.extend([negative_prompt, ""])
        print(f"[INFO] 文本缓存条目: {len(set(captions))}（含样本提示词与空 caption）", flush=True)
        conditioner = load_moss_text_encoder(
            text_encoder_path,
            tokenizer_path,
            dtype=text_dtype,
            device=device,
            quant=text_quant,
            config=MossTextEncoderConfig(max_length=max_text_length, enable_thinking=enable_thinking),
        )
        try:
            text_cache.precache(captions, conditioner, progress_label="MOSS 文本缓存")
        finally:
            release_text_encoder(conditioner)

    # ── VAE latent 预缓存 ──
    if build_latent_cache:
        print(f"[INFO] 预缓存 VAE latent（{latent_cache_dir}）", flush=True)
        precache_latents(base_dataset, latent_cache, vae, device, progress_label="MOSS latent 缓存")

    if cache_only:
        print(f"[INFO] 缓存构建完成: 文本={'已构建' if build_text_cache else '跳过'}，latent={'已构建' if build_latent_cache else '跳过'}", flush=True)
        return

    dataset = MossLatentDataset(base_dataset, latent_cache)
    network_cfg["_dataset_size"] = len(base_dataset)

    # ── 分层规格 ──
    # 必须在守卫确定生效 rank 之后、模型加载之前解析：LyCORIS+rank/alpha 覆盖这类
    # 配置错误不必先加载一遍 DiT 才失败；clamp 使用的仍是守卫降级后的 rank。
    layered_spec = parse_moss_layered_spec(net_args)
    if layered_spec.enabled:
        clamped_blocks = layered_spec.clamp_ranks(int(rank))
        if clamped_blocks:
            # WARN 必须区分两类 alpha：显式覆盖已同比例缩放；继承 global 的 alpha
            # 只跟随全局值，本层不会单独缩放。
            explicit_alpha = [index for index in clamped_blocks if layered_spec.alphas[index] > 0]
            inherited_alpha = [index for index in clamped_blocks if layered_spec.alphas[index] <= 0]
            if explicit_alpha:
                print(f"[WARN] 逐层 Rank 覆盖超过全局上限 {int(rank)}；block {explicit_alpha} 已 clamp 到该上限：显式 alpha 已按同比例缩放", flush=True)
            if inherited_alpha:
                print(
                    f"[WARN] 逐层 Rank 覆盖超过全局上限 {int(rank)}；block {inherited_alpha} 已 clamp 到该上限：alpha 继承全局，跟随全局 alpha，本层不缩放",
                    flush=True,
                )

    # ── DiT 加载 + LoRA ──
    dit_path = str(model_cfg.get("moss_dit_path", "") or "")
    if quant == "nf4":
        dit = load_moss_transformer_nf4(dit_path, device=device, dtype=dtype, blocks_to_swap=0)
    else:
        dit = load_moss_transformer_bf16(dit_path, device=device, dtype=dtype)
    dit.requires_grad_(False)
    scan = scan_moss_modules(dit)
    # 显存守卫可能降级 rank/alpha；工厂必须使用调整后的值。
    effective_network_cfg = dict(network_cfg)
    effective_network_cfg["rank"] = rank
    effective_network_cfg["alpha"] = alpha
    network = create_moss_network(dit, scan, effective_network_cfg, net_args, quant, layered=layered_spec)
    # 底模按计算 dtype 加载；LoRA 主权重固定 fp32，PEFT 在 matmul 前把输入
    # 提升到适配器精度，输出再回到底模 dtype。
    lora_dtype = _lora_dtype(dtype)
    if quant == "nf4":
        network.to(device=device)
    else:
        network.to(device=device, dtype=dtype)
    network.apply_lora_dtype(lora_dtype)
    log_moss_lora_scan(network)
    from moss_mmdit import configure_attention_backend, configure_forward_mode, configure_fp16_fix, configure_residual_rotation
    from lib.moss_residual_rotation import validate_residual_rotation_dim

    use_fp32_residual = mixed_precision == "fp16" or (mixed_precision == "bf16" and residual_cfg.fp32_residual_in_bf16)
    fp16_fix = configure_fp16_fix("fp32_residual" if use_fp32_residual else "none")
    if fp16_fix != "none":
        print(f"[INFO] MOSS 残差精度 ({mixed_precision}): {fp16_fix}（residual 流 fp32）", flush=True)
    rotation_requested = training_cfg.get("moss_residual_rotation", "none")
    rotation_text = "none" if rotation_requested is None or rotation_requested == "" else str(rotation_requested)
    try:
        residual_rotation = configure_residual_rotation(rotation_text)
        if residual_rotation != "none":
            validate_residual_rotation_dim(int(dit.config.dim))
    except ValueError as error:
        print(f"[WARN] {error}，回退 none", flush=True)
        residual_rotation = configure_residual_rotation("none")
    if residual_rotation != "none":
        print(f"[INFO] MOSS 残差旋转: {residual_rotation}", flush=True)

    forward_mode_text, forward_mode_warnings = _resolve_moss_forward_mode(training_cfg, blocks_to_swap, int(dataset_cfg.get("batch_size", 1) or 1))
    for line in forward_mode_warnings:
        print(line, flush=True)
    forward_mode = configure_forward_mode(forward_mode_text)
    print(f"[INFO] MOSS 前向模式: {forward_mode}", flush=True)

    default_attention_backend = "cudnn"
    requested_attention_backend = str(training_cfg.get("moss_attention_backend", default_attention_backend) or default_attention_backend)
    try:
        attention_backend = configure_attention_backend(requested_attention_backend)
    except RuntimeError as error:
        fallback_attention_backend = "cudnn" if device.type == "cuda" else "sdpa"
        print(f"[WARN] {requested_attention_backend} 后端不可用，回退 {fallback_attention_backend}: {error}", flush=True)
        attention_backend = configure_attention_backend(fallback_attention_backend)
    if attention_backend == "sdpa":
        sdpa_backend = verify_moss_sdpa(dit, base_resolution, max_text_length, device, dtype)
        print(f"[INFO] 注意力后端: sdpa ({sdpa_backend})", flush=True)
    elif attention_backend == "cudnn":
        if device.type != "cuda":
            attention_backend = configure_attention_backend("sdpa")
            sdpa_backend = verify_moss_sdpa(dit, base_resolution, max_text_length, device, dtype)
            print(f"[INFO] 注意力后端: sdpa ({sdpa_backend})", flush=True)
        else:
            try:
                verify_moss_cudnn(dit, base_resolution, max_text_length, device, dtype)
            except RuntimeError as error:
                print(f"[WARN] cuDNN attention 不可用，回退 sdpa: {error}", flush=True)
                attention_backend = configure_attention_backend("sdpa")
                sdpa_backend = verify_moss_sdpa(dit, base_resolution, max_text_length, device, dtype)
                print(f"[INFO] 注意力后端: sdpa ({sdpa_backend})", flush=True)
            else:
                print("[INFO] 注意力后端: cudnn", flush=True)
    elif attention_backend == "flash":
        if device.type != "cuda":
            attention_backend = configure_attention_backend("sdpa")
            sdpa_backend = verify_moss_sdpa(dit, base_resolution, max_text_length, device, dtype)
            print(f"[INFO] 注意力后端: sdpa ({sdpa_backend})", flush=True)
        else:
            try:
                verify_moss_flash(dit, base_resolution, max_text_length, device, dtype)
            except RuntimeError as error:
                print(f"[WARN] flash-attn 不可用，回退 cudnn: {error}", flush=True)
                attention_backend = configure_attention_backend("cudnn")
                try:
                    verify_moss_cudnn(dit, base_resolution, max_text_length, device, dtype)
                except RuntimeError as cudnn_error:
                    print(f"[WARN] cuDNN attention 也不可用，回退 sdpa: {cudnn_error}", flush=True)
                    attention_backend = configure_attention_backend("sdpa")
                    sdpa_backend = verify_moss_sdpa(dit, base_resolution, max_text_length, device, dtype)
                    print(f"[INFO] 注意力后端: sdpa ({sdpa_backend})", flush=True)
                else:
                    print("[INFO] 注意力后端: cudnn", flush=True)
            else:
                print("[INFO] 注意力后端: flash", flush=True)
    else:
        print(f"[INFO] 注意力后端: {attention_backend}", flush=True)

    use_gradient_checkpointing = _as_bool(training_cfg.get("gradient_checkpointing", True))
    if blocks_to_swap > 0:
        print(f"[INFO] 启用 MOSS block swap: {blocks_to_swap}/42", flush=True)
        enable_block_swap(dit, blocks_to_swap, device)
        move_to_device_except_swap_blocks(dit, device)
        prepare_block_swap_before_forward(dit)
    if use_gradient_checkpointing:
        dit.enable_gradient_checkpointing()
    activation_offload = resolve_activation_offload(training_cfg, use_gradient_checkpointing)
    if activation_offload and not use_gradient_checkpointing:
        print("[WARN] moss_activation_offload 需要 gradient_checkpointing；已忽略", flush=True)
        activation_offload = False
    if activation_offload:
        dit.enable_activation_offload(pin_memory=True)
        print("[INFO] 激活重算输入卸载: pinned CPU", flush=True)

    # ── 优化器/调度器 ──
    default_lr = float(optimizer_cfg.get("learning_rate", 1e-4) or 1e-4)
    param_groups = network.prepare_optimizer_params(default_lr)
    optimizer = create_optimizer(param_groups, optimizer_cfg)

    bucket_batch_mode = str(dataset_cfg.get("bucket_batch_mode", "fixed"))
    if bucket_batch_mode not in BucketBatchSampler.VALID_MODES:
        # 未启用 bucket 时 mode 只影响 drop_last，默认值 fixed 不是合法枚举，静默归一。
        if bool(dataset_cfg.get("enable_bucket", True)):
            print(f"[WARN] 未知 bucket_batch_mode={bucket_batch_mode}，回退 discard", flush=True)
        bucket_batch_mode = "discard"
    batch_size = int(dataset_cfg.get("batch_size", 1) or 1)
    sampler_seed = int(dataset_cfg.get("sampler_seed", 42) or 42)
    bucket_batch_sampler = None
    if bool(dataset_cfg.get("enable_bucket", True)):
        bucket_batch_sampler = BucketBatchSampler(dataset, batch_size=batch_size, mode=bucket_batch_mode, shuffle=True, seed=sampler_seed)
        active_sampler = bucket_batch_sampler
        dataloader = DataLoader(dataset, batch_sampler=bucket_batch_sampler, num_workers=0, pin_memory=False, collate_fn=_identity_collate)
        print(f"[INFO] bucket batch mode: {bucket_batch_mode}, buckets={len(bucket_batch_sampler.groups)}", flush=True)
    else:
        active_sampler = EpochShuffleSampler(dataset, seed=sampler_seed, shuffle=True)
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=active_sampler,
            num_workers=0,
            pin_memory=False,
            drop_last=bucket_batch_mode == "discard",
            collate_fn=_identity_collate,
        )

    max_train_steps = int(training_cfg.get("max_train_steps", 0) or 0)
    max_epochs = int(training_cfg.get("max_train_epochs", 0) or 0)
    max_epochs = resolve_max_epochs(max_train_steps, max_epochs, len(dataloader), gradient_accum_steps)
    mini_batches_total = bucket_batch_sampler.num_batches_for_epochs(max_epochs) if bucket_batch_sampler else len(dataloader) * max_epochs
    total_steps = max_train_steps if max_train_steps > 0 else mini_batches_total // gradient_accum_steps
    if total_steps <= 0:
        print("[ERROR] 训练步数必须大于 0", flush=True)
        sys.exit(1)

    training_layout = build_training_layout(
        batches_per_epoch=len(dataloader),
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accum_steps,
        num_processes=accelerator.num_processes,
        bucket_config={"enabled": bucket_batch_sampler is not None, "mode": bucket_batch_mode},
        dataset_fingerprint=dataset.base.resume_fingerprint,
        sampler_seed=sampler_seed,
    )
    scheduler = create_scheduler(optimizer, lr_sched_cfg, total_steps, warmup_steps=int(lr_sched_cfg.get("warmup_steps", 0) or 0))

    if blocks_to_swap > 0:
        dit = accelerator.prepare(dit, device_placement=[False])
        unwrapped_dit = accelerator.unwrap_model(dit)
        unwrapped_dit.move_to_device_except_swap_blocks(device)
        unwrapped_dit.prepare_block_swap_before_forward()
    else:
        dit = accelerator.prepare(dit)
        unwrapped_dit = accelerator.unwrap_model(dit)
    # network 持有 DiT；block swap 激活时 swap 窗口权重由 offloader 留在 CPU，
    # 默认 device placement 会把整个 network 搬回 GPU，必须显式关闭。
    network, optimizer, dataloader, scheduler = accelerator.prepare(
        network, optimizer, dataloader, scheduler, device_placement=_network_device_placement(blocks_to_swap)
    )
    if blocks_to_swap > 0:
        _assert_swap_blocks_on_cpu(unwrapped_dit)
    optimizer_trainable_params = [param for group in optimizer.param_groups for param in group["params"] if param.requires_grad]
    # 加载器把底模设为 eval；gradient checkpointing 只在 train 模式生效（moss_mmdit 判 self.training）。
    activate_training_mode(network)

    # ── 断点续训 ──
    start_epoch = 0
    resume_batch_offset = 0
    global_step = 0
    resume_weights_only = resume_path is not None and resume_path.endswith(":weights")
    if resume_weights_only and resume_path is not None:
        resume_path = resume_path[: -len(":weights")]
    if resume_path:
        if not os.path.exists(resume_path):
            _fail_unsafe_resume(f"checkpoint does not exist: {resume_path}")
        checkpoint = _load_checkpoint_weights(resume_path)
        if checkpoint is None:
            _fail_unsafe_resume("checkpoint weights could not be loaded")
        try:
            if not resume_weights_only and getattr(network, "backend", "") == "peft":
                network.validate_full_resume(checkpoint)
            network.load_lora_weights(checkpoint)
        except MossSupportError as error:
            _fail_unsafe_resume(f"checkpoint LoRA 键与当前分层配置不匹配（是否解锁了训练时锁定的 block？）: {error}")
        print(f"[INFO] 已加载 LoRA 权重: {resume_path}", flush=True)
        if resume_weights_only:
            print("[INFO] 仅加载权重模式：跳过优化器/调度器/游标恢复", flush=True)
            resume_path = None
    if resume_path:
        state_path = find_training_state_path(resume_path)
        if not state_path:
            _fail_unsafe_resume(f"missing sidecar training state for {resume_path}")
        assert state_path is not None
        train_state = load_training_state(state_path)
        if not train_state:
            _fail_unsafe_resume(f"training state file is unreadable: {state_path}")
        saved_optimizer_state = train_state["optimizer"]
        if str(optimizer_cfg.get("type", "")).lower() in ("pagedadamw8bit", "paged_adamw8bit") and paged_optimizer_state_requires_reset(saved_optimizer_state):
            print("[WARN] 旧版 PagedAdamW8bit 动量状态：仅保留 LoRA/step/epoch，重置优化器动量", flush=True)
        else:
            try:
                assert_resume_group_names(optimizer, saved_optimizer_state)
            except ValueError as error:
                _fail_unsafe_resume(str(error))
            try:
                optimizer.load_state_dict(saved_optimizer_state)
            except (ValueError, RuntimeError, KeyError) as error:
                _fail_unsafe_resume(f"optimizer state restore failed: {error}")
            restored_zero_moments = repair_bnb_second_moment(optimizer)
            if restored_zero_moments:
                print(f"[WARN] 优化器二阶矩有 {restored_zero_moments} 个元素被 8-bit 量化清零，已恢复最小量子", flush=True)
        global_step = int(train_state.get("step", 0))
        try:
            resume_decision = resolve_resume_cursor(
                training_state=train_state,
                checkpoint_path=resume_path,
                legacy_batches_per_epoch=training_layout.batches_per_epoch,
                gradient_accumulation_steps=gradient_accum_steps,
                legacy_epoch_size_is_fixed=bucket_batch_mode != "rollover",
                current_layout=training_layout,
            )
            if not resume_decision.legacy:
                active_sampler.load_state_dict(train_state["sampler_state"])
                if resume_decision.cursor.next_batch_index > len(dataloader):
                    raise ResumeStateError("resume cursor next_batch_index 超出该 epoch 实际批数")
        except (ResumeStateError, ValueError, KeyError, TypeError) as error:
            _fail_unsafe_resume(f"resume cursor or sampler state restore failed: {error}")
        start_epoch = resume_decision.cursor.next_epoch_index
        resume_batch_offset = resume_decision.cursor.next_batch_index
        try:
            scheduler.load_state_dict(train_state["scheduler"])
        except (ValueError, RuntimeError, KeyError, TypeError) as error:
            _fail_unsafe_resume(f"scheduler state restore failed: {error}")
        # 在 scheduler 恢复后按组恢复倍率与调度进度；传原 optimizer 状态，使旧量化
        # 动量重置分支也能用检查点基准 lr，不能把新建优化器的初值当旧基准。
        try:
            sync_resume_lr(optimizer, scheduler, default_lr, network.lr_ratios(), saved_optimizer_state)
        except (ValueError, KeyError) as error:
            _fail_unsafe_resume(f"layered lr groups do not match optimizer groups: {error}")
        restore_training_random_state(train_state)
        print(f"[INFO] Resume: epoch={start_epoch}, batch_offset={resume_batch_offset}, step={global_step}", flush=True)

    # ── 预览采样 ──
    sample_width = align_resolution(training_cfg.get("sample_width", base_resolution))
    sample_height = align_resolution(training_cfg.get("sample_height", base_resolution))
    sample_steps = int(training_cfg.get("sample_steps", 20) or 20)
    sample_cfg_scale = float(training_cfg.get("sample_cfg", training_cfg.get("sample_cfg_scale", 3.0)) or 3.0)
    sample_seed = int(training_cfg.get("sample_seed", 42) or 42)
    sample_every_n_steps = int(training_cfg.get("sample_every_n_steps", 0) or 0)
    sample_every_n_epochs = int(training_cfg.get("sample_every_n_epochs", 0) or 0)
    save_every_n_steps = int(training_cfg.get("save_every_n_steps", 0) or 0)
    save_every_n_epochs = int(training_cfg.get("save_every_n_epochs", 0) or 0)
    save_last_n_steps = int(training_cfg.get("save_last_n_steps", 0) or 0)
    save_last_n_epochs = int(training_cfg.get("save_last_n_epochs", 0) or 0)
    save_dtype = str(training_cfg.get("save_precision", "bf16") or "bf16")
    skip_cfg = training_cfg.get("sample_uncond_skip_layers")
    sample_uncond_skip_layers = tuple(MOSS_DEFAULT_UNCOND_SKIP_LAYERS if skip_cfg is None else skip_cfg)

    runtime_warnings: set[str] = set()

    def _sample_now(step: int, epoch: int) -> None:
        if not sample_entries or _stop_requested():
            return
        runtime_cfg = load_sample_runtime_config(output_dir)
        _warn_runtime_unsupported(runtime_cfg, sample_prompt_lines, runtime_warnings)
        runtime_steps = _runtime_int(runtime_cfg, "sample_steps", sample_steps, minimum=1)
        runtime_seed = _runtime_int(runtime_cfg, "seed", sample_seed, minimum=-1)
        runtime_guidance = _runtime_float(runtime_cfg, "sample_guidance_scale", sample_cfg_scale)
        negative_embeds, negative_mask = text_cache.get(negative_prompt, device, dtype)
        was_training = unwrapped_dit.training
        unwrapped_dit.eval()
        if block_swap_active(unwrapped_dit):
            switch_block_swap_for_inference(unwrapped_dit)
        try:
            for index, entry in enumerate(sample_entries):
                if _interrupted:
                    break
                entry_negative = negative_prompt if entry.negative_prompt is None else entry.negative_prompt
                if entry_negative == negative_prompt:
                    entry_neg_embeds, entry_neg_mask = negative_embeds, negative_mask
                else:
                    entry_neg_embeds, entry_neg_mask = text_cache.get(entry_negative, device, dtype)
                positive_embeds, positive_mask = text_cache.get(entry.prompt, device, dtype)
                images = sample_moss(
                    unwrapped_dit,
                    vae,
                    positive_embeds,
                    positive_mask,
                    negative_embeds=entry_neg_embeds,
                    negative_mask=entry_neg_mask,
                    width=entry.width if entry.width is not None else sample_width,
                    height=entry.height if entry.height is not None else sample_height,
                    steps=entry.steps if entry.steps is not None else runtime_steps,
                    guidance_scale=(entry.guidance_scale if entry.guidance_scale is not None else runtime_guidance),
                    seed=entry.seed if entry.seed is not None else _resolve_sample_seed(runtime_seed, index),
                    device=device,
                    dtype=dtype,
                    uncond_skip_layers=sample_uncond_skip_layers,
                    should_stop=_stop_requested,
                )
                sample_dir = os.path.join(output_dir, "samples")
                os.makedirs(sample_dir, exist_ok=True)
                for image_index, image in enumerate(images):
                    path = os.path.join(sample_dir, f"{output_name}_step{step:06d}_epoch{epoch:03d}_{index:02d}_{image_index}.png")
                    image.save(path)
                print(f"[INFO] 预览已保存: step {step}, prompt {index + 1}/{len(sample_prompts)}", flush=True)
        except SamplingInterrupted:
            print("[INFO] 采样已按停止请求中断，未保存本次预览", flush=True)
        finally:
            if block_swap_active(unwrapped_dit):
                switch_block_swap_for_training(unwrapped_dit)
            unwrapped_dit.train(was_training)
            vae.to("cpu")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ── 训练循环 ──
    empty_cache_interval = resolve_empty_cache_interval(training_cfg, default=1 if quant == "nf4" else 50)
    if empty_cache_interval != 50:
        print(f"[INFO] empty_cache 间隔: {empty_cache_interval} 步", flush=True)
    speed_tracker = SpeedTracker()
    loss_type, huber_c, huber_scale, huber_schedule, weighting_scheme = resolve_flow_loss_settings(training_cfg)
    max_grad_norm = float(training_cfg.get("max_grad_norm", 1.0) or 0)
    sigma_schedule_cfg = parse_moss_sigma_schedule_config(training_cfg)
    for warning in sigma_schedule_cfg.warnings:
        print(warning, flush=True)
    print(
        f"[INFO] sigma schedule: mode={sigma_schedule_cfg.mode}, "
        f"min={sigma_schedule_cfg.clean_end_min}, max={sigma_schedule_cfg.clean_end_max}, "
        f"breathe={sigma_schedule_cfg.breathe_enabled}, "
        f"cycle_epochs={sigma_schedule_cfg.clean_end_cycle_epochs}",
        flush=True,
    )
    effective_batch = batch_size * gradient_accum_steps * max(1, int(accelerator.num_processes))
    adaptive_state = MossAdaptiveCleanEndState() if sigma_schedule_cfg.mode == "auto_adaptive" else None
    sigma_tracker = MossCleanEndTracker(adaptive_state)
    sigma_log_interval = max(50, total_steps // 10)
    last_sigma_target = MOSS_NATIVE_CLEAN_END_SHARE
    last_sigma_breathe = False
    last_schedule_step = -1
    residual_telemetry = MossResidualTelemetry()
    residual_interval = residual_cfg.telemetry_interval
    last_residual_step = 0

    def _print_sigma_log(epoch_number: int) -> None:
        if sigma_tracker.window_samples <= 0:
            return
        print(
            format_moss_sigma_log(
                step=global_step,
                total_steps=total_steps,
                epoch=epoch_number,
                progress=min(1.0, max(0.0, global_step / max(1, total_steps))),
                mode=sigma_schedule_cfg.mode,
                target=last_sigma_target,
                actual=sigma_tracker.actual_share(),
                breathe=last_sigma_breathe,
                bias=adaptive_state.bias if adaptive_state is not None else 0.0,
                l_clean=sigma_tracker.ema_clean,
                l_noisy=sigma_tracker.ema_noisy,
            ),
            flush=True,
        )
        sigma_tracker.reset_window()

    optimizer.zero_grad()
    current_epoch = start_epoch
    non_finite_streak = 0
    # 梯度累积组内只要有一个 micro-batch 非有限，整组梯度都不能用于更新。
    non_finite_group = False
    epoch_batch_count = training_layout.batches_per_epoch
    for epoch in range(start_epoch, max_epochs):
        if _interrupted:
            break
        dataloader.set_epoch(epoch)
        epoch_batch_count = len(dataloader)
        epoch_loss = 0.0
        epoch_steps = 0
        stop_requested = False
        # 先给 epoch 频率一个初值：resume 偏移吃掉整轮 batch 时循环体不会执行。
        epoch_sample_frequency = _runtime_int(load_sample_runtime_config(output_dir), "sample_every_n_epochs", sample_every_n_epochs)
        for batch_idx, batch in enumerate(dataloader):
            if _interrupted:
                stop_requested = True
                break
            if batch_idx < resume_batch_offset:
                continue
            if global_step >= total_steps:
                stop_requested = True
                break
            monitor.start_step()
            # 采样频率实时化：UI 训练中可调，每 batch 读一次（mtime 缓存只 stat）。
            runtime_cfg = load_sample_runtime_config(output_dir)
            step_sample_frequency = _runtime_int(runtime_cfg, "sample_every_n_steps", sample_every_n_steps)
            epoch_sample_frequency = _runtime_int(runtime_cfg, "sample_every_n_epochs", sample_every_n_epochs)
            if not monitor.enabled:
                # 守卫关闭时也要按步重置峰值，供 allocated/reserved 诊断。
                torch.cuda.reset_peak_memory_stats()
            grad_norm = 0.0
            # 非 sync micro-batch 不会进入下面的更新分支，先给出 False 供读取。
            update_applied = False
            with accelerator.accumulate(dit):
                items = batch if isinstance(batch, list) else [batch]
                latents = torch.stack([item["latents"] for item in items], dim=0).to(device=device, dtype=dtype)
                bsz = latents.shape[0]
                target_clean_end = None
                if sigma_schedule_cfg.mode == "native":
                    last_sigma_target = MOSS_NATIVE_CLEAN_END_SHARE
                    last_sigma_breathe = False
                else:
                    # 同一优化器步内的 micro-batch 必须共用同一目标；自适应 bias 只在下一更新步生效。
                    if global_step != last_schedule_step:
                        last_sigma_target, last_sigma_breathe, _ = resolve_step_clean_end(
                            global_step,
                            total_steps,
                            sigma_schedule_cfg.clean_end_min,
                            sigma_schedule_cfg.clean_end_max,
                            cycle_epochs=sigma_schedule_cfg.clean_end_cycle_epochs,
                            max_epochs=max_epochs,
                            breathe_enabled=sigma_schedule_cfg.breathe_enabled,
                            effective_batch=effective_batch,
                            bias=adaptive_state.bias if adaptive_state is not None else 0.0,
                        )
                        last_schedule_step = global_step
                    target_clean_end = last_sigma_target
                if adaptive_state is not None:
                    sigmas, mixture_mask = sample_moss_sigmas(bsz, device, clean_end_share=target_clean_end, return_mixture_mask=True)
                else:
                    sigmas = sample_moss_sigmas(bsz, device, clean_end_share=target_clean_end)
                    mixture_mask = None
                noisy, target, timesteps = build_moss_flow_batch(latents, sigmas)

                text_parts = []
                lengths = []
                for item in items:
                    embeds, mask = text_cache.get(item["caption"], device, dtype)
                    valid = embeds[0][mask[0]]
                    if valid.shape[0] == 0:
                        raise RuntimeError(f"caption 没有任何有效 token: {item['caption']!r}")
                    text_parts.append(valid)
                    lengths.append(int(valid.shape[0]))
                max_n = max(lengths)
                hidden_dim = text_parts[0].shape[-1]
                context = torch.zeros(bsz, max_n, hidden_dim, device=device, dtype=dtype)
                txtmask = torch.zeros(bsz, max_n, device=device, dtype=torch.bool)
                for index, part in enumerate(text_parts):
                    context[index, : part.shape[0]] = part
                    txtmask[index, : part.shape[0]] = True

                display_step = global_step + 1
                sample_residual = residual_interval > 0 and (display_step == 1 or display_step % residual_interval == 0) and display_step != last_residual_step
                if sample_residual:
                    residual_telemetry.attach(unwrapped_dit)
                    residual_telemetry.set_active(True)
                try:
                    pred = dit(
                        hidden_states=noisy, timestep=timesteps.to(device), encoder_hidden_states=context, encoder_attention_mask=txtmask, return_dict=False
                    )[0]
                except BaseException:
                    if sample_residual:
                        residual_telemetry.close()
                    raise
                residual_summary = None
                if sample_residual:
                    residual_telemetry.set_active(False)
                    residual_summary = residual_telemetry.take_summary(display_step, use_fp32_residual)
                    residual_telemetry.close()
                    last_residual_step = display_step
                    print(residual_summary, flush=True)
                huber_c_t = get_huber_threshold(timesteps, loss_type, huber_c, huber_scale, huber_schedule, 1000)
                loss = conditional_loss(pred.float(), target.float(), loss_type, "none", huber_c_t)
                loss = loss.mean(dim=list(range(1, len(loss.shape))))
                unweighted_loss = loss
                weighting = compute_loss_weighting(weighting_scheme, sigmas)
                # Accelerate.backward 已按梯度累积步数缩放；这里保留原始均值。
                loss = (loss * weighting).mean()
                sigma_window_settled = sigma_tracker.record(sigmas, unweighted_loss, mixture_mask)
                if sigma_window_settled and adaptive_state is not None and adaptive_state.last_window is not None:
                    print(format_moss_adaptive_window_log(adaptive_state.last_window), flush=True)
                del unweighted_loss
                loss_value = float(loss.item())
                current_loss = loss_value
                # 只有有限 loss 才可能走到 scheduler；NaN 分支会释放 loss 的计算图。
                scheduler_loss = loss if _is_finite_number(loss_value) else None
                if _is_finite_number(loss_value):
                    accelerator.backward(loss)
                else:
                    # 非有限 loss 不能 backward：NaN 会写进 .grad，把一次前向溢出
                    # 污染成整组梯度；GradScaler 也只会为一组 NaN 白降 scale。
                    if not non_finite_group:
                        non_finite_streak = _next_non_finite_streak(non_finite_streak, "skip_update")
                    non_finite_group = True
                    print(
                        f"[WARN] loss 非有限（全局第 {global_step + 1} 次更新，连续 {non_finite_streak} 次），"
                        f"跳过该 batch 不更新权重；样本: {_format_batch_samples(items)}",
                        flush=True,
                    )
                    del pred, loss
                if accelerator.sync_gradients:
                    grad_non_finite = False
                    if non_finite_group:
                        grad_norm = 0.0
                    else:
                        if accelerator.scaler is not None:
                            # fp16 的梯度带着 GradScaler 的缩放因子；先反缩放再统计，
                            # 日志口径才与 bf16 一致。GradScaler.step 会识别已反缩放状态。
                            accelerator.unscale_gradients()
                        grad_norm = 0.0
                        for param in optimizer_trainable_params:
                            if param.grad is not None:
                                grad_norm += param.grad.data.norm(2).item() ** 2
                        grad_norm = grad_norm**0.5
                        grad_non_finite = not _is_finite_number(grad_norm)
                    if _should_skip_optimizer_step(non_finite_group, grad_norm):
                        update_applied = False
                        grad_norm = 0.0
                        if grad_non_finite:
                            # loss 有限、梯度非有限：只在这里计一次连续次数。
                            non_finite_group = True
                            non_finite_streak = _next_non_finite_streak(non_finite_streak, "skip_update")
                            # 不写成 "step N" 形态：Electron 的进度解析器会把含 step 数字的
                            # 行当成训练进度事件。
                            print(
                                f"[WARN] 梯度非有限（全局第 {global_step + 1} 次更新，连续 {non_finite_streak} 次），"
                                f"跳过本次更新；样本: {_format_batch_samples(items)}",
                                flush=True,
                            )
                            if accelerator.scaler is not None:
                                # 让 GradScaler 看到 inf/nan 并降低 scale；它会跳过权重更新。
                                optimizer.step()
                    else:
                        non_finite_streak = 0
                        update_applied = True
                        if max_grad_norm > 0:
                            torch.nn.utils.clip_grad_norm_(optimizer_trainable_params, max_grad_norm)
                if update_applied:
                    optimizer.step()
                    repaired_moments = repair_bnb_second_moment(optimizer)
                    if repaired_moments and global_step % 100 == 0:
                        print(f"[INFO] 修复 bnb 二阶矩零码: {repaired_moments} 个元素（第 {global_step + 1} 步）", flush=True)
                    if accelerator.sync_gradients and scheduler_loss is not None:
                        step_scheduler(scheduler, scheduler_loss)
                optimizer.zero_grad()
            monitor.end_step(global_step + 1)

            if accelerator.sync_gradients:
                global_step += 1
                next_resume_cursor = normalize_resume_cursor(ResumeCursor(epoch, batch_idx + 1), epoch_batch_count)
                if update_applied and _is_finite_number(current_loss):
                    epoch_steps += 1
                    epoch_loss += current_loss
                non_finite_group = False
                lr_groups = collect_optimizer_lr_groups(optimizer)
                current_lr = next(iter(lr_groups.values())) if lr_groups else scheduler.get_last_lr()[0]
                speed = speed_tracker.tick()
                log_metrics(
                    step=global_step,
                    total_steps=total_steps,
                    epoch=epoch + 1,
                    total_epochs=max_epochs,
                    loss=current_loss,
                    dit_loss=current_loss,
                    lr=current_lr,
                    grad_norm=grad_norm,
                    speed=speed,
                    muon_effective_lr=collect_muon_effective_lr(optimizer),
                )
                if global_step % sigma_log_interval == 0:
                    _print_sigma_log(epoch + 1)
                if global_step <= 3 or global_step % 10 == 0:
                    allocated = int(torch.cuda.max_memory_allocated() // (1024**2))
                    reserved = int(torch.cuda.max_memory_reserved() // (1024**2))
                    free_mib = int(torch.cuda.mem_get_info()[0] // (1024**2))
                    print(f"[INFO] step {global_step} 显存: allocated 峰值 {allocated} MiB, reserved 峰值 {reserved} MiB, 设备空闲 {free_mib} MiB", flush=True)
                if global_step % 50 == 0:
                    gc.collect()
                if global_step % empty_cache_interval == 0:
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                _check_stop_file()

                with speed_tracker.exclude_time():
                    if save_every_n_steps > 0 and global_step % save_every_n_steps == 0:
                        with _optimizer_eval_mode(optimizer):
                            _save_lora(
                                network.lora_state_dict(),
                                output_dir,
                                f"{output_name}_step{global_step}_epoch{epoch + 1}",
                                _lora_metadata(network, config, global_step, epoch + 1),
                                save_dtype,
                            )
                        _save_checkpoint_state(
                            optimizer,
                            scheduler,
                            output_dir,
                            output_name,
                            step=global_step,
                            epoch=epoch + 1,
                            resume_cursor=next_resume_cursor,
                            training_layout=training_layout,
                            sampler_state=active_sampler.state_dict(),
                            epoch_batch_count=epoch_batch_count,
                        )
                        if save_last_n_steps > 0:
                            _cleanup_old_checkpoints(output_dir, f"{output_name}_step", save_last_n_steps)
                    if step_sample_frequency > 0 and global_step % step_sample_frequency == 0:
                        _sample_now(global_step, epoch + 1)

        if stop_requested:
            break
        average_loss = epoch_loss / max(epoch_steps, 1)
        print(f"[INFO] Epoch {epoch + 1}/{max_epochs} 完成, 平均 loss: {average_loss:.6f}", flush=True)
        _print_sigma_log(epoch + 1)
        with speed_tracker.exclude_time():
            if save_every_n_epochs > 0 and (epoch + 1) % save_every_n_epochs == 0:
                with _optimizer_eval_mode(optimizer):
                    _save_lora(
                        network.lora_state_dict(),
                        output_dir,
                        f"{output_name}_step{global_step}_epoch{epoch + 1}",
                        _lora_metadata(network, config, global_step, epoch + 1),
                        save_dtype,
                    )
                _save_checkpoint_state(
                    optimizer,
                    scheduler,
                    output_dir,
                    output_name,
                    step=global_step,
                    epoch=epoch + 1,
                    resume_cursor=normalize_resume_cursor(ResumeCursor(epoch + 1, 0), epoch_batch_count),
                    training_layout=training_layout,
                    sampler_state=active_sampler.state_dict(),
                    epoch_batch_count=epoch_batch_count,
                )
                if save_last_n_epochs > 0:
                    _cleanup_old_checkpoints(output_dir, f"{output_name}_step", save_last_n_epochs)
            if epoch_sample_frequency > 0 and (epoch + 1) % epoch_sample_frequency == 0:
                _sample_now(global_step, epoch + 1)
        current_epoch = epoch

    # ── 最终保存与清理 ──
    if not _interrupted:
        print("[INFO] 训练完成！", flush=True)
    final_epoch = resolve_final_epoch(current_epoch)
    with _optimizer_eval_mode(optimizer):
        _save_lora(network.lora_state_dict(), output_dir, f"{output_name}_final", _lora_metadata(network, config, global_step, final_epoch), save_dtype)
    _save_checkpoint_state(
        optimizer,
        scheduler,
        output_dir,
        f"{output_name}_final",
        step=global_step,
        epoch=final_epoch,
        resume_cursor=normalize_resume_cursor(ResumeCursor(final_epoch, 0), epoch_batch_count),
        training_layout=training_layout,
        sampler_state=active_sampler.state_dict(),
        epoch_batch_count=epoch_batch_count,
        include_step_epoch=False,
    )
    if _stop_file_path and os.path.exists(_stop_file_path):
        try:
            os.remove(_stop_file_path)
        except OSError:
            pass


def _run_preflight(config: dict) -> int:
    """打印预检诊断并返回退出码；含 [ERROR] 时返回 1。"""
    diagnostics = moss_preflight_diagnostics(config)
    for line in diagnostics:
        print(line, flush=True)
    has_errors = any(line.startswith("[ERROR]") for line in diagnostics)
    print("[ERROR] 预检未通过" if has_errors else "[INFO] 预检完成", flush=True)
    return 1 if has_errors else 0


def main():
    global _stop_file_path
    _setup_signal_handlers()
    parser = argparse.ArgumentParser(description="MOSS-Image LoRA 训练（8 GiB 显存优化）")
    parser.add_argument("--config", required=True, help="TOML 配置文件路径")
    parser.add_argument("--resume", default=None, help="checkpoint 路径（或 :weights 仅加载权重）")
    parser.add_argument("--preflight", action="store_true", help="只做配置预检，不加载模型")
    parser.add_argument("--cache-only", action="store_true", help="只构建缓存后退出，不加载 DiT、不训练")
    parser.add_argument("--cache-target", choices=("text", "latent", "both"), default="both", help="cache-only 模式下要构建的缓存（默认 both）")
    args = parser.parse_args()
    _stop_file_path = os.path.join(os.path.dirname(os.path.abspath(args.config)), ".stop_training")
    if os.path.exists(_stop_file_path):
        try:
            os.remove(_stop_file_path)
        except OSError:
            pass
    config = load_config(args.config)
    if args.preflight:
        sys.exit(_run_preflight(config))
    try:
        train(config, args.resume, cache_only=args.cache_only, cache_target=args.cache_target)
    except KeyboardInterrupt:
        print("\n[WARN] 用户中断，训练结束", flush=True)
    except SystemExit:
        raise
    except Exception as error:
        print(f"[ERROR] {_translate_error(error)}", flush=True)
        import traceback

        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
