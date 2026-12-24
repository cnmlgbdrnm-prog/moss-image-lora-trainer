"""MOSS-Image LoRA 训练入口 — 8 GiB 显存优先的 NF4 流程。

职责：解析 CLI/TOML，按固定顺序编排预检、显存预算、VAE latent 缓存、
Qwen3.5 文本缓存（编码后立即释放）、NF4 DiT 流式加载、LoRA 注入（42 槽分层
规格解析与逐层 rank/alpha/lr 乘数，逐层 rank 覆盖值以守卫后的全局 rank 为上限，
alpha 按同比例缩放）、block swap、
梯度检查点、注意力后端（SDPA/cuDNN/flash-attn/xformers）、优化器/调度器、
断点续训（PEFT 校验键与 alpha，按参数组倍率恢复学习率）、流匹配训练循环
（可按进度启用 Clean-end 低噪声占比调度与分桶日志）、预览采样与中断清理；
训练速度排除保存和采样耗时，保留恢复后的真实训练间隔；CUDA bf16/fp16 默认启用
LoRA 分支 autocast 与局部算子编译融合，失败时逐项回退 eager。纯辅助函数、
续训恢复、注意力后端选择、预览采样回调与 CLI 参数解析位于
lib.moss_train_support.py；本文件保留信号/停止状态与训练主流程编排。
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

import gc
import os
import random as random
import signal
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.utils.data import DataLoader

from lib.anima_network_support import (
    _cleanup_old_checkpoints,
    _optimizer_eval_mode,
    compute_loss_weighting,
    conditional_loss,
    get_huber_threshold,
    parse_network_args,
    resolve_flow_loss_settings,
)
from lib.config import load_sample_runtime_config
from lib.dataset import BucketBatchSampler, EpochShuffleSampler, ImageCaptionDataset
from lib.dataset_manifest import load_dataset_sources
from lib.metrics import SpeedTracker, collect_muon_effective_lr, collect_optimizer_lr_groups, log_metrics
from lib.moss_cache import MossLatentCache, MossLatentDataset, MossTextCache, precache_latents
from lib.moss_encoder import MossTextEncoderConfig, load_moss_text_encoder, release_text_encoder, resolve_tokenizer_path
from lib.moss_lora import create_moss_network, log_moss_lora_scan
from lib.moss_offload import enable_block_swap, move_to_device_except_swap_blocks, prepare_block_swap_before_forward
from lib.moss_nf4 import load_moss_transformer_bf16, load_moss_transformer_nf4
from lib.moss_sampling import parse_moss_sample_prompts, sample_moss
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
    build_moss_flow_batch,
    moss_preflight_diagnostics,
    parse_moss_layered_spec,
    resolve_activation_offload,
    resolve_empty_cache_interval,
    scan_moss_modules,
    verify_moss_cudnn,
    verify_moss_flash,
    verify_moss_sdpa,
)
from lib.moss_vram_guard import fit_plan, probe_vram
from lib.optimizer import create_optimizer, create_scheduler, repair_bnb_second_moment, step_scheduler
from lib.resume import ResumeCursor, build_training_layout, normalize_resume_cursor
from lib.saver import sanitize_output_name, save_training_state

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


from lib.moss_train_helpers import (
    NON_FINITE_UPDATE_LIMIT as NON_FINITE_UPDATE_LIMIT,
    _as_bool,
    _assert_swap_blocks_on_cpu,
    _build_training_plan as _build_training_plan,
    _cache_targets,
    _compute_grad_norm_and_clip,
    _dataset_captions,
    _dtype_of,
    _format_batch_samples,
    _identity_collate,
    _is_finite_number,
    _lora_dtype,
    _lora_metadata,
    _network_device_placement,
    _next_non_finite_streak,
    _normalize_mixed_precision,
    _resolution_pair as _resolution_pair,
    _resolve_moss_forward_mode,
    _resolve_sample_seed as _resolve_sample_seed,
    _runtime_float as _runtime_float,
    _runtime_int,
    _save_checkpoint_state_impl,
    _save_lora,
    _should_skip_optimizer_step,
    _text_encoder_dtype,
    _warn_runtime_unsupported as _warn_runtime_unsupported,
    activate_training_mode,
    resolve_final_epoch,
    resolve_max_epochs,
    resolve_moss_training_budget,
)
from lib.moss_train_support import (
    _run_preflight as _run_preflight,
    configure_moss_attention,
    create_moss_sample_runner,
    print_moss_sigma_log,
    restore_moss_resume,
    run_moss_cli,
)


def _save_checkpoint_state(optimizer, scheduler, output_dir: str, base_name: str, **kwargs) -> str:
    """保存可续训状态；保存函数从入口取，保证测试对 save_training_state 的补丁生效。"""
    return _save_checkpoint_state_impl(save_training_state, optimizer, scheduler, output_dir, base_name, **kwargs)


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

    # ── 量化与网络参数 / 显存预算（在任何权重加载之前）──
    budget = resolve_moss_training_budget(
        config,
        model_cfg=model_cfg,
        dataset_cfg=dataset_cfg,
        training_cfg=training_cfg,
        optimizer_cfg=optimizer_cfg,
        net_args=net_args,
        probe_vram_fn=probe_vram,
        fit_plan_fn=fit_plan,
    )
    quant = budget.quant
    text_quant = budget.text_quant
    blocks_to_swap = budget.blocks_to_swap
    rank = budget.rank
    alpha = budget.alpha
    max_text_length = budget.max_text_length
    dataset_resolution = budget.dataset_resolution
    base_resolution = budget.base_resolution
    monitor = budget.monitor
    dataset_cfg = budget.dataset_cfg
    optimizer_cfg = budget.optimizer_cfg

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
    invalidate_runtime_cache = getattr(network, "invalidate_runtime_cache", None)
    log_moss_lora_scan(network)
    from moss_mmdit import configure_compiled_ops, configure_forward_mode, configure_fp16_fix, configure_residual_rotation
    from lib.moss_residual_rotation import validate_residual_rotation_dim

    fast_lora_enabled = False
    if device.type == "cuda" and dtype in (torch.bfloat16, torch.float16):
        enable_fast_lora = getattr(network, "enable_fast_lora_forward", None)
        if callable(enable_fast_lora):
            fast_lora_enabled = bool(enable_fast_lora(dtype))
    if fast_lora_enabled:
        print(f"[INFO] LoRA 分支计算: autocast {mixed_precision}（主权重 fp32）", flush=True)
    compiled_ops_enabled = configure_compiled_ops(device.type == "cuda" and dtype in (torch.bfloat16, torch.float16))
    if compiled_ops_enabled:
        print("[INFO] MOSS 编译融合: situ / rotate / rmsnorm / adaln / gated_add", flush=True)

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

    configure_moss_attention(
        dit=dit,
        device=device,
        base_resolution=base_resolution,
        max_text_length=max_text_length,
        dtype=dtype,
        requested=training_cfg.get("moss_attention_backend", "cudnn"),
        verify_sdpa=verify_moss_sdpa,
        verify_cudnn=verify_moss_cudnn,
        verify_flash=verify_moss_flash,
    )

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
    start_epoch, resume_batch_offset, global_step = restore_moss_resume(
        resume_path=resume_path,
        network=network,
        optimizer=optimizer,
        scheduler=scheduler,
        optimizer_cfg=optimizer_cfg,
        training_layout=training_layout,
        gradient_accum_steps=gradient_accum_steps,
        bucket_batch_mode=bucket_batch_mode,
        active_sampler=active_sampler,
        dataloader_len=len(dataloader),
        default_lr=default_lr,
        repair_second_moment=repair_bnb_second_moment,
        fail_unsafe_resume=_fail_unsafe_resume,
    )

    # ── 预览采样 ──
    sample_every_n_steps = int(training_cfg.get("sample_every_n_steps", 0) or 0)
    sample_every_n_epochs = int(training_cfg.get("sample_every_n_epochs", 0) or 0)
    save_every_n_steps = int(training_cfg.get("save_every_n_steps", 0) or 0)
    save_every_n_epochs = int(training_cfg.get("save_every_n_epochs", 0) or 0)
    save_last_n_steps = int(training_cfg.get("save_last_n_steps", 0) or 0)
    save_last_n_epochs = int(training_cfg.get("save_last_n_epochs", 0) or 0)
    save_dtype = str(training_cfg.get("save_precision", "bf16") or "bf16")
    sample_runner = create_moss_sample_runner(
        training_cfg,
        base_resolution=base_resolution,
        entries=sample_entries,
        prompts=sample_prompts,
        prompt_lines=sample_prompt_lines,
        text_cache=text_cache,
        negative_prompt=negative_prompt,
        device=device,
        dtype=dtype,
        output_dir=output_dir,
        output_name=output_name,
        vae=vae,
        sample_fn=sample_moss,
        stop_requested=_stop_requested,
        is_interrupted=lambda: _interrupted,
    )

    def _sample_now(step: int, epoch: int) -> None:
        sample_runner.run(step, epoch, unwrapped_dit)

    # ── 训练循环 ──
    empty_cache_interval = resolve_empty_cache_interval(training_cfg, default=50)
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
        print_moss_sigma_log(
            sigma_tracker=sigma_tracker,
            global_step=global_step,
            total_steps=total_steps,
            epoch_number=epoch_number,
            sigma_schedule_cfg=sigma_schedule_cfg,
            last_sigma_target=last_sigma_target,
            last_sigma_breathe=last_sigma_breathe,
            adaptive_state=adaptive_state,
            format_sigma_log=format_moss_sigma_log,
        )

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
                    valid, valid_length = text_cache.get_valid(item["caption"], device, dtype)
                    if valid_length == 0:
                        raise RuntimeError(f"caption 没有任何有效 token: {item['caption']!r}")
                    text_parts.append(valid)
                    lengths.append(valid_length)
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
                # 自适应统计暂存到梯度累积组末尾：只有整组梯度有效并实际更新时才提交窗口。
                sigma_tracker.record(sigmas, unweighted_loss, mixture_mask, defer_adaptive=adaptive_state is not None)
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
                        grad_norm = _compute_grad_norm_and_clip(optimizer_trainable_params, max_grad_norm)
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
                                if callable(invalidate_runtime_cache):
                                    invalidate_runtime_cache()
                    else:
                        non_finite_streak = 0
                        update_applied = True
                    if adaptive_state is not None:
                        if update_applied:
                            for stats in sigma_tracker.commit_pending_adaptive():
                                print(format_moss_adaptive_window_log(stats), flush=True)
                        else:
                            sigma_tracker.discard_pending_adaptive()
                if update_applied:
                    optimizer.step()
                    if callable(invalidate_runtime_cache):
                        invalidate_runtime_cache()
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


def main():
    run_moss_cli(sys.modules[__name__])


if __name__ == "__main__":
    main()
