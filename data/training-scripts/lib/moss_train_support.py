"""MOSS 训练入口共享支持 — 注意力选择、续训恢复、预览采样与 CLI。

职责：承载 moss_train_network 中与训练进程状态解耦的编排逻辑：注意力后端探测
      回退；LoRA/优化器/调度器续训校验恢复；预览采样回调 `MossSampleRunner`
      与 CLI 参数解析。纯辅助函数（混合精度、缓存目标、实时采样参数、非有限
      守卫、梯度裁剪、LoRA 保存、epoch/训练计划、前向模式与 block swap 断言）
      位于 lib.moss_train_helpers.py。
输入输出：配置字典、张量/参数、网络与优化器实例 → 格式化日志或原地更新后的
          训练状态。
依赖：torch、lib.anima_network_support、lib.moss_lora、lib.moss_offload、
      lib.moss_sampling、lib.moss_support、lib.moss_train_helpers、lib.optimizer、
      lib.resume、lib.saver。
副作用：采样回调生成并保存预览图、切换 eval/block swap 并清理显存；
      `run_moss_cli` 注册信号、删除旧停止标志并调用入口模块的 train。
      日志打印到 stdout。
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from collections.abc import Callable
from typing import NoReturn

import torch

from lib.anima_network_support import _load_checkpoint_weights, _translate_error
from lib.config import load_config, load_sample_runtime_config
from lib.moss_lora import assert_resume_group_names, sync_resume_lr
from lib.moss_offload import block_swap_active, switch_block_swap_for_inference, switch_block_swap_for_training
from lib.moss_sampling import MOSS_DEFAULT_UNCOND_SKIP_LAYERS, SamplingInterrupted
from lib.moss_support import MossSupportError, align_resolution, moss_preflight_diagnostics
from lib.optimizer import paged_optimizer_state_requires_reset
from lib.resume import ResumeStateError, resolve_resume_cursor
from lib.saver import find_training_state_path, load_training_state, restore_training_random_state

from lib.moss_train_helpers import (
    _resolve_sample_seed as _resolve_sample_seed,
    _runtime_float as _runtime_float,
    _runtime_int as _runtime_int,
    _warn_runtime_unsupported as _warn_runtime_unsupported,
)


def configure_moss_attention(
    *, dit, device, base_resolution: int, max_text_length: int, dtype: torch.dtype, requested: str, verify_sdpa, verify_cudnn, verify_flash
) -> str:
    """按请求的注意力后端探测可用性并逐级回退；打印最终后端日志并返回后端名。"""
    from moss_mmdit import configure_attention_backend

    default_attention_backend = "cudnn"
    requested_attention_backend = str(requested or default_attention_backend)
    try:
        attention_backend = configure_attention_backend(requested_attention_backend)
    except RuntimeError as error:
        fallback_attention_backend = "cudnn" if device.type == "cuda" else "sdpa"
        print(f"[WARN] {requested_attention_backend} 后端不可用，回退 {fallback_attention_backend}: {error}", flush=True)
        attention_backend = configure_attention_backend(fallback_attention_backend)
    if attention_backend == "sdpa":
        sdpa_backend = verify_sdpa(dit, base_resolution, max_text_length, device, dtype)
        print(f"[INFO] 注意力后端: sdpa ({sdpa_backend})", flush=True)
    elif attention_backend == "cudnn":
        if device.type != "cuda":
            attention_backend = configure_attention_backend("sdpa")
            sdpa_backend = verify_sdpa(dit, base_resolution, max_text_length, device, dtype)
            print(f"[INFO] 注意力后端: sdpa ({sdpa_backend})", flush=True)
        else:
            try:
                verify_cudnn(dit, base_resolution, max_text_length, device, dtype)
            except RuntimeError as error:
                print(f"[WARN] cuDNN attention 不可用，回退 sdpa: {error}", flush=True)
                attention_backend = configure_attention_backend("sdpa")
                sdpa_backend = verify_sdpa(dit, base_resolution, max_text_length, device, dtype)
                print(f"[INFO] 注意力后端: sdpa ({sdpa_backend})", flush=True)
            else:
                print("[INFO] 注意力后端: cudnn", flush=True)
    elif attention_backend == "flash":
        if device.type != "cuda":
            attention_backend = configure_attention_backend("sdpa")
            sdpa_backend = verify_sdpa(dit, base_resolution, max_text_length, device, dtype)
            print(f"[INFO] 注意力后端: sdpa ({sdpa_backend})", flush=True)
        else:
            try:
                verify_flash(dit, base_resolution, max_text_length, device, dtype)
            except RuntimeError as error:
                print(f"[WARN] flash-attn 不可用，回退 cudnn: {error}", flush=True)
                attention_backend = configure_attention_backend("cudnn")
                try:
                    verify_cudnn(dit, base_resolution, max_text_length, device, dtype)
                except RuntimeError as cudnn_error:
                    print(f"[WARN] cuDNN attention 也不可用，回退 sdpa: {cudnn_error}", flush=True)
                    attention_backend = configure_attention_backend("sdpa")
                    sdpa_backend = verify_sdpa(dit, base_resolution, max_text_length, device, dtype)
                    print(f"[INFO] 注意力后端: sdpa ({sdpa_backend})", flush=True)
                else:
                    print("[INFO] 注意力后端: cudnn", flush=True)
            else:
                print("[INFO] 注意力后端: flash", flush=True)
    else:
        print(f"[INFO] 注意力后端: {attention_backend}", flush=True)
    return attention_backend


def restore_moss_resume(
    *,
    resume_path: str | None,
    network,
    optimizer,
    scheduler,
    optimizer_cfg: dict,
    training_layout,
    gradient_accum_steps: int,
    bucket_batch_mode: str,
    active_sampler,
    dataloader_len: int,
    default_lr: float,
    repair_second_moment,
    fail_unsafe_resume: Callable[[str], NoReturn],
) -> tuple[int, int, int]:
    """校验并恢复 LoRA 权重、优化器/调度器状态与续训游标；返回 (start_epoch, batch_offset, global_step)。"""
    start_epoch = 0
    resume_batch_offset = 0
    global_step = 0
    resume_weights_only = resume_path is not None and resume_path.endswith(":weights")
    if resume_weights_only and resume_path is not None:
        resume_path = resume_path[: -len(":weights")]
    if resume_path:
        if not os.path.exists(resume_path):
            fail_unsafe_resume(f"checkpoint does not exist: {resume_path}")
        checkpoint = _load_checkpoint_weights(resume_path)
        if checkpoint is None:
            fail_unsafe_resume("checkpoint weights could not be loaded")
        try:
            if not resume_weights_only and getattr(network, "backend", "") == "peft":
                network.validate_full_resume(checkpoint)
            network.load_lora_weights(checkpoint)
        except MossSupportError as error:
            fail_unsafe_resume(f"checkpoint LoRA 键与当前分层配置不匹配（是否解锁了训练时锁定的 block？）: {error}")
        print(f"[INFO] 已加载 LoRA 权重: {resume_path}", flush=True)
        if resume_weights_only:
            print("[INFO] 仅加载权重模式：跳过优化器/调度器/游标恢复", flush=True)
            resume_path = None
    if not resume_path:
        return start_epoch, resume_batch_offset, global_step
    state_path = find_training_state_path(resume_path)
    if not state_path:
        fail_unsafe_resume(f"missing sidecar training state for {resume_path}")
    assert state_path is not None
    train_state = load_training_state(state_path)
    if not train_state:
        fail_unsafe_resume(f"training state file is unreadable: {state_path}")
    saved_optimizer_state = train_state["optimizer"]
    if str(optimizer_cfg.get("type", "")).lower() in ("pagedadamw8bit", "paged_adamw8bit") and paged_optimizer_state_requires_reset(saved_optimizer_state):
        print("[WARN] 旧版 PagedAdamW8bit 动量状态：仅保留 LoRA/step/epoch，重置优化器动量", flush=True)
    else:
        try:
            assert_resume_group_names(optimizer, saved_optimizer_state)
        except ValueError as error:
            fail_unsafe_resume(str(error))
        try:
            optimizer.load_state_dict(saved_optimizer_state)
        except (ValueError, RuntimeError, KeyError) as error:
            fail_unsafe_resume(f"optimizer state restore failed: {error}")
        restored_zero_moments = repair_second_moment(optimizer)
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
            if resume_decision.cursor.next_batch_index > dataloader_len:
                raise ResumeStateError("resume cursor next_batch_index 超出该 epoch 实际批数")
    except (ResumeStateError, ValueError, KeyError, TypeError) as error:
        fail_unsafe_resume(f"resume cursor or sampler state restore failed: {error}")
    start_epoch = resume_decision.cursor.next_epoch_index
    resume_batch_offset = resume_decision.cursor.next_batch_index
    try:
        scheduler.load_state_dict(train_state["scheduler"])
    except (ValueError, RuntimeError, KeyError, TypeError) as error:
        fail_unsafe_resume(f"scheduler state restore failed: {error}")
    # 在 scheduler 恢复后按组恢复倍率与调度进度；传原 optimizer 状态，使旧量化
    # 动量重置分支也能用检查点基准 lr，不能把新建优化器的初值当旧基准。
    try:
        sync_resume_lr(optimizer, scheduler, default_lr, network.lr_ratios(), saved_optimizer_state)
    except (ValueError, KeyError) as error:
        fail_unsafe_resume(f"layered lr groups do not match optimizer groups: {error}")
    restore_training_random_state(train_state)
    print(f"[INFO] Resume: epoch={start_epoch}, batch_offset={resume_batch_offset}, step={global_step}", flush=True)
    return start_epoch, resume_batch_offset, global_step


class MossSampleRunner:
    """预览采样回调：读取实时配置、生成并保存图片，异常或停止时清理模型状态。"""

    def __init__(
        self,
        *,
        entries,
        prompts: list[str],
        prompt_lines: list[str],
        runtime_warnings: set[str],
        sample_steps: int,
        sample_seed: int,
        sample_cfg_scale: float,
        sample_width: int,
        sample_height: int,
        uncond_skip_layers: tuple,
        text_cache,
        negative_prompt: str,
        device,
        dtype: torch.dtype,
        output_dir: str,
        output_name: str,
        vae,
        sample_fn,
        stop_requested,
        is_interrupted,
    ):
        self.entries = entries
        self.prompts = prompts
        self.prompt_lines = prompt_lines
        self.runtime_warnings = runtime_warnings
        self.sample_steps = sample_steps
        self.sample_seed = sample_seed
        self.sample_cfg_scale = sample_cfg_scale
        self.sample_width = sample_width
        self.sample_height = sample_height
        self.uncond_skip_layers = uncond_skip_layers
        self.text_cache = text_cache
        self.negative_prompt = negative_prompt
        self.device = device
        self.dtype = dtype
        self.output_dir = output_dir
        self.output_name = output_name
        self.vae = vae
        self.sample_fn = sample_fn
        self.stop_requested = stop_requested
        self.is_interrupted = is_interrupted

    def run(self, step: int, epoch: int, unwrapped_dit) -> None:
        if not self.entries or self.stop_requested():
            return
        text_cache = self.text_cache
        device, dtype = self.device, self.dtype
        output_dir = self.output_dir
        runtime_cfg = load_sample_runtime_config(output_dir)
        _warn_runtime_unsupported(runtime_cfg, self.prompt_lines, self.runtime_warnings)
        runtime_steps = _runtime_int(runtime_cfg, "sample_steps", self.sample_steps, minimum=1)
        runtime_seed = _runtime_int(runtime_cfg, "seed", self.sample_seed, minimum=-1)
        runtime_guidance = _runtime_float(runtime_cfg, "sample_guidance_scale", self.sample_cfg_scale)
        negative_embeds, negative_mask = text_cache.get(self.negative_prompt, device, dtype)
        was_training = unwrapped_dit.training
        unwrapped_dit.eval()
        if block_swap_active(unwrapped_dit):
            switch_block_swap_for_inference(unwrapped_dit)
        try:
            for index, entry in enumerate(self.entries):
                if self.is_interrupted():
                    break
                entry_negative = self.negative_prompt if entry.negative_prompt is None else entry.negative_prompt
                if entry_negative == self.negative_prompt:
                    entry_neg_embeds, entry_neg_mask = negative_embeds, negative_mask
                else:
                    entry_neg_embeds, entry_neg_mask = text_cache.get(entry_negative, device, dtype)
                positive_embeds, positive_mask = text_cache.get(entry.prompt, device, dtype)
                images = self.sample_fn(
                    unwrapped_dit,
                    self.vae,
                    positive_embeds,
                    positive_mask,
                    negative_embeds=entry_neg_embeds,
                    negative_mask=entry_neg_mask,
                    width=entry.width if entry.width is not None else self.sample_width,
                    height=entry.height if entry.height is not None else self.sample_height,
                    steps=entry.steps if entry.steps is not None else runtime_steps,
                    guidance_scale=(entry.guidance_scale if entry.guidance_scale is not None else runtime_guidance),
                    seed=entry.seed if entry.seed is not None else _resolve_sample_seed(runtime_seed, index),
                    device=device,
                    dtype=dtype,
                    uncond_skip_layers=self.uncond_skip_layers,
                    should_stop=self.stop_requested,
                )
                sample_dir = os.path.join(output_dir, "samples")
                os.makedirs(sample_dir, exist_ok=True)
                for image_index, image in enumerate(images):
                    path = os.path.join(sample_dir, f"{self.output_name}_step{step:06d}_epoch{epoch:03d}_{index:02d}_{image_index}.png")
                    image.save(path)
                print(f"[INFO] 预览已保存: step {step}, prompt {index + 1}/{len(self.prompts)}", flush=True)
        except SamplingInterrupted:
            print("[INFO] 采样已按停止请求中断，未保存本次预览", flush=True)
        finally:
            if block_swap_active(unwrapped_dit):
                switch_block_swap_for_training(unwrapped_dit)
            unwrapped_dit.train(was_training)
            self.vae.to("cpu")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def create_moss_sample_runner(
    training_cfg: dict,
    *,
    base_resolution: int,
    entries,
    prompts: list[str],
    prompt_lines: list[str],
    text_cache,
    negative_prompt: str,
    device,
    dtype: torch.dtype,
    output_dir: str,
    output_name: str,
    vae,
    sample_fn,
    stop_requested,
    is_interrupted,
) -> MossSampleRunner:
    """从训练配置解析预览采样参数并构造回调执行器。"""
    sample_width = align_resolution(training_cfg.get("sample_width", base_resolution))
    sample_height = align_resolution(training_cfg.get("sample_height", base_resolution))
    sample_steps = int(training_cfg.get("sample_steps", 20) or 20)
    sample_cfg_scale = float(training_cfg.get("sample_cfg", training_cfg.get("sample_cfg_scale", 3.0)) or 3.0)
    sample_seed = int(training_cfg.get("sample_seed", 42) or 42)
    skip_cfg = training_cfg.get("sample_uncond_skip_layers")
    sample_uncond_skip_layers = tuple(MOSS_DEFAULT_UNCOND_SKIP_LAYERS if skip_cfg is None else skip_cfg)
    return MossSampleRunner(
        entries=entries,
        prompts=prompts,
        prompt_lines=prompt_lines,
        runtime_warnings=set(),
        sample_steps=sample_steps,
        sample_seed=sample_seed,
        sample_cfg_scale=sample_cfg_scale,
        sample_width=sample_width,
        sample_height=sample_height,
        uncond_skip_layers=sample_uncond_skip_layers,
        text_cache=text_cache,
        negative_prompt=negative_prompt,
        device=device,
        dtype=dtype,
        output_dir=output_dir,
        output_name=output_name,
        vae=vae,
        sample_fn=sample_fn,
        stop_requested=stop_requested,
        is_interrupted=is_interrupted,
    )


def print_moss_sigma_log(
    *,
    sigma_tracker,
    global_step: int,
    total_steps: int,
    epoch_number: int,
    sigma_schedule_cfg,
    last_sigma_target: float,
    last_sigma_breathe: bool,
    adaptive_state,
    format_sigma_log,
) -> None:
    """窗口有样本时输出一行 Clean-end 调度日志。"""
    if sigma_tracker.window_samples <= 0:
        return
    print(
        format_sigma_log(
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


def _run_preflight(config: dict) -> int:
    """打印预检诊断并返回退出码；含 [ERROR] 时返回 1。"""
    diagnostics = moss_preflight_diagnostics(config)
    for line in diagnostics:
        print(line, flush=True)
    has_errors = any(line.startswith("[ERROR]") for line in diagnostics)
    print("[ERROR] 预检未通过" if has_errors else "[INFO] 预检完成", flush=True)
    return 1 if has_errors else 0


def run_moss_cli(host) -> None:
    """解析命令行并驱动预检/cache-only/训练；host 为入口模块，读取其中的 stop 状态与 train 函数。"""
    host._setup_signal_handlers()
    parser = argparse.ArgumentParser(description="MOSS-Image LoRA 训练（8 GiB 显存优化）")
    parser.add_argument("--config", required=True, help="TOML 配置文件路径")
    parser.add_argument("--resume", default=None, help="checkpoint 路径（或 :weights 仅加载权重）")
    parser.add_argument("--preflight", action="store_true", help="只做配置预检，不加载模型")
    parser.add_argument("--cache-only", action="store_true", help="只构建缓存后退出，不加载 DiT、不训练")
    parser.add_argument("--cache-target", choices=("text", "latent", "both"), default="both", help="cache-only 模式下要构建的缓存（默认 both）")
    args = parser.parse_args()
    host._stop_file_path = os.path.join(os.path.dirname(os.path.abspath(args.config)), ".stop_training")
    if os.path.exists(host._stop_file_path):
        try:
            os.remove(host._stop_file_path)
        except OSError:
            pass
    config = load_config(args.config)
    if args.preflight:
        sys.exit(_run_preflight(config))
    try:
        host.train(config, args.resume, cache_only=args.cache_only, cache_target=args.cache_target)
    except KeyboardInterrupt:
        print("\n[WARN] 用户中断，训练结束", flush=True)
    except SystemExit:
        raise
    except Exception as error:
        print(f"[ERROR] {_translate_error(error)}", flush=True)
        import traceback

        traceback.print_exc()
        sys.exit(1)
