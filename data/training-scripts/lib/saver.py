"""
Anima checkpoint 保存与加载 — 统一发布模型权重及可精确续训的状态 sidecar。

职责：保存/加载模型权重，捕获与恢复训练随机状态，并以同目录临时文件原子发布 schema v2 训练状态；兼容读取无 schema 的旧 sidecar。
数据链路：优化器、调度器、恢复游标、训练布局与采样器状态 → 写入临时 PT 文件 → 原子替换最终 sidecar；checkpoint 路径 → 权重或训练状态字典。
依赖：PyTorch 与 safetensors 负责序列化，lib.resume 提供版本化游标及布局校验契约。
副作用：创建输出目录、读写 checkpoint 文件、替换 sidecar，并读取或修改 Python、NumPy、PyTorch CPU/CUDA 随机状态。
"""

from copy import deepcopy
import os
import random
import re
import tempfile
from typing import Optional

import torch
from safetensors.torch import save_file, load_file

from lib.resume import (
    SIDECAR_SCHEMA_VERSION,
    ResumeCursor,
    ResumeStateError,
    TrainingLayout,
    validate_resume_state,
)

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is part of the training runtime
    np = None


def capture_training_random_state() -> dict:
    """Capture Python, NumPy, PyTorch CPU and CUDA RNG state for deterministic resume."""
    cuda_state = []
    if torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state_all()
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state() if np is not None else None,
        "torch": torch.get_rng_state(),
        "cuda": cuda_state,
    }


def restore_training_random_state(training_state: dict) -> None:
    """恢复 sidecar 随机状态；schema v2 必须提供全部随机源。"""
    random_state = training_state.get("random_state") if isinstance(training_state, dict) else None
    if not isinstance(random_state, dict):
        raise KeyError("random_state")

    is_schema_v2 = "schema_version" in training_state
    required_keys = ("python", "numpy", "torch", "cuda") if is_schema_v2 else ("python", "torch")
    missing_keys = [key for key in required_keys if key not in random_state]
    if missing_keys:
        raise KeyError("random_state." + "/".join(missing_keys))

    python_state = random_state["python"]
    numpy_state = random_state.get("numpy")
    torch_state = random_state["torch"]
    cuda_state = random_state.get("cuda")
    if not isinstance(python_state, tuple):
        raise TypeError("random_state.python 必须是元组")
    if is_schema_v2 and np is not None and not isinstance(numpy_state, tuple):
        raise TypeError("random_state.numpy 必须是元组")
    if (
        not isinstance(torch_state, torch.Tensor)
        or torch_state.dtype != torch.uint8
        or torch_state.dim() != 1
    ):
        raise TypeError("random_state.torch 必须是一维 uint8 Tensor")
    if is_schema_v2 and not isinstance(cuda_state, (list, tuple)):
        raise TypeError("random_state.cuda 必须是序列")
    if cuda_state is not None and any(
        not isinstance(state, torch.Tensor) or state.dtype != torch.uint8 or state.dim() != 1
        for state in cuda_state
    ):
        raise TypeError("random_state.cuda 必须仅包含一维 uint8 Tensor")
    if torch.cuda.is_available() and is_schema_v2 and len(cuda_state) != torch.cuda.device_count():
        raise ValueError("random_state.cuda 设备状态数量不匹配")

    random.setstate(python_state)
    if np is not None and numpy_state is not None:
        np.random.set_state(numpy_state)
    torch.set_rng_state(torch_state.cpu())
    if torch.cuda.is_available() and cuda_state:
        torch.cuda.set_rng_state_all(cuda_state)


_INVALID_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1F]')


def sanitize_output_name(name: str) -> str:
    """清理输出文件名前缀：路径分隔符与非法字符替换为 _。

    与 UI 构建器（trainingConfigBuilder.js 的 outputName 清洗）同一字符类
    [<>:\"/\\\\|?*\\x00-\\x1F]，作为脚本侧兜底防御——手工编辑 TOML 时
    output_name 含路径分隔符会经 os.path.join 写出输出目录。
    """
    cleaned = _INVALID_NAME_CHARS.sub("_", name)
    if cleaned != name:
        print(f"[WARN] 输出文件名含非法字符（路径分隔符等），已替换为: {cleaned}", flush=True)
    return cleaned


def save_checkpoint(
    state_dict: dict,
    output_dir: str,
    name: str,
    step: int = 0,
    epoch: int = 0,
    save_dtype: str | None = None,
    save_as: str = "safetensors",
    extra_metadata: Optional[dict] = None,
):
    """保存 checkpoint。

    Args:
        state_dict: 要保存的权重字典
        output_dir: 输出目录
        name: 文件名前缀 (不含扩展名)
        step: 当前步数
        epoch: 当前 epoch
        save_dtype: 保存精度 ('bf16', 'fp16', None=不转换)
        save_as: 输出格式 ('safetensors', 'ckpt', 'pt')
        extra_metadata: 追加到 safetensors/ckpt metadata 的键（如 PiSSA 部署版
            ss_network_dim/ss_network_alpha），供部署端计算 scale
    """
    os.makedirs(output_dir, exist_ok=True)

    # 精度转换
    if save_dtype:
        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        target_dtype = dtype_map.get(save_dtype)
        if target_dtype:
            state_dict = {
                k: v.to(target_dtype) if isinstance(v, torch.Tensor) else v
                for k, v in state_dict.items()
            }
        else:
            print(f"[WARN] 未知 save_dtype '{save_dtype}'，跳过精度转换", flush=True)

    name = sanitize_output_name(name)
    ext_map = {"safetensors": ".safetensors", "ckpt": ".ckpt", "pt": ".pt"}
    ext = ext_map.get(save_as, ".safetensors")
    filename = f"{name}_step{step}_epoch{epoch}{ext}"
    filepath = os.path.join(output_dir, filename)

    metadata = {"step": str(step), "epoch": str(epoch)}
    if extra_metadata:
        metadata.update(extra_metadata)
    # 先写同目录临时文件再原子替换：保存中断不会留下半截权重被当成有效 checkpoint。
    temporary_path = f"{filepath}.tmp"
    try:
        if save_as == "safetensors":
            save_file(state_dict, temporary_path, metadata=metadata)
        else:
            torch.save({"state_dict": state_dict, "metadata": metadata}, temporary_path)
        os.replace(temporary_path, filepath)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)
    print(f"[INFO] Checkpoint 已保存: {filepath}", flush=True)
    return filepath


def save_checkpoint_with_ema(
    accelerator,
    optimizer,
    lycoris_net,
    ema_manager,
    output_dir,
    name,
    step,
    epoch,
    save_dtype,
    save_as,
):
    """保存 checkpoint；EMA 开启时输出 EMA 版本权重（换入→保存→恢复实时权重）。

    ema_manager 禁用（decay<=0）时等价于原保存路径，快照/换入为空操作。
    PiSSA 网络额外产出 rank 2r 拼接部署版（{name}_pissa_deploy_*），供挂载到
    未减残差的原始 base；训练 checkpoint 保持 rank r，resume 契约不变。
    """
    from lib.anima_network_support import build_pissa_deploy_state_dict, _optimizer_eval_mode

    live = ema_manager.snapshot_live()
    ema_manager.apply_to_model()
    try:
        with _optimizer_eval_mode(optimizer):
            unwrapped = accelerator.unwrap_model(lycoris_net)
            lora_state = unwrapped.state_dict()
            save_checkpoint(
                lora_state,
                output_dir,
                name,
                step=step,
                epoch=epoch,
                save_dtype=save_dtype,
                save_as=save_as,
            )
            deploy_info = build_pissa_deploy_state_dict(unwrapped, lora_state)
            if deploy_info is not None:
                deploy_sd, deploy_meta = deploy_info
                save_checkpoint(
                    deploy_sd,
                    output_dir,
                    f"{name}_pissa_deploy",
                    step=step,
                    epoch=epoch,
                    save_dtype=save_dtype,
                    save_as=save_as,
                    extra_metadata=deploy_meta,
                )
    finally:
        ema_manager.restore_live(live)


def save_training_state(
    optimizer_state: dict,
    scheduler_state: dict,
    output_dir: str,
    name: str,
    step: int = 0,
    epoch: int = 0,
    *,
    resume_cursor: ResumeCursor,
    training_layout: TrainingLayout,
    sampler_state: dict[str, object],
    ema_state: Optional[dict] = None,
    epoch_batch_count: Optional[int] = None,
    include_step_epoch: bool = True,
) -> str:
    """原子保存可精确续训的 schema v2 训练状态。

    epoch_batch_count 为该 checkpoint 对应 epoch 的实际批数：rollover
    模式每 epoch 批数随尾巴交替，layout 的 batches_per_epoch 只是 epoch 0
    值，不能作为其他 epoch 游标的批数上界。

    include_step_epoch=False 用于最终保存：状态名与 `{name}.safetensors`
    严格配对为 `{name}_state.pt`，与 `find_training_state_path` 的查找规则
    一致，避免 final 权重被 UI 识别成“仅权重、不可续训”。
    """

    validate_resume_state(resume_cursor, training_layout, epoch_batch_count=epoch_batch_count)
    if not isinstance(sampler_state, dict):
        raise ResumeStateError("sampler_state 必须是字典")

    os.makedirs(output_dir, exist_ok=True)
    name = sanitize_output_name(name)
    filename = (
        f"{name}_step{step}_epoch{epoch}_state.pt" if include_step_epoch else f"{name}_state.pt"
    )
    filepath = os.path.join(output_dir, filename)
    state = {
        "schema_version": SIDECAR_SCHEMA_VERSION,
        "optimizer": optimizer_state,
        "scheduler": scheduler_state,
        "step": step,
        "epoch": epoch,
        "resume_cursor": resume_cursor.to_dict(),
        "training_layout": training_layout.to_dict(),
        "sampler_state": deepcopy(sampler_state),
        "random_state": capture_training_random_state(),
    }
    if ema_state is not None:
        state["ema"] = ema_state

    temporary_path = ""
    try:
        file_descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{filename}.",
            suffix=".tmp",
            dir=output_dir,
        )
        os.close(file_descriptor)
        torch.save(state, temporary_path)
        os.replace(temporary_path, filepath)
        temporary_path = ""
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.remove(temporary_path)

    print(f"[INFO] 训练状态已保存: {filepath}", flush=True)
    return filepath


def load_checkpoint(path: str) -> dict:
    """加载 .safetensors checkpoint。"""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint 不存在: {path}")
    return load_file(path)


def allow_numpy_globals() -> None:
    """放行 numpy ndarray 重建全局，使 weights_only=True 可加载含 random_state.numpy 的 sidecar。

    random_state.numpy 是 np.random.get_state() 的元组，序列化时 pickle 记录
    numpy._core.multiarray._reconstruct（numpy 2.x）或 numpy.core.multiarray._reconstruct
    （numpy 1.x），两者都不在 torch 默认允许清单内，不加白名单则安全加载必然拒绝。
    保持 weights_only=True 的安全面，仅按官方建议（torch.serialization.add_safe_globals）
    放行本机自产的 numpy 全局；torch 无 add_safe_globals（<2.3）或 numpy 缺失时静默跳过。
    """
    if np is None:
        return
    add_safe_globals = getattr(torch.serialization, "add_safe_globals", None)
    if add_safe_globals is None:
        return
    # ndarray 的 pickle 协议记录类型对象（ndarray/dtype）与重建函数（_reconstruct）；
    # torch build 阶段按 type(inst) 精确匹配白名单，numpy 2.x 的 dtype 是具体子类
    allowed = [np.ndarray, np.dtype]
    if hasattr(np, "dtypes"):
        allowed.extend(
            value
            for value in vars(np.dtypes).values()
            if isinstance(value, type) and issubclass(value, np.dtype)
        )
    multiarray = getattr(np, "_core", None) or getattr(np, "core", None)
    if multiarray is not None:
        allowed.append(multiarray.multiarray._reconstruct)
    add_safe_globals(allowed)


def load_training_state(path: str) -> dict | None:
    """加载优化器和调度器状态（.pt 格式）。

    Returns:
        dict with keys: 'optimizer', 'scheduler', 'step', 'epoch', 'random_state'
        如果文件不存在返回 None
    """
    if not os.path.exists(path):
        return None
    # weights_only=True：拒绝 pickle 任意对象，消除 RCE 面；random_state.numpy 的
    # ndarray 重建全局（numpy._core.multiarray._reconstruct）经白名单放行。
    allow_numpy_globals()
    return torch.load(path, map_location="cpu", weights_only=True)


def find_training_state_path(model_checkpoint_path: str) -> str | None:
    """根据模型 checkpoint 路径，查找配套的训练状态文件。

    例: model_000100_005.safetensors → model_000100_005_state.pt
    """
    base = os.path.splitext(model_checkpoint_path)[0]
    state_path = base + "_state.pt"
    if os.path.exists(state_path):
        return state_path
    return None
