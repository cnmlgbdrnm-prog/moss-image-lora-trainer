"""MOSS-Image DiT 的 NF4 流式加载器 — 权重逐片量化，峰值不放大模型。

职责：把官方 BF16 safetensors 分片按 key 逐个读入，对主 block 与 text_embedder
的 `nn.Linear` 原地替换为 bitsandbytes `Linear4bit`（NF4 + 双重量化），其余
参数（embedder、调制、时间嵌入、RMSNorm）保持 BF16。这样做是因为 9.47 GiB
的 BF16 权重无法在 8 GiB 显卡上整体驻留，也无法在 7.93 GiB 空闲内存里整体
反序列化。
输入输出：`model_dir`（含 config.json 与分片权重）→ 已加载、已冻结、已放到
目标设备的 `MOSSImageTransformer`；返回值同时暴露量化层计数供日志与预检。
依赖：safetensors 的 `safe_open`；bitsandbytes 惰性导入；`moss_mmdit` 的模型类。
副作用：逐层在 CUDA 上量化会短暂占用单层 BF16 权重（最大约 100 MiB）与打包码；
不写磁盘、不修改源权重文件。CPU 环境只允许测试路径，不承诺可用。
"""

from __future__ import annotations

import glob
import json
import os

import torch
from safetensors import safe_open
from torch import nn

MOSS_NF4_QUANT_TYPE = "nf4"
# 小于 1M 参数的 Linear 保持 BF16：量化收益可忽略，精度更敏感。
MOSS_NF4_MIN_PARAMS = 1_000_000
# 只量化 DiT 主体与文本投影；调制/时间/首尾投影保持 BF16。
MOSS_NF4_QUANT_PREFIXES = ("layers.", "text_embedder.")
MOSS_CONFIG_KEYS = ("dim", "ffn_dim", "num_heads", "num_layers", "text_dim", "freq_dim", "latent_channels", "rope_base")


class MossNf4Error(RuntimeError):
    """NF4 加载路径的可诊断错误。"""


def _import_bnb():
    try:
        import bitsandbytes as bnb
    except ImportError as error:  # pragma: no cover - 环境缺失时只走错误分支
        raise MossNf4Error("NF4 加载需要 bitsandbytes，请先安装 requirements.txt 中的版本") from error
    return bnb


def read_transformer_config(model_dir: str) -> dict:
    """读取官方 transformer config，只保留模型构造需要的键。"""
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        raise MossNf4Error(f"transformer config 不存在: {config_path}")
    with open(config_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    config = {key: payload[key] for key in MOSS_CONFIG_KEYS if key in payload}
    missing = [key for key in ("dim", "num_layers") if key not in config]
    if missing:
        raise MossNf4Error(f"transformer config 缺少必要字段: {missing}")
    return config


def build_moss_transformer(config: dict):
    """在 meta 设备上构造模型，避免先分配 9.5 GiB 的 BF16 参数。"""
    from moss_mmdit import MOSSImageTransformer

    with torch.device("meta"):
        model = MOSSImageTransformer(**config)
    return model


def is_quantized_weight(weight) -> bool:
    """识别 bnb 打包权重；不导入 bitsandbytes，供扫描与 offloader 共用。"""
    return getattr(weight, "bnb_quantized", False) is True


def should_quantize_path(path: str, module: nn.Module) -> bool:
    """判断一个 Linear 是否进入 NF4：主体前缀 + 参数量阈值。"""
    if not isinstance(module, nn.Linear) or is_quantized_weight(module.weight):
        return False
    if module.weight.numel() < MOSS_NF4_MIN_PARAMS:
        return False
    return path.startswith(MOSS_NF4_QUANT_PREFIXES)


def _shard_files(model_dir: str) -> list[str]:
    """返回需要读取的 safetensors 分片；优先使用官方 index。"""
    index_path = os.path.join(model_dir, "diffusion_pytorch_model.safetensors.index.json")
    if os.path.isfile(index_path):
        with open(index_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        shards = sorted(set(payload["weight_map"].values()))
        if not shards:
            raise MossNf4Error(f"权重 index 为空: {index_path}")
        return [os.path.join(model_dir, shard) for shard in shards]
    single = os.path.join(model_dir, "diffusion_pytorch_model.safetensors")
    if os.path.isfile(single):
        return [single]
    candidates = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not candidates:
        raise MossNf4Error(f"未找到 safetensors 权重: {model_dir}")
    return candidates


def _resolve_parent(model: nn.Module, key: str) -> tuple[nn.Module, str]:
    """按点分路径找到 key 的父模块与叶子名。"""
    path, _, leaf = key.rpartition(".")
    if not path:
        return model, leaf
    try:
        return model.get_submodule(path), leaf
    except AttributeError as error:
        raise MossNf4Error(f"权重键无法映射到模型模块: {key}") from error


def _assign_tensor(parent: nn.Module, leaf: str, tensor: torch.Tensor) -> None:
    """把张量装进已有参数或 buffer，保持 requires_grad=False。"""
    if leaf in parent._parameters:
        parent._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
        return
    if leaf in parent._buffers:
        parent._buffers[leaf] = tensor
        return
    raise MossNf4Error(f"模型模块 {type(parent).__name__} 没有参数或 buffer: {leaf}")


def _replace_linear_with_nf4(
    model: nn.Module,
    linear_path: str,
    linear: nn.Linear,
    weight: torch.Tensor,
    device,
    dtype: torch.dtype,
    bnb,
) -> None:
    """把单个 Linear 替换为 Linear4bit；bias 若已加载则一并搬运。"""
    new = bnb.nn.Linear4bit(
        linear.in_features,
        linear.out_features,
        bias=linear.bias is not None,
        compute_dtype=dtype,
        compress_statistics=True,
        quant_type=MOSS_NF4_QUANT_TYPE,
        quant_storage=torch.uint8,
    )
    if linear.bias is not None and not linear.bias.is_meta:
        new.bias = nn.Parameter(linear.bias.detach().clone().to(device), requires_grad=False)
    elif linear.bias is not None:
        # 先占住 bias 槽位；bias 键可能晚于 weight 键到达。
        new.register_parameter("bias", None)
    param = bnb.nn.Params4bit(
        weight.to(dtype),
        requires_grad=False,
        quant_type=MOSS_NF4_QUANT_TYPE,
        compress_statistics=True,
        module=new,
    )
    # Params4bit.to(device) 触发实际量化；之后原始 BF16 张量可被释放。
    new.weight = param.to(device)
    new = new.to(device)
    new.requires_grad_(False)
    parent, _, name = linear_path.rpartition(".")
    owner = model.get_submodule(parent) if parent else model
    owner._modules[name] = new


def load_moss_transformer_nf4(
    model_dir: str,
    *,
    device,
    dtype: torch.dtype = torch.bfloat16,
    blocks_to_swap: int = 0,
):
    """流式加载并量化 MOSS DiT，返回冻结的 eval 模型。

    blocks_to_swap > 0 时量化后的 block 权重直接放到 CPU，交给 offloader 在训练
    时按窗口搬运，避免加载阶段就把 3.1 GiB 全部压进显存。
    """
    bnb = _import_bnb()
    config = read_transformer_config(model_dir)
    model = build_moss_transformer(config)
    target_device = torch.device(device)
    loading_device = torch.device("cpu") if blocks_to_swap > 0 else target_device
    quantized = 0
    loaded_keys = 0
    for shard in _shard_files(model_dir):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                tensor = handle.get_tensor(key)
                parent, leaf = _resolve_parent(model, key)
                if key.endswith(".weight") and isinstance(parent, nn.Linear) and is_quantized_weight(parent.weight) is False:
                    path = key[: -len(".weight")]
                    if should_quantize_path(path, parent):
                        _replace_linear_with_nf4(
                            model, path, parent, tensor, loading_device, dtype, bnb
                        )
                        quantized += 1
                        loaded_keys += 1
                        continue
                _assign_tensor(parent, leaf, tensor)
                loaded_keys += 1
    if quantized == 0:
        raise MossNf4Error("没有任何 Linear 被量化；请确认传入的是 MOSS DiT 目录")
    meta_left = [name for name, param in model.named_parameters() if param.is_meta]
    if meta_left:
        raise MossNf4Error(f"加载后仍有 {len(meta_left)} 个 meta 参数，例如 {meta_left[0]}")
    model.eval()
    model.requires_grad_(False)
    if blocks_to_swap > 0:
        model.enable_block_swap(blocks_to_swap, target_device)
        model.move_to_device_except_swap_blocks(target_device)
    else:
        model.to(target_device)
    print(
        f"[INFO] MOSS DiT 已加载: NF4 {quantized} 层, 共 {loaded_keys} 键, "
        f"设备={target_device}, block_swap={blocks_to_swap}",
        flush=True,
    )
    return model


def load_moss_transformer_bf16(model_dir: str, *, device, dtype: torch.dtype = torch.bfloat16):
    """BF16 整模加载，仅用于显存足够的开发机与对照测试。"""
    from moss_mmdit import MOSSImageTransformer

    model = MOSSImageTransformer.from_pretrained(
        model_dir, torch_dtype=dtype, local_files_only=True
    )
    model.eval()
    model.requires_grad_(False)
    model.to(device)
    return model
