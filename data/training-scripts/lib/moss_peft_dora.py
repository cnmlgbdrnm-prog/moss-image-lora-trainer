"""PEFT LoRA/LoCon DoRA 在 NF4/BF16 下的快速旁路前向与行范数缓存。

职责：PEFT 0.21.2 的 DoRA 前向每层都会重新反量化底模权重、构造完整
`lora_B @ lora_A` 并计算 `||W + scaling * ΔW||`；训练时带 dropout 还会用
反量化后的完整权重再做一次密集 `F.linear`。本模块提供数学等价的快速前向：
底模输出走原层（NF4 下仍是量化矩阵乘），DoRA 行范数按参数版本缓存（跨梯度
检查点重算与 micro-batch 复用，optimizer step / 加载 / dtype 转换后显式失效），
范数统计按输出行分块并只在需要时反量化底模一次。

输入输出：`fused_peft_dora_forward(module, x)` 接收已注入 PEFT DoRA 的单适配器
线性层与输入激活，返回与 PEFT 前向等价的结果；不支持的形态返回 None 由
PEFT 原前向处理。`clear_peft_dora_cache(module)` 清除指定模块的行范数缓存。

依赖：PyTorch、PEFT `dequantize_module_weight` 与 `DoraLinearVariant` 类型。
副作用：原地给模块挂只读范数缓存；不修改权重与全局状态。
"""

from __future__ import annotations

import math

import torch
from torch import nn
from peft.tuners.lora.variants import DoraLinearVariant

from lib.moss_support import MossSupportError

_CACHE_ATTR = "_moss_peft_dora_weight_norm_cache"
_NORM_CHUNK_ROWS = 1024
_ALLOWED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _base_layer(module: nn.Module) -> nn.Module | None:
    """取 PEFT 模块的底模线性层；兼容 get_base_layer 与 base_layer 属性。"""
    getter = getattr(module, "get_base_layer", None)
    if callable(getter):
        try:
            layer = getter()
        except (AttributeError, TypeError):
            layer = None
        if isinstance(layer, nn.Module):
            return layer
    layer = getattr(module, "base_layer", None)
    return layer if isinstance(layer, nn.Module) else None


def _single_adapter(module: nn.Module) -> tuple[str, nn.Linear, nn.Linear, nn.Module, nn.Parameter] | None:
    """校验单适配器 DoRA 形态并返回 adapter、A/B 线性层、dropout 与幅度参数。"""
    active = getattr(module, "active_adapters", None)
    if not isinstance(active, (list, tuple)) or len(active) != 1:
        return None
    adapter = active[0]
    if not isinstance(adapter, str):
        return None
    variants = getattr(module, "lora_variant", None)
    if not isinstance(variants, dict) or not isinstance(variants.get(adapter), DoraLinearVariant):
        return None
    a_layers = getattr(module, "lora_A", None)
    b_layers = getattr(module, "lora_B", None)
    dropouts = getattr(module, "lora_dropout", None)
    magnitudes = getattr(module, "lora_magnitude_vector", None)
    if not isinstance(a_layers, nn.ModuleDict) or not isinstance(b_layers, nn.ModuleDict):
        return None
    if not isinstance(dropouts, nn.ModuleDict) or not isinstance(magnitudes, nn.ModuleDict):
        return None
    if adapter not in a_layers or adapter not in b_layers or adapter not in dropouts or adapter not in magnitudes:
        return None
    lora_a = a_layers[adapter]
    lora_b = b_layers[adapter]
    dropout = dropouts[adapter]
    magnitude_layer = magnitudes[adapter]
    if not isinstance(lora_a, nn.Linear) or not isinstance(lora_b, nn.Linear):
        return None
    if lora_a.bias is not None or lora_b.bias is not None:
        return None
    if not isinstance(dropout, nn.Module):
        return None
    magnitude = getattr(magnitude_layer, "weight", None)
    if not isinstance(magnitude, nn.Parameter):
        return None
    return adapter, lora_a, lora_b, dropout, magnitude


def _scaling_value(module: nn.Module, adapter: str) -> float | None:
    """读取单适配器的数值缩放；缺失或非有限数返回 None。"""
    scalings = getattr(module, "scaling", None)
    if not isinstance(scalings, dict) or adapter not in scalings:
        return None
    value = scalings[adapter]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    scaling = float(value)
    return scaling if math.isfinite(scaling) else None


def _parameter_stamp(module: nn.Module, adapter: str, dtype: torch.dtype) -> tuple[object, ...]:
    """记录参数版本、存储地址、计算 dtype 与缩放，用于判断行范数缓存是否有效。"""
    items = tuple((name, id(parameter), int(parameter._version), int(parameter.data_ptr())) for name, parameter in sorted(module.named_parameters()))
    return (str(dtype), _scaling_value(module, adapter), items)


def clear_peft_dora_cache(module: nn.Module) -> None:
    """清除指定 PEFT 模块缓存的行范数；optimizer step、加载或 dtype 转换后调用。"""
    module.__dict__.pop(_CACHE_ATTR, None)


def _compute_weight_norm(module: nn.Module, adapter: str, lora_a: nn.Linear, lora_b: nn.Linear, dtype: torch.dtype) -> torch.Tensor:
    """按输出行分块计算 PEFT DoRA 的 `||W + scaling * ΔW||`（detach）。

    PEFT 前向在 `x.dtype` 下计算范数；这里保持相同的 dtype 与逐行统计顺序，
    但每次只展开一个输出行块，避免构造完整 `ΔW` 与完整 fp32 权重副本。
    """
    base_layer = _base_layer(module)
    if base_layer is None:
        raise MossSupportError("PEFT DoRA 模块缺少底模线性层")
    if bool(getattr(module, "fan_in_fan_out", False)):
        raise MossSupportError("PEFT DoRA 快速前向不支持 fan_in_fan_out")
    scaling = _scaling_value(module, adapter)
    if scaling is None:
        raise MossSupportError("PEFT DoRA scaling 缺失或不是有限数")
    a_weight = lora_a.weight
    b_weight = lora_b.weight
    if a_weight.ndim != 2 or b_weight.ndim != 2 or b_weight.shape[1] != a_weight.shape[0]:
        raise MossSupportError("PEFT DoRA 低秩权重形状不匹配")
    from peft.utils.integrations import dequantize_module_weight

    with torch.no_grad():
        weight = dequantize_module_weight(base_layer)
        if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
            raise MossSupportError("无法读取 PEFT DoRA 底模权重")
        out_dim = int(weight.shape[0])
        if tuple(weight.shape) != (int(b_weight.shape[0]), int(a_weight.shape[1])):
            raise MossSupportError("PEFT DoRA 底模与低秩权重形状不匹配")
        a_cast = a_weight.to(dtype=dtype) if a_weight.dtype != dtype else a_weight
        parts: list[torch.Tensor] = []
        for start in range(0, out_dim, _NORM_CHUNK_ROWS):
            end = min(start + _NORM_CHUNK_ROWS, out_dim)
            weight_chunk = weight[start:end]
            if weight_chunk.dtype != dtype:
                weight_chunk = weight_chunk.to(dtype=dtype)
            b_chunk = b_weight[start:end]
            if b_chunk.dtype != dtype:
                b_chunk = b_chunk.to(dtype=dtype)
            lora_chunk = b_chunk @ a_cast
            combined = weight_chunk + scaling * lora_chunk
            parts.append(torch.linalg.norm(combined, dim=1))
        norm = parts[0] if len(parts) == 1 else torch.cat(parts)
        if norm.numel() != out_dim:
            raise MossSupportError(f"PEFT DoRA 行范数长度不匹配: 期望 {out_dim}，收到 {norm.numel()}")
        eps = torch.finfo(norm.dtype).eps
        norm = torch.clamp(norm, min=eps)
        return norm.detach()


def _weight_norm_for(module: nn.Module, adapter: str, lora_a: nn.Linear, lora_b: nn.Linear, magnitude: nn.Parameter, dtype: torch.dtype) -> torch.Tensor:
    """取缓存的行范数；参数版本、计算 dtype 或设备变化后重新计算。"""
    out_dim = int(lora_b.weight.shape[0])
    stamp = _parameter_stamp(module, adapter, dtype)
    cache = module.__dict__.get(_CACHE_ATTR)
    if isinstance(cache, tuple) and len(cache) == 2:
        cached_stamp, cached_norm = cache
        if cached_stamp == stamp and isinstance(cached_norm, torch.Tensor) and cached_norm.numel() == out_dim and cached_norm.device == magnitude.device:
            return cached_norm
    norm = _compute_weight_norm(module, adapter, lora_a, lora_b, dtype)
    module.__dict__[_CACHE_ATTR] = (stamp, norm)
    return norm


def fused_peft_dora_forward(module: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """单适配器 PEFT DoRA 的等价快速前向；不支持的形态返回 None 走 PEFT 原前向。

    保持 PEFT 语义：无 dropout 时为 `factor * (base + scaling * B(A(x)))`（bias
    不缩放）；训练态带 dropout 时只对 dropout 后的输入计算底模与低秩分支，按
    PEFT 的 `base + (factor - 1) * base_drop + factor * scaling * B(A(drop(x)))`
    组合。`factor = magnitude / ||W + scaling * B A||`，范数 detach。
    """
    if not isinstance(x, torch.Tensor) or x.numel() == 0:
        return None
    if getattr(module, "disable_adapters", False) or getattr(module, "merged", False):
        return None
    if bool(getattr(module, "fan_in_fan_out", False)):
        return None
    base_layer = _base_layer(module)
    if base_layer is None:
        return None
    selected = _single_adapter(module)
    if selected is None:
        return None
    adapter, lora_a, lora_b, dropout, magnitude = selected
    scaling = _scaling_value(module, adapter)
    if scaling is None:
        return None
    a_weight = lora_a.weight
    b_weight = lora_b.weight
    if a_weight.ndim != 2 or b_weight.ndim != 2 or b_weight.shape[1] != a_weight.shape[0]:
        return None
    out_dim = int(b_weight.shape[0])
    in_dim = int(a_weight.shape[1])
    if magnitude.ndim != 1 or magnitude.numel() != out_dim:
        return None
    if x.ndim < 2 or int(x.shape[-1]) != in_dim:
        return None
    if x.dtype not in _ALLOWED_DTYPES:
        return None
    base = base_layer(x)
    if not isinstance(base, torch.Tensor) or base.dtype not in _ALLOWED_DTYPES:
        return None
    if tuple(base.shape) != (*x.shape[:-1], out_dim):
        return None

    dropout_active = bool(module.training) and not isinstance(dropout, nn.Identity)
    x_eff = dropout(x) if dropout_active else x
    norm_dtype = x.dtype
    norm = _weight_norm_for(module, adapter, lora_a, lora_b, magnitude, norm_dtype)
    factor = magnitude.to(device=norm.device, dtype=torch.float32) / norm.to(dtype=torch.float32)
    factor_out = factor.to(dtype=base.dtype)
    mid = lora_a(x_eff)
    if not isinstance(mid, torch.Tensor) or tuple(mid.shape) != (*x_eff.shape[:-1], int(a_weight.shape[0])):
        raise MossSupportError("PEFT DoRA 低秩下投影输出形状不一致")
    mid_2d = mid.reshape(-1, int(a_weight.shape[0]))
    if mid_2d.dtype != base.dtype:
        mid_2d = mid_2d.to(dtype=base.dtype)
    up_t = b_weight.t().to(dtype=base.dtype)
    bias = getattr(base_layer, "bias", None)
    if not isinstance(bias, torch.Tensor):
        bias = None
    if dropout_active:
        base_eff = base_layer(x_eff)
        if not isinstance(base_eff, torch.Tensor) or tuple(base_eff.shape) != tuple(base.shape) or base_eff.dtype != base.dtype:
            raise MossSupportError("PEFT DoRA dropout 路径底模输出形状或 dtype 不一致")
        base_ref = base_eff - bias if bias is not None else base_eff
        combined = torch.addmm(base_ref.reshape(-1, out_dim), mid_2d, up_t, beta=1.0, alpha=scaling)
        return base - base_ref + factor_out * combined.view(base.shape)
    if bias is not None:
        base_ref = base - bias
        combined = torch.addmm(base_ref.reshape(-1, out_dim), mid_2d, up_t, beta=1.0, alpha=scaling)
        return bias + factor_out * combined.view(base.shape)
    combined = torch.addmm(base.reshape(-1, out_dim), mid_2d, up_t, beta=1.0, alpha=scaling)
    return factor_out * combined.view(base.shape)


__all__ = ["clear_peft_dora_cache", "fused_peft_dora_forward"]
