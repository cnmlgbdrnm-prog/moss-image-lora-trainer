"""NF4 bypass 下 LyCORIS LoHa/LoKR DoRA 的量化权重修正辅助。

职责：LyCORIS 3.4.0 的 LoHa/LoKR DoRA 初始化直接读取 `org_module.weight`，
在 NF4 `Linear4bit` 下读到的是打包 uint8，且 `.cpu()` 会把共享的 `quant_state`
张量就地迁到 CPU；bypass 前向又跳过 `apply_weight_decompose`。本模块恢复
`quant_state` 设备、按需反量化底模权重、用 fp32 分块统计重建正确形状
`[out, 1]` 的 `dora_scale`，并提供与重建路径等价的旁路 DoRA 前向。

输入输出：`prepare_lycoris_dora_bypass(module)` 接收已注入的 LyCORIS 线性模块，
原地替换其 `dora_scale` 参数、记录底模行范数平方并接管 `bypass_forward`；
前向接收激活 `x` 与 multiplier，返回缩放后的 `(W + D) x + bias`。

依赖：PyTorch、`lib.moss_support` 的错误类型，以及延迟导入的 PEFT
`dequantize_module_weight`（兼容普通 Linear 与 bitsandbytes 量化层）。
副作用：恢复并可能搬移共享 `QuantState` 张量设备；修改模块参数与绑定方法；
前向计算 `||W + D||` 并按参数版本缓存（optimizer step、加载权重或手动
invalidator 后失效），不修改全局状态。
"""

from __future__ import annotations

import math
from types import MethodType

import torch
from torch import nn

from lib.moss_support import MossSupportError

_CACHE_ATTR = "_moss_dora_weight_norm_cache"
_NORM_CHUNK_ROWS = 1024


def restore_quant_state_device(source: nn.Module) -> None:
    """把被 LyCORIS 初始化移到 CPU 的 NF4 quant_state 搬回权重设备。

    LoHa/LoKR 的 DoRA 初始化会执行 `org_module.weight.cpu()`；`Params4bit.to`
    会把共享的 `quant_state` 张量就地迁到 CPU，之后在 CUDA 上反量化或前向会直接
    触发非法显存访问。这里在读取底模前恢复设备。
    """
    weight = getattr(source, "weight", None)
    if not isinstance(weight, torch.Tensor):
        return
    device = weight.device
    quant_state = getattr(weight, "quant_state", None)
    if quant_state is not None and hasattr(quant_state, "to"):
        quant_state.to(device)
    module_state = getattr(source, "quant_state", None)
    if module_state is not None and module_state is not quant_state and hasattr(module_state, "to"):
        module_state.to(device)


def dequantize_lycoris_base_weight(module: nn.Module) -> torch.Tensor:
    """取 LyCORIS 模块挂载的线性底模反量化权重（与底模同设备，形状 [out, in]）。

    NF4 底模的 `Linear4bit.weight` 是打包 uint8，直接读取会得到错误形状与数值；
    走 PEFT 的 `dequantize_module_weight` 同时兼容普通 Linear 与 bitsandbytes 量化层。
    返回底层反量化 dtype（MOSS NF4 为 bf16），调用方按块转 fp32 统计以控制显存峰值。
    """
    org_modules = getattr(module, "org_module", None)
    if not isinstance(org_modules, (list, tuple)) or not org_modules:
        raise MossSupportError("LyCORIS 模块缺少 org_module")
    source = org_modules[0]
    if not isinstance(source, nn.Linear):
        raise MossSupportError(f"NF4 DoRA bypass 仅支持线性层，收到 {type(source).__name__}")
    restore_quant_state_device(source)
    from peft.utils.integrations import dequantize_module_weight

    weight = dequantize_module_weight(source)
    if not isinstance(weight, torch.Tensor):
        raise MossSupportError("无法读取 LyCORIS 底模权重")
    if weight.ndim != 2:
        raise MossSupportError(f"NF4 DoRA bypass 仅支持二维线性权重，收到 {tuple(weight.shape)}")
    return weight.detach()


def _row_norm_stats(flat_weight: torch.Tensor, flat_diff: torch.Tensor, *, need_base_sq: bool) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """分块计算每个输出行的 `||W||^2`（可选）、`<W, D>` 与 `||D||^2`，避免整矩阵 fp32 展开。"""
    out_dim = flat_weight.shape[0]
    base_parts: list[torch.Tensor] = []
    cross_parts: list[torch.Tensor] = []
    diff_sq_parts: list[torch.Tensor] = []
    for start in range(0, out_dim, _NORM_CHUNK_ROWS):
        end = min(start + _NORM_CHUNK_ROWS, out_dim)
        weight_chunk = flat_weight[start:end].float()
        diff_chunk = flat_diff[start:end].float()
        if need_base_sq:
            base_parts.append((weight_chunk * weight_chunk).sum(dim=1))
        cross_parts.append((weight_chunk * diff_chunk).sum(dim=1))
        diff_sq_parts.append((diff_chunk * diff_chunk).sum(dim=1))
    base_sq = torch.cat(base_parts) if len(base_parts) > 1 else (base_parts[0] if base_parts else None)
    cross = torch.cat(cross_parts) if len(cross_parts) > 1 else cross_parts[0]
    diff_sq = torch.cat(diff_sq_parts) if len(diff_sq_parts) > 1 else diff_sq_parts[0]
    return base_sq, cross, diff_sq


def _parameter_stamp(module: nn.Module) -> tuple[tuple[int, int, int], ...]:
    """记录模块参数版本与存储地址，用于判断行范数缓存是否仍然有效。"""
    items = [(id(parameter), parameter._version, parameter.data_ptr()) for parameter in module.parameters()]
    scalar = getattr(module, "scalar", None)
    if isinstance(scalar, torch.Tensor):
        items.append((id(scalar), scalar._version, scalar.data_ptr()))
    return tuple(items)


def clear_weight_norm_cache(module: nn.Module) -> None:
    """清除模块缓存的行范数；optimizer step 或权重替换后调用。"""
    module.__dict__.pop(_CACHE_ATTR, None)


def _compute_weight_norm(module: nn.Module) -> torch.Tensor:
    """反量化底模并与当前增量合成，计算每个输出行的 `||W + D||`（detach）。

    整个计算在 no_grad 下执行：`get_weight` 只为主值范数服务，不能留下被丢弃
    的 autograd 保存张量，否则梯度检查点重算与首次前向的保存张量数不一致。
    """
    with torch.no_grad():
        weight = dequantize_lycoris_base_weight(module)
        diff_weight = module.get_weight(module.shape)
        scalar = getattr(module, "scalar", None)
        if not isinstance(scalar, torch.Tensor) or scalar.numel() != 1:
            raise MossSupportError("LyCORIS DoRA 模块缺少标量缩放")
        scalar_value = float(scalar.detach().reshape(()).item())
        if not math.isfinite(scalar_value):
            raise MossSupportError(f"LyCORIS DoRA 标量缩放不是有限数: {scalar_value}")
        if scalar_value != 1.0:
            diff_weight = diff_weight * scalar
        if not isinstance(diff_weight, torch.Tensor):
            raise MossSupportError("LyCORIS get_weight 未返回张量")
        if diff_weight.shape != weight.shape:
            diff_weight = diff_weight.reshape(weight.shape)
        out_dim = weight.shape[0]
        flat_weight = weight.reshape(out_dim, -1)
        flat_diff = diff_weight.reshape(out_dim, -1)
        stored_base_sq = getattr(module, "_moss_base_norm_sq", None)
        has_stored_base = isinstance(stored_base_sq, torch.Tensor) and stored_base_sq.numel() == out_dim
        computed_base_sq, cross, diff_sq = _row_norm_stats(flat_weight, flat_diff, need_base_sq=not has_stored_base)
        base_norm_sq = stored_base_sq if has_stored_base else computed_base_sq
        if not isinstance(base_norm_sq, torch.Tensor):
            raise MossSupportError("无法计算 NF4 DoRA 底模行范数")
        if base_norm_sq.device != weight.device:
            base_norm_sq = base_norm_sq.to(device=weight.device)
        norm_sq = base_norm_sq.float() + 2.0 * cross + diff_sq
        weight_norm = torch.sqrt(torch.clamp(norm_sq, min=0.0)) + torch.finfo(torch.float32).eps
    del weight, flat_weight, flat_diff, computed_base_sq, cross, diff_sq, norm_sq
    return weight_norm


def _weight_norm_for(module: nn.Module) -> torch.Tensor:
    """取缓存的行范数；参数变化或调用显式失效后重新计算。

    梯度检查点重算与同一 optimizer step 内的多个 micro-batch 共享同一适配器
    参数，缓存命中可跳过底模反量化与 `||W + D||` 统计。带 rank_dropout 时
    每次前向增量不同，不启用缓存。
    """
    out_dim = int(module.shape[0])
    cache_enabled = float(getattr(module, "rank_dropout", 0.0) or 0.0) == 0.0
    stamp = _parameter_stamp(module) if cache_enabled else None
    if cache_enabled:
        cache = getattr(module, _CACHE_ATTR, None)
        dora_scale = getattr(module, "dora_scale", None)
        expected_device = dora_scale.device if isinstance(dora_scale, torch.Tensor) else None
        if isinstance(cache, tuple) and len(cache) == 2:
            cached_stamp, cached_norm = cache
            if cached_stamp == stamp and isinstance(cached_norm, torch.Tensor) and cached_norm.numel() == out_dim and cached_norm.device == expected_device:
                return cached_norm
    weight_norm = _compute_weight_norm(module)
    if cache_enabled:
        module.__dict__[_CACHE_ATTR] = (stamp, weight_norm.detach())
    return weight_norm


def _lycoris_dora_bypass_forward(module: nn.Module, x: torch.Tensor, scale: float = 1) -> torch.Tensor:
    """LoHa/LoKR 在 bypass 模式下的等价 DoRA 前向。

    与原非 bypass 路径一致：`new_weight = (W + D) * factor`，
    `D = get_weight * scalar`，`factor = multiplier * (dora_scale / ||W + D|| - 1) + 1`；
    `||W + D||` 按输出行用 `||W||^2 + 2<W, D> + ||D||^2` 分块计算并 detach（与 PEFT
    DoRA / 路线设计一致，范数不进反向图），同参数期间复用缓存。增量前向复用
    LyCORIS 原生 `bypass_forward_diff`（LoKR 走因子化路径），输出等价于
    `factor * (W x + D x) + bias`，避免在 NF4 下读取打包 uint8 底模或重建完整权重参与矩阵乘。
    """
    dora_scale = module.dora_scale
    out_dim = int(module.shape[0])
    if not isinstance(dora_scale, torch.Tensor) or dora_scale.numel() != out_dim:
        raise MossSupportError(f"LyCORIS DoRA 幅度向量形状不匹配: 期望 ({out_dim}, 1)，收到 {tuple(getattr(dora_scale, 'shape', ()))}")
    weight_norm = _weight_norm_for(module)
    magnitude_scale = dora_scale.to(device=weight_norm.device, dtype=torch.float32).reshape(-1) / weight_norm
    multiplier = float(scale)
    factor = multiplier * (magnitude_scale - 1.0) + 1.0 if multiplier != 1.0 else magnitude_scale
    base = module.org_forward(x)
    bias = getattr(module.org_module[0], "bias", None)
    diff_x = module.bypass_forward_diff(x, scale=1.0)
    factor_out = factor.to(dtype=base.dtype)
    if isinstance(bias, torch.Tensor):
        base_no_bias = base - bias
        return (base_no_bias + diff_x) * factor_out + bias
    return (base + diff_x) * factor_out


def prepare_lycoris_dora_bypass(module: nn.Module) -> None:
    """修正 NF4 bypass 下 LoHa/LoKR 的 dora_scale 初始化并接管 bypass_forward。"""
    if not bool(getattr(module, "wd_on_out", True)):
        raise MossSupportError("NF4 DoRA bypass 仅支持 wd_on_out=True 的 LyCORIS 模块")
    weight = dequantize_lycoris_base_weight(module)
    out_dim = weight.shape[0]
    norm_dims = weight.dim() - 1
    flat = weight.reshape(out_dim, -1)
    norm_parts: list[torch.Tensor] = []
    for start in range(0, out_dim, 512):
        end = min(start + 512, out_dim)
        chunk = flat[start:end].float()
        norm_parts.append((chunk * chunk).sum(dim=1))
    row_norm_sq = torch.cat(norm_parts) if len(norm_parts) > 1 else norm_parts[0]
    row_norm = torch.sqrt(row_norm_sq)
    scale = row_norm.reshape(out_dim, *([1] * norm_dims))
    old_scale = getattr(module, "dora_scale", None)
    dtype = old_scale.dtype if isinstance(old_scale, torch.Tensor) else torch.float32
    module.dora_scale = nn.Parameter(scale.to(device=weight.device, dtype=dtype))
    module._moss_base_norm_sq = row_norm_sq.detach().to(device=weight.device)
    object.__setattr__(module, "bypass_forward", MethodType(_lycoris_dora_bypass_forward, module))


__all__ = ["clear_weight_norm_cache", "dequantize_lycoris_base_weight", "prepare_lycoris_dora_bypass", "restore_quant_state_device"]
