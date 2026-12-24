"""NF4 bypass 下 LyCORIS LoCon/LoHa/LoKR/DyLoRA 的快速旁路前向。

职责：LyCORIS 3.4.0 的 bypass_forward 是 `org_forward(x) + bypass_forward_diff`，
其中 LoCon/DyLoRA 的增量由两次独立低秩线性与缩放/加法组成，LoHa 会对完整
ΔW 先乘 scalar 再乘 multiplier，LoKR 在 bypass 中漏乘 `self.scale` 并按转置视图
拼接。本模块为线性的 MOSS 目标提供等价的融合前向：

- LoCon/DyLoRA：把增量缩放与底模加回融合进 `torch.addmm`（`beta=1` 直接写回
  输出，`beta=0` 生成增量再应用输出 dropout）；
- LoHa：scalar 与 multiplier 合并为单次缩放（为 1 时跳过整矩阵乘法），无
  dropout 时用 `addmm` 融合底模加回；
- LoKR：按 `c @ X @ W2^T` 重排为两次直接 GEMM，并补齐 `self.scale` 缩放以
  与非 bypass 的 BF16 路径一致；
- DyLoRA：保留子秩选择与梯度检查点重放语义，融合线性尾部，子秩修正在
  `dylora_bypass_forward_diff` 中保持可单独调用。

输入输出：`bind_lycoris_fast_bypass(modules, algo)` 原地绑定模块的
`bypass_forward`（DyLoRA 同时绑定 `bypass_forward_diff`）；不支持的自定义形态
自动回退到原始 `org_forward + bypass_forward_diff`，不改变导出的权重格式。
依赖：PyTorch、torch.nn，以及 LyCORIS 模块对象上的公开属性与参数。
副作用：用 MethodType 覆盖注入后的模块方法；前向不修改权重与全局状态。
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from types import MethodType

import torch
from torch import nn

_ALLOWED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _finite_float(value: object) -> float | None:
    """把有限标量（Python 数或单元素无梯度张量）转为 float，否则返回 None。"""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        result = float(value)
    elif isinstance(value, torch.Tensor) and value.numel() == 1 and not value.requires_grad:
        result = float(value.detach().reshape(()).item())
    else:
        return None
    return result if math.isfinite(result) else None


def _linear_eligible(module: nn.Module) -> bool:
    """检查模块是否为 MOSS 线性目标且没有会改变算子语义的额外选项。"""
    if str(getattr(module, "module_type", "")) != "linear":
        return False
    if bool(getattr(module, "tucker", False)):
        return False
    kw_dict = getattr(module, "kw_dict", None)
    return not kw_dict


def _drop_state(module: nn.Module, attr: str) -> tuple[bool, nn.Module] | None:
    """返回 (是否激活 dropout, dropout 模块)；不支持的自定义形态返回 None。"""
    drop = getattr(module, attr, None)
    if isinstance(drop, nn.Identity):
        return False, drop
    if isinstance(drop, nn.Dropout):
        active = bool(module.training) and drop.p > 0.0
        return active, drop
    if drop is None:
        return False, nn.Identity()
    return None


def _fallback_bypass(module: nn.Module, x: torch.Tensor, scale: object) -> torch.Tensor:
    """回退到原始 bypass 语义：底模输出加 LyCORIS 增量。"""
    return module.org_forward(x) + module.bypass_forward_diff(x, scale=scale)


def _fast_locon_bypass_forward(module: nn.Module, x: torch.Tensor, scale: float = 1) -> torch.Tensor:
    """LoCon/LoRA 线性 bypass 前向：融合增量缩放与底模加回。"""
    if not _linear_eligible(module) or not isinstance(x, torch.Tensor) or x.ndim < 2 or x.numel() == 0:
        return _fallback_bypass(module, x, scale)
    scalar = _finite_float(getattr(module, "scalar", None))
    module_scale = _finite_float(getattr(module, "scale", None))
    scale_value = _finite_float(scale)
    drop_state = _drop_state(module, "dropout")
    rank_dropout = getattr(module, "rank_dropout", 0.0)
    if scalar is None or module_scale is None or scale_value is None or drop_state is None:
        return _fallback_bypass(module, x, scale)
    if rank_dropout and bool(module.training):
        return _fallback_bypass(module, x, scale)
    lora_down = getattr(module, "lora_down", None)
    lora_up = getattr(module, "lora_up", None)
    if not isinstance(lora_down, nn.Linear) or not isinstance(lora_up, nn.Linear):
        return _fallback_bypass(module, x, scale)
    if lora_down.bias is not None or lora_up.bias is not None:
        return _fallback_bypass(module, x, scale)
    base = module.org_forward(x)
    if not isinstance(base, torch.Tensor) or base.dtype not in _ALLOWED_DTYPES:
        return _fallback_bypass(module, x, scale)
    if base.ndim < 2 or tuple(base.shape[:-1]) != tuple(x.shape[:-1]):
        return _fallback_bypass(module, x, scale)
    mid = lora_down(x)
    if not isinstance(mid, torch.Tensor) or mid.ndim < 2:
        return _fallback_bypass(module, x, scale)
    rank = int(lora_down.weight.shape[0])
    out_features = int(lora_up.weight.shape[0])
    if int(lora_down.weight.shape[1]) != int(x.shape[-1]) or int(lora_up.weight.shape[1]) != rank:
        return _fallback_bypass(module, x, scale)
    if int(base.shape[-1]) != out_features or tuple(mid.shape) != (*x.shape[:-1], rank):
        return _fallback_bypass(module, x, scale)
    factor = scalar * module_scale * scale_value
    if not math.isfinite(factor):
        return _fallback_bypass(module, x, scale)
    mid_2d = mid.reshape(-1, rank)
    if mid_2d.dtype != base.dtype:
        mid_2d = mid_2d.to(dtype=base.dtype)
    up_t = lora_up.weight.t().to(dtype=base.dtype)
    base_2d = base.reshape(-1, out_features)
    active, drop = drop_state
    if active:
        delta = torch.addmm(base_2d, mid_2d, up_t, beta=0.0, alpha=factor)
        delta = drop(delta.view(base.shape))
        return base + delta
    out = torch.addmm(base_2d, mid_2d, up_t, beta=1.0, alpha=factor)
    return out.view(base.shape)


def _select_dylora_weights(module: nn.Module, rank: int | None) -> tuple[torch.Tensor, torch.Tensor, object]:
    """按 DyLoRA 语义选择子秩权重；未指定 rank 时从 CPU RNG 抽块。"""
    if rank is None:
        block_index = int(torch.randint(int(module.block_count), (), device="cpu").item())
        return module.get_weight(block_index * int(module.block_size))
    return module.get_weight(rank)


def dylora_bypass_forward_diff(module: nn.Module, x: torch.Tensor, scale: float = 1, rank: int | None = None) -> torch.Tensor:
    """修正 LyCORIS 3.4.0 DyLoRA bypass 的子秩视图、缩放与 dropout。

    上游 bypass 固定按满 rank 重塑当前激活子秩，rank32/block_size4 时随机子秩
    会触发矩阵形状错误，且 `scale * gamma` 计算后没有乘回输出、dropout 也未应用。
    NF4 底模只能走 bypass，这里按当前激活 rank 重塑并补上缩放与 dropout；子秩
    用 torch CPU RNG 抽取，让 checkpoint 重算能还原与首次前向相同的 rank。
    """
    down, up, gamma = _select_dylora_weights(module, rank)
    active_rank = int(up.shape[1])
    down = down.view(active_rank, -1, *module.shape[2:])
    up = up.view(module.shape[0], active_rank, *(1 for _ in module.shape[2:]))
    delta = module.op(module.op(x, down, **module.kw_dict), up)
    return module.drop(delta * scale * gamma)


def _fast_dylora_bypass_forward(module: nn.Module, x: torch.Tensor, scale: float = 1, rank: int | None = None) -> torch.Tensor:
    """DyLoRA 线性 bypass 前向：保留子秩抽取顺序并融合缩放与底模加回。"""
    if not _linear_eligible(module) or not isinstance(x, torch.Tensor) or x.ndim < 2 or x.numel() == 0:
        return _fallback_bypass(module, x, scale)
    scale_value = _finite_float(scale)
    drop_state = _drop_state(module, "drop")
    if scale_value is None or drop_state is None:
        return _fallback_bypass(module, x, scale)
    if not hasattr(module, "block_count") or not hasattr(module, "block_size") or not hasattr(module, "get_weight"):
        return _fallback_bypass(module, x, scale)
    base = module.org_forward(x)
    if not isinstance(base, torch.Tensor) or base.dtype not in _ALLOWED_DTYPES:
        return _fallback_bypass(module, x, scale)
    if base.ndim < 2 or tuple(base.shape[:-1]) != tuple(x.shape[:-1]):
        return _fallback_bypass(module, x, scale)
    out_features = int(module.shape[0])
    if int(base.shape[-1]) != out_features:
        return _fallback_bypass(module, x, scale)
    down, up, gamma = _select_dylora_weights(module, rank)
    if not isinstance(down, torch.Tensor) or not isinstance(up, torch.Tensor) or down.ndim != 2 or up.ndim != 2:
        return _fallback_bypass(module, x, scale)
    active_rank = int(up.shape[1])
    if int(down.shape[0]) != active_rank or int(up.shape[0]) != out_features or int(down.shape[1]) != int(x.shape[-1]):
        return _fallback_bypass(module, x, scale)
    down_2d = down.view(active_rank, -1)
    up_2d = up.view(out_features, active_rank)
    mid = module.op(x, down_2d, **module.kw_dict)
    if not isinstance(mid, torch.Tensor) or tuple(mid.shape) != (*x.shape[:-1], active_rank):
        return _fallback_bypass(module, x, scale)
    mid_2d = mid.reshape(-1, active_rank)
    if mid_2d.dtype != base.dtype:
        mid_2d = mid_2d.to(dtype=base.dtype)
    up_t = up_2d.t().to(dtype=base.dtype)
    base_2d = base.reshape(-1, out_features)
    gamma_value = _finite_float(gamma)
    active, drop = drop_state
    if gamma_value is None:
        delta = torch.addmm(base_2d, mid_2d, up_t, beta=0.0, alpha=scale_value)
        delta = delta.view(base.shape) * gamma
        if active:
            delta = drop(delta)
        return base + delta
    factor = scale_value * gamma_value
    if not math.isfinite(factor):
        return _fallback_bypass(module, x, scale)
    if active:
        delta = torch.addmm(base_2d, mid_2d, up_t, beta=0.0, alpha=factor)
        delta = drop(delta.view(base.shape))
        return base + delta
    out = torch.addmm(base_2d, mid_2d, up_t, beta=1.0, alpha=factor)
    return out.view(base.shape)


def _loha_reference_diff(module: nn.Module, x: torch.Tensor, scale: object) -> torch.Tensor:
    """LoHa 原始语义的增量：完整 ΔW 缩放后线性加 dropout。"""
    diff_weight = module.get_weight(module.shape) * module.scalar * scale
    delta = module.op(x, diff_weight, **module.kw_dict)
    return module.drop(delta)


def _loha_diff_parts(module: nn.Module, scale: object) -> tuple[torch.Tensor, bool, nn.Module] | None:
    """校验并构造 LoHa 的缩放后完整 ΔW；不支持时返回 None。"""
    if not _linear_eligible(module):
        return None
    scalar = _finite_float(getattr(module, "scalar", None))
    scale_value = _finite_float(scale)
    drop_state = _drop_state(module, "drop")
    if scalar is None or scale_value is None or drop_state is None:
        return None
    rank_dropout = getattr(module, "rank_dropout", 0.0)
    if rank_dropout and bool(module.training):
        return None
    if not hasattr(module, "get_weight"):
        return None
    shape = tuple(int(dim) for dim in module.shape)
    if len(shape) != 2:
        return None
    factor = scalar * scale_value
    if not math.isfinite(factor):
        return None
    diff_weight = module.get_weight(module.shape)
    if not isinstance(diff_weight, torch.Tensor) or tuple(diff_weight.shape) != shape:
        return None
    if factor != 1.0:
        diff_weight = diff_weight * factor
    active, drop = drop_state
    return diff_weight, active, drop


def _fast_loha_bypass_forward_diff(module: nn.Module, x: torch.Tensor, scale: float = 1) -> torch.Tensor:
    """LoHa 增量 bypass：合并标量缩放（为 1 时跳过整矩阵乘法）并保留 dropout。"""
    parts = _loha_diff_parts(module, scale)
    if parts is None:
        return _loha_reference_diff(module, x, scale)
    diff_weight, active, drop = parts
    delta = module.op(x, diff_weight, **module.kw_dict)
    if active:
        delta = drop(delta)
    return delta


def _fast_loha_bypass_forward(module: nn.Module, x: torch.Tensor, scale: float = 1) -> torch.Tensor:
    """LoHa 线性 bypass 前向：合并标量缩放并在无 dropout 时融合底模加回。"""
    if not _linear_eligible(module) or not isinstance(x, torch.Tensor) or x.ndim < 2 or x.numel() == 0:
        return _fallback_bypass(module, x, scale)
    if x.dtype not in _ALLOWED_DTYPES:
        return _fallback_bypass(module, x, scale)
    base = module.org_forward(x)
    if not isinstance(base, torch.Tensor) or base.dtype not in _ALLOWED_DTYPES:
        return _fallback_bypass(module, x, scale)
    if base.ndim < 2 or tuple(base.shape[:-1]) != tuple(x.shape[:-1]):
        return _fallback_bypass(module, x, scale)
    shape = tuple(int(dim) for dim in module.shape)
    if len(shape) != 2 or int(x.shape[-1]) != shape[1] or int(base.shape[-1]) != shape[0]:
        return _fallback_bypass(module, x, scale)
    parts = _loha_diff_parts(module, scale)
    if parts is None:
        return _fallback_bypass(module, x, scale)
    diff_weight, active, drop = parts
    if active:
        delta = module.op(x, diff_weight, **module.kw_dict)
        return base + drop(delta)
    if x.dtype == base.dtype and diff_weight.dtype == base.dtype:
        out = torch.addmm(base.reshape(-1, shape[0]), x.reshape(-1, shape[1]), diff_weight.t(), beta=1.0, alpha=1.0)
        return out.view(base.shape)
    delta = module.op(x, diff_weight, **module.kw_dict)
    return base + delta


def _lokr_reference_diff(module: nn.Module, x: torch.Tensor, scale: object) -> torch.Tensor:
    """LoKR 非 bypass 语义的增量：完整 ΔW（含 self.scale）缩放后线性加 dropout。"""
    diff_weight = module.get_weight(module.shape) * module.scalar * scale
    delta = module.op(x, diff_weight, **module.kw_dict)
    return module.drop(delta)


def _lokr_delta(module: nn.Module, x: torch.Tensor, scale: object) -> torch.Tensor | None:
    """校验并按 `c @ X @ W2^T` 计算缩放后的 LoKR 增量；不支持时返回 None。"""
    if not _linear_eligible(module) or not isinstance(x, torch.Tensor) or x.ndim < 2 or x.numel() == 0:
        return None
    if x.dtype not in _ALLOWED_DTYPES:
        return None
    scalar = _finite_float(getattr(module, "scalar", None))
    module_scale = _finite_float(getattr(module, "scale", None))
    scale_value = _finite_float(scale)
    drop_state = _drop_state(module, "drop")
    if scalar is None or module_scale is None or scale_value is None or drop_state is None:
        return None
    use_w1 = bool(getattr(module, "use_w1", False))
    use_w2 = bool(getattr(module, "use_w2", False))
    if use_w1:
        w1 = getattr(module, "lokr_w1", None)
        if not isinstance(w1, torch.Tensor) or w1.ndim != 2:
            return None
        out_l, in_m = int(w1.shape[0]), int(w1.shape[1])
    else:
        w1_a = getattr(module, "lokr_w1_a", None)
        w1_b = getattr(module, "lokr_w1_b", None)
        if not isinstance(w1_a, torch.Tensor) or not isinstance(w1_b, torch.Tensor):
            return None
        if w1_a.ndim != 2 or w1_b.ndim != 2 or int(w1_a.shape[1]) != int(w1_b.shape[0]):
            return None
        out_l, in_m = int(w1_a.shape[0]), int(w1_b.shape[1])
        w1 = None
    if use_w2:
        w2 = getattr(module, "lokr_w2", None)
        if not isinstance(w2, torch.Tensor) or w2.ndim != 2:
            return None
        out_k, in_n = int(w2.shape[0]), int(w2.shape[1])
    else:
        w2_a = getattr(module, "lokr_w2_a", None)
        w2_b = getattr(module, "lokr_w2_b", None)
        if not isinstance(w2_a, torch.Tensor) or not isinstance(w2_b, torch.Tensor):
            return None
        if w2_a.ndim != 2 or w2_b.ndim != 2 or int(w2_a.shape[1]) != int(w2_b.shape[0]):
            return None
        out_k, in_n = int(w2_a.shape[0]), int(w2_b.shape[1])
        w2 = None
    out_dim = int(module.shape[0])
    in_dim = int(module.shape[1])
    if out_l * out_k != out_dim or in_m * in_n != in_dim or int(x.shape[-1]) != in_dim:
        return None
    factor = scalar * module_scale * scale_value
    if not math.isfinite(factor):
        return None
    c = w1 if use_w1 else w1_a @ w1_b
    if not isinstance(c, torch.Tensor) or tuple(c.shape) != (out_l, in_m):
        return None
    w2_matrix = w2 if use_w2 else w2_a @ w2_b
    if not isinstance(w2_matrix, torch.Tensor) or tuple(w2_matrix.shape) != (out_k, in_n):
        return None
    c_scaled = c * factor if factor != 1.0 else c
    x_matrix = x.reshape(-1, in_m, in_n)
    y = torch.nn.functional.linear(x_matrix, w2_matrix)
    z = torch.matmul(c_scaled, y)
    if not isinstance(z, torch.Tensor) or tuple(z.shape) != (int(x_matrix.shape[0]), out_l, out_k):
        return None
    out = z.reshape(*x.shape[:-1], out_dim)
    active, drop = drop_state
    if active:
        out = drop(out)
    return out


def _fast_lokr_bypass_forward_diff(module: nn.Module, x: torch.Tensor, scale: float = 1) -> torch.Tensor:
    """LoKR 增量 bypass：两次直接 GEMM 并补齐 self.scale 缩放。"""
    delta = _lokr_delta(module, x, scale)
    if delta is None:
        return _lokr_reference_diff(module, x, scale)
    return delta


def _fast_lokr_bypass_forward(module: nn.Module, x: torch.Tensor, scale: float = 1) -> torch.Tensor:
    """LoKR 线性 bypass 前向：两次直接 GEMM 并补齐 self.scale 缩放。"""
    if not _linear_eligible(module) or not isinstance(x, torch.Tensor) or x.ndim < 2 or x.numel() == 0:
        return _fallback_bypass(module, x, scale)
    base = module.org_forward(x)
    if not isinstance(base, torch.Tensor) or base.dtype not in _ALLOWED_DTYPES:
        return _fallback_bypass(module, x, scale)
    if base.ndim < 2 or tuple(base.shape[:-1]) != tuple(x.shape[:-1]):
        return _fallback_bypass(module, x, scale)
    out_dim = int(module.shape[0])
    in_dim = int(module.shape[1])
    if int(base.shape[-1]) != out_dim or int(x.shape[-1]) != in_dim:
        return _fallback_bypass(module, x, scale)
    delta = _lokr_delta(module, x, scale)
    if delta is None:
        return _fallback_bypass(module, x, scale)
    return base + delta


_FAST_BYPASS = {
    "locon": _fast_locon_bypass_forward,
    "loha": _fast_loha_bypass_forward,
    "lokr": _fast_lokr_bypass_forward,
    "dylora": _fast_dylora_bypass_forward,
}


def bind_lycoris_fast_bypass(modules: Iterable[nn.Module], algo: str) -> None:
    """按算法把快速 bypass 前向绑定到 LyCORIS 模块；未知算法不修改。"""
    normalized = str(algo).strip().lower()
    handler = _FAST_BYPASS.get(normalized)
    if handler is None:
        return
    diff_handler = {"loha": _fast_loha_bypass_forward_diff, "lokr": _fast_lokr_bypass_forward_diff, "dylora": dylora_bypass_forward_diff}.get(normalized)
    for module in modules:
        if diff_handler is not None:
            object.__setattr__(module, "bypass_forward_diff", MethodType(diff_handler, module))
        object.__setattr__(module, "bypass_forward", MethodType(handler, module))


__all__ = ["bind_lycoris_fast_bypass", "dylora_bypass_forward_diff"]
