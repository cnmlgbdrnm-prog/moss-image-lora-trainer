"""MOSS 残差流在线正交旋转（Hadamard）算子。

职责：为 MOSS DiT 提供可选的残差流坐标基变换 Q 与 Q^T，按设计文档构造
Q = (Q3 ⊗ H_block) · diag(signs) · P：dim=3×2^k 时用 Q3 混合 3 组，
dim=2^k 时退化为平坦 Hadamard；所有变换严格正交，只改变残差坐标表示。

输入输出：`apply_residual_rotation(x, inverse=False/True)` 作用于最后维为通道数的
张量；inverse=False 计算 Qx，inverse=True 计算 Q^T x；输入不被修改。
依赖：PyTorch 标准库；不导入模型或训练入口。
副作用：按 (dim, device, dtype) 缓存不可训练的变换参数张量；无持久化副产物。
数值边界：低精度输入（bf16/fp16）先在 fp32 中完成变换再还原原 dtype；非法维数直接
抛出 ValueError，不静默使用非正交替代。
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

RESIDUAL_ROTATION_MODES = ("none", "hadamard")
_ROTATION_PARAM_CACHE: dict[tuple[int, str, torch.dtype], "_RotationParams"] = {}


class _RotationParams(NamedTuple):
    groups: int
    block: int
    perm: torch.Tensor
    inv_perm: torch.Tensor
    signs: torch.Tensor
    q3: torch.Tensor | None


def normalize_residual_rotation_mode(mode: object) -> str:
    """把配置值归一化为 none / hadamard；未知模式抛出 ValueError。"""
    normalized = str(mode or "none").strip().lower()
    if normalized not in RESIDUAL_ROTATION_MODES:
        raise ValueError(f"未知残差旋转模式: {mode!r}（支持 {' / '.join(RESIDUAL_ROTATION_MODES)}）")
    return normalized


def _factorize_dim(dim: int) -> tuple[int, int]:
    """返回 (groups, block)：dim = groups × block，block 为最大 2 的幂因子。"""
    if type(dim) is not int or dim < 2:
        raise ValueError(f"残差旋转通道数必须为不小于 2 的整数，收到 {dim!r}")
    groups = dim
    block = 1
    while groups % 2 == 0:
        groups //= 2
        block *= 2
    if groups not in (1, 3):
        raise ValueError(f"Hadamard 残差旋转仅支持 dim=2^k 或 3×2^k，收到 dim={dim}")
    return groups, block


def validate_residual_rotation_dim(dim: int) -> None:
    """校验通道维是否支持旋转构造；不构造参数张量。"""
    _factorize_dim(int(dim))


def _fwht_last_dim(tensor: torch.Tensor, size: int) -> torch.Tensor:
    """对最后一维做规范化 Walsh-Hadamard 变换（size 必须为 2 的幂）。"""
    if size == 1:
        return tensor
    h = tensor
    step = 1
    while step < size:
        h = h.reshape(*tensor.shape[:-1], -1, 2, step)
        a = h[..., 0, :]
        b = h[..., 1, :]
        h = torch.cat((a + b, a - b), dim=-1)
        step *= 2
    return h.reshape(*tensor.shape) * (1.0 / math.sqrt(size))


def _build_params(dim: int, device: torch.device, compute_dtype: torch.dtype) -> _RotationParams:
    groups, block = _factorize_dim(dim)
    positions = torch.arange(dim, dtype=torch.long)
    if groups == 1:
        perm = positions
    else:
        group_index = positions // block
        block_index = positions % block
        # 把相邻输入通道轮流分配到各块：输出位置 g*block+r 读取输入 r*groups+g。
        perm = block_index * groups + group_index
    inv_perm = torch.argsort(perm)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(0x4D4F5353)
    signs = torch.where(torch.rand(dim, generator=generator) > 0.5, 1.0, -1.0)
    q3: torch.Tensor | None = None
    if groups == 3:
        root2 = math.sqrt(2.0)
        root3 = math.sqrt(3.0)
        root6 = math.sqrt(6.0)
        q3 = torch.tensor(
            [[1.0 / root3, 1.0 / root3, 1.0 / root3], [1.0 / root2, -1.0 / root2, 0.0], [1.0 / root6, 1.0 / root6, -2.0 / root6]], dtype=compute_dtype
        ).to(device=device)
    return _RotationParams(
        groups=groups, block=block, perm=perm.to(device=device), inv_perm=inv_perm.to(device=device), signs=signs.to(device=device, dtype=compute_dtype), q3=q3
    )


def _get_params(dim: int, device: torch.device, compute_dtype: torch.dtype) -> _RotationParams:
    key = (dim, str(device), compute_dtype)
    params = _ROTATION_PARAM_CACHE.get(key)
    if params is None:
        params = _build_params(dim, device, compute_dtype)
        _ROTATION_PARAM_CACHE[key] = params
    return params


def apply_residual_rotation(x: torch.Tensor, *, inverse: bool = False) -> torch.Tensor:
    """对张量最后一维施加 Q（inverse=False）或 Q^T（inverse=True）。"""
    if not isinstance(x, torch.Tensor):
        raise TypeError("残差旋转输入必须是 torch.Tensor")
    if not x.is_floating_point():
        raise TypeError(f"残差旋转输入必须为浮点张量，收到 {x.dtype}")
    if x.ndim == 0 or x.shape[-1] <= 0:
        raise ValueError("残差旋转输入必须至少有一维且最后一维为正通道数")
    dim = int(x.shape[-1])
    original_dtype = x.dtype
    compute_dtype = original_dtype if original_dtype in (torch.float32, torch.float64) else torch.float32
    params = _get_params(dim, x.device, compute_dtype)
    shape = x.shape
    h = x.to(compute_dtype)
    if not inverse:
        h = (h[..., params.perm] * params.signs).reshape(*shape[:-1], params.groups, params.block)
        h = _fwht_last_dim(h, params.block)
        if params.q3 is not None:
            h = torch.einsum("ij,...jk->...ik", params.q3, h)
        return h.reshape(*shape).to(original_dtype)
    h = h.reshape(*shape[:-1], params.groups, params.block)
    if params.q3 is not None:
        h = torch.einsum("ji,...jk->...ik", params.q3, h)
    h = _fwht_last_dim(h, params.block)
    h = h.reshape(*shape) * params.signs
    h = h[..., params.inv_perm]
    return h.to(original_dtype)
