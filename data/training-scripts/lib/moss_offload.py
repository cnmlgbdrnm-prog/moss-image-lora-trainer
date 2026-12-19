"""MOSS-Image block swap 适配层 — 复用 Krea 2 的流式搬运引擎。

职责：把 MOSS DiT 的 `layers` 列表接到既有 `lib.krea2_offloader.ModelOffloader`
上，统一处理启用、设备摆放、前向准备和训练/推理模式切换。搬运引擎为 MOSS 扩展了
bnb `Params4bit` 的整体搬运（打包码与 quant_state 同步）和 LoRA 权重保留，
4-bit block 不会在 swap 时被误当成普通浮点权重，LoRA 也不会被搬到 CPU。
输入输出：已加载的 DiT 模型 + swap 数量 + 设备 → 原地启用的模型；其余函数为
薄封装，保证入口脚本不直接依赖 Krea 2 模块名。
依赖：PyTorch；`lib.krea2_offloader`（仅在模型 `enable_block_swap` 内部惰性加载）。
副作用：启用后创建单线程搬运线程池；训练/推理切换会等待未完成的搬运。
"""

from __future__ import annotations

import torch
from torch import nn

from lib.moss_support import MOSS_MAX_BLOCKS_TO_SWAP, MossSupportError


def _require_method(model: nn.Module, name: str):
    method = getattr(model, name, None)
    if not callable(method):
        raise MossSupportError(f"模型缺少 block swap 接口: {name}")
    return method


def enable_block_swap(model: nn.Module, blocks_to_swap: int, device) -> int:
    """校验数量并启用 swap；返回实际启用数量。"""
    value = int(blocks_to_swap)
    if value < 0 or value > MOSS_MAX_BLOCKS_TO_SWAP:
        raise MossSupportError(
            f"moss_blocks_to_swap 必须位于 [0, {MOSS_MAX_BLOCKS_TO_SWAP}]，收到 {value}"
        )
    _require_method(model, "enable_block_swap")(value, torch.device(device))
    return int(getattr(model, "blocks_to_swap", 0))


def move_to_device_except_swap_blocks(model: nn.Module, device) -> None:
    """把公共模块放到训练设备，swap 窗口保持 CPU。"""
    _require_method(model, "move_to_device_except_swap_blocks")(torch.device(device))


def prepare_block_swap_before_forward(model: nn.Module) -> None:
    _require_method(model, "prepare_block_swap_before_forward")()


def switch_block_swap_for_inference(model: nn.Module) -> None:
    _require_method(model, "switch_block_swap_for_inference")()


def switch_block_swap_for_training(model: nn.Module) -> None:
    _require_method(model, "switch_block_swap_for_training")()


def block_swap_active(model: nn.Module) -> bool:
    return int(getattr(model, "blocks_to_swap", 0) or 0) > 0
