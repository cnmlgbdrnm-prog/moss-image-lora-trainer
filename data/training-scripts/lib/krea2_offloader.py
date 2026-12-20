"""Krea 2（K2）块交换 offloader 超集：滑动窗口流式交换 + Params4bit 整体搬运。

职责：把 sd-scripts/library/custom_offloading_utils 的滑动窗口语义移植为自研
lib 版（不改 sd-scripts 目录），并新增 bnb Params4bit（4-bit 码 + quant_state）
的识别与整体搬运分支；bf16/int8 路径与参照实现逐字等价，行为不回归。
输入输出：block 列表 + 目标 device + 交换数量 → ModelOffloader；外部按
prepare_block_devices_before_forward / wait_for_block / submit_move_blocks /
set_forward_only 组织前向与轮换（与 krea2_mmdit.forward 相同契约）。
副作用：移动模块权重（GPU↔CPU）、注册 backward hooks、线程池异步搬运；每条
offloader 复用同一条 CUDA 搬运流，避免 caching allocator 按流分池导致预留上涨。
CUDA 配对交换的 Params4bit 复用 pinned CPU 槽位与 GPU 槽位（只覆盖 weight.data，
quant_state 仍逐次搬运）；pinned 槽位随模块保留，模块驻留 GPU 时其内容是旧副本。
"""

from concurrent.futures import ThreadPoolExecutor
import gc
import time
from typing import Callable, Optional, Union, cast

import torch
import torch.nn as nn


def _clean_memory_on_device(device: torch.device):
    """gc + 清空指定设备缓存（复制参照实现，保证行为一致）。"""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "xpu":
        torch.xpu.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _synchronize_device(device: torch.device):
    """同步指定设备（复制参照实现）。"""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def is_params4bit_weight(weight: object) -> bool:
    """特征判定 bnb Params4bit（数据是打包 4-bit 码，搬运须整体带 quant_state）。

    不 import bitsandbytes：bnn 0.45+ 的 Params4bit 恒定 bnb_quantized=True，
    用该特征即可圈定，避免强依赖。
    """
    return getattr(weight, "bnb_quantized", False) is True


def _registered_weight(module: nn.Module) -> torch.Tensor | None:
    """返回真正注册在模块上的 weight；LoRA 包装的 weight 只是代理属性。"""
    parameters = getattr(module, "_parameters", {})
    weight = parameters.get("weight")
    return weight if isinstance(weight, torch.Tensor) else None


def _store_registered_weight(module: nn.Module, weight: torch.Tensor) -> None:
    """写回注册权重；Params4bit.to() 标注为 Tensor，运行时仍是 Parameter。"""
    module._parameters["weight"] = cast(nn.Parameter, weight)


def _get_or_alloc_nf4_cpu_buffer(module: nn.Module, template: torch.Tensor) -> torch.Tensor:
    """为 Params4bit 复用单份 pinned CPU 槽位；模块驻留 GPU 时该槽位仍保留旧副本。"""
    buf = getattr(module, "_nf4_pinned_cpu_buf", None)
    if isinstance(buf, torch.Tensor) and buf.shape == template.shape and buf.dtype == template.dtype and buf.device.type == "cpu":
        return buf
    buf = torch.empty(template.shape, dtype=template.dtype, device="cpu", pin_memory=True)
    module._nf4_pinned_cpu_buf = buf
    return buf


def _can_reuse_nf4_slot(cpu_weight: torch.Tensor, cuda_weight: torch.Tensor, device: torch.device) -> bool:
    """只有 GPU→CPU 与 CPU→GPU 的同形状 Params4bit 配对才复用 weight.data 槽位。"""
    return (
        is_params4bit_weight(cpu_weight)
        and is_params4bit_weight(cuda_weight)
        and getattr(cpu_weight, "quant_state", None) is not None
        and getattr(cuda_weight, "quant_state", None) is not None
        and cpu_weight.data.device.type == device.type
        and cuda_weight.data.device.type == "cpu"
        and cpu_weight.data.shape == cuda_weight.data.shape
        and cpu_weight.data.dtype == cuda_weight.data.dtype
    )


def swap_weight_devices_cuda(device: torch.device, layer_to_cpu: nn.Module, layer_to_cuda: nn.Module, stream=None):
    """cuda 版块权重交换：配对 Params4bit 复用 GPU 槽位与 pinned CPU 槽位，其余走原搬运。

    stream 由调用方复用；缺省时临时创建一条，兼容直接调用。
    """
    assert layer_to_cpu.__class__ == layer_to_cuda.__class__

    weight_swap_jobs: list[tuple[nn.Module, nn.Module, torch.Tensor, torch.Tensor, bool]] = []

    modules_to_cpu = {k: v for k, v in layer_to_cpu.named_modules()}
    for module_to_cuda_name, module_to_cuda in layer_to_cuda.named_modules():
        # LoRA-aware: 跳过 LoRA 模块，保持 LoRA 权重在 GPU 上（optimizer 需要直接访问）
        if "lora" in module_to_cuda_name:
            continue
        weight = _registered_weight(module_to_cuda)
        if weight is None:
            continue
        module_to_cpu = modules_to_cpu.get(module_to_cuda_name, None)
        cpu_weight = _registered_weight(module_to_cpu) if module_to_cpu is not None else None
        if module_to_cpu is not None and cpu_weight is not None and cpu_weight.shape == weight.shape:
            reuse_nf4 = _can_reuse_nf4_slot(cpu_weight, weight, device)
            weight_swap_jobs.append((module_to_cpu, module_to_cuda, cpu_weight.data, weight.data, reuse_nf4))
        elif weight.data.device.type != device.type:
            if is_params4bit_weight(weight):
                _store_registered_weight(module_to_cuda, weight.to(device))
            else:
                weight.data = weight.data.to(device)

    torch.cuda.current_stream().synchronize()  # this prevents the illegal loss value

    if stream is None:
        stream = torch.cuda.Stream(device=device)
    with torch.cuda.stream(stream):
        # cuda to cpu:换出块自身的权重搬到 CPU。
        # Params4bit 配对路径复用预分配 pinned CPU 槽位并保留 gpu_slot 供换入块原地回填。
        for module_to_cpu, _module_to_cuda, cuda_data_view, _cpu_data_view, reuse_nf4 in weight_swap_jobs:
            cpu_weight = _registered_weight(module_to_cpu)
            if cpu_weight is None:
                continue
            if reuse_nf4:
                cpu_buf = _get_or_alloc_nf4_cpu_buffer(module_to_cpu, cuda_data_view)
                cuda_data_view.record_stream(stream)
                cpu_buf.copy_(cuda_data_view, non_blocking=True)
                qs = cpu_weight.quant_state
                qs.to("cpu")
                cpu_weight.data = cpu_buf
                cpu_weight.quant_state = qs
            elif is_params4bit_weight(cpu_weight):
                # 非配对/形状不匹配回退:自搬(带 quant_state 整体迁移)
                _store_registered_weight(module_to_cpu, cpu_weight.to("cpu"))
            else:
                cuda_data_view.record_stream(stream)
                cpu_weight.data = cuda_data_view.data.to("cpu", non_blocking=True)

        stream.synchronize()

        # cpu to cuda:换入块原地复用换出块的 GPU 槽位(copy_ 回填),避免每次 swap 新申请显存。
        for _module_to_cpu, module_to_cuda, cuda_data_view, cpu_data_view, reuse_nf4 in weight_swap_jobs:
            cuda_weight = _registered_weight(module_to_cuda)
            if cuda_weight is None:
                continue
            if reuse_nf4:
                cuda_data_view.copy_(cpu_data_view, non_blocking=True)
                qs = cuda_weight.quant_state
                qs.to(device)
                cuda_weight.data = cuda_data_view
                cuda_weight.quant_state = qs
            elif is_params4bit_weight(cuda_weight):
                _store_registered_weight(module_to_cuda, cuda_weight.to(device))
            else:
                cuda_data_view.copy_(cuda_weight.data, non_blocking=True)
                cuda_weight.data = cuda_data_view

    stream.synchronize()
    torch.cuda.current_stream().synchronize()  # this prevents the illegal loss value


def swap_weight_devices_no_cuda(device: torch.device, layer_to_cpu: nn.Module, layer_to_cuda: nn.Module):
    """非 cuda 版块权重交换（复制参照语义），Params4bit 走整体赋值分支。"""
    assert layer_to_cpu.__class__ == layer_to_cuda.__class__

    weight_swap_jobs: list[tuple[nn.Module, nn.Module, torch.Tensor, torch.Tensor]] = []
    for module_to_cpu, module_to_cuda in zip(layer_to_cpu.modules(), layer_to_cuda.modules(), strict=True):
        if "lora" in type(module_to_cpu).__name__.lower():
            continue
        cpu_weight = _registered_weight(module_to_cpu)
        cuda_weight = _registered_weight(module_to_cuda)
        if cpu_weight is None or cuda_weight is None:
            continue
        weight_swap_jobs.append((module_to_cpu, module_to_cuda, cpu_weight.data, cuda_weight.data))

    # device to cpu:换出块自身的权重搬到 CPU(同 cuda 版修正,见上)。
    # 偏离说明:参照实现(no_cuda 分支,自标高 not tested)用 copy_ 复用换出块
    # 旧缓冲装换入块权重——同设备 .to() 返回同一存储(实测 CPU 自搬无新分配),
    # 复用会把换出块权重原地覆盖,故仅做纯搬运,不做缓冲复用。
    for module_to_cpu, _module_to_cuda, _cuda_data_view, _cpu_data_view in weight_swap_jobs:
        cpu_weight = _registered_weight(module_to_cpu)
        if cpu_weight is None:
            continue
        if is_params4bit_weight(cpu_weight):
            _store_registered_weight(module_to_cpu, cpu_weight.to("cpu"))
        else:
            cpu_weight.data = cpu_weight.data.to("cpu", non_blocking=True)

    _synchronize_device(device)

    # cpu to device:换入块自身的权重上设备(Params4bit 自搬;纯搬运,无缓冲复用)。
    for _module_to_cpu, module_to_cuda, _cuda_data_view, _cpu_data_view in weight_swap_jobs:
        cuda_weight = _registered_weight(module_to_cuda)
        if cuda_weight is None:
            continue
        if is_params4bit_weight(cuda_weight):
            _store_registered_weight(module_to_cuda, cuda_weight.to(device))
        else:
            cuda_weight.data = cuda_weight.data.to(device, non_blocking=True)

    _synchronize_device(device)


def weighs_to_device(layer: nn.Module, device: torch.device):
    """把模块内所有权重数据搬到 device（复制参照语义；Params4bit 整体搬运）。"""
    is_cpu = device.type == "cpu"
    for name, module in layer.named_modules():
        # LoRA-aware: 搬到 CPU 时跳过 LoRA 模块，保持 LoRA 权重在 GPU 上
        if is_cpu and "lora" in name:
            continue
        weight = _registered_weight(module)
        if weight is None:
            continue
        if is_params4bit_weight(weight):
            _store_registered_weight(module, weight.to(device))
        else:
            weight.data = weight.data.to(device, non_blocking=True)


class Offloader:
    """通用 offloading 基类（复制参照实现：线程池 + 异步轮换 + 等待）。"""

    def __init__(self, num_blocks: int, blocks_to_swap: int, device: torch.device, debug: bool = False):
        self.num_blocks = num_blocks
        self.blocks_to_swap = blocks_to_swap
        self.device = device
        self.debug = debug

        self.thread_pool = ThreadPoolExecutor(max_workers=1)
        self.futures = {}
        self.cuda_available = device.type == "cuda"
        self._swap_stream = None

    def _get_swap_stream(self):
        """复用单条搬运流；每次新建 stream 会让 allocator 按流分池，预留只涨不落。"""
        if self._swap_stream is None:
            self._swap_stream = torch.cuda.Stream(device=self.device)
        return self._swap_stream

    def swap_weight_devices(self, block_to_cpu: nn.Module, block_to_cuda: nn.Module):
        if self.cuda_available:
            swap_weight_devices_cuda(self.device, block_to_cpu, block_to_cuda, self._get_swap_stream())
        else:
            swap_weight_devices_no_cuda(self.device, block_to_cpu, block_to_cuda)

    def _submit_move_blocks(self, blocks, block_idx_to_cpu, block_idx_to_cuda):
        def move_blocks(bidx_to_cpu, block_to_cpu, bidx_to_cuda, block_to_cuda):
            if self.debug:
                start_time = time.perf_counter()
                print(f"Move block {bidx_to_cpu} to CPU and block {bidx_to_cuda} to {'CUDA' if self.cuda_available else 'device'}")
            self.swap_weight_devices(block_to_cpu, block_to_cuda)
            if self.debug:
                print(f"Moved blocks {bidx_to_cpu} and {bidx_to_cuda} in {time.perf_counter() - start_time:.2f}s")
            return bidx_to_cpu, bidx_to_cuda

        block_to_cpu = blocks[block_idx_to_cpu]
        block_to_cuda = blocks[block_idx_to_cuda]
        self.futures[block_idx_to_cuda] = self.thread_pool.submit(move_blocks, block_idx_to_cpu, block_to_cpu, block_idx_to_cuda, block_to_cuda)

    def _wait_blocks_move(self, block_idx):
        if block_idx not in self.futures:
            return
        if self.debug:
            print(f"Wait for block {block_idx}")
            start_time = time.perf_counter()
        future = self.futures.pop(block_idx)
        _, bidx_to_cuda = future.result()
        assert block_idx == bidx_to_cuda, f"Block index mismatch: {block_idx} != {bidx_to_cuda}"
        if self.debug:
            print(f"Waited for block {block_idx}: {time.perf_counter() - start_time:.2f}s")


# Gradient tensors
_grad_t = Union[tuple[torch.Tensor, ...], torch.Tensor]


class ModelOffloader(Offloader):
    """模型块级 offloader（复制参照实现语义），向后通过并注册 backward hooks。"""

    def __init__(
        self, blocks: Union[list[nn.Module], nn.ModuleList], blocks_to_swap: int, device: torch.device, supports_backward: bool = True, debug: bool = False
    ):
        super().__init__(len(blocks), blocks_to_swap, device, debug)

        self.supports_backward = supports_backward
        self.forward_only = not supports_backward

        if self.supports_backward:
            self.remove_handles = []
            for i, block in enumerate(blocks):
                hook = self.create_backward_hook(blocks, i)
                if hook is not None:
                    handle = block.register_full_backward_hook(hook)
                    self.remove_handles.append(handle)

    def set_forward_only(self, forward_only: bool):
        # switching must wait for all pending transfers
        for block_idx in list(self.futures.keys()):
            self._wait_blocks_move(block_idx)
        self.forward_only = forward_only

    def __del__(self):
        if self.supports_backward:
            for handle in self.remove_handles:
                handle.remove()

    def create_backward_hook(self, blocks: Union[list[nn.Module], nn.ModuleList], block_index: int) -> Optional[Callable[[nn.Module, _grad_t, _grad_t], None]]:
        """参照实现语义(逐字等价):按 num_blocks_propagated 判定 swapping/waiting。

        训练反向下,p 个块已完成反向(propagated)时:已传播的尾部块被换出、
        下一个待反向的窗口块被换入;waiting 保证目标块落位。不适用块不注册
        hook(此前"对所有前窗块自交换"与参照窗口轮换不等价,两轮训练必错)。
        """
        # -1 for 0-based index
        num_blocks_propagated = self.num_blocks - block_index - 1
        swapping = num_blocks_propagated > 0 and num_blocks_propagated <= self.blocks_to_swap
        waiting = block_index > 0 and block_index <= self.blocks_to_swap

        if not swapping and not waiting:
            return None

        block_idx_to_cpu = self.num_blocks - num_blocks_propagated
        block_idx_to_cuda = self.blocks_to_swap - num_blocks_propagated
        block_idx_to_wait = block_index - 1

        def backward_hook(module: nn.Module, grad_input: _grad_t, grad_output: _grad_t) -> None:
            if self.debug:
                print(f"Backward hook for block {block_index}")
            if swapping:
                self._submit_move_blocks(blocks, block_idx_to_cpu, block_idx_to_cuda)
            if waiting:
                self._wait_blocks_move(block_idx_to_wait)
            return None

        return backward_hook

    def prepare_block_devices_before_forward(self, blocks: Union[list[nn.Module], nn.ModuleList]):
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return
        if self.debug:
            print("Prepare block devices before forward")

        for block_idx in list(self.futures.keys()):
            self._wait_blocks_move(block_idx)

        for b in blocks[0 : self.num_blocks - self.blocks_to_swap]:
            b.to(self.device)
            weighs_to_device(b, self.device)  # make sure weights are on device

        for b in blocks[self.num_blocks - self.blocks_to_swap :]:
            b.to(self.device)  # move block to device first. this makes sure that buffers (non weights) are on the device
            weighs_to_device(b, torch.device("cpu"))  # make sure weights are on cpu

        _synchronize_device(self.device)
        _clean_memory_on_device(self.device)

    def wait_for_block(self, block_idx: int):
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return
        self._wait_blocks_move(block_idx)

    def submit_move_blocks(self, blocks: Union[list[nn.Module], nn.ModuleList], block_idx: int):
        if self.blocks_to_swap is None or self.blocks_to_swap == 0:
            return
        if not self.forward_only and block_idx >= self.blocks_to_swap:
            return

        block_idx_to_cpu = block_idx
        block_idx_to_cuda = self.num_blocks - self.blocks_to_swap + block_idx
        block_idx_to_cuda = block_idx_to_cuda % self.num_blocks
        self._submit_move_blocks(blocks, block_idx_to_cpu, block_idx_to_cuda)
