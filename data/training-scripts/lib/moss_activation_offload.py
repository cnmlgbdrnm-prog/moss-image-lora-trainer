"""MOSS 激活重算输入卸载 — 单槽 lookahead 的异步 CPU 往返。

职责：替代 `torch.autograd.graph.save_on_cpu` 在 MOSS 主 block 上的同步往返。
大张量（默认 ≥4 MiB，实际是每层 fp32 residual 输入）在 checkpoint 保存时由
独立 copy stream 异步 D2H 到 pinned CPU；反向按层倒序解包当前层时，在独立
prefetch stream 上预取下一层输入，用固定双 GPU 槽位复用避免 caching
allocator 按流分池导致 reserved 持续上涨。小张量留在 GPU，不做无意义拷贝。

输入输出：`ActivationOffloadManager.pack/unpack` 作为 `saved_tensors_hooks`
回调；对外提供 `activation_offload_context(manager, pin_memory)`，在
`pin_memory=False`、无 manager 或 CPU 张量上与原生 save_on_cpu 等价。
依赖：仅 PyTorch CUDA stream/event；CUDA 不可用或张量不在 CUDA 时仅保留
原张量引用，不创建流。
副作用：创建两条 CUDA stream、两块 pinned CPU 缓冲与最多两个复用 GPU 槽位；
按需异步复制张量，不修改张量数值；反序列化顺序与 checkpoint 解包顺序一致时
预取命中，乱序时自动退回当前流同步加载。
"""

from __future__ import annotations

from typing import ContextManager, Optional

import torch

DEFAULT_OFFLOAD_THRESHOLD_BYTES = 4 * 1024 * 1024
_ORIGINAL_SAVE_ON_CPU = torch.autograd.graph.save_on_cpu


class _PackedGPU:
    """留在原设备的张量包装，解包时原样返回。"""

    __slots__ = ("tensor",)

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor


class _Slot:
    """可复用的 GPU 扁平存储槽位；按需扩容并记录 prefetch 完成事件。"""

    __slots__ = ("storage", "capacity", "dtype", "device", "h2d_event", "reuse_event")

    def __init__(self) -> None:
        self.storage: Optional[torch.Tensor] = None
        self.capacity = 0
        self.dtype: Optional[torch.dtype] = None
        self.device: Optional[torch.device] = None
        self.h2d_event: Optional[torch.cuda.Event] = None
        self.reuse_event: Optional[torch.cuda.Event] = None


class _Entry:
    """一次大张量卸载记录，本身作为 saved_tensors_hooks 的 packed 对象。"""

    __slots__ = ("idx", "group_id", "cpu", "shape", "dtype", "device", "d2h_done", "prefetched_slot", "prefetched_gpu", "prefetch_event")

    def __init__(
        self, idx: int, group_id: int, cpu: torch.Tensor, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, d2h_done: torch.cuda.Event
    ) -> None:
        self.idx = idx
        self.group_id = group_id
        self.cpu = cpu
        self.shape = shape
        self.dtype = dtype
        self.device = device
        self.d2h_done = d2h_done
        self.prefetched_slot: Optional[_Slot] = None
        self.prefetched_gpu: Optional[torch.Tensor] = None
        self.prefetch_event: Optional[torch.cuda.Event] = None


class ActivationOffloadManager:
    """管理 pinned CPU 缓冲、双 GPU 槽位和 D2H/H2D 异步预取。"""

    def __init__(self, threshold_bytes: int = DEFAULT_OFFLOAD_THRESHOLD_BYTES) -> None:
        if threshold_bytes <= 0:
            raise ValueError(f"threshold_bytes 必须为正数，收到 {threshold_bytes}")
        self.threshold_bytes = int(threshold_bytes)
        self.device: Optional[torch.device] = None
        self.copy_stream: Optional[torch.cuda.Stream] = None
        self.prefetch_stream: Optional[torch.cuda.Stream] = None
        self.slots: tuple[_Slot, _Slot] = (_Slot(), _Slot())
        self.pending: dict[int, _Entry] = {}
        self.next_idx = 0
        self.returned_slot: Optional[_Slot] = None
        self.active_prefetch_slot: Optional[_Slot] = None
        self.active_prefetch_entry: Optional[_Entry] = None
        self.pool_eligible = True
        self.eligibility_checked = False
        self._group_stack: list[int] = []
        self._next_group_id = 0
        self._pool_degraded_announced = False
        self._summary_announced = False
        self.inflight: list[tuple[torch.Tensor, torch.cuda.Event]] = []
        self._stats: dict[str, float | int] = {
            "packed_large": 0,
            "packed_small": 0,
            "packed_noncontig": 0,
            "bytes_large": 0,
            "prefetch_issued": 0,
            "prefetch_hits": 0,
            "sync_loads": 0,
            "slot_allocations": 0,
        }

    def stats(self) -> dict[str, float | int]:
        """返回累计计数快照，供训练日志或合同测试断言。"""
        return dict(self._stats)

    def _ensure_streams(self, device: torch.device) -> None:
        if self.copy_stream is not None:
            if self.device != device:
                raise RuntimeError(f"异步激活卸载仅支持单设备，已有 {self.device}，收到 {device}")
            return
        if device.type != "cuda":
            return
        self.device = device
        self.copy_stream = torch.cuda.Stream(device=device)
        self.prefetch_stream = torch.cuda.Stream(device=device)

    def _collect_inflight(self) -> None:
        if not self.inflight:
            return
        self.inflight = [(cpu, event) for cpu, event in self.inflight if not event.query()]

    def _begin_group(self) -> None:
        self._next_group_id += 1
        self._group_stack.append(self._next_group_id)

    def _end_group(self) -> None:
        if self._group_stack:
            self._group_stack.pop()

    def _reset_generation(self) -> None:
        self.next_idx = 0
        self.active_prefetch_slot = None
        self.active_prefetch_entry = None
        self.pool_eligible = True
        self.eligibility_checked = False

    def pack(self, tensor: torch.Tensor) -> object:
        """保存张量：大 CUDA 张量异步拷贝到 pinned CPU，小/CPU/非连续张量保持原样。"""
        self._collect_inflight()
        numel_bytes = tensor.numel() * tensor.element_size()
        if not tensor.is_cuda or tensor.element_size() == 0 or numel_bytes < self.threshold_bytes:
            self._stats["packed_small"] += 1
            return _PackedGPU(tensor)
        if not tensor.is_contiguous():
            self._stats["packed_noncontig"] += 1
            return _PackedGPU(tensor)
        if not self.pending:
            self._reset_generation()
        self._ensure_streams(tensor.device)
        if self.copy_stream is None:
            return _PackedGPU(tensor)

        if self._group_stack:
            group_id = self._group_stack[-1]
        else:
            self._next_group_id += 1
            group_id = self._next_group_id
        idx = self.next_idx
        self.next_idx += 1
        cpu = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=True)
        current = torch.cuda.current_stream(tensor.device)
        ready = torch.cuda.Event()
        ready.record(current)
        self.copy_stream.wait_event(ready)
        with torch.cuda.stream(self.copy_stream):
            cpu.copy_(tensor, non_blocking=True)
            d2h_done = torch.cuda.Event()
            d2h_done.record(self.copy_stream)
        tensor.record_stream(self.copy_stream)
        entry = _Entry(idx, group_id, cpu, tuple(tensor.shape), tensor.dtype, tensor.device, d2h_done)
        self.pending[idx] = entry
        self._stats["packed_large"] += 1
        self._stats["bytes_large"] += numel_bytes
        return entry

    def _slot_view(self, slot: _Slot, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device, current_stream: torch.cuda.Stream) -> torch.Tensor:
        numel = 1
        for size in shape:
            numel *= size
        if slot.storage is None or slot.dtype != dtype or slot.device != device or slot.capacity < numel:
            if slot.storage is not None:
                # 旧槽位的最后使用者可能在当前流上，释放前让 allocator 等当前流完成。
                slot.storage.record_stream(current_stream)
            assert self.prefetch_stream is not None
            with torch.cuda.stream(self.prefetch_stream):
                slot.storage = torch.empty(numel, dtype=dtype, device=device)
            slot.capacity = numel
            slot.dtype = dtype
            slot.device = device
            slot.h2d_event = None
            slot.reuse_event = None
            self._stats["slot_allocations"] += 1
        return slot.storage[:numel].view(shape)

    def _pick_free_slot(self) -> Optional[_Slot]:
        for slot in self.slots:
            if slot is not self.returned_slot and slot is not self.active_prefetch_slot:
                return slot
        return None

    def _issue_prefetch(self, entry: _Entry, current: torch.cuda.Stream) -> None:
        assert self.prefetch_stream is not None
        stream = self.prefetch_stream
        if not self.pool_eligible:
            if self.active_prefetch_entry is not None:
                return
            stream.wait_event(entry.d2h_done)
            with torch.cuda.stream(stream):
                gpu = torch.empty(entry.shape, dtype=entry.dtype, device=entry.device)
                gpu.copy_(entry.cpu, non_blocking=True)
                done = torch.cuda.Event()
                done.record(stream)
            entry.prefetched_gpu = gpu
            entry.prefetch_event = done
            self.active_prefetch_entry = entry
            self._stats["prefetch_issued"] += 1
            return
        slot = self._pick_free_slot()
        if slot is None:
            return
        target = self._slot_view(slot, entry.shape, entry.dtype, entry.device, current)
        if slot.reuse_event is not None:
            stream.wait_event(slot.reuse_event)
            slot.reuse_event = None
        stream.wait_event(entry.d2h_done)
        with torch.cuda.stream(stream):
            target.copy_(entry.cpu, non_blocking=True)
            done = torch.cuda.Event()
            done.record(stream)
        slot.h2d_event = done
        entry.prefetched_slot = slot
        self.active_prefetch_slot = slot
        self._stats["prefetch_issued"] += 1

    def unpack(self, packed: object) -> torch.Tensor:
        """取回张量：命中预取时等待最早完成的 H2D，未命中则同步加载并继续预取。"""
        self._collect_inflight()
        if isinstance(packed, _PackedGPU):
            return packed.tensor
        entry = packed
        if not isinstance(entry, _Entry):
            raise TypeError(f"未知的激活卸载 packed 类型: {type(entry).__name__}")
        current = torch.cuda.current_stream(entry.device)
        if not self.eligibility_checked:
            group_counts: dict[int, int] = {}
            for pending_entry in self.pending.values():
                group_counts[pending_entry.group_id] = group_counts.get(pending_entry.group_id, 0) + 1
            max_group = max(group_counts.values(), default=0)
            self.pool_eligible = max_group <= 1
            self.eligibility_checked = True
            if not self.pool_eligible and not self._pool_degraded_announced:
                self._pool_degraded_announced = True
                print(f"[WARN] MOSS 激活卸载: 单个 checkpoint 含 {max_group} 张大张量，回退非池化同步加载", flush=True)
        if self.returned_slot is not None:
            # 上一组反向已在主机侧完成；记录事件后该槽位可供下一组预取复用。
            reuse = torch.cuda.Event()
            reuse.record(current)
            self.returned_slot.reuse_event = reuse
            self.returned_slot = None

        if entry.prefetched_slot is not None:
            slot = entry.prefetched_slot
            if slot.h2d_event is not None:
                current.wait_event(slot.h2d_event)
                slot.h2d_event = None
            if slot is self.active_prefetch_slot:
                self.active_prefetch_slot = None
            entry.prefetched_slot = None
            gpu = self._slot_view(slot, entry.shape, entry.dtype, entry.device, current)
            self.returned_slot = slot
            self._stats["prefetch_hits"] += 1
        elif entry.prefetched_gpu is not None:
            gpu = entry.prefetched_gpu
            if entry.prefetch_event is not None:
                current.wait_event(entry.prefetch_event)
            entry.prefetched_gpu = None
            entry.prefetch_event = None
            if self.active_prefetch_entry is entry:
                self.active_prefetch_entry = None
            gpu.record_stream(current)
            self._stats["prefetch_hits"] += 1
        else:
            current.wait_event(entry.d2h_done)
            slot = self._pick_free_slot() if self.pool_eligible else None
            if slot is not None:
                gpu = self._slot_view(slot, entry.shape, entry.dtype, entry.device, current)
                slot.h2d_event = None
                slot.reuse_event = None
            else:
                gpu = torch.empty(entry.shape, dtype=entry.dtype, device=entry.device)
            gpu.copy_(entry.cpu, non_blocking=True)
            done = torch.cuda.Event()
            done.record(current)
            self.inflight.append((entry.cpu, done))
            if slot is not None:
                self.returned_slot = slot
            else:
                gpu.record_stream(current)
            self._stats["sync_loads"] += 1
        self.pending.pop(entry.idx, None)
        if self.pool_eligible:
            if self.active_prefetch_slot is None:
                previous = self.pending.get(entry.idx - 1)
                if previous is not None and previous.prefetched_slot is None:
                    self._issue_prefetch(previous, current)
        elif self.active_prefetch_entry is None:
            previous = self.pending.get(entry.idx - 1)
            if previous is not None and previous.prefetched_gpu is None:
                self._issue_prefetch(previous, current)
        if not self.pending and not self._summary_announced and self._stats["packed_large"] > 0:
            self._summary_announced = True
            print(
                f"[INFO] MOSS 激活卸载首轮: pool_eligible={self.pool_eligible} "
                f"prefetch_hits={self._stats['prefetch_hits']} sync_loads={self._stats['sync_loads']} "
                f"slot_allocations={self._stats['slot_allocations']}",
                flush=True,
            )
        return gpu


class _AsyncSaveOnCpuContext:
    """把 manager 的 pack/unpack 注册为当前 saved_tensors_hooks 上下文。"""

    def __init__(self, manager: ActivationOffloadManager) -> None:
        self._manager = manager
        self._hooks: Optional[torch.autograd.graph.saved_tensors_hooks] = None

    def __enter__(self) -> None:
        self._manager._collect_inflight()
        self._manager._begin_group()
        self._hooks = torch.autograd.graph.saved_tensors_hooks(self._manager.pack, self._manager.unpack)
        self._hooks.__enter__()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            if self._hooks is not None:
                self._hooks.__exit__(exc_type, exc_value, traceback)
                self._hooks = None
        finally:
            self._manager._end_group()


def activation_offload_context(manager: Optional[ActivationOffloadManager], pin_memory: bool = True) -> ContextManager[None]:
    """返回异步卸载上下文；pin_memory=False 或缺少 manager 时退回原生 save_on_cpu。"""
    if not pin_memory or manager is None:
        return _ORIGINAL_SAVE_ON_CPU(pin_memory=pin_memory)
    return _AsyncSaveOnCpuContext(manager)
