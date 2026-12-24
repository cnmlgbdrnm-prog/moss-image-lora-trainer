"""扩散模型训练数据集的确定性 epoch 采样器。

职责：提供 EpochShuffleSampler（按 seed + epoch 生成可恢复索引顺序）与
      BucketBatchSampler（按 bucket 组 batch，支持 discard/keep/rollover），
      包含状态序列化、校验与任意 epoch 重建。
数据链路：ImageCaptionDataset 的 bucket_key_for_index 与长度 → 局部随机数生成器
          → 确定性索引或 batch 列表；state_dict/load_state_dict 保持续训游标一致。
依赖：torch.Generator、dataset 索引接口；不依赖 DataLoader 或训练循环。
副作用：仅使用局部随机数生成器，不推进全局 Python 或 Torch RNG。
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import TYPE_CHECKING, Iterator, Mapping, Sequence

import torch
from torch.utils.data import Dataset, Sampler

if TYPE_CHECKING:
    from .dataset import ImageCaptionDataset


class EpochShuffleSampler(Sampler[int]):
    """按 seed 与 epoch 生成可恢复索引顺序，且不消费全局 Torch RNG。"""

    STATE_KIND = "EpochShuffleSampler"

    def __init__(self, dataset: Dataset, seed: int, shuffle: bool = True) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0
        self._length = len(dataset)

    def set_epoch(self, epoch: int) -> None:
        """选择目标 epoch；同一 seed/epoch 始终产生同一顺序。"""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.epoch = epoch

    def state_dict(self) -> dict[str, object]:
        """序列化下一次迭代所使用的 epoch 起点状态。"""
        return {"kind": self.STATE_KIND, "seed": self.seed, "shuffle": self.shuffle, "length": self._length, "epoch": self.epoch}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """校验数据长度和采样配置后恢复目标 epoch。"""
        expected = {"kind": self.STATE_KIND, "seed": self.seed, "shuffle": self.shuffle, "length": self._length}
        for field, expected_value in expected.items():
            actual_value = state.get(field)
            if type(actual_value) is not type(expected_value) or actual_value != expected_value:
                raise ValueError(f"incompatible sampler state field: {field}")
        epoch = state.get("epoch")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("invalid sampler state field: epoch")
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        if not self.shuffle:
            return iter(range(self._length))
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices: list[int] = torch.randperm(self._length, generator=generator).tolist()
        return iter(indices)

    def __len__(self) -> int:
        return self._length


class BucketBatchSampler(Sampler[list[int]]):
    """按 bucket 组 batch，并提供确定性 epoch 与 rollover 状态恢复。

    mode:
        discard: 丢弃尾巴，保持旧行为。
        keep: 尾巴作为小 batch 单独训练。
        rollover: 尾巴存到下一轮，同 bucket 优先凑满 batch。
    """

    VALID_MODES = {"discard", "keep", "rollover"}
    STATE_KIND = "BucketBatchSampler"

    def __init__(self, dataset: ImageCaptionDataset, batch_size: int, mode: str = "discard", shuffle: bool = True, seed: int = 0) -> None:
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size or 1))
        self.mode = mode if mode in self.VALID_MODES else "discard"
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.groups = self._build_groups()
        self._groups_signature = self._build_groups_signature()
        self.epoch = 0
        self._rollover = self._empty_rollover()

    def _build_groups(self) -> dict[tuple[int, int], list[int]]:
        groups: dict[tuple[int, int], list[int]] = {}
        for idx in range(len(self.dataset)):
            bucket = self.dataset.bucket_key_for_index(idx)
            groups.setdefault(bucket, []).append(idx)
        return groups

    def _build_groups_signature(self) -> str:
        layout = [[bucket[0], bucket[1], indices] for bucket, indices in self.groups.items()]
        encoded = json.dumps(layout, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _empty_rollover(self) -> dict[tuple[int, int], list[int]]:
        return {bucket: [] for bucket in self.groups}

    def _epoch_batches(self, epoch: int, rollover: Mapping[tuple[int, int], Sequence[int]]) -> tuple[list[list[int]], dict[tuple[int, int], list[int]]]:
        next_rollover = self._empty_rollover()
        batches: list[list[int]] = []
        buckets = list(self.groups)
        epoch_random = random.Random(self.seed + epoch)
        if self.shuffle:
            epoch_random.shuffle(buckets)

        for bucket in buckets:
            indices = list(self.groups[bucket])
            if self.shuffle:
                epoch_random.shuffle(indices)
            if self.mode == "rollover":
                indices = list(rollover.get(bucket, ())) + indices

            full_count = len(indices) // self.batch_size
            for batch_index in range(full_count):
                start = batch_index * self.batch_size
                batches.append(indices[start : start + self.batch_size])

            tail = indices[full_count * self.batch_size :]
            if tail:
                if self.mode == "keep":
                    batches.append(tail)
                elif self.mode == "rollover":
                    next_rollover[bucket] = tail

        if self.shuffle:
            epoch_random.shuffle(batches)
        return batches, next_rollover

    def _rollover_for_epoch(self, epoch: int) -> dict[tuple[int, int], list[int]]:
        rollover = self._empty_rollover()
        if self.mode != "rollover":
            return rollover
        for previous_epoch in range(epoch):
            _, rollover = self._epoch_batches(previous_epoch, rollover)
        return rollover

    def set_epoch(self, epoch: int) -> None:
        """推进到相邻 epoch，或从 epoch 0 确定性重建任意目标起点。"""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if epoch == self.epoch:
            return
        if epoch == self.epoch + 1:
            _, self._rollover = self._epoch_batches(self.epoch, self._rollover)
        else:
            self._rollover = self._rollover_for_epoch(epoch)
        self.epoch = epoch

    def _serialized_rollover(self) -> list[list[object]]:
        return [[bucket[0], bucket[1], list(self._rollover[bucket])] for bucket in self.groups]

    def state_dict(self) -> dict[str, object]:
        """保存目标 epoch 开始时的 rollover 和兼容性字段。"""
        return {
            "kind": self.STATE_KIND,
            "batch_size": self.batch_size,
            "mode": self.mode,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "groups_signature": self._groups_signature,
            "epoch": self.epoch,
            "rollover": self._serialized_rollover(),
        }

    def _deserialize_rollover(self, value: object) -> dict[tuple[int, int], list[int]]:
        if not isinstance(value, list) or len(value) != len(self.groups):
            raise ValueError("invalid sampler state field: rollover")
        rollover = self._empty_rollover()
        expected_buckets = list(self.groups)
        for position, entry in enumerate(value):
            if not isinstance(entry, list) or len(entry) != 3:
                raise ValueError("invalid sampler state field: rollover")
            width, height, raw_indices = entry
            if type(width) is not int or type(height) is not int or not isinstance(raw_indices, list):
                raise ValueError("invalid sampler state field: rollover")
            bucket = (width, height)
            if bucket != expected_buckets[position]:
                raise ValueError("invalid sampler state field: rollover")
            if any(type(index) is not int or index not in self.groups[bucket] for index in raw_indices):
                raise ValueError("invalid sampler state field: rollover")
            rollover[bucket] = [index for index in raw_indices if type(index) is int]
        return rollover

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """拒绝采样配置或 bucket 布局不兼容的恢复状态。"""
        expected = {
            "kind": self.STATE_KIND,
            "batch_size": self.batch_size,
            "mode": self.mode,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "groups_signature": self._groups_signature,
        }
        for field, expected_value in expected.items():
            actual_value = state.get(field)
            if type(actual_value) is not type(expected_value) or actual_value != expected_value:
                raise ValueError(f"incompatible sampler state field: {field}")
        epoch = state.get("epoch")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("invalid sampler state field: epoch")
        rollover = self._deserialize_rollover(state.get("rollover"))
        if rollover != self._rollover_for_epoch(epoch):
            raise ValueError("sampler state rollover does not match its epoch")
        self.epoch = epoch
        self._rollover = rollover

    def __iter__(self) -> Iterator[list[int]]:
        batches, _ = self._epoch_batches(self.epoch, self._rollover)
        return iter(batches)

    def __len__(self) -> int:
        batches, _ = self._epoch_batches(self.epoch, self._rollover)
        return len(batches)

    def num_batches_for_epochs(self, epochs: int) -> int:
        """从 epoch 0 预测批次数，不读取或修改实例的当前游标。"""
        epoch_count = max(1, int(epochs or 1))
        total = 0
        rollover = self._empty_rollover()
        for epoch in range(epoch_count):
            batches, rollover = self._epoch_batches(epoch, rollover)
            total += len(batches)
        return total
