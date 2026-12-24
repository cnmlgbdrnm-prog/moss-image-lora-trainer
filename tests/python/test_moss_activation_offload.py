"""MOSS 异步激活卸载合同测试 — 双槽预取、顺序回退、gradient 一致性与 CPU no-op。

被测对象：lib.moss_activation_offload.ActivationOffloadManager 与 activation_offload_context。
覆盖边界：CPU 张量保持原样；非连续/小张量不离设备；CUDA 大张量按倒序解包时
只同步首层、其余命中预取且双槽复用不覆盖仍在使用的数据；乱序解包与
pin_memory=False 回退仍返回精确值；checkpoint 前向/反向与原生 save_on_cpu
逐位一致；非法阈值报错。
测试约束：CPU 用例无 CUDA 依赖；CUDA 用例在无卡时跳过；不加载真实权重。
"""

import contextlib
import io
import os
import sys
import unittest

import torch
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib.moss_activation_offload import ActivationOffloadManager, activation_offload_context


class ActivationOffloadCpuTest(unittest.TestCase):
    def test_invalid_threshold_rejected(self):
        for value in (0, -1):
            with self.assertRaises(ValueError):
                ActivationOffloadManager(threshold_bytes=value)

    def test_cpu_tensor_roundtrip_is_identity_without_streams(self):
        manager = ActivationOffloadManager(threshold_bytes=1)
        tensor = torch.randn(8, 8)
        packed = manager.pack(tensor)
        unpacked = manager.unpack(packed)
        self.assertIs(unpacked, tensor)
        self.assertEqual(manager.stats()["packed_small"], 1)
        self.assertIsNone(manager.copy_stream)
        self.assertIsNone(manager.prefetch_stream)

    def test_pin_memory_false_and_missing_manager_fall_back(self):
        manager = ActivationOffloadManager()
        original = torch.autograd.graph.save_on_cpu
        self.assertIsInstance(activation_offload_context(manager, pin_memory=False), original)
        self.assertIsInstance(activation_offload_context(None, pin_memory=True), original)


class ActivationOffloadCudaTest(unittest.TestCase):
    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")

    def test_reverse_unpack_prefetches_and_reuses_two_slots(self):
        manager = ActivationOffloadManager(threshold_bytes=1024)
        tensors = [torch.randn(64, 64, device="cuda") for _ in range(3)]
        entries = [manager.pack(tensor) for tensor in tensors]
        self.assertEqual(manager.stats()["packed_large"], 3)
        for idx in (2, 1, 0):
            unpacked = manager.unpack(entries[idx])
            self.assertTrue(torch.equal(unpacked, tensors[idx]))
        torch.cuda.synchronize()
        stats = manager.stats()
        self.assertEqual(stats["sync_loads"], 1)
        self.assertEqual(stats["prefetch_issued"], 2)
        self.assertEqual(stats["prefetch_hits"], 2)
        self.assertEqual(stats["slot_allocations"], 2)

    def test_out_of_order_unpack_falls_back_without_corruption(self):
        manager = ActivationOffloadManager(threshold_bytes=1024)
        tensors = [torch.randn(64, 64, device="cuda") for _ in range(3)]
        entries = [manager.pack(tensor) for tensor in tensors]
        for idx in (1, 2, 0):
            unpacked = manager.unpack(entries[idx])
            self.assertTrue(torch.equal(unpacked, tensors[idx]))
        torch.cuda.synchronize()
        stats = manager.stats()
        self.assertEqual(stats["prefetch_hits"], 1)
        self.assertGreaterEqual(stats["sync_loads"], 2)

    def test_small_and_noncontiguous_tensors_stay_on_gpu(self):
        manager = ActivationOffloadManager(threshold_bytes=1024)
        small = torch.randn(4, 4, device="cuda")
        noncontiguous = torch.randn(128, 64, device="cuda").t()
        self.assertIs(manager.unpack(manager.pack(small)), small)
        self.assertIs(manager.unpack(manager.pack(noncontiguous)), noncontiguous)
        self.assertEqual(manager.stats()["packed_small"], 1)
        self.assertEqual(manager.stats()["packed_noncontig"], 1)
        self.assertIsNone(manager.copy_stream)

    def test_checkpoint_grads_match_native_save_on_cpu_exactly(self):
        dim = 64
        rope = torch.randn(64, 8, device="cuda")
        modulation = torch.randn(1, 1, dim, device="cuda")

        class _ToyBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(dim, dim, bias=False)
                self.scale = torch.nn.Parameter(torch.ones(dim))

            def forward(self, x, rope_tensor, mod_tensor):
                y = self.proj(x * self.scale)
                return torch.nn.functional.silu(y + rope_tensor.mean(dim=-1, keepdim=True) + mod_tensor)

        def run(async_mode: bool):
            torch.manual_seed(7)
            torch.cuda.manual_seed_all(7)
            layers = torch.nn.ModuleList([_ToyBlock() for _ in range(6)]).cuda()
            x = torch.randn(64, dim, device="cuda", requires_grad=True)
            manager = ActivationOffloadManager(threshold_bytes=10_000)
            outputs = []
            for _ in range(2):
                h = x
                for layer in layers:
                    if async_mode:
                        with activation_offload_context(manager, pin_memory=True):
                            h = checkpoint(layer, h, rope, modulation, use_reentrant=False)
                    else:
                        with torch.autograd.graph.save_on_cpu(pin_memory=True):
                            h = checkpoint(layer, h, rope, modulation, use_reentrant=False)
                outputs.append(h)
            out = torch.cat(outputs)
            grads = torch.autograd.grad(out.square().sum(), [x, *layers.parameters()])
            return out.detach(), [grad.detach() for grad in grads], manager

        base_out, base_grads, _ = run(False)
        async_out, async_grads, manager = run(True)
        self.assertTrue(torch.equal(base_out, async_out))
        self.assertEqual(len(base_grads), len(async_grads))
        for expected, actual in zip(base_grads, async_grads, strict=True):
            self.assertTrue(torch.equal(expected, actual))
        stats = manager.stats()
        self.assertEqual(stats["packed_large"], 12)
        self.assertEqual(stats["sync_loads"], 1)
        self.assertEqual(stats["prefetch_hits"], 11)

    def test_multiple_large_args_per_block_disable_pool_and_match_grads(self):
        class _WideArgBlock(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(64, 64, bias=False)
                self.scale = torch.nn.Parameter(torch.ones(64))

            def forward(self, x, mod_tensor):
                return torch.nn.functional.silu(self.proj(x * self.scale) + mod_tensor.mean(dim=-1, keepdim=True))

        def run(async_mode: bool):
            torch.manual_seed(11)
            torch.cuda.manual_seed_all(11)
            layers = torch.nn.ModuleList([_WideArgBlock() for _ in range(3)]).cuda()
            x = torch.randn(64, 64, device="cuda", requires_grad=True)
            mod = torch.randn(64, 64, device="cuda")
            manager = ActivationOffloadManager(threshold_bytes=1024)
            h = x
            for layer in layers:
                if async_mode:
                    with activation_offload_context(manager, pin_memory=True):
                        h = checkpoint(layer, h, mod, use_reentrant=False)
                else:
                    with torch.autograd.graph.save_on_cpu(pin_memory=True):
                        h = checkpoint(layer, h, mod, use_reentrant=False)
            grads = torch.autograd.grad(h.square().sum(), [x, *layers.parameters()])
            return h.detach(), [grad.detach() for grad in grads], manager

        base_out, base_grads, _ = run(False)
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            async_out, async_grads, manager = run(True)
        self.assertTrue(torch.equal(base_out, async_out))
        for expected, actual in zip(base_grads, async_grads, strict=True):
            self.assertTrue(torch.equal(expected, actual))
        stats = manager.stats()
        self.assertEqual(stats["packed_large"], 6)
        self.assertFalse(manager.pool_eligible)
        log = captured.getvalue()
        self.assertIn("回退非池化同步加载", log)
        self.assertIn("pool_eligible=False", log)


if __name__ == "__main__":
    unittest.main()
