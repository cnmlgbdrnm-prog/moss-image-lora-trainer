"""Muon 与 AdamW4bit 优化器合同测试。

被测对象：lib.optimizer.build_muon_param_groups 与 create_optimizer 的 Muon/AdamW4bit 分支。
覆盖边界：矩阵/非矩阵参数分组、param-group 自带 lr/weight_decay 的保留、依赖缺失时的中断或回退。
测试约束：分组函数只依赖 PyTorch；三方优化库缺失时跳过真实构造，仅验证回退与报错分支。
"""

from pathlib import Path
import sys
import unittest
from unittest import mock

import torch


SCRIPT_DIR = Path(__file__).resolve().parents[2] / "data" / "training-scripts"
original_sys_path = sys.path[:]
try:
    sys.path.insert(0, str(SCRIPT_DIR))
    from lib.optimizer import build_muon_param_groups, create_optimizer  # noqa: E402
finally:
    sys.path[:] = original_sys_path


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


# 预导入可选依赖：依赖缺失用例用 mock.patch.dict 把模块置 None，若此前从未导入，
# 退出 patch 时该键被删除，后续真实用例会重新执行包初始化（torch.compile 相关模块
# 重复注册）。缓存模块对象让 patch 恢复原值。
_HAS_PYTORCH_OPTIMIZER = _has_module("pytorch_optimizer")
_HAS_TORCHAO = _has_module("torchao")


requires_pytorch_optimizer = unittest.skipUnless(_HAS_PYTORCH_OPTIMIZER, "pytorch-optimizer 不可用，跳过")
requires_torchao = unittest.skipUnless(_HAS_TORCHAO, "torchao 不可用，跳过")


class BuildMuonParamGroupsTest(unittest.TestCase):
    def test_flat_parameter_list_is_split_by_rank(self):
        matrix = torch.nn.Parameter(torch.ones(4, 8))
        vector = torch.nn.Parameter(torch.ones(4))

        groups = build_muon_param_groups([matrix, vector], 2e-2, 0.01)

        self.assertEqual(len(groups), 2)
        self.assertTrue(groups[0]["use_muon"])
        self.assertEqual(groups[0]["params"], [matrix])
        self.assertFalse(groups[1]["use_muon"])
        self.assertEqual(groups[1]["params"], [vector])
        self.assertEqual(groups[0]["lr"], 2e-2)
        self.assertEqual(groups[1]["weight_decay"], 0.01)

    def test_param_group_keeps_its_own_lr_and_splits_by_rank(self):
        matrix = torch.nn.Parameter(torch.ones(4, 8))
        vector = torch.nn.Parameter(torch.ones(4))

        groups = build_muon_param_groups([{"params": [matrix, vector], "lr": 5e-5}], 2e-2, 0.01)

        self.assertEqual([group["use_muon"] for group in groups], [True, False])
        self.assertEqual([group["lr"] for group in groups], [5e-5, 5e-5])
        self.assertEqual([group["weight_decay"] for group in groups], [0.01, 0.01])

    def test_non_matrix_only_input_produces_single_adamw_group(self):
        vector = torch.nn.Parameter(torch.ones(4))

        groups = build_muon_param_groups([vector], 2e-2, 0.01)

        self.assertEqual(len(groups), 1)
        self.assertFalse(groups[0]["use_muon"])
        self.assertEqual(groups[0]["params"], [vector])

    def test_empty_input_produces_no_groups(self):
        self.assertEqual(build_muon_param_groups([], 2e-2, 0.01), [])


def _block_import(blocked_prefixes):
    """只拦截目标依赖的 import 调用。

    不用 mock.patch.dict(sys.modules) 制造 ImportError：patch 退出会把期间新导入的
    torch 子模块一起清掉，后续重新导入会重复注册 TORCH_LIBRARY 命名空间。
    """
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in blocked_prefixes):
            raise ImportError(f"blocked for test: {name}")
        return real_import(name, *args, **kwargs)

    return mock.patch("builtins.__import__", side_effect=fake_import)


class MuonFactoryTest(unittest.TestCase):
    def test_missing_pytorch_optimizer_stops_training(self):
        with _block_import(("pytorch_optimizer",)):
            with self.assertRaisesRegex(RuntimeError, "Muon.*不可用"):
                create_optimizer([torch.nn.Parameter(torch.ones(4, 8))], {"type": "Muon", "learning_rate": 2e-2})

    @requires_pytorch_optimizer
    def test_muon_factory_splits_matrix_and_vector_groups(self):
        matrix = torch.nn.Parameter(torch.ones(4, 8))
        vector = torch.nn.Parameter(torch.ones(4))

        optimizer = create_optimizer([{"params": [matrix, vector], "lr": 2e-2}], {"type": "Muon", "learning_rate": 2e-2, "weight_decay": 0.0})

        self.assertTrue(any(group["use_muon"] for group in optimizer.param_groups))
        self.assertTrue(any(not group["use_muon"] for group in optimizer.param_groups))

        (matrix.sum() + vector.sum()).backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        self.assertFalse(torch.equal(matrix.detach(), torch.ones_like(matrix)))

    @requires_pytorch_optimizer
    def test_muon_factory_returns_batched_muon(self):
        from lib.batched_muon import BatchedMuon

        optimizer = create_optimizer([torch.nn.Parameter(torch.ones(8, 16))], {"type": "Muon", "learning_rate": 2e-2, "weight_decay": 0.0})

        self.assertIsInstance(optimizer, BatchedMuon)


class BatchedMuonTest(unittest.TestCase):
    @staticmethod
    def _make_params(shapes, device):
        torch.manual_seed(1)
        return [torch.nn.Parameter(torch.randn(*shape, device=device, dtype=torch.float32) * 0.05) for shape in shapes]

    @requires_pytorch_optimizer
    def test_cuda_step_matches_reference_muon(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        from pytorch_optimizer import Muon

        from lib.batched_muon import BatchedMuon

        shapes = [(32, 256), (256, 32), (64, 32), (32, 192), (48,)]
        initial = self._make_params(shapes, "cuda")
        reference = [torch.nn.Parameter(p.detach().clone()) for p in initial]
        candidate = [torch.nn.Parameter(p.detach().clone()) for p in initial]
        groups_reference = build_muon_param_groups(reference, 2e-4, 0.01)
        groups_candidate = build_muon_param_groups(candidate, 2e-4, 0.01)
        optimizer_reference = Muon(groups_reference, lr=2e-4, weight_decay=0.01)
        optimizer_candidate = BatchedMuon(groups_candidate, lr=2e-4, weight_decay=0.01)
        torch.manual_seed(7)
        for _ in range(3):
            grads = [torch.randn_like(p) * 0.01 for p in initial]
            for p, g in zip(reference, grads, strict=True):
                p.grad = g.clone()
            for p, g in zip(candidate, grads, strict=True):
                p.grad = g.clone()
            optimizer_reference.step()
            optimizer_candidate.step()
        max_diff = max((a.detach() - b.detach()).abs().max().item() for a, b in zip(reference, candidate, strict=True))
        move = max((a.detach() - b.detach()).abs().max().item() for a, b in zip(initial, reference, strict=True))
        self.assertLess(max_diff, 1e-4)
        self.assertLess(max_diff, 0.05 * move + 1e-7)
        self.assertEqual([g["step"] for g in optimizer_candidate.param_groups], [g["step"] for g in optimizer_reference.param_groups])

    @requires_pytorch_optimizer
    def test_cuda_batched_shapes_match_reference_muon(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        from pytorch_optimizer import Muon

        from lib.batched_muon import BatchedMuon

        shapes = [(32, 256), (32, 256), (256, 32), (256, 32), (48,)]
        initial = self._make_params(shapes, "cuda")
        reference = [torch.nn.Parameter(p.detach().clone()) for p in initial]
        candidate = [torch.nn.Parameter(p.detach().clone()) for p in initial]
        optimizer_reference = Muon(build_muon_param_groups(reference, 2e-4, 0.01), lr=2e-4, weight_decay=0.01)
        optimizer_candidate = BatchedMuon(build_muon_param_groups(candidate, 2e-4, 0.01), lr=2e-4, weight_decay=0.01)
        torch.manual_seed(11)
        for _ in range(3):
            grads = [torch.randn_like(p) * 0.01 for p in initial]
            for p, g in zip(reference, grads, strict=True):
                p.grad = g.clone()
            for p, g in zip(candidate, grads, strict=True):
                p.grad = g.clone()
            optimizer_reference.step()
            optimizer_candidate.step()
        max_diff = max((a.detach() - b.detach()).abs().max().item() for a, b in zip(reference, candidate, strict=True))
        move = max((a.detach() - b.detach()).abs().max().item() for a, b in zip(initial, reference, strict=True))
        self.assertLess(max_diff, 1e-4)
        self.assertLess(max_diff, 0.05 * move + 1e-7)

    @requires_pytorch_optimizer
    def test_cpu_falls_back_to_parent_exactly(self):
        from pytorch_optimizer import Muon

        from lib.batched_muon import BatchedMuon

        shapes = [(4, 8), (8, 4), (6,)]
        initial = self._make_params(shapes, "cpu")
        reference = [torch.nn.Parameter(p.detach().clone()) for p in initial]
        candidate = [torch.nn.Parameter(p.detach().clone()) for p in initial]
        optimizer_reference = Muon(build_muon_param_groups(reference, 2e-4, 0.01), lr=2e-4, weight_decay=0.01)
        optimizer_candidate = BatchedMuon(build_muon_param_groups(candidate, 2e-4, 0.01), lr=2e-4, weight_decay=0.01)
        torch.manual_seed(3)
        grads = [torch.randn_like(p) * 0.01 for p in initial]
        for p, g in zip(reference, grads, strict=True):
            p.grad = g.clone()
        for p, g in zip(candidate, grads, strict=True):
            p.grad = g.clone()
        optimizer_reference.step()
        optimizer_candidate.step()
        for a, b in zip(reference, candidate, strict=True):
            self.assertTrue(torch.equal(a.detach(), b.detach()))


class AdamW4bitFactoryTest(unittest.TestCase):
    def test_missing_torchao_falls_back_without_stopping_training(self):
        with _block_import(("torchao",)):
            optimizer = create_optimizer([torch.nn.Parameter(torch.ones(4, 8))], {"type": "AdamW4bit", "learning_rate": 1e-4})

        self.assertIn(type(optimizer).__name__, ("AdamW8bit", "AdamW"))

    @requires_torchao
    def test_torchao_adamw4bit_is_created_when_available(self):
        parameter = torch.nn.Parameter(torch.ones(64, 64))

        optimizer = create_optimizer([parameter], {"type": "AdamW4bit", "learning_rate": 1e-4, "weight_decay": 0.01})

        self.assertEqual(type(optimizer).__name__, "AdamW4bit")
