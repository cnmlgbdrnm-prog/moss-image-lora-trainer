"""MOSS 优化器二阶矩修复契约测试。

被测对象：lib.optimizer.repair_bnb_second_moment
覆盖边界：code 0 且一阶矩非零的元素恢复成 code 1；一阶矩零码、absmax1/absmax2
      为零的全零块、qmap2 零码与正量子校验、非 uint8 状态、嵌套量化状态、
      多维形状、不足 256 的尾块与跨分块边界；返回修复计数；PagedAdamW8bit
      的 CPU 状态 + GPU absmax 跨设备布局。
测试约束：基础用例为 CPU 纯张量，不依赖 bitsandbytes；跨设备与真实分页用例
      在 CUDA 与 bitsandbytes 可用时运行，否则跳过；不加载真实模型。
"""

import os
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib import optimizer as optimizer_module
from lib.optimizer import repair_bnb_second_moment


ZERO_CODE = 127
MIN_POSITIVE = 3.25e-7


def make_qmap(zero_code=ZERO_CODE):
    qmap = torch.ones(256, dtype=torch.float32)
    qmap[zero_code] = 0.0
    return qmap


def make_qmap2():
    """bnb 的无符号动态码表：code 0 为 0，code 1 是最小正量子。"""
    qmap = torch.ones(256, dtype=torch.float32) * MIN_POSITIVE * 2
    qmap[0] = 0.0
    qmap[1] = MIN_POSITIVE
    return qmap


def make_entry(rows, *, zero_code=ZERO_CODE, dtype=torch.uint8, absmax1=None, absmax2=None):
    n = rows * 256
    state1 = torch.full((n,), zero_code, dtype=dtype)
    state2 = torch.zeros((n,), dtype=dtype)
    if absmax1 is None:
        absmax1 = torch.ones(rows, dtype=torch.float32)
    if absmax2 is None:
        absmax2 = torch.ones(rows, dtype=torch.float32)
    return {
        "state1": state1,
        "state2": state2,
        "absmax1": absmax1,
        "absmax2": absmax2,
        "qmap1": make_qmap(zero_code),
        "qmap2": make_qmap2(),
    }


class FakeOptimizer:
    def __init__(self, state):
        self.state = state


class RepairBnbSecondMomentTest(unittest.TestCase):
    def test_repairs_zero_v_with_nonzero_moment(self):
        entry = make_entry(2)
        entry["state1"][3] = 100
        entry["state1"][300] = 101
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 2)
        self.assertEqual(int(entry["state2"][3]), 1)
        self.assertEqual(int(entry["state2"][300]), 1)
        self.assertEqual(int(entry["state2"][0]), 0)

    def test_zero_absmax_block_is_skipped(self):
        entry = make_entry(2, absmax1=torch.tensor([0.0, 1.0]))
        entry["state1"][5] = 100
        entry["state1"][260] = 100
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 1)
        self.assertEqual(int(entry["state2"][5]), 0)
        self.assertEqual(int(entry["state2"][260]), 1)

    def test_existing_variance_is_untouched(self):
        entry = make_entry(1)
        entry["state2"][7] = 42
        entry["state1"][8] = 100
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 1)
        self.assertEqual(int(entry["state2"][7]), 42)
        self.assertEqual(int(entry["state2"][8]), 1)

    def test_fp32_state_is_skipped(self):
        entry = make_entry(1, dtype=torch.float32)
        entry["state1"][0] = 1.0
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 0)
        self.assertEqual(float(entry["state2"][0]), 0.0)

    def test_nested_quant_state_is_repaired(self):
        inner = make_entry(1)
        inner["state1"][9] = 100
        entry = {"__bnb_optimizer_quant_state__": inner}
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 1)
        self.assertEqual(int(inner["state2"][9]), 1)

    def test_multidimensional_state(self):
        entry = make_entry(1)
        entry["state1"] = entry["state1"].view(8, 32)
        entry["state2"] = entry["state2"].view(8, 32)
        entry["state1"][1, 2] = 100
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 1)
        self.assertEqual(int(entry["state2"][1, 2]), 1)

    def test_tail_block(self):
        entry = {
            "state1": torch.full((300,), ZERO_CODE, dtype=torch.uint8),
            "state2": torch.zeros((300,), dtype=torch.uint8),
            "absmax1": torch.tensor([1.0, 1.0], dtype=torch.float32),
            "absmax2": torch.tensor([1.0, 1.0], dtype=torch.float32),
            "qmap1": make_qmap(),
            "qmap2": make_qmap2(),
        }
        entry["state1"][261] = 100
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 1)
        self.assertEqual(int(entry["state2"][261]), 1)
        self.assertEqual(int(entry["state2"][0]), 0)

    def test_zero_absmax_tail_is_skipped(self):
        entry = {
            "state1": torch.full((300,), ZERO_CODE, dtype=torch.uint8),
            "state2": torch.zeros((300,), dtype=torch.uint8),
            "absmax1": torch.tensor([1.0, 0.0], dtype=torch.float32),
            "absmax2": torch.tensor([1.0, 1.0], dtype=torch.float32),
            "qmap1": make_qmap(),
            "qmap2": make_qmap2(),
        }
        entry["state1"][261] = 100
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 0)
        self.assertEqual(int(entry["state2"][261]), 0)

    def test_zero_absmax2_block_is_skipped(self):
        entry = make_entry(2, absmax2=torch.tensor([0.0, 1.0]))
        entry["state1"][5] = 100
        entry["state1"][260] = 100
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 1)
        self.assertEqual(int(entry["state2"][5]), 0)
        self.assertEqual(int(entry["state2"][260]), 1)

    def test_qmap2_must_decode_zero_at_code_zero(self):
        entry = make_entry(1)
        qmap2 = make_qmap2()
        qmap2[0] = MIN_POSITIVE
        entry["qmap2"] = qmap2
        entry["state1"][7] = 100
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 0)
        self.assertEqual(int(entry["state2"][7]), 0)

    def test_qmap2_positive_code_must_be_positive(self):
        entry = make_entry(1)
        qmap2 = make_qmap2()
        qmap2[1] = -MIN_POSITIVE
        entry["qmap2"] = qmap2
        entry["state1"][7] = 100
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 0)
        self.assertEqual(int(entry["state2"][7]), 0)

    def test_multiple_chunks_and_tail(self):
        total = 5 * 256 + 128
        entry = {
            "state1": torch.full((total,), ZERO_CODE, dtype=torch.uint8),
            "state2": torch.zeros((total,), dtype=torch.uint8),
            "absmax1": torch.ones(6, dtype=torch.float32),
            "absmax2": torch.ones(6, dtype=torch.float32),
            "qmap1": make_qmap(),
            "qmap2": make_qmap2(),
        }
        entry["state1"][3] = 100
        entry["state1"][3 * 256 + 7] = 100
        entry["state1"][5 * 256 + 10] = 100
        with patch.object(optimizer_module, "BNB_REPAIR_CHUNK_BLOCKS", 2):
            repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 3)
        self.assertEqual(int(entry["state2"][3]), 1)
        self.assertEqual(int(entry["state2"][3 * 256 + 7]), 1)
        self.assertEqual(int(entry["state2"][5 * 256 + 10]), 1)

    def test_missing_state2_is_ignored(self):
        entry = {"state1": torch.zeros(256, dtype=torch.uint8)}
        self.assertEqual(repair_bnb_second_moment(FakeOptimizer({0: entry})), 0)
        self.assertEqual(repair_bnb_second_moment(FakeOptimizer({})), 0)
        self.assertEqual(repair_bnb_second_moment(object()), 0)

    def test_qmap_zero_index_is_discovered(self):
        entry = make_entry(1, zero_code=63)
        entry["state1"][10] = 100
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 1)
        self.assertEqual(int(entry["state2"][10]), 1)
        self.assertEqual(int(entry["state2"][0]), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA 构造跨设备的分页状态")
    def test_paged_state_absmax_on_another_device_is_moved(self):
        """分页状态：state 在 CPU、absmax 在 CUDA，修复不得触发跨设备原地运算。"""
        entry = make_entry(2)
        entry["absmax1"] = entry["absmax1"].to("cuda")
        entry["state1"][3] = 100
        repaired = repair_bnb_second_moment(FakeOptimizer({0: entry}))
        self.assertEqual(repaired, 1)
        self.assertEqual(int(entry["state2"][3]), 1)
        self.assertEqual(int(entry["state2"][0]), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "需要 CUDA 与 bitsandbytes 构造真实分页状态")
    def test_real_paged_adamw8bit_state_is_repaired(self):
        """真实 PagedAdamW8bit：state 在 CPU 托管内存、absmax 在 GPU。"""
        try:
            import bitsandbytes as bnb
        except ImportError:
            self.skipTest("bitsandbytes 未安装")
        param = torch.nn.Parameter(torch.randn(300000, device="cuda"))
        optimizer = bnb.optim.PagedAdamW8bit([param], lr=1e-3, min_8bit_size=262144)
        param.grad = torch.randn_like(param)
        optimizer.step()
        state = optimizer.state[param]
        self.assertNotEqual(state["state1"].device, state["absmax1"].device)
        state["state2"][0] = 0
        state["state1"][0] = 100
        repaired = repair_bnb_second_moment(optimizer)
        self.assertGreaterEqual(repaired, 1)
        self.assertEqual(int(state["state2"][0]), 1)


if __name__ == "__main__":
    unittest.main()
