"""NF4 LyCORIS LoHa/LoKR DoRA 行范数缓存契约测试。

被测对象：lib.moss_lycoris_dora 与 MossLycorisNetwork 缓存失效入口。
覆盖边界：同一参数版本内重复前向只反量化一次；参数版本变化只重算对应模块；
模拟 bitsandbytes optimizer 的直接存储更新后，显式 invalidate_runtime_cache
触发全部重算；LoHa/LoKR 均覆盖。
测试约束：CPU、微小 2 层模型；不依赖真实 NF4 量化。
"""

import os
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

import lib.moss_lycoris_dora as moss_lycoris_dora
from lib.moss_lora import create_moss_network
from lib.moss_support import scan_moss_modules
from moss_fakes import tiny_moss_model


def _forward(model, hidden, context, mask):
    return model(hidden, torch.tensor([0.4]), context, mask, return_dict=False)[0]


class MossLycorisDoraCacheTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.hidden = torch.randn(1, 8, 4, 4)
        self.context = torch.randn(1, 3, 32)
        self.mask = torch.ones(1, 3, dtype=torch.bool)

    def _build(self, algo):
        model = tiny_moss_model(num_layers=2).eval()
        scan = scan_moss_modules(model, num_layers=2)
        network = create_moss_network(model, scan, {"rank": 4, "alpha": 4}, {"algo": algo, "dora_wd": "true"}, quant="nf4")
        return model, network

    def test_weight_norm_cache_reused_and_invalidated(self):
        for algo in ("loha", "lokr"):
            with self.subTest(algo=algo):
                model, network = self._build(algo)
                target = network.modules_by_path["layers.0.proj.q"]
                original = moss_lycoris_dora.dequantize_lycoris_base_weight
                with mock.patch.object(moss_lycoris_dora, "dequantize_lycoris_base_weight", wraps=original) as spy:
                    _forward(model, self.hidden, self.context, self.mask)
                    first_count = spy.call_count
                    self.assertEqual(first_count, len(network.modules_by_path))

                    _forward(model, self.hidden, self.context, self.mask)
                    self.assertEqual(spy.call_count, first_count)

                    parameter = next(p for p in target.parameters() if p.requires_grad)
                    with torch.no_grad():
                        parameter.add_(0.01)
                    _forward(model, self.hidden, self.context, self.mask)
                    self.assertEqual(spy.call_count, first_count + 1)

                    with torch.no_grad():
                        target.dora_scale.data.add_(0.01)
                    network.invalidate_runtime_cache()
                    self.assertFalse(hasattr(target, "_moss_dora_weight_norm_cache"))
                    before = spy.call_count
                    _forward(model, self.hidden, self.context, self.mask)
                    self.assertEqual(spy.call_count, before + len(network.modules_by_path))
                    self.assertTrue(hasattr(target, "_moss_dora_weight_norm_cache"))

                    network.apply_lora_dtype(torch.float32)
                    self.assertFalse(hasattr(target, "_moss_dora_weight_norm_cache"))


if __name__ == "__main__":
    unittest.main()
