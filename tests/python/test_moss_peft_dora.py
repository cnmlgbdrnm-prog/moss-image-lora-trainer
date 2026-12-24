"""PEFT LoRA/LoCon DoRA 快速旁路前向与行范数缓存契约测试。

被测对象：lib.moss_peft_dora 与 MossLoraNetwork 的缓存失效入口。
覆盖边界：快速前向在 dropout 训练/评估、bf16 计算与 multiplier 下对齐 PEFT
原前向与梯度；行范数在同一参数版本内复用，参数版本变化只重算对应模块，
加载权重、切换 multiplier 与转换 dtype 后显式清空缓存。
测试约束：CPU、微小 2 层模型；真实 NF4 前向由 1024² 冒烟与独立探针覆盖。
"""

import os
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

import lib.moss_peft_dora as moss_peft_dora
from lib.moss_lora import create_moss_network
from lib.moss_support import scan_moss_modules
from moss_fakes import tiny_moss_model


class MossPeftDoraFastTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = tiny_moss_model(num_layers=2)
        self.scan = scan_moss_modules(self.model, num_layers=2)

    def _network(self, algo, dropout=0.0, multiplier=1.0):
        args = {"algo": algo, "dora_wd": "true"}
        network = create_moss_network(self.model, self.scan, {"rank": 4, "alpha": 4, "dropout": dropout, "multiplier": multiplier}, args, quant="nf4")
        with torch.no_grad():
            for parameter in network.trainable_parameters():
                parameter.add_(0.05)
        return network

    def _assert_fast_matches_reference(self, algo, *, training, dropout, multiplier=1.0):
        self.model = tiny_moss_model(num_layers=2)
        self.scan = scan_moss_modules(self.model, num_layers=2)
        network = self._network(algo, dropout=dropout, multiplier=multiplier)
        module = network.modules_by_path["layers.0.proj.q"]
        reference_forward = module.forward
        self.assertTrue(network.enable_fast_lora_forward(torch.bfloat16))
        module.train(training)
        features = int(module.lora_A["default"].in_features)
        x = torch.randn(2, 5, features, dtype=torch.bfloat16)
        parameters = [p for p in module.parameters() if p.requires_grad]
        torch.manual_seed(1234)
        module.zero_grad(set_to_none=True)
        x_ref = x.detach().clone().requires_grad_(True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected = reference_forward(x_ref)
        expected.float().square().mean().backward()
        expected_grads = [parameter.grad.detach().clone() for parameter in parameters]
        torch.manual_seed(1234)
        module.zero_grad(set_to_none=True)
        x_actual = x.detach().clone().requires_grad_(True)
        actual = module(x_actual)
        actual.float().square().mean().backward()
        self.assertEqual(actual.dtype, expected.dtype)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        for parameter, expected_grad in zip(parameters, expected_grads, strict=True):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
            torch.testing.assert_close(parameter.grad, expected_grad, rtol=5e-2, atol=5e-2)

    def test_fast_forward_matches_peft_reference(self):
        for algo in ("lora", "locon"):
            for training, dropout in ((False, 0.0), (True, 0.0), (True, 0.25)):
                with self.subTest(algo=algo, training=training, dropout=dropout):
                    self._assert_fast_matches_reference(algo, training=training, dropout=dropout)

    def test_fast_forward_follows_multiplier_change(self):
        self.model = tiny_moss_model(num_layers=2)
        self.scan = scan_moss_modules(self.model, num_layers=2)
        network = self._network("lora")
        module = network.modules_by_path["layers.0.proj.q"]
        reference_forward = module.forward
        self.assertTrue(network.enable_fast_lora_forward(torch.bfloat16))
        network.set_multiplier(2.5)
        module.eval()
        x = torch.randn(2, 4, int(module.lora_A["default"].in_features), dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected = reference_forward(x)
        actual = module(x)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_weight_norm_cache_reused_and_invalidated(self):
        for algo in ("lora", "locon"):
            with self.subTest(algo=algo):
                self.model = tiny_moss_model(num_layers=2)
                self.scan = scan_moss_modules(self.model, num_layers=2)
                network = self._network(algo)
                module = network.modules_by_path["layers.0.proj.q"]
                self.assertTrue(network.enable_fast_lora_forward(torch.bfloat16))
                module.eval()
                x = torch.randn(2, 4, int(module.lora_A["default"].in_features), dtype=torch.bfloat16)
                original = moss_peft_dora._compute_weight_norm
                with mock.patch.object(moss_peft_dora, "_compute_weight_norm", wraps=original) as spy:
                    module(x)
                    self.assertEqual(spy.call_count, 1)
                    module(x)
                    self.assertEqual(spy.call_count, 1)

                    with torch.no_grad():
                        module.lora_B["default"].weight.add_(0.01)
                    module(x)
                    self.assertEqual(spy.call_count, 2)

                    network.invalidate_runtime_cache()
                    self.assertNotIn(moss_peft_dora._CACHE_ATTR, module.__dict__)
                    module(x)
                    self.assertEqual(spy.call_count, 3)

                    network.apply_lora_dtype(torch.float32)
                    self.assertNotIn(moss_peft_dora._CACHE_ATTR, module.__dict__)
                    module(x)
                    self.assertEqual(spy.call_count, 4)

                    state = network.lora_state_dict()
                    network.load_lora_weights(state)
                    self.assertNotIn(moss_peft_dora._CACHE_ATTR, module.__dict__)
                    module(x)
                    self.assertEqual(spy.call_count, 5)

                network.invalidate_runtime_cache()
                self.assertNotIn(moss_peft_dora._CACHE_ATTR, module.__dict__)


if __name__ == "__main__":
    unittest.main()
