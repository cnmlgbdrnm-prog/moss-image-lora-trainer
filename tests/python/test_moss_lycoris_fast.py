"""NF4 LyCORIS LoCon/LoHa/LoKR/DyLoRA 快速 bypass 等价性与缩放契约测试。

被测对象：lib.moss_lycoris_fast 绑定的 bypass_forward / bypass_forward_diff。
覆盖边界：非单位 alpha/rank 缩放下 LoCon/LoHa/LoKR/DyLoRA 的输出和梯度与
LyCORIS 原始语义一致；dropout 训练态与评估态一致；LoKR 补齐 self.scale 后
与非 bypass 的非缩放权重语义一致；DyLoRA 子秩抽取保持单次 RNG 语义。
测试约束：CPU、微小 2 层模型；真实 NF4 前向由 1024² 冒烟与独立探针覆盖。
"""

import os
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib.moss_lora import create_moss_network
from lib.moss_support import scan_moss_modules
from moss_fakes import tiny_moss_model


class MossLycorisFastBypassTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)

    def _network(self, algo, *, rank=8, alpha=4, dropout=0.0):
        model = tiny_moss_model(num_layers=2)
        scan = scan_moss_modules(model, num_layers=2)
        args = {"algo": algo}
        network = create_moss_network(model, scan, {"rank": rank, "alpha": alpha, "dropout": dropout}, args, quant="nf4")
        with torch.no_grad():
            for parameter in network.trainable_parameters():
                parameter.normal_(std=0.02)
        return network, model

    def _reference(self, module, algo, x):
        base = module.org_forward(x)
        if algo == "locon":
            mid = module.lora_down(x)
            delta = module.lora_up(mid) * module.scalar * module.scale * module.multiplier
            return base + module.dropout(delta)
        if algo == "loha":
            weight = module.get_weight(module.shape)
            delta = module.op(x, weight * module.scalar * module.multiplier, **module.kw_dict)
            return base + module.drop(delta)
        if algo == "lokr":
            weight = module.get_weight(module.shape)
            delta = module.op(x, weight * module.scalar * module.multiplier, **module.kw_dict)
            return base + module.drop(delta)
        block_index = int(torch.randint(int(module.block_count), (), device="cpu").item())
        down, up, gamma = module.get_weight(block_index * int(module.block_size))
        active_rank = int(up.shape[1])
        down = down.view(active_rank, -1)
        up = up.view(module.shape[0], active_rank)
        delta = module.op(module.op(x, down, **module.kw_dict), up)
        return base + module.drop(delta * module.multiplier * gamma)

    def test_fast_bypass_matches_reference_with_nonunit_scale(self):
        for algo in ("locon", "loha", "lokr", "dylora"):
            for training, dropout in ((False, 0.0), (True, 0.0), (True, 0.1)):
                with self.subTest(algo=algo, training=training, dropout=dropout):
                    network, _ = self._network(algo, rank=8, alpha=4, dropout=dropout)
                    module = network.modules_by_path["layers.0.proj.q"]
                    module.train(training)
                    x = torch.randn(2, 3, int(module.shape[1]), dtype=torch.float32)
                    parameters = [p for p in module.parameters() if p.requires_grad]
                    torch.manual_seed(777)
                    module.zero_grad(set_to_none=True)
                    x_ref = x.clone().requires_grad_(True)
                    expected = self._reference(module, algo, x_ref)
                    expected.float().square().mean().backward()
                    expected_grads = [None if p.grad is None else p.grad.detach().clone() for p in parameters]
                    self.assertTrue(any(grad is not None for grad in expected_grads))
                    torch.manual_seed(777)
                    module.zero_grad(set_to_none=True)
                    x_actual = x.clone().requires_grad_(True)
                    actual = module.bypass_forward(x_actual, scale=module.multiplier)
                    actual.float().square().mean().backward()
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
                    for parameter, expected_grad in zip(parameters, expected_grads, strict=True):
                        if expected_grad is None:
                            self.assertIsNone(parameter.grad)
                            continue
                        self.assertIsNotNone(parameter.grad)
                        torch.testing.assert_close(parameter.grad, expected_grad, rtol=5e-3, atol=5e-4)

    def test_lokr_bypass_applies_module_scale(self):
        network, _ = self._network("lokr", rank=2, alpha=1, dropout=0.0)
        module = network.modules_by_path["layers.0.proj.q"]
        module.eval()
        self.assertAlmostEqual(float(module.scale), 0.5)
        x = torch.randn(2, 3, int(module.shape[1]), dtype=torch.float32)
        actual = module.bypass_forward(x, scale=module.multiplier)
        weight = module.get_weight(module.shape)
        expected = module.org_forward(x) + module.op(x, weight * module.scalar * module.multiplier, **module.kw_dict)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_fallback_preserves_rank_dropout_path(self):
        network, _ = self._network("loha", rank=8, alpha=4, dropout=0.0)
        module = network.modules_by_path["layers.0.proj.q"]
        module.rank_dropout = 0.5
        module.train()
        x = torch.randn(2, 3, int(module.shape[1]), dtype=torch.float32)
        torch.manual_seed(5)
        actual = module.bypass_forward(x, scale=module.multiplier)
        torch.manual_seed(5)
        expected = module.org_forward(x) + module.bypass_forward_diff(x, scale=module.multiplier)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    def test_dylora_diff_keeps_single_rng_draw(self):
        network, _ = self._network("dylora", rank=8, alpha=4, dropout=0.0)
        module = network.modules_by_path["layers.0.proj.q"]
        module.eval()
        x = torch.randn(2, 3, int(module.shape[1]), dtype=torch.float32)
        with mock.patch.object(torch, "randint", wraps=torch.randint) as randint_spy:
            torch.manual_seed(23)
            module.bypass_forward(x, scale=module.multiplier)
            self.assertEqual(randint_spy.call_count, 1)

    def test_nf4_dora_bypass_matches_bf16_with_nonunit_scale(self):
        for algo in ("loha", "lokr"):
            with self.subTest(algo=algo):
                torch.manual_seed(37)
                bf16_model = tiny_moss_model(num_layers=2).eval()
                bf16_scan = scan_moss_modules(bf16_model, num_layers=2)
                bf16_network = create_moss_network(bf16_model, bf16_scan, {"rank": 2, "alpha": 1}, {"algo": algo, "dora_wd": "true"}, quant="bf16")
                with torch.no_grad():
                    for parameter in bf16_network.trainable_parameters():
                        parameter.normal_(std=0.02)
                state = bf16_network.lora_state_dict()
                torch.manual_seed(37)
                nf4_model = tiny_moss_model(num_layers=2).eval()
                nf4_scan = scan_moss_modules(nf4_model, num_layers=2)
                nf4_network = create_moss_network(nf4_model, nf4_scan, {"rank": 2, "alpha": 1}, {"algo": algo, "dora_wd": "true"}, quant="nf4")
                nf4_network.load_lora_weights(state)
                module = nf4_network.modules_by_path["layers.0.proj.q"]
                reference_module = bf16_network.modules_by_path["layers.0.proj.q"]
                self.assertAlmostEqual(float(module.scale), 0.5)
                x = torch.randn(2, 3, int(module.shape[1]), dtype=torch.float32)
                expected = reference_module.forward(x)
                actual = module.bypass_forward(x, scale=module.multiplier)
                torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
