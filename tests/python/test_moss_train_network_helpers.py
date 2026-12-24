"""MOSS 训练入口辅助与预检契约测试 — 梯度范数裁剪、保存元数据与预检退出码。

被测对象：moss_train_network._compute_grad_norm_and_clip、_run_preflight、
_save_lora 与 _lora_metadata。
覆盖边界：GPU 侧单次总范数与 clip_grad_norm_ 参考实现一致；非有限梯度保持
原值并返回非有限范数；缺失梯度返回 0；预检错误返回退出码 1 且输出可诊断，
合法配置返回 0；dora_scale 保存保持 fp32；PEFT DoRA 元数据标注算法与量化口径。
测试约束：CPU、临时目录；不加载真实 MOSS 权重。
"""

import io
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from types import SimpleNamespace

import torch
from safetensors import safe_open

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

import moss_train_network as entry


class GradNormTest(unittest.TestCase):
    def test_compute_grad_norm_and_clip_matches_reference(self):
        for max_norm in (0.0, 2.5):
            with self.subTest(max_norm=max_norm):
                params = [torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(3))]
                grads = (torch.tensor([3.0, 0.0]), torch.tensor([0.0, 4.0, 0.0]))
                refs = [torch.nn.Parameter(torch.zeros(2)), torch.nn.Parameter(torch.zeros(3))]
                for param, ref, grad in zip(params, refs, grads, strict=True):
                    param.grad = grad.clone()
                    ref.grad = grad.clone()
                if max_norm > 0:
                    ref_norm = float(torch.nn.utils.clip_grad_norm_(refs, max_norm).item())
                else:
                    ref_grads = [ref.grad for ref in refs if isinstance(ref.grad, torch.Tensor)]
                    ref_norm = float(torch.nn.utils.get_total_norm(ref_grads).item())
                norm = entry._compute_grad_norm_and_clip(params, max_norm)
                self.assertAlmostEqual(norm, ref_norm, places=5)
                for param, ref in zip(params, refs, strict=True):
                    param_grad, ref_grad = param.grad, ref.grad
                    assert param_grad is not None and ref_grad is not None
                    self.assertTrue(torch.allclose(param_grad, ref_grad))

    def test_compute_grad_norm_and_clip_leaves_nonfinite_gradients_unchanged(self):
        for bad_value, check in ((float("nan"), torch.isnan), (float("inf"), torch.isposinf)):
            with self.subTest(bad_value=bad_value):
                param = torch.nn.Parameter(torch.zeros(2))
                param.grad = torch.tensor([bad_value, 1.0])
                norm = entry._compute_grad_norm_and_clip([param], 1.0)
                self.assertFalse(math.isfinite(norm))
                self.assertTrue(bool(check(param.grad[0])))
                self.assertEqual(float(param.grad[1]), 1.0)

    def test_compute_grad_norm_and_clip_handles_missing_gradients(self):
        param = torch.nn.Parameter(torch.zeros(2))
        self.assertEqual(entry._compute_grad_norm_and_clip([param], 1.0), 0.0)


class PreflightExitCodeTest(unittest.TestCase):
    def test_run_preflight_returns_1_when_diagnostics_contain_errors(self):
        config = {
            "model": {"moss_dit_path": "Z:/missing", "moss_text_encoder": "", "moss_vae": ""},
            "dataset": {"resolution": 512},
            "network": {"rank": 8},
            "training": {},
        }
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = entry._run_preflight(config)
        self.assertEqual(code, 1)
        self.assertIn("预检未通过", buffer.getvalue())

    def test_run_preflight_returns_0_on_valid_config(self):
        with tempfile.TemporaryDirectory() as root:
            dirs = {}
            for name in ("transformer", "text_encoder", "tokenizer", "vae"):
                path = os.path.join(root, name)
                os.makedirs(path)
                dirs[name] = path
                with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as handle:
                    handle.write("{}")
            with open(os.path.join(dirs["tokenizer"], "tokenizer_config.json"), "w", encoding="utf-8") as handle:
                handle.write("{}")
            config = {
                "model": {
                    "moss_dit_path": dirs["transformer"],
                    "moss_text_encoder": dirs["text_encoder"],
                    "moss_tokenizer": dirs["tokenizer"],
                    "moss_vae": dirs["vae"],
                    "moss_quant": "nf4",
                    "moss_text_encoder_quant": "nf4",
                },
                "dataset": {"resolution": 512},
                "network": {"rank": 8},
                "training": {},
            }
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = entry._run_preflight(config)
        self.assertEqual(code, 0)
        self.assertIn("预检完成", buffer.getvalue())


class LoraSaveMetadataTest(unittest.TestCase):
    def test_save_lora_keeps_dora_scale_in_fp32(self):
        with tempfile.TemporaryDirectory() as root:
            path = entry._save_lora(
                {"lora_unet_layers_0_proj_q.lora_down.weight": torch.zeros(2, 2), "lora_unet_layers_0_proj_q.dora_scale": torch.tensor([[1.5], [2.5]])},
                root,
                "demo_dora",
                {},
                "bf16",
            )
            with safe_open(path, framework="pt") as handle:
                scale = handle.get_tensor("lora_unet_layers_0_proj_q.dora_scale")
                self.assertEqual(scale.dtype, torch.float32)
                self.assertEqual(scale.shape, (2, 1))
                self.assertEqual(handle.get_tensor("lora_unet_layers_0_proj_q.lora_down.weight").dtype, torch.bfloat16)

    def test_metadata_marks_peft_dora_and_quant(self):
        network = SimpleNamespace(network_dim=8, network_alpha=4.0, include_root=False, dropout=0.05, backend="peft", algo="lora", dora=True)
        nf4 = entry._lora_metadata(network, {"network": {}, "model": {"moss_quant": "nf4"}}, 10, 2)
        self.assertEqual(nf4["ss_network_module"], "networks.lora")
        self.assertEqual(nf4["ss_network_args"], "moss_include_root=False dora_wd=true")
        self.assertIn("lora + DoRA", nf4["ss_training_comment"])
        self.assertIn("NF4 low-VRAM", nf4["ss_training_comment"])
        bf16 = entry._lora_metadata(network, {"network": {}, "model": {"moss_quant": "bf16"}}, 10, 2)
        self.assertIn("lora + DoRA", bf16["ss_training_comment"])
        self.assertNotIn("NF4 low-VRAM", bf16["ss_training_comment"])


if __name__ == "__main__":
    unittest.main()
