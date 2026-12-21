"""MOSS 残差在线 Hadamard 旋转测试。

被测对象：lib.moss_residual_rotation 的 apply_residual_rotation / 维数校验，
以及 moss_mmdit.MOSSImageTransformer 的 configure_residual_rotation 接线。
覆盖边界：dim=2^k 与 dim=3×2^k 的正交往返、范数保持、dtype 保持、非法维数拒绝；
开关归一化与非法模式；微小模型在 sequential/batched、fp32_residual、梯度检查点、
skip_layers 下开启/关闭旋转的前向输出与输入梯度等价。
测试约束：纯 CPU 逻辑与微小模型，不使用真实权重或 CUDA。
"""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib.moss_residual_rotation import apply_residual_rotation, validate_residual_rotation_dim
from moss_fakes import tiny_moss_model
from moss_mmdit import MOSSImageTransformer, configure_attention_backend, configure_forward_mode, configure_fp16_fix, configure_residual_rotation


class ResidualRotationTransformTest(unittest.TestCase):
    def test_roundtrip_norm_and_dtype(self):
        torch.manual_seed(7)
        for dim in (64, 192, 3072):
            with self.subTest(dim=dim):
                x = torch.randn(2, 3, dim, dtype=torch.float64)
                rotated = apply_residual_rotation(x, inverse=False)
                restored = apply_residual_rotation(rotated, inverse=True)
                torch.testing.assert_close(restored, x, rtol=1e-11, atol=1e-10)
                torch.testing.assert_close(rotated.square().sum(-1), x.square().sum(-1), rtol=1e-11, atol=1e-10)
        bf16_x = torch.randn(1, 192).to(torch.bfloat16)
        bf16_y = apply_residual_rotation(bf16_x, inverse=False)
        self.assertEqual(bf16_y.dtype, torch.bfloat16)
        self.assertTrue(bool(torch.isfinite(bf16_y.float()).all()))

    def test_unsupported_dim_raises(self):
        for dim in (2, 64, 192, 3072):
            with self.subTest(valid_dim=dim):
                validate_residual_rotation_dim(dim)
        for dim in (0, 1, 80):
            with self.subTest(invalid_dim=dim):
                with self.assertRaises(ValueError):
                    validate_residual_rotation_dim(dim)
        with self.assertRaises(ValueError):
            apply_residual_rotation(torch.randn(1, 80))
        with self.assertRaises(TypeError):
            apply_residual_rotation(torch.zeros(1, 64, dtype=torch.long))

    def test_configure_residual_rotation_validates_and_normalizes(self):
        self.assertEqual(configure_residual_rotation(" Hadamard "), "hadamard")
        self.assertEqual(configure_residual_rotation("NONE"), "none")
        with self.assertRaises(ValueError):
            configure_residual_rotation("bad")


class ModelLevelResidualRotationTest(unittest.TestCase):
    def tearDown(self):
        configure_residual_rotation("none")
        configure_fp16_fix("none")
        configure_forward_mode("sequential")
        configure_attention_backend("sdpa")

    def _make_model(self, dim: int, *, layers: int = 1) -> MOSSImageTransformer:
        return MOSSImageTransformer(dim=dim, ffn_dim=128, num_heads=8, num_layers=layers, text_dim=32, freq_dim=8, latent_channels=8, rope_base=10000.0)

    def _inputs(self):
        hidden = torch.randn(2, 8, 4, 4)
        timestep = torch.tensor([0.25, 0.75])
        context = torch.randn(2, 3, 32)
        mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool)
        return hidden, timestep, context, mask

    def _run(
        self,
        model: MOSSImageTransformer,
        hidden: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        mask: torch.Tensor,
        *,
        rotation: str,
        fp16_fix: str = "none",
        forward_mode: str = "sequential",
        gradient_checkpointing: bool = False,
        skip_layers=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        configure_residual_rotation(rotation)
        configure_fp16_fix(fp16_fix)
        configure_forward_mode(forward_mode)
        configure_attention_backend("sdpa")
        model.train() if gradient_checkpointing else model.eval()
        if gradient_checkpointing:
            model.enable_gradient_checkpointing()
        else:
            model.disable_gradient_checkpointing()
        output = model(hidden, timestep, context, mask, return_dict=False, skip_layers=skip_layers)[0]
        output.float().square().sum().backward()
        grad = hidden.grad.detach().clone()
        return output.detach(), grad

    def test_model_forward_and_grad_match_sequential_and_batched(self):
        for dim in (64, 192):
            for forward_mode in ("sequential", "batched"):
                with self.subTest(dim=dim, forward_mode=forward_mode):
                    torch.manual_seed(101 + dim)
                    model = self._make_model(dim)
                    base_hidden, timestep, context, mask = self._inputs()
                    hidden_none = base_hidden.clone().requires_grad_(True)
                    output_none, grad_none = self._run(model, hidden_none, timestep, context, mask, rotation="none", forward_mode=forward_mode)
                    hidden_rot = base_hidden.clone().requires_grad_(True)
                    output_rot, grad_rot = self._run(model, hidden_rot, timestep, context, mask, rotation="hadamard", forward_mode=forward_mode)
                    torch.testing.assert_close(output_rot, output_none, rtol=2e-4, atol=2e-4)
                    torch.testing.assert_close(grad_rot, grad_none, rtol=3e-4, atol=3e-4)

    def test_model_equivalence_with_fp32_residual_and_checkpoint(self):
        torch.manual_seed(202)
        model = self._make_model(64)
        base_hidden, timestep, context, mask = self._inputs()
        hidden_none = base_hidden.clone().requires_grad_(True)
        output_none, grad_none = self._run(
            model, hidden_none, timestep, context, mask, rotation="none", fp16_fix="fp32_residual", forward_mode="batched", gradient_checkpointing=True
        )
        hidden_rot = base_hidden.clone().requires_grad_(True)
        output_rot, grad_rot = self._run(
            model, hidden_rot, timestep, context, mask, rotation="hadamard", fp16_fix="fp32_residual", forward_mode="batched", gradient_checkpointing=True
        )
        torch.testing.assert_close(output_rot, output_none, rtol=2e-4, atol=2e-4)
        torch.testing.assert_close(grad_rot, grad_none, rtol=3e-4, atol=3e-4)

    def test_skip_layers_with_rotation_is_equivalent(self):
        torch.manual_seed(303)
        model = tiny_moss_model(num_layers=2).eval()
        hidden, timestep, context, mask = self._inputs()
        with torch.no_grad():
            configure_residual_rotation("none")
            configure_fp16_fix("none")
            configure_forward_mode("sequential")
            baseline = model(hidden, timestep, context, mask, return_dict=False, skip_layers=[0])[0]
            configure_residual_rotation("hadamard")
            rotated = model(hidden, timestep, context, mask, return_dict=False, skip_layers=[0])[0]
        torch.testing.assert_close(rotated, baseline, rtol=2e-4, atol=2e-4)

    def test_rotation_changes_internal_residual_basis_without_changing_output(self):
        torch.manual_seed(404)
        model = tiny_moss_model(num_layers=2).eval()
        hidden, timestep, context, mask = self._inputs()
        hidden, timestep, context, mask = hidden[:1], timestep[:1], context[:1], mask[:1]
        captured: list[torch.Tensor] = []
        handle = model.layers[0].register_forward_hook(lambda _m, _i, output: captured.append(output.detach().clone()))
        try:
            with torch.no_grad():
                configure_residual_rotation("none")
                configure_fp16_fix("none")
                configure_forward_mode("sequential")
                baseline = model(hidden, timestep, context, mask, return_dict=False)[0]
                configure_residual_rotation("hadamard")
                rotated = model(hidden, timestep, context, mask, return_dict=False)[0]
        finally:
            handle.remove()
        self.assertEqual(len(captured), 2)
        torch.testing.assert_close(rotated, baseline, rtol=2e-4, atol=2e-4)
        self.assertFalse(torch.allclose(captured[0], captured[1]))
        torch.testing.assert_close(captured[0].square().sum(-1), captured[1].square().sum(-1), rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
