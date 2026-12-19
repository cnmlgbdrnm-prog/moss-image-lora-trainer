"""MOSS DiT 前向契约测试 — 形状、掩码、检查点与跳层。

被测对象：moss_mmdit.MOSSImageTransformer
覆盖边界：2 层微小模型（dim 64）；变长文本掩码必须与裁剪后文本等价；梯度
检查点在训练态与普通前向数值一致；skip_layers 确实跳过主 block；非法输入
报错而不是静默广播；可选 cuDNN / flash-attn / xformers 注意力后端的名称校验与数值接近 SDPA；
fp16 训练下文本块的归一化输出不得被 BF16 checkpoint 权重提升为 fp32。
测试约束：CPU、无 CUDA、无真实权重；所有随机量固定种子。
"""

import os
import sys
import types
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from moss_fakes import tiny_moss_model


class MossMmditTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)
        self.model = tiny_moss_model(num_layers=2).eval()

    def _inputs(self, batch=2, text_len=3):
        hidden = torch.randn(batch, 8, 4, 4)
        context = torch.randn(batch, text_len, 32)
        mask = torch.ones(batch, text_len, dtype=torch.bool)
        return hidden, context, mask

    def test_forward_shape_and_finiteness(self):
        hidden, context, mask = self._inputs()
        timestep = torch.tensor([0.25, 0.75])
        output = self.model(hidden, timestep, context, mask, return_dict=False)[0]
        self.assertEqual(tuple(output.shape), (2, 8, 4, 4))
        self.assertTrue(torch.isfinite(output).all())

    def test_padded_text_matches_trimmed_text(self):
        hidden, context, mask = self._inputs(batch=1, text_len=4)
        mask[0, 2:] = False
        padded = self.model(hidden, torch.tensor([0.5]), context, mask, return_dict=False)[0]
        trimmed = self.model(
            hidden, torch.tensor([0.5]), context[:, :2], torch.ones(1, 2, dtype=torch.bool),
            return_dict=False,
        )[0]
        torch.testing.assert_close(padded, trimmed, rtol=0, atol=0)

    def test_gradient_checkpointing_matches_plain_forward(self):
        hidden, context, mask = self._inputs()
        hidden = hidden.clone().requires_grad_(True)
        self.model.train()
        plain = self.model(hidden, torch.tensor([0.3, 0.6]), context, mask, return_dict=False)[0]
        plain.sum().backward()
        plain_grad = hidden.grad.detach().clone()

        checkpointed_input = hidden.detach().clone().requires_grad_(True)
        self.model.enable_gradient_checkpointing()
        checkpointed = self.model(
            checkpointed_input, torch.tensor([0.3, 0.6]), context, mask, return_dict=False
        )[0]
        checkpointed.sum().backward()
        torch.testing.assert_close(plain, checkpointed, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(plain_grad, checkpointed_input.grad, rtol=1e-5, atol=1e-5)

    def test_weight_dtype_prefers_quant_state_compute_dtype(self):
        from moss_mmdit import _weight_dtype

        class _FakeQuantWeight:
            dtype = torch.uint8
            quant_state = types.SimpleNamespace(dtype=torch.bfloat16)

        class _FakeModule:
            weight = _FakeQuantWeight()

        self.assertEqual(_weight_dtype(_FakeModule()), torch.bfloat16)

    def test_weight_dtype_falls_back_to_plain_weight_dtype(self):
        from moss_mmdit import _weight_dtype

        class _FakeModule:
            weight = types.SimpleNamespace(dtype=torch.float32)

        self.assertEqual(_weight_dtype(_FakeModule()), torch.float32)

    def test_skip_layers_changes_output(self):
        hidden, context, mask = self._inputs(batch=1)
        base = self.model(hidden, torch.tensor([0.5]), context, mask, return_dict=False)[0]
        skipped = self.model(
            hidden, torch.tensor([0.5]), context, mask, return_dict=False, skip_layers=[0]
        )[0]
        self.assertFalse(torch.allclose(base, skipped))

    def test_skip_layers_ignored_when_block_swap_active(self):
        class _Offloader:
            def __init__(self):
                self.waited: list[int] = []

            def wait_for_block(self, layer_index: int) -> None:
                self.waited.append(layer_index)

            def submit_move_blocks(self, layers, layer_index: int) -> None:
                pass

        hidden, context, mask = self._inputs(batch=1)
        base = self.model(hidden, torch.tensor([0.5]), context, mask, return_dict=False)[0]
        self.model.blocks_to_swap = 1
        self.model.offloader = _Offloader()
        swapped = self.model(
            hidden,
            torch.tensor([0.5]),
            context,
            mask,
            return_dict=False,
            skip_layers=[0],
        )[0]
        # swap 激活时跳层被禁用：每一层都必须经过 offloader 队列。
        self.assertEqual(self.model.offloader.waited, [0, 1])
        torch.testing.assert_close(base, swapped, rtol=0, atol=0)

    def test_invalid_hidden_shape_raises(self):
        context = torch.randn(1, 3, 32)
        mask = torch.ones(1, 3, dtype=torch.bool)
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 4, 4, 4), torch.tensor([0.5]), context, mask)

    def test_non_binary_mask_raises(self):
        hidden, context, mask = self._inputs(batch=1)
        mask = mask.float()
        mask[0, 0] = 2.0
        with self.assertRaises(ValueError):
            self.model(hidden, torch.tensor([0.5]), context, mask)

    def test_move_to_device_no_swap_is_plain_to(self):
        self.model.move_to_device_except_swap_blocks("cpu")
        self.assertEqual(next(self.model.parameters()).device.type, "cpu")

    def test_load_training_state_dict_rejects_prefix_mismatch(self):
        state = {"other.weight": torch.zeros(1)}
        with self.assertRaises(ValueError):
            self.model.load_training_state_dict(state, prefix="layers.")


class MossMmditOffloadTest(unittest.TestCase):
    """激活重算输入卸载：默认关闭、CPU no-op、CUDA 数值等价且确实走 save_on_cpu。"""

    def test_activation_offload_disabled_by_default(self):
        model = tiny_moss_model(num_layers=2)
        self.assertFalse(model.activation_offload, "激活卸载默认必须关闭")
        self.assertIsNone(model.enable_activation_offload(True, pin_memory=True))
        self.assertTrue(model.activation_offload)
        self.assertTrue(model.activation_offload_pin_memory)

    def test_offload_matches_checkpointed_grads_and_uses_save_on_cpu(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        torch.manual_seed(7)
        model = tiny_moss_model(num_layers=2).to("cuda").train()
        hidden = torch.randn(1, 8, 4, 4, device="cuda")
        context = torch.randn(1, 3, 32, device="cuda")
        mask = torch.ones(1, 3, dtype=torch.bool, device="cuda")
        timestep = torch.tensor([0.5], device="cuda")

        def run(offload: bool):
            x = hidden.detach().clone().requires_grad_(True)
            model.enable_gradient_checkpointing()
            model.enable_activation_offload(offload, pin_memory=True)
            if offload:
                with patch(
                    "moss_mmdit.torch.autograd.graph.save_on_cpu",
                    wraps=torch.autograd.graph.save_on_cpu,
                ) as spy:
                    out = model(x, timestep, context, mask, return_dict=False)[0]
                    out.sum().backward()
                spy.assert_called()
                self.assertEqual(spy.call_count, model.config.num_layers)
            else:
                out = model(x, timestep, context, mask, return_dict=False)[0]
                out.sum().backward()
            grad = x.grad
            if grad is None:
                self.fail("梯度必须流动到输入")
            return out.detach(), grad.detach()

        base_out, base_grad = run(False)
        offload_out, offload_grad = run(True)
        torch.testing.assert_close(base_out, offload_out, rtol=0, atol=0)
        torch.testing.assert_close(base_grad, offload_grad, rtol=1e-5, atol=1e-5)


class _FakeQuantLinear(torch.nn.Module):
    """模拟 bitsandbytes Linear4bit：按自身计算精度算，输出回到输入 dtype。"""

    def __init__(self, in_features: int, out_features: int, compute_dtype: torch.dtype):
        super().__init__()
        self.compute_dtype = compute_dtype
        self._dense = torch.nn.Parameter(
            torch.randn(out_features, in_features, dtype=compute_dtype), requires_grad=False
        )
        # _weight_dtype 先读 quant_state.dtype；打包权重本身是 uint8。
        self.weight = types.SimpleNamespace(
            dtype=torch.uint8,
            quant_state=types.SimpleNamespace(dtype=compute_dtype),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.linear(x.to(self.compute_dtype), self._dense).to(x.dtype)


def _make_fp16_text_block():
    """构造 fp16 计算的文本块：Linear 模拟 NF4 fp16，norm 权重保持 BF16。"""
    from moss_mmdit import _TextBlock

    block = _TextBlock(dim=16, ffn_dim=32, heads=2)
    for name in ("qkv", "proj", "ffn_gate", "ffn_up", "ffn_down"):
        linear = getattr(block, name)
        setattr(block, name, _FakeQuantLinear(linear.in_features, linear.out_features, torch.float16))
    # checkpoint 里的 RMSNorm 权重是 BF16，加载时不会跟随训练 dtype。
    for name in ("norm1", "norm2", "q_norm", "k_norm"):
        norm = getattr(block, name)
        norm.weight.data = norm.weight.data.to(torch.bfloat16)
    return block.eval()


def _make_fp16_main_block():
    """构造 fp16 计算的主 DiT block：proj ModuleDict 换模拟 NF4。"""
    from moss_mmdit import _Block

    block = _Block(dim=16, ffn_dim=32, heads=2)
    for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
        linear = block.proj[name]
        block.proj[name] = _FakeQuantLinear(linear.in_features, linear.out_features, torch.float16)
    for name in ("norm1", "norm2", "q_norm", "k_norm"):
        norm = getattr(block, name)
        norm.weight.data = norm.weight.data.to(torch.bfloat16)
    return block.eval()


class MossTextBlockDtypeTest(unittest.TestCase):
    """fp16 训练 + BF16 checkpoint 权重：文本块不得把激活提升成 fp32。"""

    def _block(self):
        return _make_fp16_text_block()

    def test_text_block_keeps_fp16_attention_and_output(self):
        block = self._block()
        seen = {}

        def fake_attention(q, k, v, rope, heads):
            seen["q"], seen["k"], seen["v"] = q.dtype, k.dtype, v.dtype
            return torch.zeros_like(v)

        x = torch.randn(1, 4, 16, dtype=torch.float16)
        rope = torch.zeros(1, 4, 8, dtype=torch.float16)
        with patch("moss_mmdit._attention", side_effect=fake_attention):
            with torch.no_grad():
                output = block(x, rope)

        self.assertEqual(seen["v"], torch.float16)
        self.assertEqual(output.dtype, torch.float16)


class MossFp16FixTest(unittest.TestCase):
    """fp32_residual：文本残差流保持 fp32，关闭时保留原 fp16 路径。"""

    def tearDown(self):
        from moss_mmdit import configure_fp16_fix

        configure_fp16_fix("none")

    def test_configure_fp16_fix_validates_and_normalizes(self):
        from moss_mmdit import configure_fp16_fix

        self.assertEqual(configure_fp16_fix("FP32_Residual"), "fp32_residual")
        self.assertEqual(configure_fp16_fix("none"), "none")
        with self.assertRaises(ValueError):
            configure_fp16_fix("online")

    def test_fp32_residual_keeps_text_residual_fp32(self):
        from moss_mmdit import configure_fp16_fix

        block = _make_fp16_text_block()
        x = torch.randn(1, 4, 16, dtype=torch.float16)
        rope = torch.zeros(1, 4, 8, dtype=torch.float16)

        def fake_attention(q, k, v, _rope_arg, _heads):
            return torch.zeros_like(v)

        with patch("moss_mmdit._attention", side_effect=fake_attention):
            configure_fp16_fix("none")
            with torch.no_grad():
                base = block(x, rope)
            configure_fp16_fix("fp32_residual")
            with torch.no_grad():
                fixed = block(x, rope)

        self.assertEqual(base.dtype, torch.float16)
        self.assertEqual(fixed.dtype, torch.float32)
        # 残差改精度只改变舍入路径，不改变数值量级。
        torch.testing.assert_close(fixed.to(torch.float16), base, rtol=2e-2, atol=2e-2)

    def test_fp32_residual_backward_is_finite(self):
        from moss_mmdit import configure_fp16_fix

        block = _make_fp16_text_block()
        x = torch.randn(1, 4, 16, dtype=torch.float16, requires_grad=True)
        rope = torch.zeros(1, 4, 8, dtype=torch.float16)

        def fake_attention(q, k, v, _rope_arg, _heads):
            return torch.zeros_like(v)

        configure_fp16_fix("fp32_residual")
        with patch("moss_mmdit._attention", side_effect=fake_attention):
            output = block(x, rope)
        output.float().sum().backward()

        grad = x.grad
        if grad is None:
            self.fail("梯度必须流动到输入")
        self.assertTrue(bool(torch.isfinite(grad).all()))

    def test_fp32_residual_keeps_main_block_residual_fp32(self):
        """主 DiT block 的残差流同样保持 fp32，且反向梯度有限。"""
        from moss_mmdit import configure_fp16_fix

        block = _make_fp16_main_block()
        x = torch.randn(1, 4, 16, dtype=torch.float16, requires_grad=True)
        rope = torch.zeros(1, 4, 8, dtype=torch.float16)
        modulation = torch.randn(1, 6, 16, dtype=torch.float16)

        def fake_attention(q, k, v, _rope_arg, _heads):
            return torch.zeros_like(v)

        with patch("moss_mmdit._attention", side_effect=fake_attention):
            configure_fp16_fix("none")
            with torch.no_grad():
                base = block(x, rope, modulation)
            configure_fp16_fix("fp32_residual")
            fixed = block(x, rope, modulation)

        self.assertEqual(base.dtype, torch.float16)
        self.assertEqual(fixed.dtype, torch.float32)
        fixed.float().sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(bool(torch.isfinite(x.grad).all()))


class MossAttentionBackendTest(unittest.TestCase):
    """注意力后端：未知名称报错、xformers 与 SDPA 数值接近、用后复位 SDPA。"""

    def tearDown(self):
        from moss_mmdit import configure_attention_backend

        configure_attention_backend("sdpa")

    def test_unknown_backend_rejected(self):
        from moss_mmdit import configure_attention_backend

        with self.assertRaises(ValueError):
            configure_attention_backend("math")

    def test_xformers_matches_sdpa(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        try:
            import xformers  # noqa: F401
        except ImportError:
            self.skipTest("xformers 未安装")
        from moss_mmdit import _attention, configure_attention_backend

        torch.manual_seed(5)
        batch, length, heads, head_dim = 1, 64, 24, 128
        q = torch.randn(batch, length, heads * head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        rope = torch.randn(1, length, head_dim, device="cuda", dtype=torch.bfloat16)

        configure_attention_backend("sdpa")
        base = _attention(q, k, v, rope, heads)
        configure_attention_backend("xformers")
        accelerated = _attention(q, k, v, rope, heads)
        self.assertTrue(bool(torch.isfinite(accelerated).all()))
        torch.testing.assert_close(base, accelerated, rtol=2e-2, atol=2e-2)

    def test_cudnn_matches_sdpa(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        from moss_mmdit import _attention, configure_attention_backend

        torch.manual_seed(6)
        batch, length, heads, head_dim = 1, 128, 24, 128
        q = torch.randn(batch, length, heads * head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        rope = torch.randn(1, length, head_dim, device="cuda", dtype=torch.bfloat16)

        configure_attention_backend("sdpa")
        base = _attention(q, k, v, rope, heads)
        configure_attention_backend("cudnn")
        accelerated = _attention(q, k, v, rope, heads)
        self.assertTrue(bool(torch.isfinite(accelerated).all()))
        torch.testing.assert_close(base, accelerated, rtol=2e-2, atol=2e-2)

    def test_flash_matches_sdpa(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            self.skipTest("flash-attn 未安装")
        from moss_mmdit import _attention, configure_attention_backend

        torch.manual_seed(7)
        batch, length, heads, head_dim = 1, 128, 24, 128
        q = torch.randn(batch, length, heads * head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        rope = torch.randn(1, length, head_dim, device="cuda", dtype=torch.bfloat16)

        configure_attention_backend("sdpa")
        base = _attention(q, k, v, rope, heads)
        configure_attention_backend("flash")
        accelerated = _attention(q, k, v, rope, heads)
        self.assertTrue(bool(torch.isfinite(accelerated).all()))
        torch.testing.assert_close(base, accelerated, rtol=2e-2, atol=2e-2)

    def test_flash_missing_backend_rejected(self):
        from moss_mmdit import configure_attention_backend

        with patch.dict(sys.modules, {"flash_attn": None}):
            with self.assertRaises(RuntimeError):
                configure_attention_backend("flash")


if __name__ == "__main__":
    unittest.main()
