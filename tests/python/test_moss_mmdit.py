"""MOSS DiT 前向契约测试 — 形状、掩码、检查点与跳层。

被测对象：moss_mmdit.MOSSImageTransformer
覆盖边界：2 层微小模型（dim 64）；变长文本掩码必须与裁剪后文本等价；梯度
检查点在训练态与普通前向数值一致；冻结判定识别 LyCORIS 包装器中的可训练适配器；
skip_layers 确实跳过主 block；非法输入
报错而不是静默广播；可选 cuDNN / flash-attn / xformers 注意力后端的名称校验与数值接近 SDPA；
batched 与 sequential 在变长文本、checkpoint 和 fp32_residual 下数值等价；
batched 变长 flash 通过 varlen 索引仅计算有效 token 且无回退告警；block swap
配合 sequential 拒绝 batch>1；masked attention 遵循 cudnn/sdpa，flash/xformers 显式回退；
fp16 训练下文本块的归一化输出不得被 BF16 checkpoint 权重提升为 fp32；
AdaLN-RMSNorm 调制与 gated residual 融合在 eager/compiled 路径下保持原数值路径与回退契约。
测试约束：CPU、无真实权重；所有随机量固定种子，CUDA 用例在无卡时跳过。
"""

import os
import sys
import types
import unittest
import warnings
from unittest.mock import MagicMock, patch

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
        trimmed = self.model(hidden, torch.tensor([0.5]), context[:, :2], torch.ones(1, 2, dtype=torch.bool), return_dict=False)[0]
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
        checkpointed = self.model(checkpointed_input, torch.tensor([0.3, 0.6]), context, mask, return_dict=False)[0]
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
        skipped = self.model(hidden, torch.tensor([0.5]), context, mask, return_dict=False, skip_layers=[0])[0]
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
        swapped = self.model(hidden, torch.tensor([0.5]), context, mask, return_dict=False, skip_layers=[0])[0]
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
    """激活重算输入卸载：默认关闭、CPU no-op、CUDA 数值等价且确实走异步卸载上下文。"""

    def test_activation_offload_disabled_by_default(self):
        model = tiny_moss_model(num_layers=2)
        self.assertFalse(model.activation_offload, "激活卸载默认必须关闭")
        self.assertIsNone(model.enable_activation_offload(True, pin_memory=True))
        self.assertTrue(model.activation_offload)
        self.assertTrue(model.activation_offload_pin_memory)

    def test_offload_matches_checkpointed_grads_and_uses_save_on_cpu(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        from moss_mmdit import activation_offload_context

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
                assert model._activation_offload_manager is not None
                model._activation_offload_manager.threshold_bytes = 2000
                with patch("moss_mmdit.activation_offload_context", wraps=activation_offload_context) as spy:
                    out = model(x, timestep, context, mask, return_dict=False)[0]
                    out.sum().backward()
                spy.assert_called()
                self.assertEqual(spy.call_count, model.config.num_layers)
                stats = model._activation_offload_manager.stats()
                self.assertGreaterEqual(stats["packed_large"], 1)
                self.assertGreaterEqual(stats["prefetch_hits"], 1)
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


class FrozenPrefixCheckpointTest(unittest.TestCase):
    """冻结前缀在输入无梯度时跳过 checkpoint；需要梯度的层仍保留 checkpoint。"""

    def setUp(self):
        from moss_mmdit import configure_forward_mode, configure_fp16_fix

        configure_forward_mode("sequential")
        configure_fp16_fix("none")
        torch.manual_seed(29)

    def tearDown(self):
        from moss_mmdit import configure_forward_mode, configure_fp16_fix

        configure_forward_mode("sequential")
        configure_fp16_fix("none")

    @staticmethod
    def _inputs(batch=1, requires_grad=False):
        hidden = torch.randn(batch, 8, 4, 4)
        if requires_grad:
            hidden.requires_grad_(True)
        context = torch.randn(batch, 3, 32)
        mask = torch.ones(batch, 3, dtype=torch.bool)
        timestep = torch.tensor([0.5] if batch == 1 else [0.3, 0.6])
        return hidden, timestep, context, mask

    def test_frozen_prefix_skips_checkpoint_and_matches_plain(self):
        model = tiny_moss_model(num_layers=2).train()
        model.requires_grad_(False)
        for parameter in model.layers[1].parameters():
            parameter.requires_grad_(True)
        hidden, timestep, context, mask = self._inputs()

        model.disable_gradient_checkpointing()
        plain = model(hidden, timestep, context, mask, return_dict=False)[0]
        plain.square().mean().backward()
        plain_grads = [parameter.grad.detach().clone() for parameter in model.layers[1].parameters()]
        model.zero_grad(set_to_none=True)

        model.enable_gradient_checkpointing()
        model.enable_activation_offload(True, pin_memory=True)
        from moss_mmdit import activation_offload_context

        with patch("moss_mmdit.torch.utils.checkpoint.checkpoint", wraps=torch.utils.checkpoint.checkpoint) as checkpoint_spy:
            with patch("moss_mmdit.activation_offload_context", wraps=activation_offload_context) as offload_spy:
                out = model(hidden, timestep, context, mask, return_dict=False)[0]
                out.square().mean().backward()
        self.assertEqual(checkpoint_spy.call_count, 1)
        self.assertIs(checkpoint_spy.call_args.args[0], model.layers[1])
        self.assertEqual(offload_spy.call_count, 1)
        torch.testing.assert_close(out, plain, rtol=1e-5, atol=1e-5)
        for expected, parameter in zip(plain_grads, model.layers[1].parameters(), strict=True):
            torch.testing.assert_close(parameter.grad, expected, rtol=1e-5, atol=1e-5)

    def test_batched_frozen_prefix_skips_checkpoint(self):
        from moss_mmdit import configure_forward_mode

        configure_forward_mode("batched")
        model = tiny_moss_model(num_layers=2).train()
        model.requires_grad_(False)
        for parameter in model.layers[1].parameters():
            parameter.requires_grad_(True)
        hidden, timestep, context, mask = self._inputs(batch=2)

        model.disable_gradient_checkpointing()
        plain = model(hidden, timestep, context, mask, return_dict=False)[0]
        plain.square().mean().backward()
        plain_grads = [parameter.grad.detach().clone() for parameter in model.layers[1].parameters()]
        model.zero_grad(set_to_none=True)

        model.enable_gradient_checkpointing()
        with patch("moss_mmdit.torch.utils.checkpoint.checkpoint", wraps=torch.utils.checkpoint.checkpoint) as checkpoint_spy:
            out = model(hidden, timestep, context, mask, return_dict=False)[0]
            out.square().mean().backward()
        self.assertEqual(checkpoint_spy.call_count, 1)
        self.assertIs(checkpoint_spy.call_args.args[0], model.layers[1])
        torch.testing.assert_close(out, plain, rtol=1e-5, atol=1e-5)
        for expected, parameter in zip(plain_grads, model.layers[1].parameters(), strict=True):
            torch.testing.assert_close(parameter.grad, expected, rtol=1e-5, atol=1e-5)

    def test_lycoris_wrapper_trainable_adapter_is_not_frozen(self):
        from moss_mmdit import _layer_is_frozen

        layer = torch.nn.Linear(4, 4)
        layer.requires_grad_(False)
        self.assertTrue(_layer_is_frozen(layer))
        wrapper = torch.nn.Linear(4, 4)
        layer._lycoris_wrappers = [wrapper]
        self.assertFalse(_layer_is_frozen(layer))
        wrapper.requires_grad_(False)
        self.assertTrue(_layer_is_frozen(layer))

    def test_frozen_layer_with_grad_input_keeps_checkpoint(self):
        model = tiny_moss_model(num_layers=2).train()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        hidden, timestep, context, mask = self._inputs(requires_grad=True)

        model.disable_gradient_checkpointing()
        plain = model(hidden, timestep, context, mask, return_dict=False)[0]
        plain.square().mean().backward()
        plain_grad = hidden.grad.detach().clone()
        model.zero_grad(set_to_none=True)
        hidden.grad = None

        model.enable_gradient_checkpointing()
        with patch("moss_mmdit.torch.utils.checkpoint.checkpoint", wraps=torch.utils.checkpoint.checkpoint) as checkpoint_spy:
            out = model(hidden, timestep, context, mask, return_dict=False)[0]
            out.square().mean().backward()
        self.assertEqual(checkpoint_spy.call_count, model.config.num_layers)
        self.assertIsNotNone(hidden.grad)
        torch.testing.assert_close(out, plain, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(hidden.grad, plain_grad, rtol=1e-5, atol=1e-5)


class _FakeQuantLinear(torch.nn.Module):
    """模拟 bitsandbytes Linear4bit：按自身计算精度算，输出回到输入 dtype。"""

    def __init__(self, in_features: int, out_features: int, compute_dtype: torch.dtype):
        super().__init__()
        self.compute_dtype = compute_dtype
        self._dense = torch.nn.Parameter(torch.randn(out_features, in_features, dtype=compute_dtype), requires_grad=False)
        # _weight_dtype 先读 quant_state.dtype；打包权重本身是 uint8。
        self.weight = types.SimpleNamespace(dtype=torch.uint8, quant_state=types.SimpleNamespace(dtype=compute_dtype))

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


class MossForwardModeTest(unittest.TestCase):
    """前向模式契约：默认 sequential、batched 等价、swap 组合校验与 masked 后端路由。"""

    def tearDown(self):
        from moss_mmdit import configure_attention_backend, configure_forward_mode, configure_fp16_fix

        configure_forward_mode("sequential")
        configure_attention_backend("sdpa")
        configure_fp16_fix("none")

    def _variable_inputs(self):
        hidden = torch.randn(3, 8, 4, 4)
        timestep = torch.tensor([0.2, 0.5, 0.8])
        context = torch.randn(3, 5, 32)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool)
        return hidden, timestep, context, mask

    def test_configure_forward_mode_validates_and_normalizes(self):
        from moss_mmdit import configure_forward_mode

        self.assertEqual(configure_forward_mode("Batched"), "batched")
        self.assertEqual(configure_forward_mode("sequential"), "sequential")
        with self.assertRaises(ValueError):
            configure_forward_mode("parallel")

    def test_batched_matches_sequential_for_variable_text_lengths(self):
        from moss_mmdit import configure_forward_mode

        torch.manual_seed(11)
        model = tiny_moss_model(num_layers=2).eval()
        hidden, timestep, context, mask = self._variable_inputs()
        with torch.no_grad():
            configure_forward_mode("sequential")
            expected = model(hidden, timestep, context, mask, return_dict=False)[0]
            configure_forward_mode("batched")
            actual = model(hidden, timestep, context, mask, return_dict=False)[0]
        self.assertTrue(bool(torch.isfinite(actual).all()))
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_batched_checkpoint_and_fp32_residual_match_sequential(self):
        from moss_mmdit import configure_forward_mode, configure_fp16_fix

        torch.manual_seed(12)
        hidden, timestep, context, mask = self._variable_inputs()
        for fix in ("none", "fp32_residual"):
            with self.subTest(fp16_fix=fix):
                configure_fp16_fix(fix)
                model = tiny_moss_model(num_layers=2).train()
                model.enable_gradient_checkpointing()
                configure_forward_mode("sequential")
                seq_input = hidden.clone().requires_grad_(True)
                seq_output = model(seq_input, timestep, context, mask, return_dict=False)[0]
                seq_output.square().mean().backward()
                configure_forward_mode("batched")
                batch_input = hidden.clone().requires_grad_(True)
                batch_output = model(batch_input, timestep, context, mask, return_dict=False)[0]
                batch_output.square().mean().backward()
                torch.testing.assert_close(batch_output, seq_output, rtol=1e-5, atol=1e-5)
                self.assertIsNotNone(seq_input.grad)
                self.assertIsNotNone(batch_input.grad)
                torch.testing.assert_close(batch_input.grad, seq_input.grad, rtol=1e-5, atol=1e-5)

    def test_sequential_rejects_batch_with_block_swap(self):
        from moss_mmdit import configure_forward_mode

        model = tiny_moss_model(num_layers=4).eval()
        model.blocks_to_swap = 1
        hidden, timestep, context, mask = self._variable_inputs()
        configure_forward_mode("sequential")
        with self.assertRaisesRegex(ValueError, "batched"):
            model(hidden, timestep, context, mask, return_dict=False)

    def test_masked_cudnn_matches_sdpa_and_uses_cudnn_kernel(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        from torch.nn.attention import SDPBackend, sdpa_kernel

        from moss_mmdit import _attention, configure_attention_backend

        torch.manual_seed(13)
        batch, length, heads, head_dim = 2, 64, 24, 128
        q = torch.randn(batch, length, heads * head_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        rope = torch.randn(1, length, head_dim, device="cuda", dtype=torch.bfloat16)
        mask = torch.ones(batch, 1, 1, length, device="cuda", dtype=torch.bool)
        mask[1, :, :, 40:] = False
        configure_attention_backend("sdpa")
        expected = _attention(q, k, v, rope, heads, attn_mask=mask)
        configure_attention_backend("cudnn")
        with patch("moss_mmdit.sdpa_kernel", wraps=sdpa_kernel) as spy:
            actual = _attention(q, k, v, rope, heads, attn_mask=mask)
        self.assertIn(SDPBackend.CUDNN_ATTENTION, [call.args[0] for call in spy.call_args_list if call.args])
        self.assertTrue(bool(torch.isfinite(actual).all()))
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_masked_flash_and_xformers_fallback_to_sdpa_with_warning(self):
        from moss_mmdit import _attention

        torch.manual_seed(14)
        q = torch.randn(2, 16, 2 * 16)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        rope = torch.randn(1, 16, 16)
        mask = torch.ones(2, 1, 1, 16, dtype=torch.bool)
        mask[1, :, :, 8:] = False
        with patch("moss_mmdit._ATTENTION_BACKEND", "sdpa"):
            expected = _attention(q, k, v, rope, 2, attn_mask=mask)
        for backend, attr in (("flash", "_FLASH_ATTN_FUNC"), ("xformers", "_XFORMERS_MEMORY_EFFICIENT")):
            with self.subTest(backend=backend):
                sentinel = MagicMock(side_effect=AssertionError(f"{backend} 不应接收 padding mask"))
                with patch("moss_mmdit._ATTENTION_BACKEND", backend), patch(f"moss_mmdit.{attr}", sentinel), patch("moss_mmdit._MASK_FALLBACK_WARNED", set()):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        actual = _attention(q, k, v, rope, 2, attn_mask=mask)
                sentinel.assert_not_called()
                self.assertTrue(any("回退 sdpa" in str(item.message) for item in caught))
                torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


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


class CompiledOpsTest(unittest.TestCase):
    """局部 torch.compile 融合：结果接近 eager，失败项回退 eager。"""

    def tearDown(self):
        import moss_mmdit

        moss_mmdit.configure_compiled_ops(False)

    def test_rotate_eager_matches_expanded_reference_bitwise(self):
        import moss_mmdit

        for dtype in (torch.float32, torch.bfloat16):
            torch.manual_seed(5)
            x = torch.randn(1, 4, 2, 8, dtype=dtype)
            rope = torch.randn(1, 4, 8, dtype=dtype)
            sin, cos = rope.chunk(2, -1)
            sin_expanded = torch.cat((sin, sin), -1).unsqueeze(-2)
            cos_expanded = torch.cat((cos, cos), -1).unsqueeze(-2)
            a, b = x.chunk(2, -1)
            expected = x * cos_expanded + torch.cat((-b, a), -1) * sin_expanded
            actual = moss_mmdit._rotate_eager(x, rope)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_compiled_ops_match_eager_on_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        import moss_mmdit

        hidden = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn_like(hidden)
        rope = torch.randn(1, 4, 8, device="cuda", dtype=torch.bfloat16)
        x = torch.randn(1, 4, 2, 8, device="cuda", dtype=torch.bfloat16)
        norm = moss_mmdit._RMSNorm(64).cuda()
        norm_input = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16)
        moss_mmdit.configure_compiled_ops(True)
        torch.testing.assert_close(moss_mmdit._situ(hidden, gate), moss_mmdit._situ_eager(hidden, gate), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(moss_mmdit._rotate(x, rope), moss_mmdit._rotate_eager(x, rope), rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(norm(norm_input), moss_mmdit._rms_norm_eager(norm_input, norm.weight), rtol=2e-2, atol=2e-2)

    def test_block_fusion_compiled_matches_eager_on_cuda(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        import moss_mmdit

        torch.manual_seed(8)
        norm = moss_mmdit._RMSNorm(64).cuda()
        norm.weight.data = norm.weight.data.to(torch.bfloat16)
        x = torch.randn(1, 4, 64, device="cuda", dtype=torch.float32)
        scale = torch.randn(1, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        shift = torch.randn(1, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        delta = torch.randn(1, 4, 64, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn(1, 64, device="cuda", dtype=torch.bfloat16) * 0.1
        moss_mmdit.configure_compiled_ops(True)
        adaln = moss_mmdit._adaln_rmsnorm(norm, x, scale, shift, torch.bfloat16)
        adaln_eager = moss_mmdit._adaln_rmsnorm_eager(x, norm.weight, 1 + scale, shift, torch.bfloat16)
        torch.testing.assert_close(adaln, adaln_eager, rtol=1e-2, atol=1e-2)
        gated = moss_mmdit._gated_residual_add(x, delta, gate)
        gated_eager = moss_mmdit._gated_residual_add_eager(x, delta, gate)
        torch.testing.assert_close(gated, gated_eager, rtol=0, atol=0)

    def test_compile_failure_falls_back_to_eager(self):
        import moss_mmdit

        saved_ops = dict(moss_mmdit._COMPILED_OPS)
        saved_failed = set(moss_mmdit._COMPILED_OPS_FAILED)
        moss_mmdit._COMPILED_OPS.clear()
        moss_mmdit._COMPILED_OPS_FAILED.clear()
        hidden = torch.randn(2, 8)
        gate = torch.randn(2, 8)
        expected = moss_mmdit._situ_eager(hidden, gate)
        try:
            with patch.object(moss_mmdit.torch, "compile", side_effect=RuntimeError("compile unavailable")):
                moss_mmdit.configure_compiled_ops(True)
                actual = moss_mmdit._situ(hidden, gate)
            self.assertIn("situ", moss_mmdit._COMPILED_OPS_FAILED)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        finally:
            moss_mmdit._COMPILED_OPS.clear()
            moss_mmdit._COMPILED_OPS.update(saved_ops)
            moss_mmdit._COMPILED_OPS_FAILED.clear()
            moss_mmdit._COMPILED_OPS_FAILED.update(saved_failed)
            moss_mmdit.configure_compiled_ops(False)


class BlockFusionTest(unittest.TestCase):
    """AdaLN 与 gated residual 融合：eager 数值等价、hadamard 回退与编译失败回退。"""

    def tearDown(self):
        import moss_mmdit

        moss_mmdit.configure_compiled_ops(False)
        moss_mmdit.configure_fp16_fix("none")
        moss_mmdit.configure_residual_rotation("none")

    def test_eager_fusion_matches_unfused_formula(self):
        import moss_mmdit

        torch.manual_seed(11)
        moss_mmdit.configure_compiled_ops(False)
        cases = [
            (torch.float32, torch.bfloat16, torch.bfloat16, torch.bfloat16, "fp32_residual"),
            (torch.bfloat16, torch.bfloat16, torch.bfloat16, torch.bfloat16, "none"),
            (torch.float16, torch.float16, torch.float16, torch.float16, "none"),
            (torch.float32, torch.bfloat16, torch.float16, torch.float16, "fp32_residual"),
            (torch.float16, torch.bfloat16, torch.float16, torch.float16, "none"),
        ]
        for x_dtype, weight_dtype, mod_dtype, out_dtype, fix in cases:
            with self.subTest(x_dtype=x_dtype, weight_dtype=weight_dtype, out_dtype=out_dtype, fix=fix):
                moss_mmdit.configure_fp16_fix(fix)
                norm = moss_mmdit._RMSNorm(64)
                norm.weight.data = torch.randn(64).to(weight_dtype)
                x = torch.randn(1, 4, 64).to(x_dtype) * 0.25
                if fix == "fp32_residual":
                    x = x.float()
                scale = torch.randn(1, 64).to(mod_dtype) * 0.1
                shift = torch.randn(1, 64).to(mod_dtype) * 0.1
                expected = (moss_mmdit._rms_norm_input(norm, x) * (1 + scale[:, None]) + shift[:, None]).to(out_dtype)
                actual = moss_mmdit._adaln_rmsnorm(norm, x, scale, shift, out_dtype)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                delta = torch.randn(1, 4, 64).to(out_dtype) * 0.25
                gate = torch.randn(1, 64).to(mod_dtype) * 0.1
                expected_gated = moss_mmdit._add_rotated_delta(x, delta * gate[:, None])
                actual_gated = moss_mmdit._gated_residual_add(x, delta, gate)
                torch.testing.assert_close(actual_gated, expected_gated, rtol=0, atol=0)

    def test_rotation_fallback_matches_unfused_formula(self):
        import moss_mmdit

        torch.manual_seed(12)
        moss_mmdit.configure_compiled_ops(False)
        moss_mmdit.configure_fp16_fix("fp32_residual")
        moss_mmdit.configure_residual_rotation("hadamard")
        norm = moss_mmdit._RMSNorm(64)
        norm.weight.data = norm.weight.data.to(torch.bfloat16)
        x = torch.randn(1, 4, 64, dtype=torch.float32) * 0.25
        scale = torch.randn(1, 64, dtype=torch.bfloat16) * 0.1
        shift = torch.randn(1, 64, dtype=torch.bfloat16) * 0.1
        expected = (moss_mmdit._rms_norm_input(norm, x) * (1 + scale[:, None]) + shift[:, None]).to(torch.bfloat16)
        actual = moss_mmdit._adaln_rmsnorm(norm, x, scale, shift, torch.bfloat16)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        delta = torch.randn(1, 4, 64, dtype=torch.bfloat16) * 0.25
        gate = torch.randn(1, 64, dtype=torch.bfloat16) * 0.1
        expected_gated = moss_mmdit._add_rotated_delta(x, delta * gate[:, None])
        actual_gated = moss_mmdit._gated_residual_add(x, delta, gate)
        torch.testing.assert_close(actual_gated, expected_gated, rtol=0, atol=0)

    def test_block_forward_matches_unfused_reference(self):
        import moss_mmdit

        torch.manual_seed(13)
        moss_mmdit.configure_compiled_ops(False)
        moss_mmdit.configure_fp16_fix("fp32_residual")
        block = _make_fp16_main_block()
        x = torch.randn(1, 4, 16, dtype=torch.float16) * 0.25
        rope = torch.zeros(1, 4, 8, dtype=torch.float16)
        modulation = torch.randn(1, 6, 16, dtype=torch.float16) * 0.1

        def fake_attention(q, k, v, _rope_arg, _heads):
            return torch.zeros_like(v)

        with patch("moss_mmdit._attention", side_effect=fake_attention):
            with torch.no_grad():
                actual = block(x, rope, modulation)
        with patch("moss_mmdit._attention", side_effect=fake_attention):
            with torch.no_grad():
                reference_x = x.float()
                shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
                dtype = moss_mmdit._weight_dtype(block.proj["q"])
                y = moss_mmdit._rms_norm_input(block.norm1, reference_x) * (1 + scale_a[:, None]) + shift_a[:, None]
                y = y.to(dtype)
                q = block.q_norm(block.proj["q"](y).unflatten(-1, (block.heads, -1))).flatten(2)
                k = block.k_norm(block.proj["k"](y).unflatten(-1, (block.heads, -1))).flatten(2)
                v = block.proj["v"](y)
                attn_out = moss_mmdit._attention(q, k, v, rope, block.heads)
                reference_x = moss_mmdit._add_rotated_delta(reference_x, block.proj["o"](attn_out) * gate_a[:, None])
                y = moss_mmdit._rms_norm_input(block.norm2, reference_x) * (1 + scale_f[:, None]) + shift_f[:, None]
                hidden, gate = block.proj["ffn_up_gate"](y.to(dtype)).chunk(2, -1)
                reference = moss_mmdit._add_rotated_delta(reference_x, block.proj["ffn_down"](moss_mmdit._situ(hidden, gate)) * gate_f[:, None])
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_block_fusion_compile_options_and_failure_fallback(self):
        import moss_mmdit

        saved_ops = dict(moss_mmdit._COMPILED_OPS)
        saved_failed = set(moss_mmdit._COMPILED_OPS_FAILED)
        moss_mmdit._COMPILED_OPS.clear()
        moss_mmdit._COMPILED_OPS_FAILED.clear()
        torch.manual_seed(14)
        x = torch.randn(1, 4, 64) * 0.25
        delta = torch.randn(1, 4, 64) * 0.25
        gate = torch.randn(1, 64) * 0.1
        norm = moss_mmdit._RMSNorm(64)
        scale = torch.randn(1, 64) * 0.1
        shift = torch.randn(1, 64) * 0.1
        recorded = []

        def fake_compile(fn, **kwargs):
            recorded.append(kwargs)
            return fn

        try:
            with patch.object(moss_mmdit.torch, "compile", side_effect=fake_compile):
                moss_mmdit.configure_compiled_ops(True)
                gated = moss_mmdit._gated_residual_add(x, delta, gate)
                adaln = moss_mmdit._adaln_rmsnorm(norm, x, scale, shift, torch.float32)
            self.assertEqual(recorded[0]["options"], {"emulate_precision_casts": True})
            self.assertTrue(recorded[0]["dynamic"])
            self.assertNotIn("options", recorded[1])
            torch.testing.assert_close(gated, moss_mmdit._gated_residual_add_eager(x, delta, gate), rtol=0, atol=0)
            torch.testing.assert_close(adaln, moss_mmdit._adaln_rmsnorm_eager(x, norm.weight, 1 + scale, shift, torch.float32), rtol=0, atol=0)
            moss_mmdit._COMPILED_OPS.clear()
            moss_mmdit._COMPILED_OPS_FAILED.clear()

            class _StopRecomputationError(Exception):
                pass

            def raise_control_exception(*_args):
                raise _StopRecomputationError()

            with patch.object(moss_mmdit.torch, "compile", return_value=raise_control_exception):
                moss_mmdit.configure_compiled_ops(True)
                with self.assertRaises(_StopRecomputationError):
                    moss_mmdit._gated_residual_add(x, delta, gate)
            self.assertIn("gated_residual_add", moss_mmdit._COMPILED_OPS)
            self.assertNotIn("gated_residual_add", moss_mmdit._COMPILED_OPS_FAILED)
            moss_mmdit._COMPILED_OPS.clear()
            moss_mmdit._COMPILED_OPS_FAILED.clear()
            moss_mmdit.configure_compiled_ops(True)
            with patch.object(moss_mmdit.torch, "compile", side_effect=RuntimeError("compile unavailable")):
                gated_fallback = moss_mmdit._gated_residual_add(x, delta, gate)
                adaln_fallback = moss_mmdit._adaln_rmsnorm(norm, x, scale, shift, torch.float32)
            self.assertIn("gated_residual_add", moss_mmdit._COMPILED_OPS_FAILED)
            self.assertIn("adaln_rmsnorm:torch.float32", moss_mmdit._COMPILED_OPS_FAILED)
            torch.testing.assert_close(gated_fallback, moss_mmdit._gated_residual_add_eager(x, delta, gate), rtol=0, atol=0)
            torch.testing.assert_close(adaln_fallback, moss_mmdit._adaln_rmsnorm_eager(x, norm.weight, 1 + scale, shift, torch.float32), rtol=0, atol=0)
        finally:
            moss_mmdit._COMPILED_OPS.clear()
            moss_mmdit._COMPILED_OPS.update(saved_ops)
            moss_mmdit._COMPILED_OPS_FAILED.clear()
            moss_mmdit._COMPILED_OPS_FAILED.update(saved_failed)
            moss_mmdit.configure_compiled_ops(False)


class RoPECacheTest(unittest.TestCase):
    def test_rope_cache_reuses_matches_fresh_and_invalidates_on_apply(self):
        import moss_mmdit

        rope = moss_mmdit._RoPE(16, 10000.0)
        first = rope(4, 4, 3, torch.device("cpu"))
        second = rope(4, 4, 3, torch.device("cpu"))
        self.assertIs(first, second)
        fresh = moss_mmdit._RoPE(16, 10000.0)(4, 4, 3, torch.device("cpu"))
        torch.testing.assert_close(first, fresh, rtol=0, atol=0)
        other = rope(4, 4, 4, torch.device("cpu"))
        self.assertIsNot(other, first)
        batched = rope.forward_batch(4, 4, [2, 3], 4, torch.device("cpu"))
        self.assertIs(batched, rope.forward_batch(4, 4, [2, 3], 4, torch.device("cpu")))
        rope.to(torch.device("cpu"))
        self.assertIsNot(rope(4, 4, 3, torch.device("cpu")), first)
        torch.testing.assert_close(rope(4, 4, 3, torch.device("cpu")), fresh, rtol=0, atol=0)


class FlashVarlenAttentionTest(unittest.TestCase):
    """batched 变长 flash varlen：索引布局、padding 梯度、真卡等价与 checkpoint 兼容。"""

    def tearDown(self):
        from moss_mmdit import configure_attention_backend, configure_compiled_ops, configure_forward_mode, configure_fp16_fix

        configure_forward_mode("sequential")
        configure_attention_backend("sdpa")
        configure_fp16_fix("none")
        configure_compiled_ops(False)

    def test_build_varlen_spec_builds_text_and_full_indices(self):
        from moss_mmdit import _build_varlen_spec

        device = torch.device("cpu")
        cu, max_len, indices = _build_varlen_spec([3, 5], 5, device)
        self.assertEqual(cu.dtype, torch.int32)
        self.assertEqual(cu.tolist(), [0, 3, 8])
        self.assertEqual(max_len, 5)
        self.assertEqual(indices.dtype, torch.long)
        self.assertEqual(indices.tolist(), [0, 1, 2, 5, 6, 7, 8, 9])

        full_cu, full_max, full_indices = _build_varlen_spec([7, 9], 9, device)
        self.assertEqual(full_cu.tolist(), [0, 7, 16])
        self.assertEqual(full_max, 9)
        self.assertEqual(full_indices.tolist(), list(range(7)) + list(range(9, 18)))
        for bad in ([], [0, 2]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _build_varlen_spec(bad, 3, device)
        with self.assertRaises(ValueError):
            _build_varlen_spec([3, 3], 2, device)

    def test_attention_varlen_pads_output_and_keeps_gradients_on_valid_tokens(self):
        import moss_mmdit

        torch.manual_seed(21)
        batch, length, heads, head_dim = 2, 4, 2, 4
        q = torch.randn(batch, length, heads * head_dim, requires_grad=True)
        k = torch.randn_like(q, requires_grad=True)
        v = torch.randn_like(q, requires_grad=True)
        rope = torch.cat((torch.zeros(1, length, head_dim // 2), torch.ones(1, length, head_dim // 2)), dim=-1)
        cu, max_len, indices = moss_mmdit._build_varlen_spec([2, 3], length, torch.device("cpu"))
        seen = {}

        def fake_varlen(q_flat, k_flat, v_flat, cu_q, cu_k, max_q, max_k, dropout_p=0.0, causal=False):
            seen["shapes"] = (tuple(q_flat.shape), tuple(k_flat.shape), tuple(v_flat.shape))
            seen["max"] = (max_q, max_k, dropout_p, causal)
            self.assertEqual(cu_q.tolist(), [0, 2, 5])
            self.assertEqual(cu_k.tolist(), [0, 2, 5])
            return (q_flat + k_flat + v_flat) / 3.0

        with patch.object(moss_mmdit, "_FLASH_ATTN_VARLEN_FUNC", fake_varlen):
            out = moss_mmdit._attention(
                q, k, v, rope, heads, varlen_cu_seqlens=cu, varlen_max_seqlen=max_len, varlen_indices=indices
            )
        self.assertEqual(seen["shapes"], ((5, 2, 4), (5, 2, 4), (5, 2, 4)))
        self.assertEqual(seen["max"], (3, 3, 0.0, False))
        expected = torch.zeros_like(q)
        expected[0, :2] = (q.detach()[0, :2] + k.detach()[0, :2] + v.detach()[0, :2]) / 3.0
        expected[1, :3] = (q.detach()[1, :3] + k.detach()[1, :3] + v.detach()[1, :3]) / 3.0
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(out[0, 2:]).item(), 0)
        self.assertEqual(torch.count_nonzero(out[1, 3:]).item(), 0)
        out.sum().backward()
        self.assertEqual(torch.count_nonzero(q.grad[0, 2:]).item(), 0)
        self.assertEqual(torch.count_nonzero(v.grad[0, 2:]).item(), 0)
        self.assertEqual(torch.count_nonzero(q.grad[1, 3:]).item(), 0)
        self.assertTrue(bool(torch.isfinite(k.grad).all()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 不可用")
    def test_batched_flash_varlen_matches_sequential_on_cuda(self):
        import moss_mmdit

        try:
            import flash_attn  # noqa: F401
        except ImportError:
            self.skipTest("flash-attn 未安装")
        torch.manual_seed(22)
        model = tiny_moss_model(num_layers=2).to(device="cuda", dtype=torch.bfloat16).eval()
        hidden = torch.randn(3, 8, 4, 4, device="cuda", dtype=torch.bfloat16)
        timestep = torch.tensor([0.2, 0.5, 0.8], device="cuda")
        context = torch.randn(3, 5, 32, device="cuda", dtype=torch.bfloat16)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool, device="cuda")
        moss_mmdit.configure_compiled_ops(False)
        moss_mmdit.configure_attention_backend("flash")
        moss_mmdit.configure_forward_mode("sequential")
        with torch.no_grad():
            expected = model(hidden, timestep, context, mask, return_dict=False)[0]
        moss_mmdit.configure_forward_mode("batched")
        moss_mmdit._MASK_FALLBACK_WARNED.clear()
        with patch.object(moss_mmdit, "_FLASH_ATTN_VARLEN_FUNC", wraps=moss_mmdit._FLASH_ATTN_VARLEN_FUNC) as spy:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                actual = model(hidden, timestep, context, mask, return_dict=False)[0]
        self.assertGreater(spy.call_count, 0)
        self.assertFalse(any("回退 sdpa" in str(item.message) for item in caught))
        torch.testing.assert_close(actual, expected, rtol=3e-2, atol=3e-2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA 不可用")
    def test_batched_flash_varlen_checkpoint_fp32_residual_grad_matches_sequential(self):
        import moss_mmdit

        try:
            import flash_attn  # noqa: F401
        except ImportError:
            self.skipTest("flash-attn 未安装")
        torch.manual_seed(23)
        model = tiny_moss_model(num_layers=2).to(device="cuda", dtype=torch.bfloat16).train()
        model.enable_gradient_checkpointing()
        hidden = torch.randn(3, 8, 4, 4, device="cuda", dtype=torch.bfloat16)
        timestep = torch.tensor([0.2, 0.5, 0.8], device="cuda")
        context = torch.randn(3, 5, 32, device="cuda", dtype=torch.bfloat16)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool, device="cuda")
        moss_mmdit.configure_compiled_ops(False)
        moss_mmdit.configure_fp16_fix("fp32_residual")
        moss_mmdit.configure_attention_backend("flash")
        moss_mmdit.configure_forward_mode("sequential")
        seq_input = hidden.clone().requires_grad_(True)
        seq_output = model(seq_input, timestep, context, mask, return_dict=False)[0]
        seq_output.float().square().mean().backward()
        moss_mmdit.configure_forward_mode("batched")
        batch_input = hidden.clone().requires_grad_(True)
        batch_output = model(batch_input, timestep, context, mask, return_dict=False)[0]
        batch_output.float().square().mean().backward()
        torch.testing.assert_close(batch_output, seq_output, rtol=3e-2, atol=3e-2)
        self.assertTrue(bool(torch.isfinite(batch_input.grad).all()))
        torch.testing.assert_close(batch_input.grad, seq_input.grad, rtol=5e-2, atol=5e-2)


if __name__ == "__main__":
    unittest.main()
