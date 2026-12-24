"""MOSS LoRA 契约测试 — PEFT 注入、恒等初值、保存/恢复与参数组。

被测对象：lib.moss_lora
覆盖边界：默认只注入 12 个 block 目标；include_root 注入 29 个；lora_B 为零
时输出与底模完全一致；非零后输出改变；kohya 键名与 [rank,in]/[out,rank]
形状可往返；标准格式与旧格式恢复行为一致，导出 alpha 保持推理缩放；
缺键与非法 multiplier 报错；NF4 场景 apply_lora_dtype 只改 LoRA；
分层规格下锁定层不注入/不导出、逐层 rank/alpha 同时作用于 PEFT 缩放与
导出，优化器按倍率拆组；快速 LoRA 前向保持 fp32 主权重，addmm 融合尾部在
输出、梯度、dropout、multiplier 与 base bias 下对齐 autocast 参考并支持回退；
LyCORIS 后端同样跳过锁定层并按倍率拆组，且拒绝逐层 rank/alpha 覆盖；
NF4 下 LyCORIS 注入显式启用 bypass 并保持可前向/反传，DyLoRA 修正子秩视图、缩放与 dropout；
LoRA/LoCon + DoRA 走 PEFT 原生 use_dora（支持 NF4），导出 fp32 dora_scale、恒等初值、
可前向/反传、快速前向融合 addmm 且恢复校验拒绝缺键与错形状；LoHa/LoKR + DoRA 在
NF4 bypass 下修正 dora_scale 初始化、恢复被 LyCORIS 迁到 CPU 的 quant_state 并输出对齐 BF16 非 bypass 参考；续训按参数组名恢复 lr 并保留调度进度，未知组名显式报错；
优化器兼容性预检枚举 42 槽，Rank 广播与部分复制被拒绝，旧 Plateau 基准缺失明确兼容。
测试约束：CPU、微小 2 层模型；bitsandbytes 不可用时跳过 PagedAdamW8bit 续训用例。
"""

import os
import copy
import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn
from torch.optim.optimizer import register_optimizer_step_pre_hook

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib.moss_lora import MossLoraNetwork, create_moss_network, log_moss_lora_scan, sync_resume_lr
from lib.moss_lycoris_dora import restore_quant_state_device
from lib.moss_support import MOSS_ROOT_TARGETS, MossLayeredSpec, MossSupportError, scan_moss_modules, moss_preflight_diagnostics
from lib.optimizer import create_scheduler
from moss_fakes import tiny_moss_model


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except ImportError:
        return False


# PagedAdamW8bit 用例通过 patch bitsandbytes 构造器来隔离 GPU 依赖；CI 的 CPU
# 环境不安装 bitsandbytes，patch 会先导入模块并直接报 ModuleNotFoundError，故缺
# 依赖时跳过，保持本套件「不依赖 bitsandbytes」的契约。
requires_bitsandbytes = unittest.skipUnless(_has_module("bitsandbytes"), "bitsandbytes 不可用，跳过")


def _forward(model, hidden, context, mask):
    return model(hidden, torch.tensor([0.4]), context, mask, return_dict=False)[0]


def _lora_pair(module):
    """返回 PEFT 注入后的 (lora_A, lora_B) 权重。"""
    return module.lora_A["default"].weight, module.lora_B["default"].weight


class MossLoraTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = tiny_moss_model(num_layers=2).eval()
        self.scan = scan_moss_modules(self.model, num_layers=2)
        self.hidden = torch.randn(1, 8, 4, 4)
        self.context = torch.randn(1, 3, 32)
        self.mask = torch.ones(1, 3, dtype=torch.bool)

    def test_default_injection_count(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        self.assertEqual(len(network.modules_by_path), 12)
        self.assertEqual(len(list(network.trainable_parameters())), 24)

    def test_include_root_injection_count(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, include_root=True)
        self.assertEqual(len(network.modules_by_path), 12 + len(MOSS_ROOT_TARGETS))

    def test_zero_up_is_identity(self):
        before = _forward(self.model, self.hidden, self.context, self.mask)
        MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        after = _forward(self.model, self.hidden, self.context, self.mask)
        torch.testing.assert_close(before, after, rtol=1e-6, atol=1e-6)

    def test_nonzero_up_changes_output(self):
        before = _forward(self.model, self.hidden, self.context, self.mask)
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        for module in network.modules_by_path.values():
            nn.init.ones_(module.lora_B["default"].weight)
        after = _forward(self.model, self.hidden, self.context, self.mask)
        self.assertFalse(torch.allclose(before, after))

    def test_state_dict_roundtrip(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        for module in network.modules_by_path.values():
            nn.init.normal_(module.lora_B["default"].weight, mean=0.0, std=0.02)
        state = network.lora_state_dict()
        self.assertIn("lora_unet_layers_0_proj_q.lora_down.weight", set(state))
        self.assertEqual(len(state), 36)

        fresh_model = tiny_moss_model(num_layers=2).eval()
        fresh_scan = scan_moss_modules(fresh_model, num_layers=2)
        fresh = MossLoraNetwork(fresh_model, fresh_scan, network_dim=4, network_alpha=4)
        loaded = fresh.load_lora_weights(state)
        self.assertEqual(len(loaded), 12)
        for path, module in fresh.modules_by_path.items():
            _, fresh_up = _lora_pair(module)
            _, original_up = _lora_pair(network.modules_by_path[path])
            torch.testing.assert_close(fresh_up, original_up, rtol=0, atol=0)

    def test_full_resume_validates_alpha_and_exact_layer_set_before_loading(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        state = network.lora_state_dict()
        network.validate_full_resume(state)
        key = "lora_unet_layers_1_proj_q.alpha"
        for replacement in (torch.tensor(2.0), torch.tensor(float("nan")), None):
            with self.subTest(replacement=replacement):
                broken = dict(state)
                if replacement is None:
                    del broken[key]
                else:
                    broken[key] = replacement
                with self.assertRaisesRegex(MossSupportError, "alpha"):
                    network.validate_full_resume(broken)
        extra = dict(state)
        extra["lora_unet_layers_42_proj_q.lora_down.weight"] = torch.ones(1)
        with self.assertRaisesRegex(MossSupportError, "键集合"):
            network.validate_full_resume(extra)

    def test_kohya_shapes_match_down_up_convention(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        state = network.lora_state_dict()
        down = state["lora_unet_layers_0_proj_q.lora_down.weight"]
        up = state["lora_unet_layers_0_proj_q.lora_up.weight"]
        self.assertEqual(tuple(down.shape), (4, 64))
        self.assertEqual(tuple(up.shape), (64, 4))

    def test_export_reconstructs_each_adapter_with_kohya_alpha(self):
        """独立按 ComfyUI 的 up @ down * alpha/rank 还原全部 block/root 层。"""
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=2, include_root=True)
        for module in network.modules_by_path.values():
            nn.init.normal_(module.lora_B["default"].weight, std=0.02)
        self.model.eval()
        state = network.lora_state_dict()
        consumed = set()
        for path, module in network.modules_by_path.items():
            with self.subTest(path=path):
                base = "lora_unet_" + path.replace(".", "_")
                down_key, up_key, alpha_key = (base + ".lora_down.weight", base + ".lora_up.weight", base + ".alpha")
                down, up, alpha = state[down_key], state[up_key], state[alpha_key]
                self.assertEqual(alpha.item(), 2)
                x = torch.randn(2, down.shape[1])
                delta = torch.nn.functional.linear(x, up @ down) * (alpha / down.shape[0])
                torch.testing.assert_close(module(x), module.base_layer(x) + delta, rtol=1e-5, atol=1e-6)
                consumed.update((down_key, up_key, alpha_key))
        self.assertEqual(consumed, set(state))

    def test_standard_and_legacy_checkpoints_restore_identical_outputs(self):
        torch.manual_seed(31)
        original_model = tiny_moss_model(num_layers=2).eval()
        original = MossLoraNetwork(original_model, scan_moss_modules(original_model, num_layers=2), network_dim=4, network_alpha=2, include_root=True)
        for module in original.modules_by_path.values():
            nn.init.normal_(module.lora_B["default"].weight, std=0.02)
        state = original.lora_state_dict()
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                checkpoint = (
                    {
                        key.replace(".lora_down.weight", "_lora_down.weight").replace(".lora_up.weight", "_lora_up.weight"): value
                        for key, value in state.items()
                        if not key.endswith(".alpha")
                    }
                    if legacy
                    else state
                )
                torch.manual_seed(31)
                model = tiny_moss_model(num_layers=2).eval()
                network = MossLoraNetwork(model, scan_moss_modules(model, num_layers=2), network_dim=4, network_alpha=2, include_root=True)
                network.load_lora_weights(checkpoint)
                torch.testing.assert_close(
                    _forward(original_model, self.hidden, self.context, self.mask), _forward(model, self.hidden, self.context, self.mask), rtol=0, atol=0
                )

    def test_incomplete_standard_pair_does_not_fall_back_to_legacy(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        base = "lora_unet_layers_0_proj_q"
        for missing in ("down", "up"):
            with self.subTest(missing=missing):
                state = network.lora_state_dict()
                state[base + "_lora_down.weight"] = state[base + ".lora_down.weight"]
                state[base + "_lora_up.weight"] = state[base + ".lora_up.weight"]
                del state[base + f".lora_{missing}.weight"]
                with self.assertRaisesRegex(MossSupportError, "缺少键"):
                    network.load_lora_weights(state)

    def test_missing_key_raises(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        with self.assertRaises(ValueError):
            network.load_lora_weights({})

    def test_invalid_multiplier_raises(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        with self.assertRaises(ValueError):
            network.load_lora_weights(network.lora_state_dict(), multiplier=0.0)

    def test_optimizer_groups(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        groups = network.prepare_optimizer_params(1e-3)
        self.assertEqual([group["group_name"] for group in groups], ["blocks"])
        self.assertEqual(groups[0]["lr"], 1e-3)

        root_model = tiny_moss_model(num_layers=2).eval()
        root_scan = scan_moss_modules(root_model, num_layers=2)
        root_network = MossLoraNetwork(root_model, root_scan, network_dim=4, network_alpha=4, include_root=True)
        root_groups = root_network.prepare_optimizer_params(2e-3)
        self.assertEqual([group["group_name"] for group in root_groups], ["blocks", "root"])

    def test_apply_lora_dtype_keeps_base_dtype(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        network.apply_lora_dtype(torch.bfloat16)
        for module in network.modules_by_path.values():
            down, up = _lora_pair(module)
            self.assertEqual(down.dtype, torch.bfloat16)
            self.assertEqual(up.dtype, torch.bfloat16)
            self.assertEqual(module.base_layer.weight.dtype, torch.float32)

    def test_fast_lora_forward_keeps_fp32_master_weights(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        for target in network.modules_by_path.values():
            nn.init.normal_(target.lora_B["default"].weight, std=0.02)
        module = network.modules_by_path["layers.0.proj.q"]
        module.base_layer.to(torch.bfloat16)
        down, up = _lora_pair(module)
        x = torch.randn(4, down.shape[1], dtype=torch.bfloat16, requires_grad=True)
        reference = module(x)
        reference.square().mean().backward()
        reference_grads = (down.grad.detach().clone(), up.grad.detach().clone())
        down.grad = None
        up.grad = None
        x.grad = None

        self.assertTrue(network.enable_fast_lora_forward(torch.bfloat16))
        self.assertTrue(network.enable_fast_lora_forward(torch.bfloat16))
        self.assertFalse(network.enable_fast_lora_forward(torch.float32))
        actual = module(x)
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(actual, reference, rtol=2e-2, atol=2e-2)
        actual.square().mean().backward()
        self.assertEqual(down.dtype, torch.float32)
        self.assertEqual(up.dtype, torch.float32)
        self.assertIsNotNone(down.grad)
        self.assertIsNotNone(up.grad)
        assert down.grad is not None and up.grad is not None
        self.assertEqual(down.grad.dtype, torch.float32)
        self.assertEqual(up.grad.dtype, torch.float32)
        torch.testing.assert_close(down.grad, reference_grads[0], rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(up.grad, reference_grads[1], rtol=5e-2, atol=5e-2)

    def test_fast_lora_forward_disables_peft_input_cast(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        module = network.modules_by_path["layers.0.proj.q"]
        had_cast_flag = hasattr(module, "cast_input_dtype_enabled")
        self.assertTrue(network.enable_fast_lora_forward(torch.bfloat16))
        if had_cast_flag:
            self.assertFalse(module.cast_input_dtype_enabled)
        for target in network.modules_by_path.values():
            self.assertTrue(getattr(target, "_moss_fast_lora_forward", False))

    def test_fast_lora_forward_fuses_tail_with_addmm(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        module = network.modules_by_path["layers.0.proj.q"]
        for target in network.modules_by_path.values():
            nn.init.normal_(target.lora_B["default"].weight, std=0.02)
        module.base_layer.to(torch.bfloat16)
        original_forward = module.forward
        down, up = _lora_pair(module)
        self.assertTrue(network.enable_fast_lora_forward(torch.bfloat16))

        def run_fused(x):
            module.zero_grad(set_to_none=True)
            with mock.patch.object(torch, "addmm", wraps=torch.addmm) as addmm_spy:
                actual = module(x)
            addmm_spy.assert_called_once()
            actual.square().mean().backward()
            grads = (down.grad.detach().clone(), up.grad.detach().clone())
            self.assertEqual(down.grad.dtype, torch.float32)
            self.assertEqual(up.grad.dtype, torch.float32)
            return actual.detach().clone(), grads, addmm_spy.call_args

        def run_reference(x):
            module.zero_grad(set_to_none=True)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                expected = original_forward(x)
            expected.square().mean().backward()
            grads = (down.grad.detach().clone(), up.grad.detach().clone())
            return expected.detach().clone(), grads

        x = torch.randn(4, down.shape[1], dtype=torch.bfloat16, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        expected, expected_grads = run_reference(x_ref)
        actual, actual_grads, call = run_fused(x)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(call.kwargs["alpha"], module.scaling["default"])
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(actual_grads[0], expected_grads[0], rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(actual_grads[1], expected_grads[1], rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(x.grad, x_ref.grad, rtol=5e-2, atol=5e-2)

        network.set_multiplier(2.5)
        x = torch.randn(4, down.shape[1], dtype=torch.bfloat16, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        expected, expected_grads = run_reference(x_ref)
        actual, actual_grads, call = run_fused(x)
        self.assertEqual(call.kwargs["alpha"], 2.5)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(actual_grads[1], expected_grads[1], rtol=5e-2, atol=5e-2)

    def test_fast_lora_forward_fused_matches_dropout_reference(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=2, dropout=0.25)
        module = network.modules_by_path["layers.0.proj.q"]
        nn.init.normal_(module.lora_B["default"].weight, std=0.02)
        module.base_layer.to(torch.bfloat16)
        original_forward = module.forward
        down, up = _lora_pair(module)
        module.train()
        self.assertTrue(network.enable_fast_lora_forward(torch.bfloat16))
        x = torch.randn(4, down.shape[1], dtype=torch.bfloat16, requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        torch.manual_seed(1234)
        module.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected = original_forward(x_ref)
        expected.square().mean().backward()
        expected_grads = (down.grad.detach().clone(), up.grad.detach().clone())
        torch.manual_seed(1234)
        module.zero_grad(set_to_none=True)
        actual = module(x)
        actual.square().mean().backward()
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(down.grad, expected_grads[0], rtol=5e-2, atol=5e-2)
        torch.testing.assert_close(up.grad, expected_grads[1], rtol=5e-2, atol=5e-2)

    def test_fast_lora_forward_fused_preserves_base_bias(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, include_root=True)
        module = next(target for target in network.modules_by_path.values() if target.base_layer.bias is not None)
        nn.init.normal_(module.lora_B["default"].weight, std=0.02)
        original_forward = module.forward
        self.assertTrue(network.enable_fast_lora_forward(torch.bfloat16))
        x = torch.randn(3, module.lora_A["default"].in_features, dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected = original_forward(x)
        with mock.patch.object(torch, "addmm", wraps=torch.addmm) as addmm_spy:
            actual = module(x)
        addmm_spy.assert_called_once()
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_fast_lora_forward_falls_back_for_unsupported_lora_bias(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        module = network.modules_by_path["layers.0.proj.q"]
        nn.init.normal_(module.lora_B["default"].weight, std=0.02)
        module.base_layer.to(torch.bfloat16)
        lora_a = module.lora_A["default"]
        lora_a.bias = nn.Parameter(torch.zeros(lora_a.out_features, dtype=torch.float32))
        original_forward = module.forward
        self.assertTrue(network.enable_fast_lora_forward(torch.bfloat16))
        x = torch.randn(4, lora_a.in_features, dtype=torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected = original_forward(x)
        with mock.patch.object(torch, "addmm", wraps=torch.addmm) as addmm_spy:
            actual = module(x)
        addmm_spy.assert_not_called()
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)

    def test_log_scan_prints_summary(self):
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4)
        log_moss_lora_scan(network)


class MossLycorisBackendTest(unittest.TestCase):
    """LoRA 族算法：工厂路由、恒等初值、保存/恢复与参数组。"""

    def setUp(self):
        torch.manual_seed(11)
        self.hidden = torch.randn(1, 8, 4, 4)
        self.context = torch.randn(1, 3, 32)
        self.mask = torch.ones(1, 3, dtype=torch.bool)

    def _model_and_scan(self):
        model = tiny_moss_model(num_layers=2).eval()
        return model, scan_moss_modules(model, num_layers=2)

    def _build(self, algo, dora=False, quant="bf16", rank=4, block_size=None):
        model, scan = self._model_and_scan()
        args = {"algo": algo, "dora_wd": "true" if dora else "false"}
        if block_size is not None:
            args["block_size"] = str(block_size)
        network = create_moss_network(model, scan, {"rank": rank, "alpha": rank}, args, quant=quant)
        return model, network

    def test_factory_routes_plain_lora_to_peft(self):
        _, network = self._build("lora")
        self.assertEqual(network.backend, "peft")
        self.assertEqual(network.algo, "lora")
        self.assertFalse(network.dora)

    def test_factory_routes_lora_family_to_lycoris(self):
        cases = [("locon", False), ("loha", False), ("lokr", False), ("dylora", False), ("loha", True), ("lokr", True)]
        for algo, dora in cases:
            with self.subTest(algo=algo, dora=dora):
                _, network = self._build(algo, dora=dora)
                self.assertEqual(network.backend, "lycoris")
                self.assertEqual(network.algo, algo)
                self.assertEqual(network.dora, dora)
                self.assertEqual(len(network.modules_by_path), 12)

    def test_factory_routes_lora_locon_dora_to_peft(self):
        for algo in ("lora", "locon"):
            for quant in ("bf16", "nf4"):
                with self.subTest(algo=algo, quant=quant):
                    _, network = self._build(algo, dora=True, quant=quant)
                    self.assertEqual(network.backend, "peft")
                    self.assertEqual(network.algo, algo)
                    self.assertTrue(network.dora)
                    self.assertEqual(len(network.modules_by_path), 12)
                    self.assertEqual(len(list(network.trainable_parameters())), 36)
                    module = network.modules_by_path["layers.0.proj.q"]
                    self.assertIn("default", module.lora_variant)
                    self.assertIn("default", module.lora_magnitude_vector)

    def test_zero_delta_is_identity(self):
        for algo in ("locon", "loha", "lokr", "dylora"):
            with self.subTest(algo=algo):
                model, _ = self._model_and_scan()
                before = _forward(model, self.hidden, self.context, self.mask)
                self._build_model(model, algo)
                after = _forward(model, self.hidden, self.context, self.mask)
                torch.testing.assert_close(before, after, rtol=1e-6, atol=1e-6)
        for algo in ("lora", "locon"):
            with self.subTest(algo=algo, dora=True):
                model, _ = self._model_and_scan()
                before = _forward(model, self.hidden, self.context, self.mask)
                self._build_model(model, algo, dora=True)
                after = _forward(model, self.hidden, self.context, self.mask)
                torch.testing.assert_close(before, after, rtol=1e-6, atol=1e-6)

    def test_peft_dora_forward_backward_and_parameter_updates(self):
        for algo in ("lora", "locon"):
            for quant in ("bf16", "nf4"):
                with self.subTest(algo=algo, quant=quant):
                    torch.manual_seed(13)
                    model, network = self._build(algo, dora=True, quant=quant)
                    before = _forward(model, self.hidden, self.context, self.mask)
                    with torch.no_grad():
                        for parameter in network.trainable_parameters():
                            parameter.add_(0.05)
                    after = _forward(model, self.hidden, self.context, self.mask)
                    self.assertFalse(torch.allclose(before, after))
                    after.float().square().mean().backward()
                    for parameter in network.trainable_parameters():
                        self.assertIsNotNone(parameter.grad)
                        self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_nf4_lycoris_enables_bypass_mode(self):
        for algo in ("locon", "loha", "lokr", "dylora"):
            with self.subTest(algo=algo):
                model, network = self._build(algo, quant="nf4")
                self.assertTrue(network.bypass_mode)
                for module in network.modules_by_path.values():
                    self.assertTrue(getattr(module, "bypass_mode", False))
                out = _forward(model, self.hidden, self.context, self.mask)
                self.assertTrue(torch.isfinite(out).all())
                out.float().square().mean().backward()
                for parameter in network.trainable_parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())
        _, bf16_network = self._build("lokr", quant="bf16")
        self.assertFalse(bf16_network.bypass_mode)
        self.assertFalse(getattr(bf16_network.modules_by_path["layers.0.proj.q"], "bypass_mode", True))

    def test_nf4_dylora_bypass_sub_rank_scaling(self):
        model, scan = self._model_and_scan()
        model.requires_grad_(False)
        network = create_moss_network(model, scan, {"rank": 8, "alpha": 8}, {"algo": "dylora"}, quant="nf4")
        module = network.modules_by_path["layers.0.proj.q"]
        module.eval()
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.normal_(std=0.02)
        x = torch.randn(4, 64)
        with mock.patch.object(torch, "randint", return_value=torch.tensor(0)):
            down, up, gamma = module.get_weight(0)
            expected = torch.nn.functional.linear(torch.nn.functional.linear(x, down), up) * gamma
            actual = module.bypass_forward_diff(x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_nf4_dylora_checkpoint_replays_rank_selection(self):
        model, scan = self._model_and_scan()
        model.train()
        model.requires_grad_(False)
        network = create_moss_network(model, scan, {"rank": 8, "alpha": 8}, {"algo": "dylora"}, quant="nf4")
        model.enable_gradient_checkpointing()
        try:
            torch.manual_seed(123)
            out = _forward(model, self.hidden, self.context, self.mask)
            out.float().square().mean().backward()
            grads = [parameter.grad for parameter in network.trainable_parameters()]
            self.assertTrue(any(grad is not None for grad in grads))
            for grad in grads:
                if grad is not None:
                    self.assertTrue(torch.isfinite(grad).all())
        finally:
            model.disable_gradient_checkpointing()

    def test_nf4_lycoris_checkpoint_forward_keeps_grad(self):
        model, scan = self._model_and_scan()
        model.train()
        model.requires_grad_(False)
        network = create_moss_network(model, scan, {"rank": 4, "alpha": 4}, {"algo": "lokr"}, quant="nf4")
        model.enable_gradient_checkpointing()
        try:
            out = _forward(model, self.hidden, self.context, self.mask)
            self.assertTrue(out.requires_grad)
            out.float().square().mean().backward()
            grads = [parameter.grad for parameter in network.trainable_parameters()]
            self.assertTrue(grads)
            for grad in grads:
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
        finally:
            model.disable_gradient_checkpointing()

    def _build_model(self, model, algo, dora=False):
        scan = scan_moss_modules(model, num_layers=2)
        args = {"algo": algo, "dora_wd": "true" if dora else "false"}
        return create_moss_network(model, scan, {"rank": 4, "alpha": 4}, args, quant="bf16")

    def test_nonzero_delta_changes_output(self):
        model, network = self._build("loha")
        before = _forward(model, self.hidden, self.context, self.mask)
        with torch.no_grad():
            for parameter in network.network.parameters():
                parameter.add_(0.1)
        after = _forward(model, self.hidden, self.context, self.mask)
        self.assertFalse(torch.allclose(before, after))

    def test_state_dict_roundtrip(self):
        cases = [("locon", False), ("loha", False), ("lokr", False), ("dylora", False), ("loha", True), ("lokr", True)]
        for algo, dora in cases:
            with self.subTest(algo=algo, dora=dora):
                torch.manual_seed(21)
                model, _ = self._model_and_scan()
                network = self._build_model(model, algo, dora=dora)
                with torch.no_grad():
                    for parameter in network.network.parameters():
                        parameter.add_(0.05)
                state = network.lora_state_dict()
                self.assertTrue(any(key.startswith("lora_unet_layers_0_proj_q.") for key in state))

                torch.manual_seed(21)
                fresh_model, _ = self._model_and_scan()
                fresh = self._build_model(fresh_model, algo, dora=dora)
                loaded = fresh.load_lora_weights(state)
                self.assertEqual(len(loaded), 12)
                torch.testing.assert_close(
                    _forward(model, self.hidden, self.context, self.mask), _forward(fresh_model, self.hidden, self.context, self.mask), rtol=1e-5, atol=1e-5
                )

    def test_peft_dora_state_dict_roundtrip_and_validation(self):
        for algo in ("lora", "locon"):
            with self.subTest(algo=algo):
                torch.manual_seed(23)
                model, network = self._build(algo, dora=True, quant="nf4")
                with torch.no_grad():
                    for parameter in network.trainable_parameters():
                        parameter.add_(0.05)
                state = network.lora_state_dict()
                key_base = "lora_unet_layers_0_proj_q"
                scale = state[f"{key_base}.dora_scale"]
                self.assertEqual(scale.shape, (64, 1))
                self.assertEqual(scale.dtype, torch.float32)
                self.assertIn(f"{key_base}.lora_down.weight", state)
                self.assertIn(f"{key_base}.lora_up.weight", state)
                self.assertIn(f"{key_base}.alpha", state)

                torch.manual_seed(23)
                fresh_model, fresh = self._build(algo, dora=True, quant="nf4")
                fresh.validate_full_resume(state)
                loaded = fresh.load_lora_weights(state)
                self.assertEqual(len(loaded), 12)
                torch.testing.assert_close(
                    _forward(model, self.hidden, self.context, self.mask), _forward(fresh_model, self.hidden, self.context, self.mask), rtol=1e-5, atol=1e-5
                )

                missing = {key: value for key, value in state.items() if not key.endswith(".dora_scale")}
                with self.assertRaises(MossSupportError):
                    fresh.validate_full_resume(missing)
                with self.assertRaises(MossSupportError):
                    fresh.load_lora_weights(missing)
                bad_shape = {**state, f"{key_base}.dora_scale": torch.ones(64, 2)}
                with self.assertRaises(MossSupportError):
                    fresh.load_lora_weights(bad_shape)
                vector_scale = {**state, f"{key_base}.dora_scale": state[f"{key_base}.dora_scale"].reshape(-1)}
                fresh.load_lora_weights(vector_scale)
                torch.testing.assert_close(
                    _forward(model, self.hidden, self.context, self.mask), _forward(fresh_model, self.hidden, self.context, self.mask), rtol=1e-5, atol=1e-5
                )

    def test_peft_dora_fast_forward_uses_fused_addmm(self):
        _, network = self._build("lora", dora=True, quant="bf16")
        self.assertTrue(network.enable_fast_lora_forward(torch.bfloat16))
        module = network.modules_by_path["layers.0.proj.q"]
        x = torch.randn(4, module.in_features, dtype=torch.bfloat16)
        with mock.patch.object(torch, "addmm", wraps=torch.addmm) as addmm_spy:
            out = module(x)
        addmm_spy.assert_called_once()
        self.assertTrue(torch.isfinite(out).all())
        out.float().square().mean().backward()
        for parameter in module.parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_dylora_rank_must_be_multiple_of_block_size(self):
        _, network = self._build("dylora", rank=8, block_size=4)
        self.assertEqual(network.block_size, 4)
        _, fallback = self._build("dylora", rank=6, block_size=4)
        self.assertEqual(fallback.block_size, 1)

    def test_optimizer_groups_with_root(self):
        model, scan = self._model_and_scan()
        network = create_moss_network(model, scan, {"rank": 4, "alpha": 4}, {"algo": "loha", "moss_lora_include_root": "1"}, quant="bf16")
        groups = network.prepare_optimizer_params(1e-3)
        self.assertEqual([group["group_name"] for group in groups], ["blocks", "root"])

    def test_nf4_dora_routes_by_algo(self):
        for algo in ("lora", "locon"):
            with self.subTest(algo=algo):
                model, scan = self._model_and_scan()
                network = create_moss_network(model, scan, {"rank": 4, "alpha": 4}, {"algo": algo, "dora_wd": "true"}, quant="nf4")
                self.assertEqual(network.backend, "peft")
        for algo in ("loha", "lokr"):
            with self.subTest(algo=algo):
                model, scan = self._model_and_scan()
                network = create_moss_network(model, scan, {"rank": 4, "alpha": 4}, {"algo": algo, "dora_wd": "true"}, quant="nf4")
                self.assertEqual(network.backend, "lycoris")
                self.assertEqual(network.algo, algo)
                self.assertTrue(network.dora)
                self.assertTrue(network.bypass_mode)

    def test_restore_quant_state_device_moves_shared_state_back(self):
        class _State:
            def __init__(self):
                self.devices = []

            def to(self, device):
                self.devices.append(device)

        weight = torch.empty(1)
        shared_state = _State()
        object.__setattr__(weight, "quant_state", shared_state)
        module_state = _State()
        source = SimpleNamespace(weight=weight, quant_state=module_state)
        restore_quant_state_device(source)
        self.assertEqual(shared_state.devices, [weight.device])
        self.assertEqual(module_state.devices, [weight.device])

    def test_nf4_lycoris_dora_matches_bf16_reference(self):
        for algo in ("loha", "lokr"):
            with self.subTest(algo=algo):
                torch.manual_seed(31)
                bf16_model, bf16_network = self._build(algo, dora=True, quant="bf16")
                self.assertFalse(bf16_network.bypass_mode)
                with torch.no_grad():
                    for parameter in bf16_network.trainable_parameters():
                        parameter.add_(0.05)
                state = bf16_network.lora_state_dict()
                self.assertEqual(state["lora_unet_layers_0_proj_q.dora_scale"].shape, (64, 1))

                torch.manual_seed(31)
                nf4_model, nf4_network = self._build(algo, dora=True, quant="nf4")
                for module in nf4_network.modules_by_path.values():
                    self.assertEqual(tuple(module.dora_scale.shape), (module.shape[0], 1))
                    self.assertEqual(module.dora_scale.dtype, torch.float32)
                loaded = nf4_network.load_lora_weights(state)
                self.assertEqual(len(loaded), 12)
                out_bf16 = _forward(bf16_model, self.hidden, self.context, self.mask)
                out_nf4 = _forward(nf4_model, self.hidden, self.context, self.mask)
                self.assertTrue(torch.isfinite(out_nf4).all())
                torch.testing.assert_close(out_nf4, out_bf16, rtol=1e-4, atol=1e-4)
                out_nf4.float().square().mean().backward()
                for parameter in nf4_network.trainable_parameters():
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_peft_dora_rejects_layered_rank_override(self):
        model, scan = self._model_and_scan()
        spec = MossLayeredSpec(enabled=True)
        spec.ranks = [8, 0]
        spec.alphas = [0.0, 0.0]
        with self.assertRaises(MossSupportError):
            create_moss_network(model, scan, {"rank": 4, "alpha": 4}, {"algo": "lora", "dora_wd": "true"}, "nf4", layered=spec)

    def test_unknown_algo_is_rejected(self):
        model, scan = self._model_and_scan()
        with self.assertRaises(MossSupportError):
            create_moss_network(model, scan, {"rank": 4, "alpha": 4}, {"algo": "bogus"}, quant="bf16")

    def test_dora_requires_supported_algo(self):
        model, scan = self._model_and_scan()
        with self.assertRaises(MossSupportError):
            create_moss_network(model, scan, {"rank": 4, "alpha": 4}, {"algo": "dylora", "dora_wd": "true"}, quant="bf16")


class MossLayeredLoraTest(unittest.TestCase):
    """分层规格驱动的注入过滤、逐层 rank/alpha 与 lr 分组。"""

    def setUp(self):
        torch.manual_seed(7)
        self.model = tiny_moss_model(num_layers=2).eval()
        self.scan = scan_moss_modules(self.model, num_layers=2)

    def _spec(self):
        spec = MossLayeredSpec(enabled=True)
        spec.ranks = [0, 0]
        spec.alphas = [0.0, 0.0]
        return spec

    def test_locked_block_not_injected(self):
        spec = self._spec()
        spec.lr_weights[0] = 0.0
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, layered=spec)
        self.assertEqual(len(network.modules_by_path), 6)
        self.assertNotIn("layers.0.proj.q", network.modules_by_path)

    def test_export_excludes_locked_block(self):
        spec = self._spec()
        spec.lr_weights[1] = 0.0
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, layered=spec)
        state = network.lora_state_dict()
        self.assertFalse(any(key.startswith("lora_unet_layers_1_") for key in state))

    def test_rank_override_applies_from_rank_pattern(self):
        spec = self._spec()
        spec.ranks[1] = 8
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, layered=spec)
        down = network.modules_by_path["layers.1.proj.q"].lora_A["default"].weight
        self.assertEqual(tuple(down.shape), (8, 64))

    def test_lr_ratios_split_only_changed_blocks(self):
        spec = self._spec()
        spec.lr_weights = [1.0, 0.5]
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, layered=spec)
        groups = network.prepare_optimizer_params(1e-4)
        names = {group["group_name"]: group["lr"] for group in groups}
        self.assertEqual(names["blocks"], 1e-4)
        self.assertAlmostEqual(names["blk_1"], 5e-5)

    def test_rank_override_keeps_scaling_and_export_consistent(self):
        """逐层 rank 必须同时改写 PEFT 缩放与导出 alpha：alpha/rank 恒等于缩放。"""
        spec = self._spec()
        spec.ranks[1] = 8
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, layered=spec)
        module = network.modules_by_path["layers.1.proj.q"]
        self.assertEqual(module.r["default"], 8)
        self.assertAlmostEqual(module.scaling["default"], 4 / 8)
        alpha = network.lora_state_dict()["lora_unet_layers_1_proj_q.alpha"].item()
        self.assertEqual(alpha, 4)
        self.assertAlmostEqual(alpha / module.r["default"], module.scaling["default"])

    def test_alpha_override_applies_from_alpha_pattern(self):
        """逐层 alpha 覆盖只作用于自身路径，其余路径仍导出全局 alpha。"""
        spec = self._spec()
        spec.alphas[0] = 8.0
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, layered=spec)
        module = network.modules_by_path["layers.0.proj.q"]
        self.assertEqual(module.lora_alpha["default"], 8)
        self.assertAlmostEqual(module.scaling["default"], 2.0)
        state = network.lora_state_dict()
        self.assertEqual(state["lora_unet_layers_0_proj_q.alpha"].item(), 8)
        self.assertEqual(state["lora_unet_layers_1_proj_q.alpha"].item(), 4)

    def test_root_group_keeps_unit_ratio_and_locked_blocks_skip_optimizer(self):
        """root 组倍率恒为 1；锁定 block 的参数不进入任何优化器组。"""
        spec = self._spec()
        spec.lr_weights = [0.0, 0.5]
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, include_root=True, layered=spec)
        self.assertEqual(len(network.modules_by_path), 6 + len(MOSS_ROOT_TARGETS))
        groups = {group["group_name"]: group for group in network.prepare_optimizer_params(1e-3)}
        self.assertEqual(set(groups), {"blk_1", "root"})
        self.assertEqual(groups["root"]["lr"], 1e-3)
        self.assertEqual(groups["blk_1"]["lr"], 5e-4)
        self.assertEqual(network.lr_ratios(), {"blk_1": 0.5, "root": 1.0})
        trained = {id(p) for group in groups.values() for p in group["params"]}
        self.assertEqual(trained, {id(p) for p in network.trainable_parameters()})

    def test_lycoris_locked_block_not_injected_and_ratio_grouped(self):
        """硬约束第 3 条：LyCORIS 后端同样跳过锁定层，并按倍率拆优化器组。"""
        torch.manual_seed(11)
        model = tiny_moss_model(num_layers=3).eval()
        scan = scan_moss_modules(model, num_layers=3)
        spec = MossLayeredSpec(enabled=True)
        spec.lr_weights = [0.0, 1.0, 0.5]
        spec.ranks = [0, 0, 0]
        spec.alphas = [0.0, 0.0, 0.0]
        network = create_moss_network(model, scan, {"rank": 4, "alpha": 4}, {"algo": "loha"}, "bf16", layered=spec)
        self.assertEqual(network.backend, "lycoris")
        self.assertEqual(len(network.modules_by_path), 12)
        self.assertFalse(any(path.startswith("layers.0.") for path in network.modules_by_path))
        self.assertFalse(any(key.startswith("lora_unet_layers_0_") for key in network.lora_state_dict()))
        groups = {group["group_name"]: group for group in network.prepare_optimizer_params(1e-3)}
        self.assertEqual(set(groups), {"blocks", "blk_2"})
        self.assertAlmostEqual(groups["blocks"]["lr"], 1e-3)
        self.assertAlmostEqual(groups["blk_2"]["lr"], 5e-4)
        self.assertEqual(network.lr_ratios(), {"blocks": 1.0, "blk_2": 0.5})

    def test_lycoris_rejects_rank_override(self):
        spec = self._spec()
        spec.ranks[0] = 8
        with self.assertRaises(MossSupportError):
            create_moss_network(self.model, self.scan, {"rank": 4, "alpha": 4}, {"algo": "loha"}, "bf16", layered=spec)


class SyncResumeLrTest(unittest.TestCase):
    """续训后学习率必须按参数组倍率恢复；未启用分层时保持均匀 lr。"""

    def _optimizer(self):
        params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
        return torch.optim.SGD(
            [
                {"params": [params[0]], "lr": 1.0, "group_name": "blocks"},
                {"params": [params[1]], "lr": 1.0, "group_name": "blk_3"},
                {"params": [params[2]], "lr": 1.0, "group_name": "root"},
            ],
            lr=1.0,
        )

    def test_ratios_restore_layered_lr(self):
        optimizer = self._optimizer()
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        sync_resume_lr(optimizer, scheduler, 1e-4, {"blocks": 1.0, "blk_3": 0.5, "root": 1.0})
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1e-4)
        self.assertAlmostEqual(optimizer.param_groups[1]["lr"], 5e-5)
        self.assertAlmostEqual(optimizer.param_groups[2]["lr"], 1e-4)
        self.assertAlmostEqual(scheduler.base_lrs[1], 5e-5)

    def test_without_ratios_keeps_uniform_lr(self):
        optimizer = self._optimizer()
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        sync_resume_lr(optimizer, scheduler, 2e-4)
        self.assertTrue(all(group["lr"] == 2e-4 for group in optimizer.param_groups))

    def test_unknown_optimizer_group_name_raises(self):
        """优化器里存在 ratios 未覆盖的组名时必须报错；静默回落 1.0 会让分层 lr 失效。"""
        optimizer = self._optimizer()
        scheduler = SimpleNamespace(base_lrs=[1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            sync_resume_lr(optimizer, scheduler, 1e-4, {"blocks": 1.0, "blk_9": 0.5, "root": 1.0})

    def test_ratio_group_absent_from_optimizer_raises(self):
        """ratios 里的组名在优化器中不存在时同样必须报错（检查点组名可能来自上次配置）。"""
        optimizer = self._optimizer()
        scheduler = SimpleNamespace(base_lrs=[1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            sync_resume_lr(optimizer, scheduler, 1e-4, {"blk_3": 0.5})


class MossResumeRegressionTest(unittest.TestCase):
    """真实调度器与训练入口回归：恢复进度、Rank 拒绝及启动前优化器兼容性。"""

    def test_optimizer_preflight_checks_all_slots_and_root(self):
        for optimizer in ("Prodigy", "DAdaptAdam", "DAdaptLion", "dadaptation", "dadapt_lion"):
            for index in range(42):
                weights = [1.0] * 42
                weights[index] = 0.5
                config = {
                    "optimizer": {"type": optimizer},
                    "network": {"network_args": ["moss_layered_enabled=1", "moss_lr_weights=" + ",".join(map(str, weights))]},
                }
                with self.subTest(optimizer=optimizer, index=index):
                    self.assertTrue(any("不支持不同的分层学习率" in line for line in moss_preflight_diagnostics(config)))
                weights[index] = 0.0
                config["network"]["network_args"][1] = "moss_lr_weights=" + ",".join(map(str, weights))
                self.assertFalse(any("不支持不同的分层学习率" in line for line in moss_preflight_diagnostics(config)))
        for enabled, root, optimizer, expected in [(1, 0, "Prodigy", False), (1, 1, "Prodigy", True), (0, 1, "Prodigy", False), (1, 1, "AdamW", False)]:
            config = {
                "optimizer": {"type": optimizer},
                "network": {"network_args": [f"moss_layered_enabled={enabled}", f"moss_lora_include_root={root}", "moss_lr_weights=" + ",".join(["0.5"] * 42)]},
            }
            self.assertEqual(any("不支持不同的分层学习率" in line for line in moss_preflight_diagnostics(config)), expected)

    def test_rank_broadcast_is_rejected_before_any_weights_are_copied(self):
        model = tiny_moss_model()
        network = MossLoraNetwork(model, scan_moss_modules(model), 4, 4)
        original = {k: v.clone() for k, v in network.lora_state_dict().items()}
        for suffix, shape in [("lora_down.weight", (1, 128)), ("lora_up.weight", (64, 1))]:
            state = {k: torch.ones_like(v) for k, v in original.items()}
            key = "lora_unet_layers_1_proj_ffn_down." + suffix
            state[key] = torch.ones(shape)
            with self.subTest(suffix=suffix), self.assertRaisesRegex(MossSupportError, "形状不匹配"):
                network.load_lora_weights(state)
            for name, value in network.lora_state_dict().items():
                torch.testing.assert_close(value, original[name], rtol=0, atol=0)

    def _optimizer_scheduler(self, kind):
        params = [nn.Parameter(torch.zeros(1)), nn.Parameter(torch.zeros(1))]
        optimizer = torch.optim.SGD(
            [
                {"params": [params[0]], "lr": 0.001, "initial_lr": 0.001, "group_name": "blocks"},
                {"params": [params[1]], "lr": 0.0005, "initial_lr": 0.0005, "group_name": "blk_3"},
            ]
        )
        scheduler = create_scheduler(optimizer, {"type": kind, "plateau_patience": 1, "min_lr_ratio": 0.01}, 100, warmup_steps=10)
        return optimizer, scheduler

    def test_resume_keeps_schedule_progress_and_scales_changed_base_lr(self):
        for kind in ("constant", "constant_with_warmup", "cosine", "linear", "one_cycle", "reduce_lr_on_plateau"):
            for step_count in (0, 3, 50):
                for factor in (1.0, 2.0):
                    with self.subTest(kind=kind, step_count=step_count, factor=factor):
                        opt, scheduler = self._optimizer_scheduler(kind)
                        for _ in range(step_count):
                            opt.step()
                            scheduler.step(1.0) if kind == "reduce_lr_on_plateau" else scheduler.step()
                        before = [g["lr"] for g in opt.param_groups]
                        floors = list(getattr(scheduler, "min_lrs", []))
                        epoch = scheduler.last_epoch
                        wrapper = SimpleNamespace(scheduler=scheduler)
                        sync_resume_lr(opt, wrapper, 0.001 * factor, {"blocks": 1.0, "blk_3": 0.5})
                        self.assertEqual(scheduler.last_epoch, epoch)
                        for i, group in enumerate(opt.param_groups):
                            self.assertAlmostEqual(group["lr"], before[i] * factor, places=14)
                            self.assertEqual(group["initial_lr"], [0.001, 0.0005][i] * factor)
                        self.assertEqual(scheduler.get_last_lr(), [g["lr"] for g in opt.param_groups])
                        self.assertEqual(getattr(scheduler, "min_lrs", []), [v * factor for v in floors])

    def test_legacy_plateau_without_base_lr_preserves_restored_rates(self):
        opt, scheduler = self._optimizer_scheduler("reduce_lr_on_plateau")
        for _ in range(5):
            opt.step()
            scheduler.step(1.0)
        for group in opt.param_groups:
            del group["initial_lr"]
        before = [g["lr"] for g in opt.param_groups]
        sync_resume_lr(opt, scheduler, 0.002, {"blocks": 1.0, "blk_3": 0.5})
        self.assertEqual([g["lr"] for g in opt.param_groups], before)

    def test_plateau_momentum_reset_uses_checkpoint_base_and_does_not_invent_legacy_base(self):
        for legacy in (False, True):
            opt, scheduler = self._optimizer_scheduler("reduce_lr_on_plateau")
            for _ in range(5):
                opt.step()
                scheduler.step(1.0)
            saved = copy.deepcopy(opt.state_dict())
            before = scheduler.get_last_lr()
            if legacy:
                for group in saved["param_groups"]:
                    del group["initial_lr"]
            # 模拟入口只恢复 scheduler、重置 optimizer 动量。
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] = 0.002
            sync_resume_lr(opt, scheduler, 0.002, {"blocks": 1.0, "blk_3": 0.5}, saved)
            self.assertEqual([g["lr"] for g in opt.param_groups], [v * (1 if legacy else 2) for v in before])
            if legacy:
                self.assertTrue(all("initial_lr" not in g for g in opt.param_groups))

    def test_training_entry_resume_matches_uninterrupted_first_update(self):
        from test_moss_train_network import TrainingLoopEndToEndTest

        harness = TrainingLoopEndToEndTest()
        harness.setUp()
        self.addCleanup(harness.tearDown)
        config = harness._config(max_train_steps=4, max_train_epochs=0, save_last_n_steps=10)
        config["network"]["network_args"] = harness._layered_args(lr_weight_first=0.5, rank_first=0)
        config["lr_scheduler"]["type"] = "cosine"
        rates = []
        handle = register_optimizer_step_pre_hook(lambda opt, args, kwargs: rates.append([g["lr"] for g in opt.param_groups]))
        self.addCleanup(handle.remove)
        harness._run_train(copy.deepcopy(config))
        expected = rates[2:]
        rates.clear()
        checkpoint = os.path.join(harness.out_dir, "demo_step2_epoch1.safetensors")
        harness._run_train(copy.deepcopy(config), resume_path=checkpoint)
        self.assertEqual(rates, expected)

    def test_training_entry_rejects_prodigy_before_loading_model(self):
        from unittest.mock import Mock
        from test_moss_train_network import TrainingLoopEndToEndTest

        harness = TrainingLoopEndToEndTest()
        harness.setUp()
        self.addCleanup(harness.tearDown)
        config = harness._config(max_train_steps=1)
        config["network"]["network_args"] = harness._layered_args(lr_weight_first=0.5, rank_first=0)
        config["optimizer"]["type"] = "Prodigy"
        loader = Mock(return_value=tiny_moss_model())
        output = harness._run_train(config, expect_exit=True, dit_loader=loader)
        self.assertIn("不支持不同的分层学习率", output)
        loader.assert_not_called()

    def test_training_entry_rejects_changed_rank_in_both_resume_modes(self):
        from test_moss_train_network import TrainingLoopEndToEndTest

        harness = TrainingLoopEndToEndTest()
        harness.setUp()
        self.addCleanup(harness.tearDown)
        config = harness._config(max_train_steps=1)
        config["network"]["network_args"] = harness._layered_args(lr_weight_first=0.5, rank_first=1)
        harness._run_train(config)
        config["training"]["max_train_steps"] = 2
        config["network"]["network_args"] = harness._layered_args(lr_weight_first=0.5, rank_first=4)
        checkpoint = os.path.join(harness.out_dir, "demo_step1_epoch1.safetensors")
        for suffix in ("", ":weights"):
            with self.subTest(mode=suffix):
                output = harness._run_train(config, resume_path=checkpoint + suffix, expect_exit=True)
                self.assertIn("Unsafe resume blocked", output)
                self.assertIn("形状不匹配", output)

    @requires_bitsandbytes
    def test_training_entry_plateau_reset_reads_saved_initial_lr(self):
        from unittest.mock import patch
        from test_moss_train_network import TrainingLoopEndToEndTest

        harness = TrainingLoopEndToEndTest()
        harness.setUp()
        self.addCleanup(harness.tearDown)
        config = harness._config(max_train_steps=1)
        config["optimizer"]["type"] = "PagedAdamW8bit"
        config["lr_scheduler"]["type"] = "reduce_lr_on_plateau"
        config["network"]["network_args"] = harness._layered_args(lr_weight_first=0.5, rank_first=0)

        def cpu_adam(params, lr, weight_decay, **kwargs):
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

        # 仅替换需要 GPU 的外部优化器构造；预检、旧状态检测及恢复链路全部走真实入口。
        with patch("bitsandbytes.optim.PagedAdamW8bit", side_effect=cpu_adam):
            harness._run_train(config)
            checkpoint = os.path.join(harness.out_dir, "demo_step1_epoch1.safetensors")
            sidecar = os.path.join(harness.out_dir, "demo_step1_epoch1_state.pt")
            state = torch.load(sidecar, weights_only=False)
            old_rates = [0.0002, 0.0004]
            state["scheduler"]["_last_lr"] = old_rates
            for group, lr in zip(state["optimizer"]["param_groups"], old_rates, strict=True):
                group["lr"] = lr
            first_state = next(iter(state["optimizer"]["state"].values()))
            first_state["state1"] = torch.ones(1, dtype=torch.uint8)
            torch.save(state, sidecar)
            config["training"]["max_train_steps"] = 2
            config["optimizer"]["learning_rate"] = 0.002
            rates = []
            handle = register_optimizer_step_pre_hook(lambda opt, args, kwargs: rates.append([g["lr"] for g in opt.param_groups]))
            try:
                output = harness._run_train(config, resume_path=checkpoint)
            finally:
                handle.remove()
            self.assertIn("重置优化器动量", output)
            self.assertEqual(rates[0], [value * 2 for value in old_rates])


if __name__ == "__main__":
    unittest.main()
