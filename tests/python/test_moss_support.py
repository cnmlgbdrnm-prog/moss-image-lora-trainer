"""MOSS 支持层契约测试 — 扫描拓扑、flow-matching 采样、block swap 与预检诊断。

被测对象：lib.moss_support（sigma 混合采样用例导入 lib.moss_sigma_schedule）
覆盖边界：微小 2 层模型的 block/root 计数与分组；未知 Linear 必须报错；
block swap 上下界；分辨率对齐；截断 logit-normal sigma 与 1000σ 时间步；
预检对缺失路径、非法量化模式和非法分辨率给出 [ERROR]，对合法配置不产生错误；
SDPA/cuDNN/flash-attn 守卫在 CPU 下 no-op、CUDA 下按真实形状探测；
分层规格解析：锁定只由 lr 权重决定、rank/alpha 为 0 表示沿用全局、
数量不符与 NaN 必须抛错、lr/rank/alpha 值域与包含边界均被复核、
clamp 以守卫后的全局 rank 为上限、按比例缩放 alpha 并报告下标。
测试约束：CPU、临时目录；不加载真实权重。
"""

import json
import os
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib.moss_support import (
    MOSS_ROOT_TARGETS,
    MossLayeredSpec,
    MossSupportError,
    align_resolution,
    build_moss_flow_batch,
    moss_blocks_to_swap,
    moss_preflight_diagnostics,
    parse_moss_layered_spec,
    resolve_activation_offload,
    resolve_empty_cache_interval,
    scan_moss_modules,
    verify_cudnn_attention,
    verify_flash_attention,
    verify_mem_efficient_sdpa,
    verify_moss_cudnn,
    verify_moss_flash,
    verify_moss_sdpa,
)
from lib.moss_sigma_schedule import sample_moss_sigmas
from moss_fakes import tiny_moss_model


def _write_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)


class MossSupportScanTest(unittest.TestCase):
    def test_scan_counts_and_groups(self):
        model = tiny_moss_model(num_layers=2)
        scan = scan_moss_modules(model, num_layers=2)
        self.assertEqual(scan.block_count(), 2)
        self.assertEqual(len(scan.block_paths()), 12)
        self.assertEqual(len(scan.root_paths()), len(MOSS_ROOT_TARGETS))
        self.assertEqual(scan.total_count(), 12 + len(MOSS_ROOT_TARGETS))
        self.assertEqual(scan.group_of("layers.1.proj.ffn_down"), ("block1", 1))
        self.assertEqual(scan.group_of("video_embedder"), ("root", -1))

    def test_unknown_linear_raises(self):
        class Wrapper(nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = tiny_moss_model(num_layers=2)
                self.extra = nn.Linear(8, 8)

        with self.assertRaises(ValueError):
            scan_moss_modules(Wrapper(), num_layers=2)

    def test_block_count_mismatch_raises(self):
        model = tiny_moss_model(num_layers=2)
        with self.assertRaises(ValueError):
            scan_moss_modules(model, num_layers=3)

    def test_blocks_to_swap_bounds(self):
        self.assertEqual(moss_blocks_to_swap({}), 0)
        self.assertEqual(moss_blocks_to_swap({"moss_blocks_to_swap": "8"}), 8)
        with self.assertRaises(ValueError):
            moss_blocks_to_swap({"moss_blocks_to_swap": 41})
        with self.assertRaises(ValueError):
            moss_blocks_to_swap({"moss_blocks_to_swap": "abc"})

    def test_align_resolution(self):
        self.assertEqual(align_resolution(512), 512)
        self.assertEqual(align_resolution(513), 528)
        with self.assertRaises(ValueError):
            align_resolution(0)


class MossPreflightTest(unittest.TestCase):
    def _base_config(self, root: str) -> dict:
        dit = os.path.join(root, "transformer")
        text_encoder = os.path.join(root, "text_encoder")
        tokenizer = os.path.join(root, "tokenizer")
        vae = os.path.join(root, "vae")
        _write_json(os.path.join(dit, "config.json"), {"dim": 3072, "num_layers": 42})
        _write_json(os.path.join(text_encoder, "config.json"), {"model_type": "qwen3_5"})
        _write_json(os.path.join(tokenizer, "tokenizer_config.json"), {})
        _write_json(os.path.join(vae, "config.json"), {"_class_name": "AutoencoderKLFlux2"})
        return {
            "model": {
                "moss_dit_path": dit,
                "moss_text_encoder": text_encoder,
                "moss_tokenizer": tokenizer,
                "moss_vae": vae,
                "moss_quant": "nf4",
                "moss_text_encoder_quant": "nf4",
            },
            "dataset": {"resolution": 512},
            "network": {"rank": 8, "moss_blocks_to_swap": 0},
            "training": {},
        }

    def test_valid_config_has_no_errors(self):
        with tempfile.TemporaryDirectory() as root:
            diagnostics = moss_preflight_diagnostics(self._base_config(root))
        errors = [line for line in diagnostics if line.startswith("[ERROR]")]
        self.assertEqual(errors, [])

    def test_missing_paths_produce_errors(self):
        diagnostics = moss_preflight_diagnostics(
            {
                "model": {"moss_dit_path": "Z:/nope", "moss_text_encoder": "", "moss_vae": ""},
                "dataset": {"resolution": 512},
                "network": {"rank": 8},
                "training": {},
            }
        )
        errors = [line for line in diagnostics if line.startswith("[ERROR]")]
        self.assertGreaterEqual(len(errors), 4)

    def test_bad_quant_and_resolution(self):
        with tempfile.TemporaryDirectory() as root:
            config = self._base_config(root)
            config["model"]["moss_quant"] = "int4"
            config["model"]["moss_text_encoder_quant"] = "int8"
            config["dataset"]["resolution"] = 500
            diagnostics = moss_preflight_diagnostics(config)
        joined = "\n".join(line for line in diagnostics if line.startswith("[ERROR]"))
        self.assertIn("moss_quant", joined)
        self.assertIn("moss_text_encoder_quant", joined)
        self.assertIn("不是 16 的倍数", joined)

    def test_bf16_swap_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            config = self._base_config(root)
            config["model"]["moss_quant"] = "bf16"
            config["network"]["moss_blocks_to_swap"] = 8
            diagnostics = moss_preflight_diagnostics(config)
        self.assertTrue(any("block swap 只支持 NF4" in line for line in diagnostics))

    def test_tokenizer_in_text_encoder_dir_matches_runtime(self):
        # 运行时 resolve_tokenizer_path 认 TE 目录本身；预检必须同样放过。
        with tempfile.TemporaryDirectory() as root:
            config = self._base_config(root)
            config["model"]["moss_tokenizer"] = ""
            te_dir = config["model"]["moss_text_encoder"]
            _write_json(os.path.join(te_dir, "tokenizer_config.json"), {})
            diagnostics = moss_preflight_diagnostics(config)
        errors = [line for line in diagnostics if line.startswith("[ERROR]")]
        self.assertEqual(errors, [])

    def test_sibling_only_tokenizer_is_rejected_like_runtime(self):
        # 只有 <model>/tokenizer（TE 的兄弟目录）时运行时找不到；预检不得放行。
        with tempfile.TemporaryDirectory() as root:
            config = self._base_config(root)
            config["model"]["moss_tokenizer"] = ""
            te_dir = config["model"]["moss_text_encoder"]
            sibling = os.path.join(os.path.dirname(te_dir), "tokenizer")
            _write_json(os.path.join(sibling, "tokenizer_config.json"), {})
            diagnostics = moss_preflight_diagnostics(config)
        joined = "\n".join(line for line in diagnostics if line.startswith("[ERROR]"))
        self.assertIn("tokenizer", joined)


class MossFlowMatchingTest(unittest.TestCase):
    def test_sigma_sampling_shape_range_and_determinism(self):
        first = sample_moss_sigmas(1024, "cpu", torch.Generator().manual_seed(1234))
        second = sample_moss_sigmas(1024, "cpu", torch.Generator().manual_seed(1234))
        self.assertEqual(tuple(first.shape), (1024,))
        self.assertTrue(bool(torch.isfinite(first).all()))
        self.assertTrue(bool((first > 0).all()))
        self.assertTrue(bool((first <= 1.0).all()))
        self.assertTrue(bool(torch.equal(first, second)))

    def test_logit_normal_component_is_high_noise(self):
        # 关掉 1% 均匀混合，单独验证 logit-normal 分支：
        # sigma = sigmoid(s·z − mu) / cutoff，mu=-1.09 时中位数落在高噪声端。
        # 参考实现 AcademiaSD / KohakuMossTrainer 均为 median≈0.79。
        with patch("lib.moss_sigma_schedule.MOSS_SIGMA_UNIFORM", 0.0):
            sigmas = sample_moss_sigmas(20000, "cpu", torch.Generator().manual_seed(7))
        median = float(sigmas.median())
        below_half = float((sigmas <= 0.5).float().mean())
        self.assertLessEqual(float(sigmas.max()), 1.0)
        self.assertGreater(float(sigmas.max()), 0.99)
        self.assertGreater(median, 0.77)
        self.assertLess(median, 0.81)
        self.assertGreater(below_half, 0.10)
        self.assertLess(below_half, 0.15)
        # 截断必须真的去掉上尾：除 1% 均匀混合外不应有 sigma≈1 的点质量。
        self.assertLess(float((sigmas >= 0.9999).float().mean()), 0.001)

    def test_uniform_mix_branch_is_uniform(self):
        with patch("lib.moss_sigma_schedule.MOSS_SIGMA_UNIFORM", 1.0):
            sigmas = sample_moss_sigmas(20000, "cpu", torch.Generator().manual_seed(11))
        self.assertGreater(float(sigmas.mean()), 0.48)
        self.assertLess(float(sigmas.mean()), 0.52)
        self.assertLess(float(sigmas.min()), 0.05)
        self.assertGreater(float(sigmas.max()), 0.95)

    def test_flow_batch_uses_1000_sigma_as_timestep(self):
        latents = torch.zeros(2, 1, 2, 2)
        noise = torch.ones(2, 1, 2, 2)
        sigmas = torch.tensor([0.0, 0.5])
        noisy, target, timesteps = build_moss_flow_batch(latents, sigmas, noise)
        self.assertTrue(bool(torch.equal(noisy[0], latents[0])))
        self.assertTrue(bool(torch.equal(noisy[1], torch.full_like(latents[1], 0.5))))
        self.assertTrue(bool(torch.equal(target, noise - latents)))
        self.assertTrue(bool(torch.equal(timesteps, torch.tensor([0.0, 500.0]))))

    def test_flow_batch_rejects_shape_mismatch(self):
        with self.assertRaises(ValueError):
            build_moss_flow_batch(torch.zeros(2, 1), torch.zeros(3))
        with self.assertRaises(ValueError):
            build_moss_flow_batch(torch.zeros(2, 1), torch.zeros(2), torch.zeros(1))


class EmptyCacheIntervalTest(unittest.TestCase):
    """empty_cache 间隔：默认 50、数字字符串可解析、0/负数夹到 1、垃圾回退 50。"""

    def test_default_is_50(self):
        self.assertEqual(resolve_empty_cache_interval({}), 50)

    def test_custom_default_is_used_when_missing_or_invalid(self):
        self.assertEqual(resolve_empty_cache_interval({}, default=1), 1)
        self.assertEqual(resolve_empty_cache_interval({"moss_empty_cache_interval": "bad"}, default=1), 1)

    def test_accepts_int_and_numeric_string(self):
        self.assertEqual(resolve_empty_cache_interval({"moss_empty_cache_interval": 1}), 1)
        self.assertEqual(resolve_empty_cache_interval({"moss_empty_cache_interval": "10"}), 10)

    def test_clamps_to_one_and_falls_back_on_garbage(self):
        self.assertEqual(resolve_empty_cache_interval({"moss_empty_cache_interval": 0}), 1)
        self.assertEqual(resolve_empty_cache_interval({"moss_empty_cache_interval": -5}), 1)
        self.assertEqual(resolve_empty_cache_interval({"moss_empty_cache_interval": "bad"}), 50)


class ActivationOffloadResolveTest(unittest.TestCase):
    """激活卸载开关：缺省随检查点开启，显式值覆盖，字符串按布尔语义解析。"""

    def test_defaults_follow_checkpointing(self):
        self.assertTrue(resolve_activation_offload({}, True))
        self.assertFalse(resolve_activation_offload({}, False))

    def test_explicit_values_override_default(self):
        self.assertFalse(resolve_activation_offload({"moss_activation_offload": False}, True))
        self.assertTrue(resolve_activation_offload({"moss_activation_offload": "true"}, False))
        self.assertFalse(resolve_activation_offload({"moss_activation_offload": "0"}, True))


class MossSdpaProbeTest(unittest.TestCase):
    """MOSS 形状包装：CPU 下 no-op，模型配置参与 token 长度计算。"""

    def test_cpu_noop_uses_model_config(self):
        dit = SimpleNamespace(config=SimpleNamespace(num_heads=8, dim=64))
        self.assertEqual(verify_moss_sdpa(dit, 512, 64, torch.device("cpu"), torch.float32), "cpu")
        self.assertEqual(verify_moss_cudnn(dit, 512, 64, torch.device("cpu"), torch.float32), "cpu")
        self.assertEqual(verify_moss_flash(dit, 512, 64, torch.device("cpu"), torch.float32), "cpu")


class SdpaGuardTest(unittest.TestCase):
    """SDPA 守卫：CPU no-op、参数校验、CUDA 探测与后端缺失时的可诊断失败。"""

    def test_cpu_is_noop(self):
        self.assertEqual(verify_mem_efficient_sdpa(2, 8, [16], torch.device("cpu"), torch.float32), "cpu")

    def test_rejects_invalid_shape_arguments(self):
        with self.assertRaises(ValueError):
            verify_mem_efficient_sdpa(0, 8, [16], torch.device("cpu"), torch.float32)
        with self.assertRaises(ValueError):
            verify_mem_efficient_sdpa(2, 8, [], torch.device("cpu"), torch.float32)
        with self.assertRaises(ValueError):
            verify_mem_efficient_sdpa(2, 8, [0], torch.device("cpu"), torch.float32)

    def test_cuda_probe_passes(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        self.assertEqual(verify_mem_efficient_sdpa(2, 8, [16, 256], torch.device("cuda"), torch.bfloat16), "mem-efficient")

    def test_cuda_probe_raises_when_backend_missing(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        with patch("lib.moss_support.torch.nn.functional.scaled_dot_product_attention", side_effect=RuntimeError("no kernel")):
            with self.assertRaises(RuntimeError):
                verify_mem_efficient_sdpa(2, 8, [16], torch.device("cuda"), torch.bfloat16)


class CudnnGuardTest(unittest.TestCase):
    """cuDNN 守卫：CPU no-op、参数校验、CUDA 探测与后端缺失时的可诊断失败。"""

    def test_cpu_is_noop(self):
        self.assertEqual(verify_cudnn_attention(2, 8, [16], torch.device("cpu"), torch.float32), "cpu")

    def test_rejects_invalid_shape_arguments(self):
        with self.assertRaises(ValueError):
            verify_cudnn_attention(0, 8, [16], torch.device("cpu"), torch.float32)
        with self.assertRaises(ValueError):
            verify_cudnn_attention(2, 8, [], torch.device("cpu"), torch.float32)
        with self.assertRaises(ValueError):
            verify_cudnn_attention(2, 8, [0], torch.device("cpu"), torch.float32)

    def test_cuda_probe_passes(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        self.assertEqual(verify_cudnn_attention(24, 128, [16, 256], torch.device("cuda"), torch.bfloat16), "cudnn")

    def test_cuda_probe_raises_when_backend_missing(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        with patch("lib.moss_support.torch.nn.functional.scaled_dot_product_attention", side_effect=RuntimeError("no kernel")):
            with self.assertRaises(RuntimeError):
                verify_cudnn_attention(24, 128, [16], torch.device("cuda"), torch.bfloat16)


class FlashGuardTest(unittest.TestCase):
    """flash-attn 守卫：CPU no-op、参数校验、CUDA 探测与缺失时的可诊断失败。"""

    def test_cpu_is_noop(self):
        self.assertEqual(verify_flash_attention(2, 8, [16], torch.device("cpu"), torch.float32), "cpu")

    def test_rejects_invalid_shape_arguments(self):
        with self.assertRaises(ValueError):
            verify_flash_attention(0, 8, [16], torch.device("cpu"), torch.float32)
        with self.assertRaises(ValueError):
            verify_flash_attention(2, 8, [], torch.device("cpu"), torch.float32)
        with self.assertRaises(ValueError):
            verify_flash_attention(2, 8, [0], torch.device("cpu"), torch.float32)

    def test_cuda_probe_passes(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            self.skipTest("flash-attn 未安装")
        self.assertEqual(verify_flash_attention(24, 128, [16, 256], torch.device("cuda"), torch.bfloat16), "flash")

    def test_cuda_probe_raises_when_backend_missing(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        with patch.dict(sys.modules, {"flash_attn": None}):
            with self.assertRaises(RuntimeError):
                verify_flash_attention(24, 128, [16], torch.device("cuda"), torch.bfloat16)

    def test_cuda_probe_requires_varlen_function(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        try:
            import flash_attn
        except ImportError:
            self.skipTest("flash-attn 未安装")
        fake_module = types.ModuleType("flash_attn")
        fake_module.flash_attn_func = flash_attn.flash_attn_func
        with patch.dict(sys.modules, {"flash_attn": fake_module}):
            with self.assertRaisesRegex(RuntimeError, "flash_attn_varlen_func"):
                verify_flash_attention(24, 128, [16], torch.device("cuda"), torch.bfloat16)

    def test_cuda_probe_rejects_varlen_failure(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        try:
            import flash_attn
        except ImportError:
            self.skipTest("flash-attn 未安装")
        fake_module = types.ModuleType("flash_attn")
        fake_module.flash_attn_func = flash_attn.flash_attn_func
        fake_module.flash_attn_varlen_func = MagicMock(side_effect=RuntimeError("varlen boom"))
        with patch.dict(sys.modules, {"flash_attn": fake_module}):
            with self.assertRaisesRegex(RuntimeError, "varlen"):
                verify_flash_attention(24, 128, [16], torch.device("cuda"), torch.bfloat16)


class MossLayeredSpecTest(unittest.TestCase):
    def test_locked_only_by_zero_lr(self):
        spec = MossLayeredSpec(enabled=True)
        self.assertFalse(spec.is_locked(0))
        spec.lr_weights[3] = 0.0
        self.assertTrue(spec.is_locked(3))

    def test_rank_zero_means_default_not_locked(self):
        spec = MossLayeredSpec(enabled=True)
        self.assertFalse(spec.is_locked(5))
        rank, alpha = spec.rank_alpha_for_block(5, default_dim=8, default_alpha=8)
        self.assertEqual(rank, 8)
        self.assertEqual(alpha, 8.0)

    def test_parse_requires_all_42_values(self):
        with self.assertRaises(MossSupportError):
            parse_moss_layered_spec({"moss_layered_enabled": "1", "moss_lr_weights": "1,1"})

    def test_parse_missing_key_disables(self):
        self.assertFalse(parse_moss_layered_spec({}).enabled)

    def test_parse_rejects_nan(self):
        payload = {"moss_layered_enabled": "1", "moss_lr_weights": ",".join(["nan"] * 42)}
        with self.assertRaises(MossSupportError):
            parse_moss_layered_spec(payload)

    def test_clamp_ranks_reports_indices(self):
        spec = MossLayeredSpec(enabled=True)
        spec.ranks[2] = 64
        spec.ranks[4] = 8
        clamped = spec.clamp_ranks(16)
        self.assertEqual(clamped, [2])
        self.assertEqual(spec.ranks[2], 16)
        self.assertEqual(spec.ranks[4], 8)

    def test_clamp_ranks_scales_alpha_proportionally(self):
        """降 rank 必须同比例缩放 alpha，保持该层 alpha/rank 缩放不变。"""
        old_rank, new_rank = 64, 16
        spec = MossLayeredSpec(enabled=True)
        spec.ranks[2] = old_rank
        spec.alphas[2] = 64.0
        spec.ranks[5] = old_rank
        spec.alphas[5] = 0.0
        clamped = spec.clamp_ranks(new_rank)
        self.assertEqual(clamped, [2, 5])
        self.assertEqual(spec.ranks[2], new_rank)
        self.assertAlmostEqual(spec.alphas[2], 16.0)
        # 按新 rank 还原回原 rank 后必须等于原 alpha：alpha/rank 缩放不变。
        self.assertAlmostEqual(spec.alphas[2] * old_rank / new_rank, 64.0)
        self.assertAlmostEqual(spec.alphas[2] / spec.ranks[2], 64.0 / old_rank)
        # alpha=0 表示沿用全局值；全局 alpha 已由守卫自己缩放，这里不能重复缩放。
        self.assertEqual(spec.alphas[5], 0.0)

    def test_parse_full_payload_reads_all_fields(self):
        lr_weights = [0.0 if index == 0 else 1.5 for index in range(42)]
        ranks = [0] * 42
        ranks[1] = 16
        alphas = [0] * 42
        alphas[1] = 32
        spec = parse_moss_layered_spec(
            {
                "moss_layered_enabled": "true",
                "moss_lr_weights": ",".join(str(value) for value in lr_weights),
                "moss_ranks": ",".join(str(value) for value in ranks),
                "moss_alphas": ",".join(str(value) for value in alphas),
            }
        )
        self.assertTrue(spec.enabled)
        self.assertTrue(spec.is_locked(0))
        self.assertFalse(spec.is_locked(1))
        self.assertEqual(spec.lr_multiplier_for_block(1), 1.5)
        self.assertEqual(spec.rank_alpha_for_block(1, 8, 8.0), (16, 32.0))
        self.assertEqual(spec.rank_alpha_for_block(2, 8, 8.0), (8, 8.0))
        self.assertTrue(spec.has_rank_alpha_override())

    def test_parse_defaults_when_optional_keys_missing(self):
        spec = parse_moss_layered_spec({"moss_layered_enabled": "1", "moss_lr_weights": ",".join(["1"] * 42)})
        self.assertEqual(spec.ranks, [0] * 42)
        self.assertEqual(spec.alphas, [0.0] * 42)
        self.assertEqual(spec.rank_alpha_for_block(7, 8, 6.0), (8, 6.0))
        self.assertFalse(spec.has_rank_alpha_override())

    def test_parse_missing_lr_list_defaults_to_ones(self):
        spec = parse_moss_layered_spec({"moss_layered_enabled": "1"})
        self.assertEqual(spec.lr_weights, [1.0] * 42)
        self.assertFalse(any(spec.is_locked(index) for index in range(42)))

    def test_parse_rejects_out_of_range_lr(self):
        for bad in ("0.009", "10.5", "-1"):
            payload = {"moss_layered_enabled": "1", "moss_lr_weights": ",".join([bad] + ["1"] * 41)}
            with self.assertRaises(MossSupportError, msg=bad):
                parse_moss_layered_spec(payload)

    def test_parse_rejects_nan_alpha(self):
        payload = {"moss_layered_enabled": "1", "moss_lr_weights": ",".join(["1"] * 42), "moss_alphas": ",".join(["nan"] * 42)}
        with self.assertRaises(MossSupportError):
            parse_moss_layered_spec(payload)

    def test_parse_rejects_rank_count_and_non_integer(self):
        base = {"moss_layered_enabled": "1", "moss_lr_weights": ",".join(["1"] * 42)}
        with self.assertRaises(MossSupportError):
            parse_moss_layered_spec({**base, "moss_ranks": "1,2"})
        with self.assertRaises(MossSupportError):
            parse_moss_layered_spec({**base, "moss_ranks": ",".join(["1.5"] * 42)})
        # Python 侧按 int() 严格解析："8.0" 不是整数写法，必须拒绝。
        with self.assertRaises(MossSupportError):
            parse_moss_layered_spec({**base, "moss_ranks": ",".join(["8.0"] * 42)})

    def test_parse_rejects_out_of_range_rank(self):
        """手改 TOML 时越界 rank 必须在解析期拒绝，不能进入 PEFT 按超大 rank 建层。"""
        base = {"moss_layered_enabled": "1", "moss_lr_weights": ",".join(["1"] * 42)}
        for bad in ("-1", "257", "1000000", "1e3"):
            with self.subTest(bad=bad):
                with self.assertRaises(MossSupportError):
                    parse_moss_layered_spec({**base, "moss_ranks": ",".join([bad] + ["0"] * 41)})

    def test_parse_rejects_out_of_range_alpha(self):
        """alpha 同样有上下限：负数与超上限会让 scaling 失真或溢出。"""
        base = {"moss_layered_enabled": "1", "moss_lr_weights": ",".join(["1"] * 42)}
        for bad in ("-0.5", "1024.5", "1e308"):
            with self.subTest(bad=bad):
                with self.assertRaises(MossSupportError):
                    parse_moss_layered_spec({**base, "moss_alphas": ",".join([bad] + ["0"] * 41)})

    def test_parse_accepts_rank_and_alpha_upper_boundaries(self):
        """rank=256 / alpha=1024.0 是包含边界；0 继续表示沿用全局。"""
        payload = {
            "moss_layered_enabled": "1",
            "moss_lr_weights": ",".join(["1"] * 42),
            "moss_ranks": ",".join(["256"] + ["0"] * 41),
            "moss_alphas": ",".join(["1024.0"] + ["0"] * 41),
        }
        spec = parse_moss_layered_spec(payload)
        self.assertEqual(spec.ranks[0], 256)
        self.assertEqual(spec.alphas[0], 1024.0)
        self.assertEqual(spec.ranks[1], 0)
        self.assertEqual(spec.alphas[1], 0.0)

    def test_parse_accepts_exact_lr_boundaries(self):
        """lr 倍率的包含边界：0.01 与 10.0 必须被接受（锁定仍是精确 0）。"""
        base = {"moss_layered_enabled": "1"}
        for good in ("0.01", "10.0", "0"):
            with self.subTest(good=good):
                spec = parse_moss_layered_spec({**base, "moss_lr_weights": ",".join([good] + ["1"] * 41)})
                self.assertEqual(spec.lr_weights[0], float(good))

    def test_disabled_flag_skips_validation(self):
        spec = parse_moss_layered_spec({"moss_layered_enabled": "0", "moss_lr_weights": "nan"})
        self.assertFalse(spec.enabled)
        self.assertEqual(spec.lr_weights, [1.0] * 42)

    def test_enabled_flag_accepts_documented_forms(self):
        for raw in ("1", "true", "TRUE", "yes", "on", True, 1):
            with self.subTest(raw=raw):
                self.assertTrue(parse_moss_layered_spec({"moss_layered_enabled": raw}).enabled)
        for raw in ("0", "false", "off", "", None, False):
            with self.subTest(raw=raw):
                self.assertFalse(parse_moss_layered_spec({"moss_layered_enabled": raw}).enabled)

    def test_lr_multiplier_clamps_negative_to_zero(self):
        spec = MossLayeredSpec(enabled=True)
        spec.lr_weights[1] = -2.0
        self.assertTrue(spec.is_locked(1))
        self.assertEqual(spec.lr_multiplier_for_block(1), 0.0)

    def test_has_rank_alpha_override_tracks_both_lists(self):
        spec = MossLayeredSpec(enabled=True)
        self.assertFalse(spec.has_rank_alpha_override())
        spec.alphas[4] = 16.0
        self.assertTrue(spec.has_rank_alpha_override())
        spec.alphas[4] = 0.0
        spec.ranks[6] = 16
        self.assertTrue(spec.has_rank_alpha_override())

    def test_clamp_ranks_keeps_exact_boundary(self):
        spec = MossLayeredSpec(enabled=True)
        spec.ranks[4] = 16
        self.assertEqual(spec.clamp_ranks(16), [])
        self.assertEqual(spec.ranks[4], 16)


class ClampLayeredRanksTest(unittest.TestCase):
    """显存守卫降级后的全局 rank 必须成为逐层覆盖值的上限。"""

    def test_clamp_uses_guard_rank(self):
        spec = MossLayeredSpec(enabled=True)
        spec.ranks[3] = 64
        clamped = spec.clamp_ranks(16)
        self.assertEqual(clamped, [3])
        self.assertEqual(spec.ranks[3], 16)


if __name__ == "__main__":
    unittest.main()
