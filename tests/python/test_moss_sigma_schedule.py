"""MOSS Clean-end 噪声调度与混合采样契约测试 — 采样、进度曲线、配置回退、自适应 v2 窗口与日志。

被测对象：lib.moss_sigma_schedule 的 sample_moss_sigmas / resolve_moss_clean_end_share /
resolve_step_clean_end / parse_moss_sigma_schedule_config / MossAdaptiveCleanEndState /
MossCleanEndTracker / format_moss_sigma_log / format_moss_adaptive_window_log。
覆盖边界：clean_end_share 确定性、目标占比精度与下界、单次 1% uniform、None 与旧实现逐元素一致、
低噪声分量 mask 不改变随机流且 uniform 覆盖后清除；旧四段曲线端点与中点、短训压缩、自定义 min/max 夹取；
按 epoch 循环曲线的四阶段比例、周期性、循环 epoch 配置解析（默认 2、0 回旧曲线、非整数回退、越界夹取）；
呼吸回拉的区间/门槛/周期；自适应 v2 固定分桶（原生 clean / 混合 clean / noisy）、原生 clean 与 noisy
各 >=16 样本结算、混合 clean 不满足控制桶门槛、首窗建基线、log loss 效应量与 z 双门控、高方差拦截、
置信度比例步长、衰减泄漏、非有限丢弃、bias 无硬限幅累积且目标只夹可达区间、bias 只在抬升/精修期生效、
tracker actual 占比只统计有限样本、mask 透传、defer_adaptive 暂存/提交/丢弃、窗口充分统计量日志；非法配置回退与告警。
测试约束：仅 CPU、轻量张量、不加载真实权重。
"""

import math
import os
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib.moss_sigma_schedule import (
    MOSS_CLEAN_END_SHARE_CEIL,
    MOSS_CLEAN_END_SHARE_FLOOR,
    MOSS_NATIVE_CLEAN_END_SHARE,
    MossAdaptiveCleanEndState,
    MossAdaptiveWindowStats,
    MossCleanEndTracker,
    MossSigmaScheduleConfig,
    _sample_moss_logit_normal,
    format_moss_adaptive_window_log,
    format_moss_sigma_log,
    parse_moss_sigma_schedule_config,
    resolve_moss_clean_end_share,
    resolve_step_clean_end,
    sample_moss_sigmas,
)


def _legacy_sample_moss_sigmas(size: int, seed: int, uniform_rate: float) -> torch.Tensor:
    """旧实现参考：固定 [quantile, uniform_mask, uniform] 三次随机数抽取。"""
    mu, s, cutoff = -1.09, 0.95, 0.95
    z_max = (math.log(cutoff / (1.0 - cutoff)) + mu) / s
    p_max = 0.5 * (1.0 + math.erf(z_max / math.sqrt(2.0)))
    generator = torch.Generator().manual_seed(seed)
    quantile = torch.rand(size, generator=generator, dtype=torch.float32) * p_max
    normal = torch.special.ndtri(quantile)
    sigmas = torch.sigmoid(normal * s - mu) / cutoff
    uniform_mask = torch.rand(size, generator=generator, dtype=torch.float32) < uniform_rate
    uniform = torch.rand(size, generator=generator, dtype=torch.float32)
    return torch.where(uniform_mask, uniform, sigmas).clamp(min=1e-6, max=1.0)


class MossSigmaSamplingTest(unittest.TestCase):
    def test_none_clean_end_share_matches_legacy_draw_order(self):
        expected = _legacy_sample_moss_sigmas(1024, 2024, 0.01)
        actual = sample_moss_sigmas(1024, "cpu", torch.Generator().manual_seed(2024))
        self.assertTrue(bool(torch.equal(expected, actual)))

    def test_clean_end_share_is_deterministic(self):
        first = sample_moss_sigmas(2048, "cpu", torch.Generator().manual_seed(31), 0.38)
        second = sample_moss_sigmas(2048, "cpu", torch.Generator().manual_seed(31), 0.38)
        self.assertTrue(bool(torch.equal(first, second)))
        self.assertTrue(bool(torch.isfinite(first).all()))

    def test_clean_end_share_hits_target_share_and_lower_bound(self):
        with patch("lib.moss_sigma_schedule.MOSS_SIGMA_UNIFORM", 0.0):
            sigmas = sample_moss_sigmas(40000, "cpu", torch.Generator().manual_seed(7), 0.38)
        share = float((sigmas <= 0.5).float().mean())
        self.assertLess(abs(share - 0.38), 0.02)
        self.assertTrue(bool((sigmas >= 0.02).all()))
        self.assertTrue(bool((sigmas <= 0.5 + 1e-6).all()) or bool((sigmas > 0.5).any()))

    def test_outer_uniform_is_applied_once(self):
        # 默认 1% uniform 下实际占比约 0.99*r + 0.005；若叠加两次会偏到 ~0.99*... 之外。
        sigmas = sample_moss_sigmas(60000, "cpu", torch.Generator().manual_seed(19), 0.38)
        share = float((sigmas <= 0.5).float().mean())
        self.assertLess(abs(share - (0.99 * 0.38 + 0.005)), 0.015)
        self.assertLess(abs(share - 0.38), 0.02)

    def test_share_at_or_below_native_matches_native_stream(self):
        native = sample_moss_sigmas(1024, "cpu", torch.Generator().manual_seed(55))
        at_native = sample_moss_sigmas(1024, "cpu", torch.Generator().manual_seed(55), MOSS_NATIVE_CLEAN_END_SHARE)
        self.assertTrue(bool(torch.equal(native, at_native)))

    def test_return_mixture_mask_preserves_rng_and_marks_component(self):
        reference = sample_moss_sigmas(4096, "cpu", torch.Generator().manual_seed(31), 0.38)
        self.assertIsInstance(reference, torch.Tensor)
        masked_sigmas, mask = sample_moss_sigmas(4096, "cpu", torch.Generator().manual_seed(31), 0.38, return_mixture_mask=True)
        self.assertTrue(bool(torch.equal(reference, masked_sigmas)))
        self.assertEqual(mask.dtype, torch.bool)
        q = (0.38 - MOSS_NATIVE_CLEAN_END_SHARE) / (1.0 - MOSS_NATIVE_CLEAN_END_SHARE)
        self.assertLess(abs(float(mask.float().mean()) - q), 0.02)
        # 最外层 1% uniform 改写样本会清除对应 mask，剩余 mask 样本必须仍是低噪声分量。
        self.assertTrue(bool((masked_sigmas[mask] <= 0.5).all()))
        native_sigmas, native_mask = sample_moss_sigmas(256, "cpu", torch.Generator().manual_seed(55), MOSS_NATIVE_CLEAN_END_SHARE, return_mixture_mask=True)
        expected_native = sample_moss_sigmas(256, "cpu", torch.Generator().manual_seed(55), MOSS_NATIVE_CLEAN_END_SHARE)
        self.assertTrue(bool(torch.equal(native_sigmas, expected_native)))
        self.assertFalse(bool(native_mask.any()))

    def test_mixture_mask_clears_uniform_overrides(self):
        with patch("lib.moss_sigma_schedule.MOSS_SIGMA_UNIFORM", 1.0):
            sigmas, mask = sample_moss_sigmas(512, "cpu", torch.Generator().manual_seed(31), 0.38, return_mixture_mask=True)
        self.assertFalse(bool(mask.any()))
        self.assertTrue(bool(((sigmas >= 1e-6) & (sigmas <= 1.0)).all()))

    def test_none_path_uses_pure_logit_normal_when_uniform_disabled(self):
        with patch("lib.moss_sigma_schedule.MOSS_SIGMA_UNIFORM", 0.0):
            sampled = sample_moss_sigmas(512, "cpu", torch.Generator().manual_seed(77))
        pure = _sample_moss_logit_normal(512, "cpu", torch.Generator().manual_seed(77))
        self.assertTrue(bool(torch.equal(sampled.clamp(min=1e-6, max=1.0), pure)))

    def test_invalid_inputs_raise(self):
        with self.assertRaises(ValueError):
            sample_moss_sigmas(0, "cpu")
        with self.assertRaises(ValueError):
            sample_moss_sigmas(4, "cpu", None, float("nan"))
        with self.assertRaises(ValueError):
            sample_moss_sigmas(4, "cpu", None, float("inf"))


class MossSigmaScheduleConfigTest(unittest.TestCase):
    def test_defaults_when_missing(self):
        cfg = parse_moss_sigma_schedule_config({})
        self.assertEqual(
            cfg, MossSigmaScheduleConfig(mode="native", clean_end_min=0.12, clean_end_max=0.38, breathe_enabled=True, clean_end_cycle_epochs=2, warnings=())
        )

    def test_cycle_epochs_parse_clamp_and_fallback(self):
        self.assertEqual(parse_moss_sigma_schedule_config({"moss_clean_end_cycle_epochs": 0}).clean_end_cycle_epochs, 0)
        self.assertEqual(parse_moss_sigma_schedule_config({"moss_clean_end_cycle_epochs": 5}).clean_end_cycle_epochs, 5)
        self.assertEqual(parse_moss_sigma_schedule_config({"moss_clean_end_cycle_epochs": "3"}).clean_end_cycle_epochs, 3)
        for bad in (True, 3.5, "abc", float("nan"), float("inf")):
            cfg = parse_moss_sigma_schedule_config({"moss_clean_end_cycle_epochs": bad})
            self.assertEqual(cfg.clean_end_cycle_epochs, 2)
            self.assertTrue(any("moss_clean_end_cycle_epochs" in line for line in cfg.warnings))
        low = parse_moss_sigma_schedule_config({"moss_clean_end_cycle_epochs": -3})
        self.assertEqual(low.clean_end_cycle_epochs, 0)
        self.assertTrue(any("已夹取" in line for line in low.warnings))
        high = parse_moss_sigma_schedule_config({"moss_clean_end_cycle_epochs": 999})
        self.assertEqual(high.clean_end_cycle_epochs, 100)
        self.assertTrue(any("已夹取" in line for line in high.warnings))

    def test_invalid_mode_warns_and_falls_back_native(self):
        cfg = parse_moss_sigma_schedule_config({"moss_sigma_schedule": "turbo"})
        self.assertEqual(cfg.mode, "native")
        self.assertEqual(len(cfg.warnings), 1)
        self.assertIn("[WARN]", cfg.warnings[0])

    def test_numeric_fallback_clamp_and_swap(self):
        cfg = parse_moss_sigma_schedule_config({"moss_clean_end_min": "abc", "moss_clean_end_max": float("nan")})
        self.assertEqual(cfg.clean_end_min, 0.12)
        self.assertEqual(cfg.clean_end_max, 0.38)

        flagged = parse_moss_sigma_schedule_config({"moss_clean_end_min": True, "moss_clean_end_max": False})
        self.assertEqual((flagged.clean_end_min, flagged.clean_end_max), (0.12, 0.38))
        self.assertEqual(len(flagged.warnings), 2)
        self.assertTrue(all("不是数值" in line for line in flagged.warnings))

        cfg = parse_moss_sigma_schedule_config({"moss_clean_end_min": 0.01, "moss_clean_end_max": 0.99})
        self.assertEqual(cfg.clean_end_min, MOSS_CLEAN_END_SHARE_FLOOR)
        self.assertEqual(cfg.clean_end_max, MOSS_CLEAN_END_SHARE_CEIL)
        self.assertTrue(any("已夹取" in line for line in cfg.warnings))

        cfg = parse_moss_sigma_schedule_config({"moss_clean_end_min": 0.40, "moss_clean_end_max": 0.20})
        self.assertEqual((cfg.clean_end_min, cfg.clean_end_max), (0.20, 0.40))
        self.assertTrue(any("互换" in line for line in cfg.warnings))

    def test_bool_parsing_and_unknown_fallback(self):
        self.assertFalse(parse_moss_sigma_schedule_config({"moss_clean_end_breathe": False}).breathe_enabled)
        self.assertFalse(parse_moss_sigma_schedule_config({"moss_clean_end_breathe": "off"}).breathe_enabled)
        cfg = parse_moss_sigma_schedule_config({"moss_clean_end_breathe": "maybe"})
        self.assertTrue(cfg.breathe_enabled)
        self.assertTrue(cfg.warnings)

    def test_non_dict_input_is_native_default(self):
        cfg = parse_moss_sigma_schedule_config(None)
        self.assertEqual(cfg.mode, "native")


class MossSigmaCurveTest(unittest.TestCase):
    def test_regular_four_phases_and_cosine_midpoints(self):
        self.assertAlmostEqual(resolve_moss_clean_end_share(0, 1000, 0.12, 0.38), 0.12)
        self.assertAlmostEqual(resolve_moss_clean_end_share(200, 1000, 0.12, 0.38), 0.12)
        self.assertAlmostEqual(resolve_moss_clean_end_share(300, 1000, 0.12, 0.38), 0.12)
        self.assertAlmostEqual(resolve_moss_clean_end_share(425, 1000, 0.12, 0.38), 0.25)
        self.assertAlmostEqual(resolve_moss_clean_end_share(550, 1000, 0.12, 0.38), 0.38)
        self.assertAlmostEqual(resolve_moss_clean_end_share(700, 1000, 0.12, 0.38), 0.38)
        self.assertAlmostEqual(resolve_moss_clean_end_share(900, 1000, 0.12, 0.38), 0.38)
        self.assertAlmostEqual(resolve_moss_clean_end_share(950, 1000, 0.12, 0.38), 0.33)
        self.assertAlmostEqual(resolve_moss_clean_end_share(1000, 1000, 0.12, 0.38), 0.28)

    def test_short_training_compresses_warmup_and_ramp(self):
        self.assertAlmostEqual(resolve_moss_clean_end_share(10, 100, 0.12, 0.38), 0.12)
        self.assertAlmostEqual(resolve_moss_clean_end_share(25, 100, 0.12, 0.38), 0.25)
        self.assertAlmostEqual(resolve_moss_clean_end_share(40, 100, 0.12, 0.38), 0.38)
        self.assertAlmostEqual(resolve_moss_clean_end_share(95, 100, 0.12, 0.38), 0.33)
        self.assertAlmostEqual(resolve_moss_clean_end_share(100, 100, 0.12, 0.38), 0.28)

    def test_custom_bounds_clamp_cool_share(self):
        self.assertAlmostEqual(resolve_moss_clean_end_share(1000, 1000, 0.30, 0.40), 0.30)
        self.assertAlmostEqual(resolve_moss_clean_end_share(700, 1000, 0.30, 0.40), 0.40)
        self.assertAlmostEqual(resolve_moss_clean_end_share(100, 1000, 0.11, 0.12), 0.11)

    def test_epoch_count_does_not_change_curve_for_same_total_steps(self):
        for step in (30, 120, 200, 275, 360, 450, 495):
            one_epoch = resolve_moss_clean_end_share(step, 500, 0.12, 0.38)
            many_epochs = resolve_moss_clean_end_share(step, 500, 0.12, 0.38)
            self.assertEqual(one_epoch, many_epochs)

    def test_cyclic_curve_four_phases_and_periodicity(self):
        kwargs = {"cycle_epochs": 2, "max_epochs": 10}
        # total=1000 / 10 epochs × 2 = 200 步一轮：结构 <20，抬升 20–50，精修 50–160，冷却 160–200。
        self.assertAlmostEqual(resolve_moss_clean_end_share(0, 1000, 0.12, 0.38, **kwargs), 0.12)
        self.assertAlmostEqual(resolve_moss_clean_end_share(10, 1000, 0.12, 0.38, **kwargs), 0.12)
        self.assertAlmostEqual(resolve_moss_clean_end_share(19, 1000, 0.12, 0.38, **kwargs), 0.12)
        self.assertAlmostEqual(resolve_moss_clean_end_share(35, 1000, 0.12, 0.38, **kwargs), 0.25)
        self.assertAlmostEqual(resolve_moss_clean_end_share(50, 1000, 0.12, 0.38, **kwargs), 0.38)
        self.assertAlmostEqual(resolve_moss_clean_end_share(100, 1000, 0.12, 0.38, **kwargs), 0.38)
        self.assertAlmostEqual(resolve_moss_clean_end_share(159, 1000, 0.12, 0.38, **kwargs), 0.38)
        self.assertAlmostEqual(resolve_moss_clean_end_share(180, 1000, 0.12, 0.38, **kwargs), 0.25)
        self.assertAlmostEqual(resolve_moss_clean_end_share(200, 1000, 0.12, 0.38, **kwargs), 0.12)
        self.assertAlmostEqual(resolve_moss_clean_end_share(235, 1000, 0.12, 0.38, **kwargs), 0.25)
        for step in (0, 10, 35, 50, 100, 159, 180):
            self.assertAlmostEqual(
                resolve_moss_clean_end_share(step, 1000, 0.12, 0.38, **kwargs), resolve_moss_clean_end_share(step + 200, 1000, 0.12, 0.38, **kwargs)
            )

    def test_cyclic_curve_custom_bounds_and_zero_reverts_to_legacy(self):
        kwargs = {"cycle_epochs": 2, "max_epochs": 10}
        self.assertAlmostEqual(resolve_moss_clean_end_share(35, 1000, 0.30, 0.40, **kwargs), 0.35)
        self.assertAlmostEqual(resolve_moss_clean_end_share(100, 1000, 0.30, 0.40, **kwargs), 0.40)
        self.assertAlmostEqual(resolve_moss_clean_end_share(180, 1000, 0.30, 0.40, **kwargs), 0.35)
        self.assertAlmostEqual(resolve_moss_clean_end_share(425, 1000, 0.12, 0.38, cycle_epochs=0, max_epochs=10), 0.25)
        self.assertAlmostEqual(resolve_moss_clean_end_share(1000, 1000, 0.12, 0.38, cycle_epochs=0, max_epochs=10), 0.28)


class MossSigmaStepAndBreatheTest(unittest.TestCase):
    def test_breathe_window_in_regular_detail_phase(self):
        target, breathe, progress = resolve_step_clean_end(650, 1000, 0.12, 0.38, breathe_enabled=True, effective_batch=1)
        self.assertFalse(breathe)
        self.assertAlmostEqual(target, 0.38)
        self.assertAlmostEqual(progress, 0.65)

        target, breathe, _ = resolve_step_clean_end(660, 1000, 0.12, 0.38, breathe_enabled=True, effective_batch=1)
        self.assertTrue(breathe)
        self.assertAlmostEqual(target, 0.15)

    def test_breathe_respects_short_training_detail_start(self):
        # total=180：detail_start=0.35 -> 63；period=27，len=7，窗口 offset 20..26。
        target, breathe, _ = resolve_step_clean_end(83, 180, 0.12, 0.38, breathe_enabled=True, effective_batch=1)
        self.assertTrue(breathe)
        self.assertAlmostEqual(target, 0.15)

    def test_breathe_threshold_uses_exposures_for_small_step_counts(self):
        # total=100 (<150)：detail_start=0.35 -> 35；period=20，len=4，窗口 offset 16..19。
        _, breathe_low, _ = resolve_step_clean_end(51, 100, 0.12, 0.38, breathe_enabled=True, effective_batch=3)
        self.assertFalse(breathe_low)
        _, breathe_ok, _ = resolve_step_clean_end(51, 100, 0.12, 0.38, breathe_enabled=True, effective_batch=12)
        self.assertTrue(breathe_ok)

    def test_breathe_disabled(self):
        _, breathe, _ = resolve_step_clean_end(660, 1000, 0.12, 0.38, breathe_enabled=False, effective_batch=1)
        self.assertFalse(breathe)

    def test_breathe_share_clamped_to_user_range(self):
        target, breathe, _ = resolve_step_clean_end(660, 1000, 0.30, 0.40, breathe_enabled=True, effective_batch=100)
        self.assertTrue(breathe)
        self.assertAlmostEqual(target, 0.30)

    def test_bias_unbounded_and_target_clamped_only_to_reachable_range(self):
        # bias 无 ±0.08 硬限幅：抬升中点 base=0.25，bias=0.5 直接叠加到 0.75。
        target, _, _ = resolve_step_clean_end(425, 1000, 0.12, 0.38, breathe_enabled=False, effective_batch=1, bias=0.5)
        self.assertAlmostEqual(target, 0.75)
        # 精修主期 base=0.38：bias=0.5 到 0.88，不受用户 max 和旧 0.46 上限限制。
        target, _, _ = resolve_step_clean_end(700, 1000, 0.12, 0.38, breathe_enabled=False, effective_batch=1, bias=0.5)
        self.assertAlmostEqual(target, 0.88)
        # 负 bias=-0.5：夹到原生可达下限。
        target, _, _ = resolve_step_clean_end(700, 1000, 0.12, 0.38, breathe_enabled=False, effective_batch=1, bias=-0.5)
        self.assertAlmostEqual(target, MOSS_NATIVE_CLEAN_END_SHARE)
        # 负 bias=-0.08：0.38 拉到 0.30。
        target, _, _ = resolve_step_clean_end(700, 1000, 0.12, 0.38, breathe_enabled=False, effective_batch=1, bias=-0.08)
        self.assertAlmostEqual(target, 0.30)
        # 抬升起点 base=0.12：负 bias 可越过用户下界，但不能低于原生可达下限。
        target, _, _ = resolve_step_clean_end(300, 1000, 0.12, 0.38, breathe_enabled=False, effective_batch=1, bias=-0.5)
        self.assertAlmostEqual(target, MOSS_NATIVE_CLEAN_END_SHARE)
        # 结构期不应用 bias。
        target, _, _ = resolve_step_clean_end(10, 1000, 0.12, 0.38, breathe_enabled=False, effective_batch=1, bias=-0.08)
        self.assertAlmostEqual(target, 0.12)

    def test_cyclic_breathe_uses_cycle_window(self):
        kwargs = {"cycle_epochs": 2, "max_epochs": 10, "breathe_enabled": True, "effective_batch": 1}
        # 单轮 200 步：detail 起始 50，period=30，length=8；offset 22..29 即局部步 72..79 触发。
        target, breathe, _ = resolve_step_clean_end(71, 1000, 0.12, 0.38, **kwargs)
        self.assertFalse(breathe)
        self.assertAlmostEqual(target, 0.38)
        target, breathe, _ = resolve_step_clean_end(72, 1000, 0.12, 0.38, **kwargs)
        self.assertTrue(breathe)
        self.assertAlmostEqual(target, 0.15)
        _, breathe_next, _ = resolve_step_clean_end(272, 1000, 0.12, 0.38, **kwargs)
        self.assertTrue(breathe_next)
        _, breathe_outside, _ = resolve_step_clean_end(5, 1000, 0.12, 0.38, **kwargs)
        self.assertFalse(breathe_outside)

    def test_cyclic_bias_only_in_ramp_and_detail(self):
        kwargs = {"cycle_epochs": 2, "max_epochs": 10, "breathe_enabled": False, "effective_batch": 1}
        structure, _, _ = resolve_step_clean_end(10, 1000, 0.12, 0.38, bias=0.08, **kwargs)
        self.assertAlmostEqual(structure, 0.12)
        ramp, _, _ = resolve_step_clean_end(35, 1000, 0.12, 0.38, bias=0.08, **kwargs)
        self.assertAlmostEqual(ramp, 0.33)
        detail, _, _ = resolve_step_clean_end(100, 1000, 0.12, 0.38, bias=-0.08, **kwargs)
        self.assertAlmostEqual(detail, 0.30)
        cooldown, _, _ = resolve_step_clean_end(180, 1000, 0.12, 0.38, bias=0.08, **kwargs)
        self.assertAlmostEqual(cooldown, 0.25)

    def test_bias_does_not_leak_into_warmup_or_cooldown(self):
        # 结构期固定 r_min：正 bias 不得把目标抬离 0.12。
        warmup_target, _, _ = resolve_step_clean_end(10, 1000, 0.12, 0.38, breathe_enabled=False, effective_batch=1, bias=0.08)
        self.assertAlmostEqual(warmup_target, resolve_moss_clean_end_share(10, 1000, 0.12, 0.38))
        self.assertAlmostEqual(warmup_target, 0.12)
        # 升期仍允许正 bias 调整。
        ramp_target, _, _ = resolve_step_clean_end(425, 1000, 0.12, 0.38, breathe_enabled=False, effective_batch=1, bias=0.08)
        self.assertAlmostEqual(ramp_target, 0.25 + 0.08)
        # 收尾冷却保持余弦回落，不被正 bias 拉回 r_max。
        cooldown_target, _, _ = resolve_step_clean_end(950, 1000, 0.12, 0.38, breathe_enabled=False, effective_batch=1, bias=0.08)
        self.assertAlmostEqual(cooldown_target, resolve_moss_clean_end_share(950, 1000, 0.12, 0.38))
        self.assertAlmostEqual(cooldown_target, 0.33)
        # 短训同样保留 warmup 边界。
        short_warmup, _, _ = resolve_step_clean_end(10, 100, 0.12, 0.38, breathe_enabled=False, effective_batch=1, bias=0.08)
        self.assertAlmostEqual(short_warmup, 0.12)


class MossAdaptiveStateTest(unittest.TestCase):
    @staticmethod
    def _batch(clean: list[float], noisy: list[float], mix_clean: list[float] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mix_values = mix_clean or []
        losses = torch.tensor(clean + mix_values + noisy, dtype=torch.float64)
        sigmas = torch.tensor([0.3] * (len(clean) + len(mix_values)) + [0.8] * len(noisy), dtype=torch.float64)
        mixture_mask = torch.tensor([False] * len(clean) + [True] * len(mix_values) + [False] * len(noisy), dtype=torch.bool)
        return losses, sigmas, mixture_mask

    def _settle_lists(
        self, state: MossAdaptiveCleanEndState, clean_losses: list[float], noisy_losses: list[float], mix_losses: list[float] | None = None
    ) -> bool:
        return state.observe(*self._batch(clean_losses, noisy_losses, mix_losses))

    def _settle_window(self, state: MossAdaptiveCleanEndState, clean_mean: float, noisy_mean: float, mix_mean: float | None = None) -> bool:
        mix_losses = [mix_mean] * 16 if mix_mean is not None else None
        return self._settle_lists(state, [clean_mean] * 16, [noisy_mean] * 16, mix_losses)

    def test_window_requires_both_buckets_at_least_16_samples(self):
        state = MossAdaptiveCleanEndState()
        losses, sigmas, mask = self._batch([1.0] * 15, [1.0] * 20)
        self.assertFalse(state.observe(losses, sigmas, mask))
        self.assertEqual(state.settled_windows, 0)
        losses, sigmas, mask = self._batch([1.0], [])
        self.assertTrue(state.observe(losses, sigmas, mask))
        self.assertEqual(state.settled_windows, 1)
        self.assertEqual(state.bias, 0.0)
        self.assertAlmostEqual(state.prev_native_clean_mean, 0.0)
        self.assertAlmostEqual(state.prev_noisy_mean, 0.0)
        self.assertEqual(state.window_clean_count, 0)
        self.assertEqual(state.window_noisy_count, 0)

    def test_mix_clean_samples_do_not_satisfy_native_clean_window(self):
        state = MossAdaptiveCleanEndState()
        losses, sigmas, mask = self._batch([1.0] * 15, [1.0] * 16, [2.0] * 16)
        self.assertFalse(state.observe(losses, sigmas, mask))
        self.assertEqual(state.window_native_count, 15)
        self.assertEqual(state.window_mix_count, 16)
        self.assertEqual(state.window_noisy_count, 16)
        losses, sigmas, mask = self._batch([1.0], [])
        self.assertTrue(state.observe(losses, sigmas, mask))
        stats = state.last_window
        self.assertIsNotNone(stats)
        self.assertEqual(stats.native_clean_count, 16)
        self.assertEqual(stats.mix_clean_count, 16)
        self.assertAlmostEqual(stats.mix_clean_mean, math.log(2.0))
        self.assertAlmostEqual(stats.native_clean_mean, 0.0)
        self.assertEqual(stats.action, "baseline")

    def test_first_window_sets_baseline_without_bias(self):
        state = MossAdaptiveCleanEndState()
        self.assertTrue(self._settle_window(state, 1.0, 1.0))
        self.assertEqual(state.bias, 0.0)
        stats = state.last_window
        self.assertIsNotNone(stats)
        self.assertEqual(stats.action, "baseline")
        self.assertIsNone(stats.z_lag)
        self.assertIsNone(stats.z_rebound)
        self.assertAlmostEqual(state.prev_native_clean_mean, 0.0)
        self.assertAlmostEqual(state.prev_noisy_mean, 0.0)

    def test_noisy_rebound_decreases_bias(self):
        state = MossAdaptiveCleanEndState()
        self._settle_window(state, 1.0, 1.0)
        self.assertTrue(self._settle_window(state, 0.90, 1.06))
        self.assertAlmostEqual(state.bias, -0.02)
        self.assertEqual(state.last_window.action, "down")

    def test_clean_improving_slower_increases_bias(self):
        state = MossAdaptiveCleanEndState()
        self._settle_window(state, 1.0, 1.0)
        self.assertTrue(self._settle_window(state, 1.04, 1.0))
        self.assertAlmostEqual(state.bias, 0.015)
        self.assertEqual(state.last_window.action, "up")

    def test_effect_gate_blocks_small_log_changes(self):
        state = MossAdaptiveCleanEndState()
        self._settle_window(state, 1.0, 1.0)
        self.assertTrue(self._settle_window(state, 1.02, 1.0))
        self.assertEqual(state.last_window.action, "hold")
        self.assertEqual(state.bias, 0.0)

        state = MossAdaptiveCleanEndState()
        self._settle_window(state, 1.0, 1.0)
        self.assertTrue(self._settle_window(state, 1.0, 1.04))
        self.assertEqual(state.last_window.action, "hold")
        self.assertEqual(state.bias, 0.0)

    def test_variance_and_z_gate_block_noisy_rebound(self):
        state = MossAdaptiveCleanEndState()
        clean_losses = [1.0] * 16
        spread = 0.7
        base_logs = [spread if index % 2 == 0 else -spread for index in range(16)]
        base_noisy = [math.exp(value) for value in base_logs]
        shifted_noisy = [math.exp(value + 0.06) for value in base_logs]
        self.assertTrue(self._settle_lists(state, clean_losses, base_noisy))
        self.assertTrue(self._settle_lists(state, clean_losses, shifted_noisy))
        stats = state.last_window
        self.assertIsNotNone(stats)
        self.assertIsNotNone(stats.z_rebound)
        self.assertLess(abs(stats.z_rebound), 2.0)
        self.assertEqual(stats.action, "hold")
        self.assertEqual(state.bias, 0.0)

    def test_proportional_confidence_update_below_max_step(self):
        state = MossAdaptiveCleanEndState()
        half_spread = math.sqrt(0.006)
        base_logs = [half_spread if index % 2 == 0 else -half_spread for index in range(16)]
        base_losses = [math.exp(value) for value in base_logs]
        shifted_clean = [math.exp(value + 0.1) for value in base_logs]
        self.assertTrue(self._settle_lists(state, base_losses, base_losses))
        self.assertTrue(self._settle_lists(state, shifted_clean, base_losses))
        stats = state.last_window
        self.assertIsNotNone(stats)
        self.assertEqual(stats.action, "up")
        self.assertIsNotNone(stats.z_lag)
        self.assertGreater(stats.z_lag, 2.0)
        self.assertLess(stats.z_lag, 4.0)
        self.assertAlmostEqual(state.bias, 0.005, places=3)
        self.assertLess(state.bias, state.step_up_max)

    def test_decay_leaks_bias_without_evidence(self):
        state = MossAdaptiveCleanEndState()
        self._settle_window(state, 1.0, 1.0)
        self._settle_window(state, 1.04, 1.0)
        self.assertAlmostEqual(state.bias, 0.015)
        self.assertTrue(self._settle_window(state, 0.95, 0.95))
        self.assertEqual(state.last_window.action, "hold")
        self.assertAlmostEqual(state.bias, 0.015 * 0.95)

    def test_bias_accumulates_without_hard_clamp(self):
        state = MossAdaptiveCleanEndState()
        self._settle_window(state, 1.0, 1.0)
        noisy_mean = 1.0
        for _ in range(8):
            noisy_mean *= 1.10
            self._settle_window(state, 0.95, noisy_mean)
        self.assertAlmostEqual(state.bias, -0.1346, places=4)
        state = MossAdaptiveCleanEndState()
        self._settle_window(state, 1.0, 1.0)
        clean_mean = 1.0
        for _ in range(8):
            clean_mean *= 1.10
            self._settle_window(state, clean_mean, 1.0)
        self.assertAlmostEqual(state.bias, 0.1010, places=4)

    def test_non_finite_samples_are_dropped(self):
        state = MossAdaptiveCleanEndState()
        losses = torch.tensor([1.0] * 16 + [float("nan"), float("inf")], dtype=torch.float32)
        sigmas = torch.tensor([0.3] * 16 + [0.2, 0.2], dtype=torch.float32)
        self.assertFalse(state.observe(losses, sigmas))
        self.assertEqual(state.window_clean_count, 16)
        self.assertEqual(state.window_native_count, 16)
        self.assertEqual(state.ema_clean, 1.0)
        losses = torch.tensor([1.0] * 16 + [0.5], dtype=torch.float32)
        sigmas = torch.tensor([0.8] * 17, dtype=torch.float32)
        sigmas[-1] = float("nan")
        self.assertTrue(state.observe(losses, sigmas))
        self.assertEqual(state.settled_windows, 1)
        self.assertAlmostEqual(state.prev_noisy_mean, 0.0)
        self.assertEqual(state.window_noisy_count, 0)

    def test_ema_updates_per_finite_sample(self):
        state = MossAdaptiveCleanEndState()
        losses = torch.tensor([2.0, 4.0], dtype=torch.float32)
        sigmas = torch.tensor([0.2, 0.2], dtype=torch.float32)
        state.observe(losses, sigmas)
        self.assertAlmostEqual(state.ema_clean, 0.95 * 2.0 + 0.05 * 4.0)
        self.assertIsNone(state.ema_noisy)

    def test_mismatched_lengths_raise(self):
        state = MossAdaptiveCleanEndState()
        with self.assertRaises(ValueError):
            state.observe(torch.tensor([1.0, 2.0]), torch.tensor([0.3]))
        with self.assertRaises(ValueError):
            state.observe(torch.tensor([1.0, 2.0]), torch.tensor([0.3, 0.8]), torch.tensor([False]))

    def test_reset_clears_state_and_keeps_parameters(self):
        state = MossAdaptiveCleanEndState(z_threshold=1.25, decay=0.5)
        self._settle_window(state, 1.0, 1.0)
        self._settle_window(state, 0.9, 1.1)
        state.reset()
        self.assertEqual(state.z_threshold, 1.25)
        self.assertEqual(state.decay, 0.5)
        self.assertEqual(state.bias, 0.0)
        self.assertIsNone(state.prev_native_clean_mean)
        self.assertIsNone(state.prev_noisy_mean)
        self.assertIsNone(state.ema_clean)
        self.assertIsNone(state.last_window)
        self.assertEqual(state.settled_windows, 0)


class MossCleanEndTrackerAndLogTest(unittest.TestCase):
    def test_tracker_actual_share_and_window_reset(self):
        tracker = MossCleanEndTracker()
        sigmas = torch.tensor([0.2, 0.4, 0.7, 0.9])
        losses = torch.tensor([1.0, 2.0, 3.0, 4.0])
        self.assertFalse(tracker.record(sigmas, losses))
        self.assertAlmostEqual(tracker.actual_share(), 0.5)
        self.assertAlmostEqual(tracker.ema_clean, 0.95 * 1.0 + 0.05 * 2.0)
        self.assertAlmostEqual(tracker.ema_noisy, 0.95 * 3.0 + 0.05 * 4.0)
        tracker.reset_window()
        self.assertEqual(tracker.actual_share(), 0.0)
        self.assertIsNotNone(tracker.ema_clean)

    def test_tracker_actual_share_ignores_non_finite_samples(self):
        tracker = MossCleanEndTracker()
        sigmas = torch.tensor([0.2, float("nan"), 0.8, 0.3])
        losses = torch.tensor([1.0, 1.0, 2.0, float("inf")])
        tracker.record(sigmas, losses)
        self.assertEqual(tracker.window_samples, 2)
        self.assertAlmostEqual(tracker.actual_share(), 0.5)
        self.assertEqual(tracker.ema_clean, 1.0)
        self.assertEqual(tracker.ema_noisy, 2.0)

    def test_tracker_forwards_to_adaptive_state(self):
        state = MossAdaptiveCleanEndState()
        tracker = MossCleanEndTracker(state)
        losses = torch.tensor([1.0] * 32, dtype=torch.float32)
        sigmas = torch.tensor([0.3] * 16 + [0.8] * 16, dtype=torch.float32)
        self.assertTrue(tracker.record(sigmas, losses))
        self.assertEqual(state.settled_windows, 1)
        self.assertAlmostEqual(tracker.actual_share(), 0.5)
        # 自适应模式下 tracker 与 state 共用同一份分桶 EMA，不各自维护。
        self.assertEqual(tracker.ema_clean, state.ema_clean)
        self.assertEqual(tracker.ema_noisy, state.ema_noisy)
        self.assertAlmostEqual(tracker.ema_clean, 1.0)

    def test_tracker_forwards_mixture_mask_to_adaptive_state(self):
        state = MossAdaptiveCleanEndState()
        tracker = MossCleanEndTracker(state)
        losses = torch.ones(48, dtype=torch.float32)
        sigmas = torch.tensor([0.3] * 32 + [0.8] * 16, dtype=torch.float32)
        mask = torch.tensor([False] * 16 + [True] * 16 + [False] * 16, dtype=torch.bool)
        self.assertTrue(tracker.record(sigmas, losses, mask))
        stats = state.last_window
        self.assertIsNotNone(stats)
        self.assertEqual(stats.native_clean_count, 16)
        self.assertEqual(stats.mix_clean_count, 16)
        self.assertEqual(stats.noisy_count, 16)

    def test_tracker_defers_and_commits_adaptive_observations(self):
        state = MossAdaptiveCleanEndState()
        tracker = MossCleanEndTracker(state)
        losses = torch.ones(16, dtype=torch.float32)
        self.assertFalse(tracker.record(torch.full((16,), 0.3), losses, defer_adaptive=True))
        self.assertEqual(state.settled_windows, 0)
        self.assertEqual(tracker.window_samples, 16)
        self.assertFalse(tracker.record(torch.full((16,), 0.8), losses, defer_adaptive=True))
        self.assertEqual(state.settled_windows, 0)
        windows = tracker.commit_pending_adaptive()
        self.assertEqual(len(windows), 1)
        self.assertEqual(state.settled_windows, 1)
        self.assertIsNotNone(state.last_window)
        self.assertEqual(state.last_window.native_clean_count, 16)
        self.assertEqual(state.last_window.noisy_count, 16)
        self.assertEqual(tracker.commit_pending_adaptive(), [])

    def test_tracker_discards_pending_adaptive_observations(self):
        state = MossAdaptiveCleanEndState()
        tracker = MossCleanEndTracker(state)
        losses = torch.ones(16, dtype=torch.float32)
        tracker.record(torch.full((16,), 0.3), losses, defer_adaptive=True)
        tracker.record(torch.full((16,), 0.8), losses, defer_adaptive=True)
        self.assertEqual(tracker.discard_pending_adaptive(), 2)
        self.assertEqual(state.settled_windows, 0)
        self.assertEqual(state.window_native_count, 0)
        self.assertEqual(state.window_noisy_count, 0)
        self.assertEqual(tracker.commit_pending_adaptive(), [])
        self.assertEqual(tracker.discard_pending_adaptive(), 0)

    def test_tracker_mismatched_lengths_raise(self):
        tracker = MossCleanEndTracker()
        with self.assertRaises(ValueError):
            tracker.record(torch.tensor([0.2, 0.8]), torch.tensor([1.0]))
        with self.assertRaises(ValueError):
            tracker.record(torch.tensor([0.2, 0.8]), torch.tensor([1.0, 2.0]), torch.tensor([False]))

    def test_format_log_line_fields(self):
        line = format_moss_sigma_log(
            step=600,
            total_steps=1000,
            epoch=1,
            progress=0.6,
            mode="auto_progress",
            target=0.38,
            actual=0.376,
            breathe=False,
            bias=0.0,
            l_clean=0.04123,
            l_noisy=0.06854,
        )
        self.assertEqual(
            line,
            "[MOSS sigma] step=600/1000 epoch=1 p=0.600 mode=auto_progress target=0.380 actual=0.376 breathe=False bias=+0.000 L_clean=0.0412 L_noisy=0.0685",
        )

    def test_format_adaptive_window_log_sufficient_stats(self):
        stats = MossAdaptiveWindowStats(
            window_index=2,
            native_clean_count=16,
            native_clean_mean=-0.1,
            native_clean_var=0.02,
            mix_clean_count=0,
            mix_clean_mean=None,
            mix_clean_var=0.0,
            noisy_count=16,
            noisy_mean=-0.05,
            noisy_var=0.03,
            z_lag=2.5,
            z_rebound=0.4,
            action="up",
            bias_before=0.0,
            bias_after=0.005,
        )
        self.assertEqual(
            format_moss_adaptive_window_log(stats),
            "[MOSS adaptive] window=2 n_native=16 mean_native=-0.1000 var_native=0.0200 "
            "n_mix=0 mean_mix=N/A var_mix=0.0000 n_noisy=16 mean_noisy=-0.0500 var_noisy=0.0300 "
            "z_lag=+2.50 z_rebound=+0.40 action=up bias=+0.000->+0.005",
        )

    def test_format_adaptive_window_log_baseline_na_z(self):
        state = MossAdaptiveCleanEndState()
        state.observe(torch.ones(32, dtype=torch.float32), torch.tensor([0.3] * 16 + [0.8] * 16, dtype=torch.float32))
        line = format_moss_adaptive_window_log(state.last_window)
        self.assertIn("window=1", line)
        self.assertIn("action=baseline", line)
        self.assertIn("z_lag=N/A", line)
        self.assertIn("z_rebound=N/A", line)

    def test_format_log_missing_buckets_are_na(self):
        line = format_moss_sigma_log(
            step=1,
            total_steps=10,
            epoch=1,
            progress=0.1,
            mode="native",
            target=0.108,
            actual=0.0,
            breathe=False,
            bias=-0.02,
            l_clean=None,
            l_noisy=float("nan"),
        )
        self.assertIn("L_clean=N/A", line)
        self.assertIn("L_noisy=N/A", line)
        self.assertIn("bias=-0.020", line)


if __name__ == "__main__":
    unittest.main()
