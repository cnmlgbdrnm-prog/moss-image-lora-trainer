"""MOSS 显存守卫契约测试 — 预算估算、降级顺序与红线。

被测对象：lib.moss_vram_guard
覆盖边界：实测校准的 NF4 512²/rank8 估算峰值 3528 MiB；空闲低于 7000 MiB 必须
拒绝启动，7000 MiB 本身必须放行；BF16 请求在 8 GiB 上必须降到 NF4；rank 与
batch 必须进入估算并参与降级；非方形画布按宽×高面积估算，不按长边方形高估；
降级顺序按 batch → max_seq → rank → 8-bit AdamW → 分辨率 → NF4；12 档全走完时
最后一档必须被评估；1536² 在 8GB 上必须降级、在 16GB 上必须保留；门槛按
设备总量缩放；红线不得低于目标线；监控关闭时返回 disabled。
测试约束：纯逻辑；不初始化 CUDA。
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib.moss_vram_guard import (
    CUDA_OVERHEAD_MIB,
    MOSS_LORA_MIB_RANK8,
    MOSS_NF4_WEIGHT_MIB,
    StepVramMonitor,
    TrainingPlan,
    VramGuardError,
    _degrade_steps,
    describe_plan,
    estimate_peak_mib,
    evaluate_step_reading,
    fit_plan,
    resolve_guard_thresholds,
)


class MossVramEstimateTest(unittest.TestCase):
    def test_nf4_512_rank8_matches_measured_calibration(self):
        self.assertEqual(estimate_peak_mib(TrainingPlan()), 3528)

    def test_bf16_exceeds_eight_gib(self):
        self.assertEqual(estimate_peak_mib(TrainingPlan(nf4=False)), 10601)

    def test_swap_does_not_reduce_estimate(self):
        # NF4 下 block swap 实测净负收益，预算不再把它当减项。
        self.assertEqual(estimate_peak_mib(TrainingPlan(blocks_to_swap=8)), 3528)

    def test_long_text_increases_activation_budget(self):
        self.assertEqual(estimate_peak_mib(TrainingPlan(max_text_length=4096)), 3864)

    def test_rank_scales_lora_budget(self):
        rank8 = estimate_peak_mib(TrainingPlan(rank=8))
        rank32 = estimate_peak_mib(TrainingPlan(rank=32))
        rank256 = estimate_peak_mib(TrainingPlan(rank=256))
        self.assertEqual(rank32 - rank8, 216)  # (32-8) × 9 MiB/rank
        self.assertGreater(rank256, rank32)

    def test_batch_scales_activation_budget(self):
        single = estimate_peak_mib(TrainingPlan())
        doubled = estimate_peak_mib(TrainingPlan(batch_size=2))
        self.assertEqual(doubled - single, 320)

    def test_include_root_adds_lora_budget(self):
        base = estimate_peak_mib(TrainingPlan())
        rooted = estimate_peak_mib(TrainingPlan(include_root=True))
        self.assertEqual(rooted - base, 7)  # 72 × 1.1 向上取整

    def test_high_resolution_applies_safety_factor(self):
        # 1536² 在 8GB 实测会触发共享内存换页；估算必须高于目标线。
        self.assertGreater(estimate_peak_mib(TrainingPlan(resolution=1536, rank=32, max_text_length=256)), 7168)
        # 1024² 实测可跑；估算必须低于目标线。
        self.assertLessEqual(estimate_peak_mib(TrainingPlan(resolution=1024, rank=32, max_text_length=256)), 7168)

    def test_non_square_uses_area_not_max_edge(self):
        """768×1024 必须按面积（1024² 的 75%）估算，而不是按长边方形。"""
        fixed = MOSS_NF4_WEIGHT_MIB + CUDA_OVERHEAD_MIB + int(round(MOSS_LORA_MIB_RANK8))
        non_square = estimate_peak_mib(TrainingPlan(resolution=768, resolution_h=1024)) - fixed
        square = estimate_peak_mib(TrainingPlan(resolution=1024)) - fixed
        self.assertLess(non_square, square)
        self.assertAlmostEqual(non_square / square, 0.75, places=2)


class MossGuardThresholdTest(unittest.TestCase):
    def test_eight_gib_keeps_existing_thresholds(self):
        self.assertEqual(resolve_guard_thresholds(8192), (7168, 7373, 7000))

    def test_larger_cards_scale_with_total_memory(self):
        self.assertEqual(resolve_guard_thresholds(16384), (15360, 15565, 15192))
        self.assertEqual(resolve_guard_thresholds(24576), (23552, 23757, 23384))


class MossVramFitTest(unittest.TestCase):
    def test_free_below_start_gate_raises(self):
        with self.assertRaises(VramGuardError) as context:
            fit_plan(TrainingPlan(), free_mib=6999)
        self.assertIn("7000", str(context.exception))

    def test_free_equal_to_start_gate_is_allowed(self):
        # 门槛语义是「低于才拒绝」；7000 本身必须放行。
        self.assertEqual(fit_plan(TrainingPlan(), free_mib=7000), TrainingPlan())

    def test_process_level_baseline_passes_start_gate(self):
        # nvidia-smi 7300 MiB 时进程内 mem_get_info 实测 7113 MiB；
        # 门槛若仍按 7300 判定，目标机永远无法启动。
        fitted = fit_plan(TrainingPlan(), free_mib=7113)
        self.assertEqual(fitted, TrainingPlan())

    def test_batch_degrades_before_other_steps(self):
        fitted = fit_plan(TrainingPlan(batch_size=2), free_mib=7300, target_mib=3600)
        self.assertEqual(fitted.batch_size, 1)
        self.assertEqual(fitted.rank, 8)
        self.assertEqual(fitted.resolution, 512)
        self.assertLessEqual(estimate_peak_mib(fitted), 3600)

    def test_bf16_request_degrades_to_nf4(self):
        fitted = fit_plan(TrainingPlan(nf4=False), free_mib=7300)
        self.assertTrue(fitted.nf4)
        self.assertLessEqual(estimate_peak_mib(fitted), 7168)

    def test_1536_degrades_on_eight_gib(self):
        request = TrainingPlan(resolution=1536, rank=32, max_text_length=256)
        fitted = fit_plan(request, free_mib=7300)
        self.assertNotEqual(fitted, request)
        self.assertEqual(fitted.resolution, 1280)
        self.assertLessEqual(estimate_peak_mib(fitted), 7168)

    def test_1536_survives_on_sixteen_gib(self):
        request = TrainingPlan(resolution=1536, rank=32, max_text_length=256)
        fitted = fit_plan(
            request,
            free_mib=16000,
            target_mib=15360,
            start_free_mib=15184,
            total_mib=16384,
        )
        self.assertEqual(fitted.resolution, 1536)
        self.assertLessEqual(estimate_peak_mib(fitted), 15360)

    def test_long_text_degrades_max_seq_first(self):
        fitted = fit_plan(TrainingPlan(max_text_length=4096), free_mib=7300, target_mib=3600)
        self.assertEqual(fitted.max_text_length, 256)
        self.assertEqual(fitted.rank, 8)
        self.assertLessEqual(estimate_peak_mib(fitted), 3600)

    def test_high_rank_degrades(self):
        fitted = fit_plan(
            TrainingPlan(rank=16, max_text_length=256),
            free_mib=7300,
            target_mib=3550,
        )
        self.assertLess(fitted.rank, 16)
        self.assertLessEqual(estimate_peak_mib(fitted), 3550)

    def test_rank_degrade_preserves_alpha_ratio(self):
        steps = list(_degrade_steps(TrainingPlan(rank=16, alpha=16)))
        rank_steps = [plan for plan, label in steps if label.startswith("rank")]
        self.assertEqual(
            [(plan.rank, plan.alpha) for plan in rank_steps],
            [(8, 8), (4, 4), (2, 2)],
        )

    def test_rank_degrade_scales_nonunit_alpha_ratio(self):
        steps = list(_degrade_steps(TrainingPlan(rank=8, alpha=16)))
        rank_steps = [plan for plan, label in steps if label.startswith("rank")]
        self.assertEqual(
            [(plan.rank, plan.alpha) for plan in rank_steps],
            [(4, 8), (2, 4)],
        )

    def test_fit_plan_keeps_alpha_rank_ratio(self):
        fitted = fit_plan(
            TrainingPlan(rank=16, alpha=16, max_text_length=256),
            free_mib=7300,
            target_mib=3550,
        )
        self.assertLess(fitted.rank, 16)
        self.assertAlmostEqual(fitted.alpha / fitted.rank, 1.0)

    def test_unreachable_target_raises(self):
        with self.assertRaises(VramGuardError):
            fit_plan(TrainingPlan(), free_mib=7300, target_mib=1000)

    def test_deep_degrade_evaluates_last_generated_step(self):
        """12 档全走完时，最后一档（256²）必须被评估后返回，而不是直接抛错。"""
        request = TrainingPlan(
            resolution=1536,
            rank=32,
            alpha=32,
            max_text_length=4096,
            nf4=False,
            batch_size=4,
            optimizer="adamw",
        )
        fitted = fit_plan(request, free_mib=7300, target_mib=3300)
        self.assertEqual(fitted.resolution, 256)
        self.assertLessEqual(estimate_peak_mib(fitted), 3300)

    def test_describe_plan_contains_estimate(self):
        self.assertIn("估算峰值", describe_plan(TrainingPlan()))


class MossStepMonitorTest(unittest.TestCase):
    def test_disabled_monitor_returns_disabled(self):
        monitor = StepVramMonitor(enabled=False)
        monitor.start_step()
        reading = monitor.end_step(1)
        self.assertEqual(reading.status, "disabled")

    def test_redline_must_exceed_target(self):
        with self.assertRaises(VramGuardError):
            StepVramMonitor(target_mib=7168, redline_mib=7168, enabled=False)


class MossStepReadingTest(unittest.TestCase):
    def test_ok_when_device_used_under_target(self):
        reading = evaluate_step_reading(
            step=1, allocated_peak_mib=3360, device_used_mib=4684,
            device_free_mib=3508, device_total_mib=8192,
            target_mib=7168, redline_mib=7373,
        )
        self.assertEqual(reading.status, "ok")
        self.assertEqual(reading.allocated_peak_mib, 3360)
        self.assertEqual(reading.device_free_mib, 3508)

    def test_warn_when_device_used_between_target_and_redline(self):
        reading = evaluate_step_reading(
            step=2, allocated_peak_mib=3360, device_used_mib=7200,
            device_free_mib=992, device_total_mib=8192,
            target_mib=7168, redline_mib=7373,
        )
        self.assertEqual(reading.status, "warn")

    def test_redline_uses_device_used_not_process_allocated(self):
        # 本进程只分配 3360 MiB，但桌面进程把设备总占用推到 7400 MiB：
        # 用进程分配峰值判红线会漏报，必须按设备总占用中止。
        with self.assertRaises(VramGuardError):
            evaluate_step_reading(
                step=7, allocated_peak_mib=3360, device_used_mib=7400,
                device_free_mib=792, device_total_mib=8192,
                target_mib=7168, redline_mib=7373,
            )

    def test_device_used_equal_to_redline_is_not_over(self):
        reading = evaluate_step_reading(
            step=8, allocated_peak_mib=3360, device_used_mib=7373,
            device_free_mib=819, device_total_mib=8192,
            target_mib=7168, redline_mib=7373,
        )
        self.assertEqual(reading.status, "warn")


if __name__ == "__main__":
    unittest.main()
