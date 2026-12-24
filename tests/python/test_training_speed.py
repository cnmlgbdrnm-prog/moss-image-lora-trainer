"""训练速度计时回归：排除保存与预览耗时，保留真实训练慢步和滑动历史。

职责：验证 SpeedTracker 的暂停、嵌套、异常与重置行为，并通过真实 MOSS
训练入口核对按步、按轮保存采样和梯度累积的计时边界。
输入输出：手动单调时钟与微小 CPU 模型 → 速度数值、训练日志及真实临时产物。
依赖：unittest、现有 MOSS CPU 训练夹具；仅替换时间、设备与外部模型依赖。
副作用：临时目录内生成 checkpoint 和预览图；测试结束清理，不加载真实权重。
"""

import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import safetensors.torch
import torch

SCRIPT_DIR = Path(__file__).resolve().parents[2] / "data" / "training-scripts"
sys.path.insert(0, str(SCRIPT_DIR))

from lib import metrics
import test_moss_train_network as moss_entry_tests


class ManualClock:
    """由测试中的实际工作推进时间，不依赖被测代码读取时钟的次数。"""

    def __init__(self):
        self.seconds = 0.0

    def monotonic(self):
        return self.seconds

    def advance(self, seconds):
        self.seconds += seconds


class SpeedTrackerTest(unittest.TestCase):
    """直接使用真实计时器，只替换 metrics 模块自己的时钟绑定。"""

    def setUp(self):
        self.clock = ManualClock()
        clock_patch = patch.object(metrics, "time", SimpleNamespace(monotonic=self.clock.monotonic))
        clock_patch.start()
        self.addCleanup(clock_patch.stop)

    def test_first_tick_and_zero_elapsed_keep_existing_behavior(self):
        tracker = metrics.SpeedTracker()
        self.assertEqual(tracker.tick(), 0.0)
        self.assertEqual(tracker.tick(), 0.0)

    def test_custom_window_uses_only_latest_intervals(self):
        tracker = metrics.SpeedTracker(window=2)
        tracker.tick()
        self.clock.advance(30)
        tracker.tick()
        self.clock.advance(10)
        self.assertAlmostEqual(tracker.tick(), 2 / 40)
        self.clock.advance(20)
        self.assertAlmostEqual(tracker.tick(), 2 / 30)

    def test_exclusion_preserves_twenty_step_history_and_real_slow_step(self):
        tracker = metrics.SpeedTracker()
        tracker.tick()
        for _ in range(20):
            self.clock.advance(28)
            self.assertAlmostEqual(tracker.tick(), 1 / 28)

        with tracker.exclude_time():
            self.clock.advance(280)
        self.clock.advance(56)
        self.assertAlmostEqual(tracker.tick(), 20 / (19 * 28 + 56))

        for _ in range(19):
            self.clock.advance(28)
            self.assertAlmostEqual(tracker.tick(), 20 / (19 * 28 + 56))
        self.clock.advance(28)
        self.assertAlmostEqual(tracker.tick(), 1 / 28)

    def test_only_time_inside_exclusion_is_removed(self):
        tracker = metrics.SpeedTracker()
        tracker.tick()
        self.clock.advance(7)
        with tracker.exclude_time():
            self.clock.advance(120)
        self.clock.advance(21)
        self.assertAlmostEqual(tracker.tick(), 1 / 28)

    def test_multiple_and_nested_exclusions_do_not_double_subtract(self):
        tracker = metrics.SpeedTracker()
        tracker.tick()
        self.clock.advance(3)
        with tracker.exclude_time():
            self.clock.advance(40)
            with tracker.exclude_time():
                self.clock.advance(80)
            self.clock.advance(40)
        self.clock.advance(4)
        with tracker.exclude_time():
            self.clock.advance(100)
        self.clock.advance(7)
        self.assertAlmostEqual(tracker.tick(), 1 / 14)

    def test_exception_propagates_and_later_training_is_counted(self):
        tracker = metrics.SpeedTracker()
        tracker.tick()
        with self.assertRaisesRegex(RuntimeError, "save failed"):
            with tracker.exclude_time():
                self.clock.advance(100)
                raise RuntimeError("save failed")
        self.clock.advance(12)
        self.assertAlmostEqual(tracker.tick(), 1 / 12)

    def test_cancellation_restores_clock_in_finally(self):
        tracker = metrics.SpeedTracker()
        tracker.tick()
        with self.assertRaises(KeyboardInterrupt):
            with tracker.exclude_time():
                self.clock.advance(90)
                raise KeyboardInterrupt()
        self.clock.advance(15)
        self.assertAlmostEqual(tracker.tick(), 1 / 15)

    def test_reset_starts_a_fresh_window_after_exclusion(self):
        tracker = metrics.SpeedTracker()
        tracker.tick()
        self.clock.advance(10)
        tracker.tick()
        with tracker.exclude_time():
            self.clock.advance(90)
        tracker.reset()
        self.assertEqual(tracker.tick(), 0.0)
        self.clock.advance(20)
        self.assertAlmostEqual(tracker.tick(), 1 / 20)


class MossTrainingSpeedIntegrationTest(unittest.TestCase):
    """复用夹具而不继承其测试；训练、保存、采样与日志都执行真实实现。"""

    def setUp(self):
        moss_entry_tests.reset_accelerate_state()
        self.harness = moss_entry_tests.TrainingLoopEndToEndTest("test_two_step_training_writes_checkpoints_and_final_sidecar")
        self.harness.setUp()
        self.addCleanup(self.harness.tearDown)
        self.clock = ManualClock()

    def _run_timed_training(self, config, training_seconds=None):
        durations = iter(training_seconds) if training_seconds is not None else None
        events = {"train": 0, "sample": 0, "weights": 0, "state": 0}
        handles = []
        real_model = moss_entry_tests.tiny_moss_model
        real_save_weights = safetensors.torch.save_file
        real_save_state = torch.save

        def record_forward(model, _inputs):
            self.assertEqual(next(model.parameters()).device.type, "cpu")
            if model.training:
                events["train"] += 1
                self.clock.advance(next(durations) if durations is not None else 7)
            else:
                events["sample"] += 1
                self.clock.advance(90)

        def timed_model(*args, **kwargs):
            model = real_model(*args, **kwargs)
            handles.append(model.register_forward_pre_hook(record_forward))
            return model

        def timed_save_weights(*args, **kwargs):
            events["weights"] += 1
            self.clock.advance(20)
            return real_save_weights(*args, **kwargs)

        def timed_save_state(*args, **kwargs):
            events["state"] += 1
            self.clock.advance(40)
            return real_save_state(*args, **kwargs)

        try:
            with (
                patch.dict(os.environ, {"ACCELERATE_USE_CPU": "true"}),
                patch("torch.cuda.is_available", return_value=False),
                patch.object(metrics, "time", SimpleNamespace(monotonic=self.clock.monotonic)),
                patch.object(moss_entry_tests, "tiny_moss_model", side_effect=timed_model),
                patch("safetensors.torch.save_file", side_effect=timed_save_weights),
                patch("torch.save", side_effect=timed_save_state),
            ):
                output = self.harness._run_train(config)
        finally:
            for handle in handles:
                handle.remove()

        speeds = {}
        for line in output.splitlines():
            match = re.match(r"step (\d+)/.* speed: ([0-9.]+)(s/it|it/s)", line)
            if match:
                value = float(match.group(2))
                speeds[int(match.group(1))] = value if match.group(3) == "s/it" else (1 / value if value else 0.0)
        self.assertIn("设备=cpu", output)
        self.assertGreater(events["sample"], 0)
        self.assertGreater(events["weights"], 0)
        self.assertGreater(events["state"], 0)
        self.assertTrue(list(Path(self.harness.out_dir).glob("samples/*.png")))
        self.assertTrue(list(Path(self.harness.out_dir).glob("*_state.pt")))
        return speeds, events

    def _sample_config(self, **overrides):
        config = self.harness._config(
            max_train_steps=4,
            max_train_epochs=2,
            save_every_n_steps=0,
            save_every_n_epochs=0,
            sample_every_n_steps=0,
            sample_every_n_epochs=0,
            sample_prompts=["a cat"],
            sample_width=64,
            sample_height=64,
            sample_steps=1,
            sample_cfg=1.0,
            sample_uncond_skip_layers=[],
        )
        config["training"].update(overrides)
        return config

    def test_step_checkpoint_and_sample_time_are_excluded(self):
        config = self._sample_config(save_every_n_steps=1, sample_every_n_steps=1)
        speeds, events = self._run_timed_training(config)
        self.assertEqual(speeds, {1: 0.0, 2: 7.0, 3: 7.0, 4: 7.0})
        self.assertEqual(events["train"], 4)
        self.assertEqual(events["sample"], 4)

    def test_epoch_checkpoint_and_sample_time_are_excluded(self):
        config = self._sample_config(save_every_n_epochs=1, sample_every_n_epochs=1)
        speeds, events = self._run_timed_training(config)
        self.assertEqual(speeds, {1: 0.0, 2: 7.0, 3: 7.0, 4: 7.0})
        self.assertEqual(events["train"], 4)
        self.assertEqual(events["sample"], 2)

    def test_gradient_accumulation_keeps_optimizer_step_units(self):
        config = self._sample_config(max_train_steps=3, max_train_epochs=3, gradient_accumulation_steps=2, save_every_n_epochs=1, sample_every_n_epochs=1)
        speeds, events = self._run_timed_training(config)
        self.assertEqual(speeds, {1: 0.0, 2: 14.0, 3: 14.0})
        self.assertEqual(events["train"], 6)
        self.assertEqual(events["sample"], 3)

    def test_real_slow_first_step_after_sampling_stays_in_history(self):
        config = self._sample_config(save_every_n_epochs=1, sample_every_n_epochs=1)
        speeds, _events = self._run_timed_training(config, training_seconds=[7, 7, 21, 7])
        self.assertEqual(speeds, {1: 0.0, 2: 7.0, 3: 14.0, 4: 11.7})


if __name__ == "__main__":
    unittest.main()
