"""flow loss 配置与 sigma_sqrt 权重保护测试。

被测对象：lib.anima_network_support.get_huber_threshold /
          resolve_flow_loss_settings / compute_loss_weighting。
覆盖边界：缺省与字符串归一化，Huber 阈值拒绝零/负/非有限参数，exp 别名，
          sigma_sqrt 在极低 sigma 处被夹到权重上限 100，cosmap/uniform 保持原值。
测试约束：纯逻辑，无 CUDA。
"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

import torch

from lib.anima_network_support import (
    compute_loss_weighting,
    get_huber_threshold,
    resolve_flow_loss_settings,
)


class FlowLossSettingsTest(unittest.TestCase):
    def test_defaults_and_normalization(self):
        self.assertEqual(resolve_flow_loss_settings({}), ("l2", 0.1, 1.0, "exponential", "uniform"))
        custom = resolve_flow_loss_settings(
            {"loss_type": " Smooth_L1 ", "huber_c": "0.25", "huber_scale": 2, "huber_schedule": " Constant ", "weighting_scheme": " COSMAP "}
        )
        self.assertEqual(custom, ("smooth_l1", 0.25, 2.0, "constant", "cosmap"))

    def test_sigma_sqrt_weights_are_capped(self):
        sigmas = torch.tensor([0.0, 1e-6, 1e-4, 1e-2, 0.05, 0.1, 0.5, 1.0])
        weights = compute_loss_weighting("sigma_sqrt", sigmas)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertLessEqual(float(weights.max()), 100.0)
        self.assertGreaterEqual(float(weights[0]), 99.999)
        self.assertGreaterEqual(float(weights[5]), 99.999)
        self.assertAlmostEqual(float(weights[-2]), 4.0, places=5)
        self.assertAlmostEqual(float(weights[-1]), 1.0, places=6)
        self.assertTrue(torch.all(weights[:-1] >= weights[1:]))

    def test_cosmap_and_uniform_unchanged(self):
        sigmas = torch.tensor([0.01, 0.5, 1.0])
        cosmap = compute_loss_weighting("cosmap", sigmas)
        expected = 2 / (math.pi * (1 - 2 * sigmas + 2 * sigmas**2))
        self.assertTrue(torch.allclose(cosmap, expected))
        uniform = compute_loss_weighting("uniform", sigmas)
        self.assertTrue(torch.equal(uniform, torch.ones_like(sigmas)))


class GetHuberThresholdTest(unittest.TestCase):
    def test_schedule_exp_alias_and_case_insensitive(self):
        timesteps = torch.tensor([0.0, 250.0, 999.0])
        expected = get_huber_threshold(timesteps, "huber", 0.1, 1.0, "exponential")
        for schedule in ("exp", " EXP ", "Exponential"):
            with self.subTest(schedule=schedule):
                actual = get_huber_threshold(timesteps, "huber", 0.1, 1.0, schedule)
                self.assertTrue(torch.allclose(actual, expected))

    def test_invalid_huber_parameters_rejected(self):
        timesteps = torch.tensor([1.0])
        for schedule in ("exponential", "constant"):
            for bad_c in (0.0, -0.1, float("nan"), float("inf"), "bad"):
                with self.subTest(schedule=schedule, huber_c=bad_c):
                    with self.assertRaises(ValueError):
                        get_huber_threshold(timesteps, "smooth_l1", bad_c, 1.0, schedule)
        for bad_scale in (0.0, -1.0, float("nan"), float("inf"), "bad"):
            with self.subTest(huber_scale=bad_scale):
                with self.assertRaises(ValueError):
                    get_huber_threshold(timesteps, "huber", 0.1, bad_scale, "exponential")
        with self.assertRaises(ValueError):
            get_huber_threshold(timesteps, "huber", 0.1, 1.0, "bogus")


if __name__ == "__main__":
    unittest.main()
