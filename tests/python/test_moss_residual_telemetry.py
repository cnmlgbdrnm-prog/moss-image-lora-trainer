"""MOSS 残差稳定性遥测契约测试 — 配置、统计、hook、checkpoint 与日志格式。

被测对象：lib.moss_residual_telemetry 的配置解析、MossResidualTelemetry、
format_moss_residual_log；以及 moss_mmdit fp32_residual 的 bf16 前向精度。
覆盖边界：配置非法值回退/夹取；统计轴与全零/NaN；42 层 map 长度与分级；
hot_layers/nonfinite/top3/med 格式；batch=3 第 3 样本 NaN；真实
checkpoint(use_reentrant=False) 下 hook 只采一次且 active=False 零计算；
hook close 清理；bf16 残差流 dtype。
测试约束：仅 CPU、轻量张量、不加载真实权重。
"""

import math
import os
import statistics
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib.moss_residual_telemetry import (
    MossResidualTelemetry,
    ResidualLayerMetrics,
    _map_char,
    _merge_ranges,
    _sample_residual_stats,
    format_moss_residual_log,
    parse_moss_residual_config,
)


class MossResidualConfigTest(unittest.TestCase):
    def test_defaults_and_valid_values(self):
        cfg = parse_moss_residual_config({})
        self.assertFalse(cfg.fp32_residual_in_bf16)
        self.assertEqual(cfg.telemetry_interval, 50)
        self.assertEqual(cfg.warnings, ())
        cfg = parse_moss_residual_config({"moss_fp32_residual_in_bf16": True, "moss_residual_telemetry_interval": 0})
        self.assertTrue(cfg.fp32_residual_in_bf16)
        self.assertEqual(cfg.telemetry_interval, 0)
        self.assertEqual(parse_moss_residual_config(None).telemetry_interval, 50)

    def test_bool_non_bool_falls_back_with_warning(self):
        for value in ("true", 1, [], {}):
            cfg = parse_moss_residual_config({"moss_fp32_residual_in_bf16": value})
            self.assertFalse(cfg.fp32_residual_in_bf16)
            self.assertTrue(any("moss_fp32_residual_in_bf16" in line for line in cfg.warnings))

    def test_interval_boundaries_and_fallback(self):
        self.assertEqual(parse_moss_residual_config({"moss_residual_telemetry_interval": 1}).telemetry_interval, 1)
        self.assertEqual(parse_moss_residual_config({"moss_residual_telemetry_interval": 10000}).telemetry_interval, 10000)
        cfg = parse_moss_residual_config({"moss_residual_telemetry_interval": 10001})
        self.assertEqual(cfg.telemetry_interval, 10000)
        self.assertTrue(any("夹取" in line for line in cfg.warnings))
        for value in (-1, -50, 50.5, "50", True, float("nan"), float("inf")):
            cfg = parse_moss_residual_config({"moss_residual_telemetry_interval": value})
            self.assertEqual(cfg.telemetry_interval, 50, msg=repr(value))
            self.assertTrue(any("moss_residual_telemetry_interval" in line for line in cfg.warnings))
        cfg = parse_moss_residual_config({"moss_residual_telemetry_interval": None})
        self.assertEqual(cfg.telemetry_interval, 50)
        self.assertEqual(cfg.warnings, ())


class MossResidualStatsTest(unittest.TestCase):
    def test_known_tensor_stats_and_top8_share(self):
        x = torch.zeros(1, 1, 16)
        x[0, 0, :8] = 2.0
        x[0, 0, 8:] = 1.0
        abs_max, crest, top8, nonfinite = _sample_residual_stats(x)
        self.assertFalse(nonfinite)
        self.assertAlmostEqual(abs_max, 2.0)
        expected_rms = math.sqrt(40.0 / 16.0 + 1e-12)
        self.assertAlmostEqual(crest, 2.0 / expected_rms, places=5)
        self.assertAlmostEqual(top8, 0.8)

    def test_zero_tensor_has_zero_crest_and_top8(self):
        abs_max, crest, top8, nonfinite = _sample_residual_stats(torch.zeros(1, 4, 8))
        self.assertFalse(nonfinite)
        self.assertEqual(abs_max, 0.0)
        self.assertEqual(crest, 0.0)
        self.assertEqual(top8, 0.0)

    def test_nonfinite_output_is_flagged(self):
        x = torch.ones(1, 2, 8)
        x[0, 1, 3] = float("nan")
        self.assertEqual(_sample_residual_stats(x), (None, None, None, True))
        x[0, 1, 3] = float("inf")
        self.assertEqual(_sample_residual_stats(x), (None, None, None, True))

    def test_chunked_stats_match_full_tensor(self):
        x = torch.randn(1, 300, 16)
        full_abs, full_crest, full_top8, _ = _sample_residual_stats(x)
        with patch("lib.moss_residual_telemetry.MOSS_RESIDUAL_CHUNK_TOKENS", 7):
            chunk_abs, chunk_crest, chunk_top8, nonfinite = _sample_residual_stats(x)
        self.assertFalse(nonfinite)
        self.assertAlmostEqual(full_abs, chunk_abs, places=5)
        self.assertAlmostEqual(full_crest, chunk_crest, places=5)
        self.assertAlmostEqual(full_top8, chunk_top8, places=5)


class _TinyBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(16, 16, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _TinyModel(nn.Module):
    def __init__(self, layers: int = 3) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_TinyBlock() for _ in range(layers)])
        self.gradient_checkpointing = True

    def forward(self, x: torch.Tensor, *, use_checkpoint: bool = False) -> torch.Tensor:
        for layer in self.layers:
            if use_checkpoint and self.gradient_checkpointing:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x


class MossResidualTelemetryTest(unittest.TestCase):
    def test_attach_records_and_close_removes_hooks(self):
        model = _TinyModel()
        telemetry = MossResidualTelemetry()
        self.assertEqual(telemetry.attach(model), 3)
        self.assertEqual(sum(len(layer._forward_hooks) for layer in model.layers), 3)
        telemetry.set_active(True)
        model(torch.ones(1, 2, 16))
        text = telemetry.take_summary(1, True)
        self.assertIn("step=1 fp32_residual=True hot=", text)
        self.assertEqual(text.splitlines()[1].count("map 00-41: "), 1)
        telemetry.close()
        self.assertEqual(sum(len(layer._forward_hooks) for layer in model.layers), 0)
        self.assertFalse(telemetry.active)

    def test_active_false_skips_all_stat_computation(self):
        model = _TinyModel()
        telemetry = MossResidualTelemetry()
        telemetry.attach(model)
        with patch("lib.moss_residual_telemetry._sample_residual_stats", side_effect=AssertionError("inactive hook must not compute")):
            model(torch.ones(1, 2, 16))
        text = telemetry.take_summary(1, False)
        self.assertIn("hot=0/3", text)
        self.assertIn("top3: none", text)
        telemetry.close()

    def test_checkpoint_non_reentrant_records_once_and_backward_skipped(self):
        model = _TinyModel()
        telemetry = MossResidualTelemetry()
        telemetry.attach(model)
        telemetry.set_active(True)
        x = torch.randn(1, 4, 16, requires_grad=True)
        with patch("lib.moss_residual_telemetry._sample_residual_stats", wraps=_sample_residual_stats) as stats_spy:
            y = model(x, use_checkpoint=True)
            # 非重入 checkpoint 的初始 forward 也处于 grad_enabled=True，仍必须被采集。
            self.assertEqual(stats_spy.call_count, 3)
            telemetry.set_active(False)
            y.sum().backward()
            # backward 重算会再次触发 layer forward，但 active 已关，不再计算统计。
            self.assertEqual(stats_spy.call_count, 3)
        text = telemetry.take_summary(1, False)
        self.assertNotIn("top3: none", text)
        self.assertFalse(telemetry.active)
        telemetry.close()

    def test_batch_loop_third_sample_nan_is_captured(self):
        model = _TinyModel(layers=1)
        telemetry = MossResidualTelemetry()
        telemetry.attach(model)
        telemetry.set_active(True)
        with torch.no_grad():
            for index in range(3):
                sample = torch.ones(1, 2, 16)
                if index == 2:
                    sample[0, 1, 0] = float("nan")
                model(sample)
        text = telemetry.take_summary(1, False)
        self.assertIn("hot=1/1", text)
        self.assertIn("hot_layers=L0", text)
        self.assertIn("nonfinite=L0(1)", text)
        self.assertIn("L0(NONFINITE, max=N/A, top8=N/A)", text)
        map_line = text.splitlines()[1]
        self.assertIn("map 00-41: !", map_line)
        telemetry.close()

    def test_set_active_true_resets_previous_stats(self):
        model = _TinyModel(layers=1)
        telemetry = MossResidualTelemetry()
        telemetry.attach(model)
        telemetry.set_active(True)
        model(torch.ones(1, 2, 16))
        telemetry.set_active(False)
        telemetry.set_active(True)
        model(torch.zeros(1, 2, 16))
        text = telemetry.take_summary(1, False)
        self.assertIn("L0(0x, max=0, top8=0%)", text)
        telemetry.close()


class MossResidualFormatTest(unittest.TestCase):
    def _layers(self) -> list[ResidualLayerMetrics]:
        layers = [ResidualLayerMetrics(abs_max=100.0, crest=10.0, top8_share=0.2) for _ in range(42)]
        layers[0] = ResidualLayerMetrics(abs_max=10.0, crest=10.0, top8_share=0.1)
        layers[1] = ResidualLayerMetrics(abs_max=10.0, crest=30.0, top8_share=0.1)
        layers[2] = ResidualLayerMetrics(abs_max=10.0, crest=60.0, top8_share=0.1)
        layers[3] = ResidualLayerMetrics(abs_max=58000.0, crest=503.0, top8_share=0.82)
        layers[4] = ResidualLayerMetrics(abs_max=200.0, crest=300.0, top8_share=0.5)
        layers[5] = ResidualLayerMetrics(nonfinite=True)
        for index in (17, 18, 22, 23, 24):
            layers[index] = ResidualLayerMetrics(abs_max=1000.0, crest=120.0 + index, top8_share=0.6)
        return layers

    def test_summary_map_top3_exact_format(self):
        layers = self._layers()
        text = format_moss_residual_log(step=100, fp32_residual=True, layers=layers)
        lines = text.splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("step=100 fp32_residual=True hot=8/42", lines[0])
        self.assertIn("hot_layers=L3-L5,L17-L18,L22-L24", lines[0])
        self.assertIn("nonfinite=L5(1)", lines[0])
        self.assertTrue(lines[0].endswith("nonfinite=L5(1)"))
        finite = [layers[i].crest for i in range(42) if not layers[i].nonfinite]
        self.assertIn(f"med={statistics.median(finite):.1f}", lines[0])
        map_chars = lines[1].split("map 00-41: ")[1].split("  ")[0]
        self.assertEqual(len(map_chars.replace("|", "")), 42)
        self.assertEqual([index for index, char in enumerate(map_chars) if char == "|"], [10, 21, 32, 43])
        self.assertEqual(map_chars.replace("|", "")[:6], "▄████!")
        self.assertIn("(×med ·<0.5 ▂≥0.5 ▄≥0.8 ▆≥1.25 █≥1.5 !=NaN/Inf)", lines[1])
        self.assertIn("L5(NONFINITE, max=N/A, top8=N/A)", lines[2])
        self.assertIn("L3(503x, max=58k, top8=82%)", lines[2])
        self.assertIn("L4(300x, max=200, top8=50%)", lines[2])
        self.assertLess(lines[2].index("L5(NONFINITE"), lines[2].index("L4("))

    def test_empty_layers_summary(self):
        text = format_moss_residual_log(step=1, fp32_residual=False, layers=[])
        lines = text.splitlines()
        self.assertIn("hot=0/0 med=N/A hot_layers=none nonfinite=none", lines[0])
        self.assertEqual(len(lines[1].split("map 00-41: ")[1].split("  ")[0]), 0)
        self.assertEqual(lines[2], "[MOSS residual] top3: none")

    def test_native_scale_map_not_saturated(self):
        layers = [ResidualLayerMetrics(abs_max=59000.0, crest=1171.5, top8_share=0.84) for _ in range(42)]
        layers[25] = ResidualLayerMetrics(abs_max=59000.0, crest=1595.0, top8_share=0.85)
        layers[26] = ResidualLayerMetrics(abs_max=59000.0, crest=1599.0, top8_share=0.84)
        layers[27] = ResidualLayerMetrics(abs_max=59000.0, crest=1597.0, top8_share=0.83)
        text = format_moss_residual_log(step=50, fp32_residual=True, layers=layers)
        lines = text.splitlines()
        self.assertIn("hot=0/42 med=1171.5 hot_layers=none nonfinite=none", lines[0])
        map_chars = lines[1].split("map 00-41: ")[1].split("  ")[0].replace("|", "")
        self.assertEqual(map_chars.count("▆"), 3)
        self.assertEqual(map_chars.count("▄"), 39)
        self.assertNotIn("█", map_chars)
        self.assertIn("L26(1599x, max=59k, top8=84%)", lines[2])
        scaled = [
            ResidualLayerMetrics(abs_max=(layer.abs_max or 0.0) / 30.0, crest=(layer.crest or 0.0) / 30.0, top8_share=layer.top8_share) for layer in layers
        ]
        scaled_map = format_moss_residual_log(step=50, fp32_residual=True, layers=scaled).splitlines()[1]
        self.assertEqual(scaled_map, lines[1])

    def test_map_char_relative_ratio_boundaries(self):
        cases = [(49.9, "·"), (50.0, "▂"), (79.9, "▂"), (80.0, "▄"), (100.0, "▄"), (124.9, "▄"), (125.0, "▆"), (149.9, "▆"), (150.0, "█")]
        for crest, expected in cases:
            with self.subTest(crest=crest):
                self.assertEqual(_map_char(ResidualLayerMetrics(crest=crest), 100.0), expected)
        self.assertEqual(_map_char(ResidualLayerMetrics(crest=5.0), 0.0), "█")
        self.assertEqual(_map_char(ResidualLayerMetrics(crest=0.0), 0.0), "·")
        self.assertEqual(_map_char(ResidualLayerMetrics(crest=5.0), None), "·")
        self.assertEqual(_map_char(ResidualLayerMetrics(crest=float("nan")), 100.0), "·")
        self.assertEqual(_map_char(ResidualLayerMetrics(nonfinite=True), 100.0), "!")

    def test_hot_threshold_combines_absolute_floor_and_median_factor(self):
        layers = [
            ResidualLayerMetrics(crest=1000.0),
            ResidualLayerMetrics(crest=1000.0),
            ResidualLayerMetrics(crest=1000.0),
            ResidualLayerMetrics(crest=1499.0),
            ResidualLayerMetrics(crest=1500.0),
            ResidualLayerMetrics(nonfinite=True),
        ]
        summary = format_moss_residual_log(step=1, fp32_residual=False, layers=layers).splitlines()[0]
        self.assertIn("hot=2/6 med=1000.0 hot_layers=L4-L5 nonfinite=L5(1)", summary)
        small = [
            ResidualLayerMetrics(crest=39.0),
            ResidualLayerMetrics(crest=39.0),
            ResidualLayerMetrics(crest=39.0),
            ResidualLayerMetrics(crest=99.9),
            ResidualLayerMetrics(crest=100.0),
        ]
        small_summary = format_moss_residual_log(step=1, fp32_residual=False, layers=small).splitlines()[0]
        self.assertIn("hot=1/5 med=39.0 hot_layers=L4 nonfinite=none", small_summary)

    def test_merge_ranges_helpers(self):
        self.assertEqual(_merge_ranges([]), "none")
        self.assertEqual(_merge_ranges([0]), "L0")
        self.assertEqual(_merge_ranges([0, 1, 3, 4, 5]), "L0-L1,L3-L5")
        self.assertEqual(_merge_ranges([0, 1, 3], with_count=True), "L0-L1(2),L3(1)")


class MossBf16ResidualTest(unittest.TestCase):
    def tearDown(self):
        from moss_mmdit import configure_fp16_fix

        configure_fp16_fix("none")

    def test_bf16_fp32_residual_keeps_output_fp32_and_finite(self):
        from moss_mmdit import _Block, configure_fp16_fix

        block = _Block(dim=16, ffn_dim=32, heads=2).to(torch.bfloat16).eval()
        x = torch.randn(1, 4, 16, dtype=torch.bfloat16)
        rope = torch.zeros(1, 4, 8, dtype=torch.bfloat16)
        modulation = torch.randn(1, 6, 16, dtype=torch.bfloat16)

        def fake_attention(q, k, v, _rope_arg, _heads):
            return torch.zeros_like(v)

        with patch("moss_mmdit._attention", side_effect=fake_attention):
            configure_fp16_fix("none")
            with torch.no_grad():
                base = block(x, rope, modulation)
            configure_fp16_fix("fp32_residual")
            with torch.no_grad():
                fixed = block(x, rope, modulation)
        self.assertEqual(base.dtype, torch.bfloat16)
        self.assertEqual(fixed.dtype, torch.float32)
        self.assertTrue(bool(torch.isfinite(fixed).all()))


if __name__ == "__main__":
    unittest.main()
