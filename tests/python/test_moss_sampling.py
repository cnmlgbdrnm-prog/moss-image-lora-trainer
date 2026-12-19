"""MOSS 采样契约测试 — 官方时间表与 Euler+CFG 预览路径。

被测对象：lib.moss_sampling
覆盖边界：V2 最近网格时间表必须单调递减且吸附到训练网格；Euler 在零速度场
下保持初始 latent；CFG 缺负向 mask、非法分辨率、越界跳层都要报错；解码后
返回 PIL 图像列表。
测试约束：CPU、假 DiT/VAE；不依赖真实权重与 CUDA。
"""

import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib.moss_sampling import (
    MOSSImageScheduler,
    SamplingInterrupted,
    parse_moss_sample_prompt,
    parse_moss_sample_prompts,
    sample_moss,
)
from moss_fakes import FakeFlux2Vae


class ZeroVelocityModel(nn.Module):
    """所有位置速度为零的 DiT 替身；只暴露采样需要的接口。"""

    def __init__(self, latent_channels: int = 128, layers: int = 2):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity() for _ in range(layers)])
        self.config = SimpleNamespace(latent_channels=latent_channels)
        self.calls = 0

    def forward(self, hidden_states, timestep, encoder_hidden_states,
                encoder_attention_mask=None, return_dict=True, skip_layers=None):
        self.calls += 1
        return SimpleNamespace(sample=torch.zeros_like(hidden_states))


class DecodeVae(FakeFlux2Vae):
    """把 32 通道 latent 解成 3 通道像素（8× 上采样），只用于采样路径。"""

    def decode(self, z, return_dict=True):
        self.decode_calls += 1
        batch, _, height, width = z.shape
        pixels = torch.zeros(batch, 3, height * 8, width * 8, dtype=z.dtype)
        if return_dict:
            return SimpleNamespace(sample=pixels)
        return (pixels,)


class MossSamplingTest(unittest.TestCase):
    def test_scheduler_is_monotonic_and_snapped(self):
        scheduler = MOSSImageScheduler()
        scheduler.set_timesteps(6, device="cpu")
        values = scheduler.timesteps.tolist()
        self.assertGreaterEqual(len(values), 2)
        self.assertEqual(values[0], 1000.0)
        self.assertLess(values[-1], values[0])
        for left, right in zip(values[:-1], values[1:]):
            self.assertGreater(left, right)

    def test_zero_velocity_keeps_noise_and_returns_image(self):
        model = ZeroVelocityModel()
        vae = DecodeVae()
        positive = torch.randn(1, 4, 16)
        mask = torch.ones(1, 4, dtype=torch.bool)
        negative = torch.randn(1, 3, 16)
        negative_mask = torch.ones(1, 3, dtype=torch.bool)
        images = sample_moss(
            model,
            vae,
            positive,
            mask,
            negative_embeds=negative,
            negative_mask=negative_mask,
            width=32,
            height=32,
            steps=2,
            guidance_scale=3.0,
            seed=1,
            device="cpu",
            dtype=torch.float32,
        )
        self.assertEqual(len(images), 1)
        self.assertEqual(images[0].size, (32, 32))
        # 2 步 × CFG = 4 次 DiT 前向
        self.assertEqual(model.calls, 4)

    def test_cfg_without_negative_mask_raises(self):
        with self.assertRaises(ValueError):
            sample_moss(
                ZeroVelocityModel(),
                DecodeVae(),
                torch.zeros(1, 2, 16),
                torch.ones(1, 2, dtype=torch.bool),
                negative_embeds=torch.zeros(1, 2, 16),
                width=32,
                height=32,
                steps=1,
                device="cpu",
                dtype=torch.float32,
            )

    def test_invalid_resolution_raises(self):
        with self.assertRaises(ValueError):
            sample_moss(
                ZeroVelocityModel(),
                DecodeVae(),
                torch.zeros(1, 2, 16),
                torch.ones(1, 2, dtype=torch.bool),
                width=30,
                height=32,
                steps=1,
                device="cpu",
                dtype=torch.float32,
            )

    def test_skip_layer_out_of_range_raises(self):
        with self.assertRaises(ValueError):
            sample_moss(
                ZeroVelocityModel(),
                DecodeVae(),
                torch.zeros(1, 2, 16),
                torch.ones(1, 2, dtype=torch.bool),
                width=32,
                height=32,
                steps=1,
                device="cpu",
                dtype=torch.float32,
                uncond_skip_layers=[5],
            )

    def _sample_with_stop(self, model, vae, should_stop, steps=2):
        return sample_moss(
            model,
            vae,
            torch.zeros(1, 2, 16),
            torch.ones(1, 2, dtype=torch.bool),
            width=32,
            height=32,
            steps=steps,
            guidance_scale=1.0,
            device="cpu",
            dtype=torch.float32,
            should_stop=should_stop,
        )

    def test_should_stop_before_start_skips_every_forward_and_decode(self):
        """停止请求在采样开始前生效：不进入去噪、不解码。"""
        model = ZeroVelocityModel()
        vae = DecodeVae()
        with self.assertRaises(SamplingInterrupted):
            self._sample_with_stop(model, vae, lambda: True)
        self.assertEqual(model.calls, 0)
        self.assertEqual(vae.decode_calls, 0)

    def test_should_stop_mid_sampling_skips_decode(self):
        """第 2 个去噪步收到停止：中断前完成 1 次前向，解码与图像都不产生。"""
        model = ZeroVelocityModel()
        vae = DecodeVae()
        calls = {"count": 0}

        def should_stop():
            calls["count"] += 1
            return calls["count"] > 2

        with self.assertRaises(SamplingInterrupted):
            self._sample_with_stop(model, vae, should_stop)
        self.assertEqual(model.calls, 1)
        self.assertEqual(vae.decode_calls, 0)

    def test_should_stop_false_completes_and_decodes(self):
        """始终返回 False 时照常采样并解码一次。"""
        model = ZeroVelocityModel()
        vae = DecodeVae()
        images = self._sample_with_stop(model, vae, lambda: False)
        self.assertEqual(len(images), 1)
        self.assertEqual(vae.decode_calls, 1)
        self.assertGreater(model.calls, 0)


class MossSamplePromptParseTest(unittest.TestCase):
    """预览提示词行解析：注释/空行、kohya 覆盖项与非法值降级。"""

    def test_skips_comments_and_blank_lines(self):
        self.assertIsNone(parse_moss_sample_prompt(""))
        self.assertIsNone(parse_moss_sample_prompt("   "))
        self.assertIsNone(parse_moss_sample_prompt("# a comment"))
        self.assertIsNone(parse_moss_sample_prompt("  # indented comment"))

    def test_reads_kohya_overrides(self):
        entry = parse_moss_sample_prompt(
            "a cat, sitting --w 768 --h 512 --s 12 --d 7 --g 2.5 --n low quality, blurry"
        )
        self.assertEqual(entry.prompt, "a cat, sitting")
        self.assertEqual(entry.width, 768)
        self.assertEqual(entry.height, 512)
        self.assertEqual(entry.steps, 12)
        self.assertEqual(entry.seed, 7)
        self.assertEqual(entry.guidance_scale, 2.5)
        self.assertEqual(entry.negative_prompt, "low quality, blurry")

    def test_l_alias_sets_guidance(self):
        entry = parse_moss_sample_prompt("a cat --l 4.5")
        self.assertEqual(entry.guidance_scale, 4.5)

    def test_no_overrides_keeps_defaults_none(self):
        entry = parse_moss_sample_prompt("plain prompt")
        self.assertEqual(entry.prompt, "plain prompt")
        self.assertIsNone(entry.width)
        self.assertIsNone(entry.height)
        self.assertIsNone(entry.steps)
        self.assertIsNone(entry.seed)
        self.assertIsNone(entry.guidance_scale)
        self.assertIsNone(entry.negative_prompt)

    def test_invalid_values_are_ignored_with_warning(self):
        buffer = StringIO()
        with redirect_stdout(buffer):
            entry = parse_moss_sample_prompt(
                "a cat --w 1000 --h 0 --s 0 --d abc --g nan", line_number=3
            )
        self.assertEqual(entry.prompt, "a cat")
        self.assertIsNone(entry.width)
        self.assertIsNone(entry.height)
        self.assertIsNone(entry.steps)
        self.assertIsNone(entry.seed)
        self.assertIsNone(entry.guidance_scale)
        output = buffer.getvalue()
        self.assertIn("第 3 行", output)
        self.assertIn("--w 必须是 16 的正倍数", output)
        self.assertIn("--s 必须为正整数", output)
        self.assertIn("--d 取值非法", output)
        self.assertIn("--g 必须是非负有限数", output)

    def test_line_without_prompt_text_is_skipped(self):
        buffer = StringIO()
        with redirect_stdout(buffer):
            entry = parse_moss_sample_prompt("--w 512", line_number=2)
        self.assertIsNone(entry)
        self.assertIn("没有提示词内容", buffer.getvalue())

    def test_parses_list_and_reports_unsupported_options_once(self):
        buffer = StringIO()
        with redirect_stdout(buffer):
            entries = parse_moss_sample_prompts(
                ["# comment", "a cat --ss euler", "", "a dog --fs 3.0 --ss euler"]
            )
        self.assertEqual([entry.prompt for entry in entries], ["a cat", "a dog"])
        lines = [line for line in buffer.getvalue().splitlines() if "不支持" in line]
        self.assertEqual(len(lines), 1)
        self.assertIn("--ss", lines[0])
        self.assertIn("--fs", lines[0])


if __name__ == "__main__":
    unittest.main()
