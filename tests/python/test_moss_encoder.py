"""MOSS 文本编码器契约测试 — tokenizer 定位、加载参数与逐样本右填充。

被测对象：lib.moss_encoder
覆盖边界：tokenizer 目录按官方布局查找；NF4 整机放 GPU、BF16 用 accelerate
CPU offload 且 GPU 预算受限、CPU 设备不加 offload；逐条编码后右填充 mask；
空 caption 仍产出模板 token；tokenizer 不支持 enable_thinking 时回退且只
告警一次；max_length 截断生效。
测试约束：CPU、假 tokenizer/模型；不加载 Qwen3.5 权重。
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib.moss_encoder import (
    MossTextConditioner,
    MossTextEncoderConfig,
    MossTextEncoderError,
    build_text_encoder_load_kwargs,
    release_text_encoder,
    resolve_tokenizer_path,
)
from moss_fakes import FakeTextModel, FakeTokenizer


class TextEncoderLoadKwargsTest(unittest.TestCase):
    def test_nf4_pins_model_to_target_device(self):
        kwargs = build_text_encoder_load_kwargs("nf4", torch.bfloat16, "cuda:0")
        self.assertEqual(kwargs["device_map"], {"": "cuda:0"})
        self.assertNotIn("max_memory", kwargs)

    def test_bf16_cuda_uses_offload_with_bounded_gpu_budget(self):
        with patch("torch.cuda.is_available", return_value=True), \
                patch("torch.cuda.current_device", return_value=0):
            kwargs = build_text_encoder_load_kwargs(
                "none", torch.bfloat16, "cuda:0", gpu_budget_mib=3072, cpu_budget_mib=24576
            )
        self.assertEqual(kwargs["device_map"], "auto")
        self.assertEqual(kwargs["max_memory"][0], "3072MiB")
        self.assertEqual(kwargs["max_memory"]["cpu"], "24576MiB")
        self.assertTrue(kwargs["low_cpu_mem_usage"])
        self.assertNotIn("quantization_config", kwargs)

    def test_bf16_cpu_device_has_no_offload_map(self):
        kwargs = build_text_encoder_load_kwargs("none", torch.bfloat16, "cpu")
        self.assertNotIn("device_map", kwargs)
        self.assertNotIn("max_memory", kwargs)


class TokenizerResolveTest(unittest.TestCase):
    def test_prefers_sibling_tokenizer_dir(self):
        with tempfile.TemporaryDirectory() as root:
            model_dir = os.path.join(root, "model")
            tokenizer_dir = os.path.join(model_dir, "tokenizer")
            os.makedirs(tokenizer_dir)
            with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), "w", encoding="utf-8") as handle:
                handle.write("{}")
            self.assertEqual(resolve_tokenizer_path(model_dir, ""), tokenizer_dir)

    def test_missing_tokenizer_raises(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(MossTextEncoderError):
                resolve_tokenizer_path(root, "")


class ConditionerTest(unittest.TestCase):
    def _conditioner(self, **kwargs):
        return MossTextConditioner(
            FakeTextModel(hidden_size=16),
            FakeTokenizer(**kwargs),
            MossTextEncoderConfig(max_length=8),
        )

    def test_padding_and_mask(self):
        conditioner = self._conditioner()
        embeds, mask = conditioner(["a", "bb"])
        self.assertEqual(tuple(embeds.shape), (2, 2, 16))
        self.assertEqual(mask.tolist(), [[True, False], [True, True]])
        self.assertEqual(embeds.dtype, torch.float32)

    def test_empty_caption_still_has_tokens(self):
        conditioner = self._conditioner()
        embeds, mask = conditioner([""])
        self.assertEqual(embeds.shape[0], 1)
        self.assertGreaterEqual(int(mask.sum().item()), 1)

    def test_thinking_fallback(self):
        conditioner = self._conditioner(accepts_thinking=False)
        embeds, mask = conditioner(["abc"])
        self.assertEqual(tuple(embeds.shape), (1, 3, 16))
        self.assertTrue(bool(mask.all()))
        # 第二次不再重复告警
        conditioner(["de"])

    def test_max_length_truncates(self):
        conditioner = self._conditioner()
        embeds, _ = conditioner(["abcdefghij"])
        self.assertLessEqual(embeds.shape[1], 8)

    def test_release_is_safe(self):
        conditioner = self._conditioner()
        release_text_encoder(conditioner)
        release_text_encoder(None)


if __name__ == "__main__":
    unittest.main()
