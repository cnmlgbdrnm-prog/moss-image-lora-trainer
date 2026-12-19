"""MOSS NF4 加载契约测试 — 量化筛选、分片发现与流式装载。

被测对象：lib.moss_nf4
覆盖边界：只有 blocks/text_embedder 且参数量达标的 Linear 进入 NF4；小层与
调制层保持 BF16；config/index 读取；用假 bnb 驱动完整流式加载，验证所有
参数都有实体值、bias 槽位可被后续键填充、前向输出与原始模型一致。
测试约束：CPU；假 bnb 只模拟搬运契约，不测真实量化数学。
"""

import json
import os
import sys
import tempfile
import unittest

import torch
from torch import nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

import lib.moss_nf4 as moss_nf4
from lib.moss_nf4 import (
    _shard_files,
    is_quantized_weight,
    load_moss_transformer_bf16,
    load_moss_transformer_nf4,
    read_transformer_config,
    should_quantize_path,
)
from moss_fakes import tiny_moss_model
from nf4_fakes import FakeLinear4bit, FakeParams4bit, install_fake_bnb, remove_fake_bnb


class MossNf4SelectionTest(unittest.TestCase):
    def test_should_quantize_path(self):
        original = moss_nf4.MOSS_NF4_MIN_PARAMS
        moss_nf4.MOSS_NF4_MIN_PARAMS = 1
        try:
            big = nn.Linear(64, 64)
            self.assertTrue(should_quantize_path("layers.0.proj.q", big))
            self.assertTrue(should_quantize_path("text_embedder.proj", big))
            self.assertFalse(should_quantize_path("video_embedder", big))
            self.assertFalse(should_quantize_path("final_linear_video", big))
            moss_nf4.MOSS_NF4_MIN_PARAMS = 100000
            self.assertFalse(should_quantize_path("layers.0.proj.q", big))
        finally:
            moss_nf4.MOSS_NF4_MIN_PARAMS = original

    def test_is_quantized_weight(self):
        fake = FakeParams4bit(torch.zeros(4, dtype=torch.uint8), bnb_quantized=True)
        self.assertTrue(is_quantized_weight(fake))
        self.assertFalse(is_quantized_weight(nn.Parameter(torch.zeros(4))))

    def test_read_config_and_shards(self):
        with tempfile.TemporaryDirectory() as root:
            with open(os.path.join(root, "config.json"), "w", encoding="utf-8") as handle:
                json.dump({"dim": 64, "num_layers": 2, "extra": "ignored"}, handle)
            config = read_transformer_config(root)
            self.assertEqual(config["dim"], 64)
            self.assertNotIn("extra", config)
            index = {
                "weight_map": {
                    "a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                    "b": "diffusion_pytorch_model-00002-of-00002.safetensors",
                }
            }
            with open(
                os.path.join(root, "diffusion_pytorch_model.safetensors.index.json"),
                "w",
                encoding="utf-8",
            ) as handle:
                json.dump(index, handle)
            shards = _shard_files(root)
            self.assertEqual(len(shards), 2)
            self.assertTrue(shards[0].endswith("00001-of-00002.safetensors"))


class MossNf4LoadTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.model_dir = self._tmp.name
        torch.manual_seed(11)
        self.model = tiny_moss_model(num_layers=2).eval()
        # 假 Linear4bit 不实现 bias；把 bias 归零后，两条前向路径才可精确对比。
        for module in self.model.modules():
            if isinstance(module, nn.Linear) and module.bias is not None:
                module.bias.data.zero_()
        self.model.save_pretrained(self.model_dir)
        self.original_min = moss_nf4.MOSS_NF4_MIN_PARAMS
        moss_nf4.MOSS_NF4_MIN_PARAMS = 1

    def tearDown(self):
        moss_nf4.MOSS_NF4_MIN_PARAMS = self.original_min
        # 清除全部 bitsandbytes.* 子模块：只弹顶层会留下真实 optim 等子模块，
        # 后续 import 顶层包时不再绑定 optim 属性。
        remove_fake_bnb()
        self._tmp.cleanup()

    def test_bf16_loader_roundtrip(self):
        loaded = load_moss_transformer_bf16(self.model_dir, device="cpu", dtype=torch.float32)
        hidden = torch.randn(1, 8, 4, 4)
        context = torch.randn(1, 3, 32)
        mask = torch.ones(1, 3, dtype=torch.bool)
        with torch.no_grad():
            expected = self.model(hidden, torch.tensor([0.4]), context, mask, return_dict=False)[0]
            actual = loaded(hidden, torch.tensor([0.4]), context, mask, return_dict=False)[0]
        torch.testing.assert_close(expected, actual, rtol=1e-6, atol=1e-6)

    def test_nf4_streaming_load_with_fake_bnb(self):
        install_fake_bnb()
        loaded = load_moss_transformer_nf4(
            self.model_dir, device="cpu", dtype=torch.float32, blocks_to_swap=0
        )
        quantized = [
            module for module in loaded.modules() if isinstance(module, FakeLinear4bit)
        ]
        self.assertGreater(len(quantized), 0)
        for parameter in loaded.parameters():
            self.assertFalse(parameter.is_meta)
        hidden = torch.randn(1, 8, 4, 4)
        context = torch.randn(1, 3, 32)
        mask = torch.ones(1, 3, dtype=torch.bool)
        with torch.no_grad():
            expected = self.model(hidden, torch.tensor([0.4]), context, mask, return_dict=False)[0]
            actual = loaded(hidden, torch.tensor([0.4]), context, mask, return_dict=False)[0]
        torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
