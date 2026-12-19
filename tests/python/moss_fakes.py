"""MOSS 训练测试夹具 — 微小模型与假 VAE/编码器，不依赖 CUDA 与真实权重。

职责：为 MOSS 合同测试提供可复现的最小对象：2 层 DiT（dim 64）、带 BN 统计
的假 FLUX.2 VAE、假 tokenizer 与假文本模型。所有数值路径都走真实实现，只有
外部权重与设备被替换。
输入输出：构造函数返回 `nn.Module` 或简单对象，供各 test_moss_*.py 复用。
依赖：torch、numpy；不导入 bitsandbytes、transformers 或 diffusers。
副作用：无。
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn

from moss_mmdit import MOSSImageTransformer


def tiny_moss_model(num_layers: int = 2) -> MOSSImageTransformer:
    """最小可前向的 MOSS DiT：dim 64、8 头、8 通道 latent、2 层文本投影。"""
    return MOSSImageTransformer(
        dim=64,
        ffn_dim=128,
        num_heads=8,
        num_layers=num_layers,
        text_dim=32,
        freq_dim=8,
        latent_channels=8,
        rope_base=10000.0,
    )


class FakeLatentDist:
    """固定 latent 的分布替身，sample/mode 都返回同一张量。"""

    def __init__(self, latent: torch.Tensor):
        self.latent = latent

    def sample(self) -> torch.Tensor:
        return self.latent.clone()

    def mode(self) -> torch.Tensor:
        return self.latent.clone()


class FakeFlux2Vae(nn.Module):
    """只实现 MOSS 缓存模块用到的 encode/decode/bn 契约。"""

    def __init__(self, latent_channels: int = 32, dit_channels: int = 128):
        super().__init__()
        self.bn = nn.BatchNorm2d(dit_channels, eps=1e-4, affine=False)
        # 让 (running_var + eps).sqrt() == 1，便于断言 patch/反 patch 的精确往返。
        self.bn.running_var.fill_(1.0 - self.bn.eps)
        self.latent_channels = latent_channels
        self.forced_latent: torch.Tensor | None = None
        self.decode_calls = 0
        self.dummy = nn.Parameter(torch.zeros(1))

    def encode(self, pixels: torch.Tensor):
        if self.forced_latent is not None:
            latent = self.forced_latent
        else:
            batch, _, height, width = pixels.shape
            latent = torch.zeros(
                batch, self.latent_channels, height // 8, width // 8, dtype=pixels.dtype
            )
        return SimpleNamespace(latent_dist=FakeLatentDist(latent))

    def decode(self, z: torch.Tensor, return_dict: bool = True):
        self.decode_calls += 1
        if return_dict:
            return SimpleNamespace(sample=z)
        return (z,)


class FakeTokenizer:
    """可配置 chat template 支持的 tokenizer 替身。"""

    def __init__(self, accepts_thinking: bool = True):
        self.accepts_thinking = accepts_thinking
        self.calls: list[str] = []

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        if kwargs.get("enable_thinking") and not self.accepts_thinking:
            raise TypeError("enable_thinking not supported")
        return messages[0]["content"]

    def __call__(self, text, return_tensors=None, truncation=False, max_length=None):
        # 真实 chat template 即使空内容也会产出模板 token。
        length = max(1, len(text))
        if truncation and max_length is not None:
            length = min(length, int(max_length))
        input_ids = torch.arange(length, dtype=torch.long).unsqueeze(0)
        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
        }


class FakeTextModel(nn.Module):
    """按 token id 生成确定性 hidden state 的文本模型替身。"""

    def __init__(self, hidden_size: int = 16):
        super().__init__()
        self.embedding = nn.Embedding(64, hidden_size)

    def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
        hidden = self.embedding(input_ids % 64)
        return SimpleNamespace(last_hidden_state=hidden)
