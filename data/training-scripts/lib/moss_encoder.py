"""MOSS-Image 文本编码器 — Qwen3.5-9B 加载与逐样本编码。

职责：按官方 `pipeline_moss_image.py` 的方式渲染 chat template
（`add_generation_prompt=True, enable_thinking=True`），逐条编码、取
`last_hidden_state`，再右填充成 batch。官方明确逐条不 padding 前向，避免
Qwen GDN 的 padding 影响，这里保持一致。
输入输出：`text_encoder` 目录 + tokenizer 目录 → `MossTextConditioner`；
`list[str]` → `(embeds [B,S,4096], mask [B,S] bool)`。
依赖：transformers（AutoModel/AutoTokenizer/BitsAndBytesConfig）、accelerate
（BF16 不量化时的 CPU offload）。
副作用：`quant="nf4"` 时以 4-bit 加载 9B 编码器，显存约 6 GiB；`quant="none"`
时 9B BF16 权重约 18 GiB，8 GiB 卡放不下，改用 accelerate 的 `device_map="auto"`
把大部分层放到 CPU（编码明显变慢）。编码完成后由调用方
`release_text_encoder` 释放。缓存写入由 `lib.moss_cache` 负责。
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass

import torch
from torch import nn


class MossTextEncoderError(RuntimeError):
    """文本编码器加载或编码失败。"""


# BF16 不量化时 9B 权重约 18 GiB；只给 GPU 3 GiB 预算，其余层由
# accelerate 放到 CPU（本机 31 GiB 内存足够）。预算只限制上限，不预分配。
MOSS_TE_GPU_BUDGET_MIB = 3072
MOSS_TE_CPU_BUDGET_MIB = 24 * 1024


@dataclass(frozen=True)
class MossTextEncoderConfig:
    """编码器推理参数；改动会改变缓存语义。"""

    max_length: int = 512
    enable_thinking: bool = True


def build_text_encoder_load_kwargs(
    quant: str,
    dtype: torch.dtype,
    device,
    *,
    gpu_budget_mib: int = MOSS_TE_GPU_BUDGET_MIB,
    cpu_budget_mib: int = MOSS_TE_CPU_BUDGET_MIB,
) -> dict:
    """构造 `AutoModel.from_pretrained` 的加载参数（纯函数，便于合同测试）。

    NF4 直接整机放到目标 GPU；BF16 走 accelerate 自动分层：GPU 只保留
    `gpu_budget_mib` 以内的层，其余在 CPU，避免 8 GiB 卡必 OOM。
    """
    kwargs: dict = {"local_files_only": True, "dtype": dtype}
    if str(quant).lower() == "nf4":
        kwargs["device_map"] = {"": str(device)}
        return kwargs
    if torch.cuda.is_available() and str(device).startswith("cuda"):
        kwargs["device_map"] = "auto"
        kwargs["max_memory"] = {
            int(torch.cuda.current_device()): f"{int(gpu_budget_mib)}MiB",
            "cpu": f"{int(cpu_budget_mib)}MiB",
        }
        kwargs["low_cpu_mem_usage"] = True
    return kwargs


def _has_tokenizer(path: str) -> bool:
    return any(
        os.path.isfile(os.path.join(path, name))
        for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json")
    )


def resolve_tokenizer_path(model_dir: str, text_encoder_path: str) -> str:
    """按官方仓库布局寻找 tokenizer 目录。"""
    candidates = [
        str(model_dir or ""),
        os.path.join(str(model_dir or ""), "tokenizer"),
        str(text_encoder_path or ""),
        os.path.join(str(text_encoder_path or ""), "tokenizer"),
    ]
    for candidate in candidates:
        if candidate and os.path.isdir(candidate) and _has_tokenizer(candidate):
            return candidate
    raise MossTextEncoderError(
        f"找不到 tokenizer；已检查: {[c for c in candidates if c]}"
    )


def load_moss_text_encoder(
    text_encoder_path: str,
    tokenizer_path: str,
    *,
    dtype: torch.dtype = torch.bfloat16,
    device="cuda",
    quant: str = "nf4",
    config: MossTextEncoderConfig | None = None,
):
    """加载编码器与 tokenizer，返回 `MossTextConditioner`。"""
    from transformers import AutoModel, AutoTokenizer

    if not os.path.isdir(text_encoder_path):
        raise MossTextEncoderError(f"文本编码器目录不存在: {text_encoder_path}")
    quant_mode = str(quant).lower()
    if quant_mode not in {"nf4", "none"}:
        raise MossTextEncoderError(f"moss_text_encoder_quant 必须是 nf4 或 none，收到 {quant}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    except Exception as error:  # transformers 的异常类型跨版本不稳定
        raise MossTextEncoderError(f"tokenizer 加载失败: {tokenizer_path}: {error}") from error
    kwargs = build_text_encoder_load_kwargs(quant_mode, dtype, device)
    if quant_mode == "nf4":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
    try:
        model = AutoModel.from_pretrained(text_encoder_path, **kwargs)
    except Exception as error:
        raise MossTextEncoderError(f"文本编码器加载失败: {text_encoder_path}: {error}") from error
    if quant_mode == "none":
        if "device_map" in kwargs:
            print("[INFO] 文本编码器 BF16 使用 CPU offload（编码较慢）", flush=True)
        else:
            model = model.to(device)
    model.eval()
    model.requires_grad_(False)
    return MossTextConditioner(model, tokenizer, config or MossTextEncoderConfig())


class MossTextConditioner(nn.Module):
    """官方 chat template + 逐样本前向；输出已右填充的 batch。"""

    def __init__(self, model, tokenizer, config: MossTextEncoderConfig):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self._thinking_warned = False

    def _device(self):
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _apply_template(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        try:
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=self.config.enable_thinking,
            )
        except TypeError:
            if not self._thinking_warned:
                print("[WARN] tokenizer 不支持 enable_thinking，按默认模板编码", flush=True)
                self._thinking_warned = True
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

    def encode_one(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """单条编码，返回 (S,4096) 与 (S,) bool。"""
        formatted = self._apply_template(prompt)
        inputs = self.tokenizer(
            formatted,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_length,
        )
        device = self._device()
        inputs = {key: value.to(device) for key, value in inputs.items()}
        with torch.no_grad():
            output = self.model(**inputs, use_cache=False, return_dict=True)
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:
            raise MossTextEncoderError("文本编码器输出缺少 last_hidden_state")
        return hidden[0], torch.ones(hidden.shape[1], dtype=torch.bool, device=hidden.device)

    def forward(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        if isinstance(prompts, str):
            prompts = [prompts]
        rows = [self.encode_one(prompt) for prompt in prompts]
        length = max(row.shape[0] for row, _ in rows)
        dtype = rows[0][0].dtype
        embeds = rows[0][0].new_zeros(len(rows), length, rows[0][0].shape[-1])
        mask = torch.zeros(len(rows), length, device=embeds.device, dtype=torch.bool)
        for index, (row, _) in enumerate(rows):
            embeds[index, : row.shape[0]] = row.to(dtype)
            mask[index, : row.shape[0]] = True
        return embeds, mask


def release_text_encoder(conditioner) -> None:
    """释放编码器并清空缓存，供预缓存后立刻让位给 DiT。"""
    if conditioner is None:
        return
    try:
        conditioner.model.to("cpu")
    except (RuntimeError, ValueError):
        pass
    del conditioner.model
    del conditioner
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("[INFO] 文本编码器已释放", flush=True)
