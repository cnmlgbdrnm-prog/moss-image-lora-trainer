"""MOSS-Image 训练支持层 — 架构常量、LoRA 目标扫描、flow-matching 批构造与配置预检。

职责：集中描述 MOSS DiT 的可训练 Linear 拓扑（42 个主 block × 6 个投影 +
text_embedder 与根组），供 LoRA 注入、NF4 量化与预检共用；同时把网络参数、
分辨率对齐、模型路径校验、42 槽分层规格解析、优化器倍率兼容性预检与 1000σ 时间步构造
收在一处，避免入口脚本散落模型知识。sigma 采样与 Clean-end 调度见 `lib.moss_sigma_schedule`。
输入输出：已加载的 `MOSSImageTransformer` → `MossScanResult`（路径 → 分组）；
配置字典 → 诊断行列表（"[ERROR]" / "[WARN]" / "[INFO]"）；network_args 字典
→ `MossLayeredSpec`（逐层 lr 乘数 / rank / alpha 与启用标记）；
latents/sigma/noise → noisy/target/1000σ timestep。
依赖：PyTorch（SDPA/cuDNN/flash-attn 守卫仅在 CUDA 上做一次真实形状探测，
flash-attn 按需惰性导入）；`lib.moss_nf4` 的
量化识别；`lib.anima_network_support` 的网络参数解析；预检内局部导入
`lib.moss_encoder` 的 tokenizer 定位。不导入 bitsandbytes。
副作用：无持久副作用；SDPA/cuDNN/flash-attn 守卫会短暂分配约 50–110 MiB 显存后释放。
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn.attention import SDPBackend

from lib.moss_nf4 import is_quantized_weight

MOSS_NUM_LAYERS = 42
MOSS_PATCH = 2
MOSS_VAE_COMPRESSION = 8
MOSS_ALIGN = MOSS_VAE_COMPRESSION * MOSS_PATCH
MOSS_MAX_BLOCKS_TO_SWAP = MOSS_NUM_LAYERS - 2
MOSS_BLOCK_TARGETS = ("q", "k", "v", "o", "ffn_up_gate", "ffn_down")
MOSS_ROOT_TARGETS = (
    "video_embedder",
    "text_embedder.proj",
    "text_embedder.blocks.0.qkv",
    "text_embedder.blocks.0.proj",
    "text_embedder.blocks.0.ffn_gate",
    "text_embedder.blocks.0.ffn_up",
    "text_embedder.blocks.0.ffn_down",
    "text_embedder.blocks.1.qkv",
    "text_embedder.blocks.1.proj",
    "text_embedder.blocks.1.ffn_gate",
    "text_embedder.blocks.1.ffn_up",
    "text_embedder.blocks.1.ffn_down",
    "time_embedding.0",
    "time_embedding.2",
    "shared_block_modulation",
    "video_head_modulation",
    "final_linear_video",
)
MOSS_TIMESTEP_SCALE = 1000.0
_BLOCK_RE = re.compile(r"^layers\.(\d+)\.proj\.(q|k|v|o|ffn_up_gate|ffn_down)$")


class MossSupportError(ValueError):
    """MOSS 训练配置或模型拓扑的可诊断错误。"""


MOSS_LR_MULTIPLIER_MIN = 0.01
MOSS_LR_MULTIPLIER_MAX = 10.0
# 与主进程 mossTrainingConfig.js 的白名单同源：rank 上限 256、alpha 上限 1024。
MOSS_RANK_MAX = 256
MOSS_ALPHA_MAX = 1024.0


@dataclass
class MossLayeredSpec:
    """MOSS 分层规格：每 block 的 lr 乘数 / rank / alpha。

    锁定判定只看 lr 乘数是否为 0；rank/alpha 为 0 表示沿用全局值，
    因此未指定 rank 的启用层不会被误锁。
    """

    lr_weights: list[float] = field(default_factory=lambda: [1.0] * MOSS_NUM_LAYERS)
    ranks: list[int] = field(default_factory=lambda: [0] * MOSS_NUM_LAYERS)
    alphas: list[float] = field(default_factory=lambda: [0.0] * MOSS_NUM_LAYERS)
    enabled: bool = False

    def is_locked(self, block_idx: int) -> bool:
        """该 block 是否被锁定；判据只有 lr 乘数 <= 0，与 rank/alpha 无关。"""
        return self.lr_weights[block_idx] <= 0

    def lr_multiplier_for_block(self, block_idx: int) -> float:
        """该 block 的 lr 乘数；负值夹到 0，不向上传播非法状态。"""
        return max(0.0, float(self.lr_weights[block_idx]))

    def rank_alpha_for_block(self, block_idx: int, default_dim: int, default_alpha: float) -> tuple[int, float]:
        """该 block 生效的 (rank, alpha)；覆盖值为 0 时回落到全局默认。"""
        rank = self.ranks[block_idx] if self.ranks[block_idx] > 0 else default_dim
        alpha = self.alphas[block_idx] if self.alphas[block_idx] > 0 else default_alpha
        return int(rank), float(alpha)

    def has_rank_alpha_override(self) -> bool:
        """是否存在逐层 rank/alpha 覆盖；LyCORIS 后端用它决定是否拒绝。"""
        return any(value > 0 for value in self.ranks) or any(value > 0 for value in self.alphas)

    def clamp_ranks(self, max_rank: int) -> list[int]:
        """把超过显存守卫后全局 rank 的覆盖值夹回上限，返回被改动的下标。

        与 `moss_vram_guard._scaled_alpha` 同一不变量：降 rank 时按同比例缩放
        该层显式设置的 alpha，使该层生效缩放 alpha/rank 不变。alpha 为 0 表示
        沿用全局值：守卫启用时全局 alpha 已由守卫自己缩放，这里不能再乘一次；
        守卫未启用或 alpha 直接来自 TOML 时，继承 alpha 不随 rank 变化。
        """
        clamped: list[int] = []
        for index, value in enumerate(self.ranks):
            if value > max_rank:
                old_rank = value
                new_rank = int(max_rank)
                self.ranks[index] = new_rank
                if self.alphas[index] > 0:
                    self.alphas[index] = float(self.alphas[index]) * new_rank / old_rank
                clamped.append(index)
        return clamped


def _as_bool(value) -> bool:
    """按 1/true/yes/on 语义解析布尔值；布尔原样返回，其余按字符串判定。"""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _parse_float_list(raw, expected: int, name: str, default: float) -> list[float]:
    """解析固定长度的逗号分隔浮点串；缺省填 default，数量不符或非有限值即报错。"""
    if raw is None:
        return [default] * expected
    parts = str(raw).split(",")
    if len(parts) != expected:
        raise MossSupportError(f"{name} 必须是 {expected} 个逗号分隔数值，收到 {len(parts)} 个")
    values: list[float] = []
    for part in parts:
        try:
            value = float(part)
        except ValueError as error:
            raise MossSupportError(f"{name} 包含非法数值: {part!r}") from error
        if not math.isfinite(value):
            raise MossSupportError(f"{name} 包含非有限数值: {part!r}")
        values.append(value)
    return values


def _parse_int_list(raw, expected: int, name: str) -> list[int]:
    """解析固定长度的逗号分隔整数串；缺省全 0（沿用全局），数量不符或非法即报错。"""
    if raw is None:
        return [0] * expected
    parts = str(raw).split(",")
    if len(parts) != expected:
        raise MossSupportError(f"{name} 必须是 {expected} 个逗号分隔整数，收到 {len(parts)} 个")
    values: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as error:
            raise MossSupportError(f"{name} 包含非法整数: {part!r}") from error
        values.append(value)
    return values


def parse_moss_layered_spec(network_args: dict, num_blocks: int = MOSS_NUM_LAYERS) -> MossLayeredSpec:
    """从 network_args 解析 42 槽分层规格；键与 mossParams.ts 输出一一对应。"""
    if not _as_bool(network_args.get("moss_layered_enabled")):
        return MossLayeredSpec(enabled=False)
    spec = MossLayeredSpec(enabled=True)
    spec.lr_weights = _parse_float_list(network_args.get("moss_lr_weights"), num_blocks, "moss_lr_weights", 1.0)
    spec.ranks = _parse_int_list(network_args.get("moss_ranks"), num_blocks, "moss_ranks")
    spec.alphas = _parse_float_list(network_args.get("moss_alphas"), num_blocks, "moss_alphas", 0.0)
    for value in spec.lr_weights:
        if value != 0 and not (MOSS_LR_MULTIPLIER_MIN <= value <= MOSS_LR_MULTIPLIER_MAX):
            raise MossSupportError(f"moss_lr_weights 必须是 0 或 {MOSS_LR_MULTIPLIER_MIN}～{MOSS_LR_MULTIPLIER_MAX}，收到 {value}")
    # 主进程白名单是第一道防线；手改 train.toml 时这里必须独立复核，否则超大 rank
    # 会按原样建层（OOM）、超大 alpha 会让 scaling 溢出。
    for index, value in enumerate(spec.ranks):
        if value < 0 or value > MOSS_RANK_MAX:
            raise MossSupportError(f"moss_ranks[{index}] 必须位于 0～{MOSS_RANK_MAX}（0 = 沿用全局），收到 {value}")
    for index, value in enumerate(spec.alphas):
        if value < 0 or value > MOSS_ALPHA_MAX:
            raise MossSupportError(f"moss_alphas[{index}] 必须位于 0～{MOSS_ALPHA_MAX}（0.0 = 沿用全局），收到 {value}")
    return spec


def is_moss_target_linear(module: nn.Module) -> bool:
    """普通 Linear 或 bnb 4-bit Linear 都算可注入目标。"""
    weight = getattr(module, "weight", None)
    return isinstance(module, nn.Linear) or is_quantized_weight(weight)


@dataclass
class MossScanResult:
    """扫描结果：主 block 路径、根组路径与文本投影路径。"""

    blocks: dict[int, dict[str, str]] = field(default_factory=dict)
    root: dict[str, str] = field(default_factory=dict)

    def block_count(self) -> int:
        return len(self.blocks)

    def block_paths(self) -> list[str]:
        paths: list[str] = []
        for index in sorted(self.blocks):
            paths.extend(self.blocks[index][name] for name in MOSS_BLOCK_TARGETS)
        return paths

    def root_paths(self) -> list[str]:
        return [self.root[name] for name in MOSS_ROOT_TARGETS if name in self.root]

    def all_paths(self) -> list[str]:
        return self.block_paths() + self.root_paths()

    def total_count(self) -> int:
        return len(self.block_paths()) + len(self.root_paths())

    def group_of(self, path: str) -> tuple[str, int]:
        """返回 (分组名, block 下标)；根组下标固定 -1。"""
        for index, modules in self.blocks.items():
            if path in modules.values():
                return f"block{index}", index
        if path in self.root.values():
            return "root", -1
        raise MossSupportError(f"路径不属于扫描结果: {path}")


def scan_moss_modules(model: nn.Module, num_layers: int | None = None) -> MossScanResult:
    """遍历模型，把所有可训练 Linear 映射到已知拓扑；未知 Linear 直接报错。"""
    config = getattr(model, "config", None)
    expected_layers = int(num_layers or getattr(config, "num_layers", MOSS_NUM_LAYERS))
    result = MossScanResult()
    for name, module in model.named_modules():
        if not is_moss_target_linear(module):
            continue
        block_match = _BLOCK_RE.match(name)
        if block_match:
            index = int(block_match.group(1))
            target = block_match.group(2)
            if index >= expected_layers:
                raise MossSupportError(f"block 下标越界: {name}")
            result.blocks.setdefault(index, {})[target] = name
            continue
        if name in MOSS_ROOT_TARGETS:
            result.root[name] = name
            continue
        raise MossSupportError(f"未归类的 Linear 目标: {name}（拒绝静默跳过）")
    if sorted(result.blocks) != list(range(expected_layers)):
        raise MossSupportError(f"block 数量不符: 期望 {expected_layers}，实际 {sorted(result.blocks)}")
    for index, modules in result.blocks.items():
        missing = [name for name in MOSS_BLOCK_TARGETS if name not in modules]
        if missing:
            raise MossSupportError(f"block {index} 缺少目标: {missing}")
    for name in MOSS_ROOT_TARGETS:
        if name not in result.root:
            raise MossSupportError(f"缺少根组目标: {name}")
    return result


def moss_blocks_to_swap(network_args: dict) -> int:
    """读取并校验 moss_blocks_to_swap（0..num_layers-2）。"""
    raw = network_args.get("moss_blocks_to_swap", 0)
    try:
        value = int(raw)
    except (TypeError, ValueError) as error:
        raise MossSupportError(f"moss_blocks_to_swap 必须是整数，收到 {raw!r}") from error
    if value < 0 or value > MOSS_MAX_BLOCKS_TO_SWAP:
        raise MossSupportError(f"moss_blocks_to_swap 必须位于 [0, {MOSS_MAX_BLOCKS_TO_SWAP}]，收到 {value}")
    return value


def align_resolution(value: int) -> int:
    """把分辨率对齐到 16（VAE 8× × patch 2）。"""
    try:
        resolution = int(value)
    except (TypeError, ValueError) as error:
        raise MossSupportError(f"分辨率必须是整数，收到 {value!r}") from error
    if resolution <= 0:
        raise MossSupportError(f"分辨率必须为正数，收到 {resolution}")
    return ((resolution + MOSS_ALIGN - 1) // MOSS_ALIGN) * MOSS_ALIGN


def _config_section(config: dict, name: str) -> dict:
    section = config.get(name)
    return section if isinstance(section, dict) else {}


def _check_dir(label: str, path: str, errors: list[str], required_file: str = "config.json") -> None:
    if not path:
        errors.append(f"[ERROR] 未配置 {label}")
        return
    if not os.path.isdir(path):
        errors.append(f"[ERROR] {label} 目录不存在: {path}")
        return
    if required_file and not os.path.isfile(os.path.join(path, required_file)):
        errors.append(f"[ERROR] {label} 缺少 {required_file}: {path}")


def moss_preflight_diagnostics(config: dict) -> list[str]:
    """检查模型路径、量化、分辨率、block swap 与分层优化器；不加载任何权重。"""
    model_cfg = _config_section(config, "model")
    network_cfg = _config_section(config, "network")
    training_cfg = _config_section(config, "training")
    dataset_cfg = _config_section(config, "dataset")
    errors: list[str] = []
    warnings: list[str] = []
    optimizer = str(_config_section(config, "optimizer").get("type", "")).lower()
    if optimizer in {"prodigy", "dadaptadam", "dadaptation", "dadaptlion", "dadapt_lion"}:
        from lib.anima_network_support import parse_network_args

        args = parse_network_args(network_cfg.get("network_args", []))
        try:
            spec = parse_moss_layered_spec(args)
            if spec.enabled:
                ratios = {value for value in spec.lr_weights if value > 0}
                if _as_bool(args.get("moss_lora_include_root", network_cfg.get("moss_lora_include_root", False))):
                    ratios.add(1.0)
                if len(ratios) > 1:
                    errors.append(f"[ERROR] {optimizer} 不支持不同的分层学习率；请统一启用层倍率（根组固定为 1），或选择 AdamW 等支持参数组学习率的优化器。")
        except MossSupportError as error:
            errors.append(f"[ERROR] {error}")

    dit_path = str(model_cfg.get("moss_dit_path", "") or "")
    text_encoder_path = str(model_cfg.get("moss_text_encoder", "") or "")
    vae_path = str(model_cfg.get("moss_vae", "") or "")
    tokenizer_path = str(model_cfg.get("moss_tokenizer", "") or "")
    _check_dir("moss_dit_path", dit_path, errors)
    _check_dir("moss_text_encoder", text_encoder_path, errors)
    _check_dir("moss_vae", vae_path, errors)
    if not tokenizer_path and text_encoder_path:
        # 与运行时共用同一判定，避免“预检按兄弟目录放过、加载时却找不到”。
        from lib.moss_encoder import MossTextEncoderError, resolve_tokenizer_path

        try:
            tokenizer_path = resolve_tokenizer_path("", text_encoder_path)
        except MossTextEncoderError:
            tokenizer_path = ""
    if not tokenizer_path or not os.path.isdir(tokenizer_path):
        errors.append(f"[ERROR] 找不到 tokenizer 目录: {tokenizer_path or '未配置'}")

    quant = str(model_cfg.get("moss_quant", "nf4") or "nf4").lower()
    if quant not in {"nf4", "bf16"}:
        errors.append(f"[ERROR] moss_quant 必须是 nf4 或 bf16，收到 {quant}")
    text_quant = str(model_cfg.get("moss_text_encoder_quant", "nf4") or "nf4").lower()
    if text_quant not in {"nf4", "none"}:
        errors.append(f"[ERROR] moss_text_encoder_quant 必须是 nf4 或 none，收到 {text_quant}")
    if quant == "bf16":
        warnings.append("[WARN] BF16 DiT 需要约 9.5 GiB 权重显存，8 GiB 显卡不可用")

    try:
        blocks_to_swap = moss_blocks_to_swap(network_cfg)
    except MossSupportError as error:
        errors.append(f"[ERROR] {error}")
        blocks_to_swap = 0
    if blocks_to_swap > 0 and quant != "nf4":
        errors.append("[ERROR] block swap 只支持 NF4 路径")

    resolution = dataset_cfg.get("resolution", training_cfg.get("resolution", 512))
    try:
        if isinstance(resolution, (list, tuple)):
            raw_values = [int(resolution[0]), int(resolution[-1])]
        else:
            raw_values = [int(resolution), int(resolution)]
    except (TypeError, ValueError):
        errors.append(f"[ERROR] resolution 非法: {resolution!r}")
        raw_values = [512, 512]
    for value in raw_values:
        if value % MOSS_ALIGN:
            errors.append(f"[ERROR] resolution={value} 不是 {MOSS_ALIGN} 的倍数")
    if max(raw_values) > 768:
        warnings.append(f"[WARN] resolution={max(raw_values)} 超出 8 GiB 建议上限 768")

    rank = network_cfg.get("rank", network_cfg.get("network_dim", 8))
    try:
        if int(rank) <= 0:
            raise ValueError
    except (TypeError, ValueError):
        errors.append(f"[ERROR] rank 必须是正整数，收到 {rank!r}")

    if not warnings:
        warnings.append("[INFO] 预检未发现警告")
    return errors + warnings


def build_moss_flow_batch(latents: torch.Tensor, sigmas: torch.Tensor, noise: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """构造 MOSS flow-matching 训练批。

    输入：latents [B, C, H, W]、sigmas [B]、可选 noise [B, C, H, W]。
    输出：(noisy, noise - latents, 1000 * sigma)。时间步按设计文档使用 1000σ，
    与推理侧 scheduler 的 [0, 1000] 时间步口径一致。
    """
    if latents.ndim == 0 or latents.shape[0] <= 0:
        raise ValueError("latents 必须是非空张量")
    if sigmas.ndim != 1 or sigmas.shape[0] != latents.shape[0]:
        raise ValueError("sigmas 必须是 [B] 且与 latents 首维一致")
    if noise is None:
        noise = torch.randn_like(latents)
    if noise.shape != latents.shape:
        raise ValueError("noise 形状必须与 latents 一致")
    time_view = sigmas.to(dtype=latents.dtype).view(-1, *([1] * (latents.dim() - 1)))
    noisy = (1 - time_view) * latents + time_view * noise
    timesteps = sigmas.to(dtype=torch.float32) * MOSS_TIMESTEP_SCALE
    return noisy, noise - latents, timesteps


def resolve_empty_cache_interval(training_cfg: dict, default: int = 50) -> int:
    """每 N 个优化步清一次 allocator 缓存；非法值回退 default，下限 1。"""
    raw = training_cfg.get("moss_empty_cache_interval", default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(1, value)


def resolve_activation_offload(training_cfg: dict, gradient_checkpointing: bool) -> bool:
    """解析激活卸载开关；未显式配置时随梯度检查点开启。"""
    if "moss_activation_offload" not in training_cfg:
        return bool(gradient_checkpointing)
    raw = training_cfg.get("moss_activation_offload")
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


def verify_moss_sdpa(dit, resolution: int, max_text_length: int, device, dtype) -> str:
    """按 MOSS 的头数与训练 token 长度做 mem-efficient SDPA 后端探测。"""
    return verify_mem_efficient_sdpa(
        int(dit.config.num_heads),
        int(dit.config.dim // dit.config.num_heads),
        [int(max_text_length), (int(resolution) // 16) ** 2 + int(max_text_length)],
        device,
        dtype,
    )


def verify_moss_cudnn(dit, resolution: int, max_text_length: int, device, dtype) -> str:
    """按 MOSS 的头数与训练 token 长度做 cuDNN attention 后端探测。"""
    return verify_cudnn_attention(
        int(dit.config.num_heads),
        int(dit.config.dim // dit.config.num_heads),
        [int(max_text_length), (int(resolution) // 16) ** 2 + int(max_text_length)],
        device,
        dtype,
    )


def _verify_sdpa_backend(
    *, backend: object, backend_label: str, heads: int, head_dim: int, token_lengths: Sequence[int], device: torch.device, dtype: torch.dtype
) -> str:
    """按真实训练形状探测指定 SDPA 后端；失败时抛可诊断错误而不是静默回退。"""
    if int(heads) <= 0 or int(head_dim) <= 0:
        raise ValueError("heads 与 head_dim 必须为正整数")
    lengths = [int(length) for length in token_lengths]
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("token_lengths 必须是非空正整数序列")
    if device.type != "cuda":
        return "cpu"
    for length in lengths:
        query = torch.randn(1, int(heads), length, int(head_dim), device=device, dtype=dtype)
        try:
            with torch.nn.attention.sdpa_kernel(backend):
                output = torch.nn.functional.scaled_dot_product_attention(query, query, query)
            if not bool(torch.isfinite(output).all()):
                raise RuntimeError(f"SDPA 探针输出包含非有限值: length={length}")
        except RuntimeError as error:
            raise RuntimeError(f"MOSS 训练需要 {backend_label} SDPA，但 length={length} 探测失败: {error}") from error
        finally:
            del query
    return backend_label


def verify_mem_efficient_sdpa(heads: int, head_dim: int, token_lengths: Sequence[int], device: torch.device, dtype: torch.dtype) -> str:
    """确认训练形状走 mem-efficient SDPA；math 回退在 1024² 会一次分配约 4GB。"""
    return _verify_sdpa_backend(
        backend=SDPBackend.EFFICIENT_ATTENTION,
        backend_label="mem-efficient",
        heads=heads,
        head_dim=head_dim,
        token_lengths=token_lengths,
        device=device,
        dtype=dtype,
    )


def verify_cudnn_attention(heads: int, head_dim: int, token_lengths: Sequence[int], device: torch.device, dtype: torch.dtype) -> str:
    """确认训练形状走 cuDNN attention；不可用时由调用方决定是否回退。"""
    backend = getattr(SDPBackend, "CUDNN_ATTENTION", None)
    if backend is None:
        raise RuntimeError("当前 PyTorch 不支持 cuDNN attention")
    return _verify_sdpa_backend(backend=backend, backend_label="cudnn", heads=heads, head_dim=head_dim, token_lengths=token_lengths, device=device, dtype=dtype)


def verify_flash_attention(heads: int, head_dim: int, token_lengths: Sequence[int], device: torch.device, dtype: torch.dtype) -> str:
    """确认训练形状可走 flash-attn；未安装或形状不支持时抛可诊断错误。"""
    if int(heads) <= 0 or int(head_dim) <= 0:
        raise ValueError("heads 与 head_dim 必须为正整数")
    lengths = [int(length) for length in token_lengths]
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("token_lengths 必须是非空正整数序列")
    if device.type != "cuda":
        return "cpu"
    try:
        from flash_attn import flash_attn_func
    except ImportError as error:
        raise RuntimeError("flash-attn 注意力后端不可用，请先安装 flash-attn") from error
    try:
        from flash_attn import flash_attn_varlen_func
    except ImportError as error:
        raise RuntimeError("flash-attn 缺少 flash_attn_varlen_func，无法支持 batched 变长注意力") from error
    if dtype not in (torch.float16, torch.bfloat16):
        raise RuntimeError(f"flash-attn 只支持 fp16/bf16，当前 dtype={dtype}")
    for length in lengths:
        query = torch.randn(1, length, int(heads), int(head_dim), device=device, dtype=dtype)
        try:
            output = flash_attn_func(query, query, query, causal=False)
            if not bool(torch.isfinite(output).all()):
                raise RuntimeError(f"flash-attn 探针输出包含非有限值: length={length}")
        except (RuntimeError, ValueError, AssertionError) as error:
            raise RuntimeError(f"MOSS 训练需要 flash-attn，但 length={length} 探测失败: {error}") from error
        finally:
            del query
        first_length = max(1, length // 2)
        packed_length = first_length + length
        cu_seqlens = torch.tensor([0, first_length, packed_length], dtype=torch.int32, device=device)
        packed = torch.randn(packed_length, int(heads), int(head_dim), device=device, dtype=dtype)
        try:
            varlen_output = flash_attn_varlen_func(
                packed,
                packed,
                packed,
                cu_seqlens,
                cu_seqlens,
                length,
                length,
                dropout_p=0.0,
                causal=False,
            )
            if varlen_output.shape != packed.shape or not bool(torch.isfinite(varlen_output).all()):
                raise RuntimeError(f"flash-attn varlen 探针输出异常: length={length}, shape={tuple(varlen_output.shape)}")
        except (RuntimeError, ValueError, AssertionError) as error:
            raise RuntimeError(f"MOSS 训练需要 flash-attn varlen，但 length={length} 探测失败: {error}") from error
        finally:
            del packed, cu_seqlens
    return "flash"


def verify_moss_flash(dit, resolution: int, max_text_length: int, device, dtype) -> str:
    """按 MOSS 的头数与训练 token 长度做 flash-attn 后端探测。"""
    return verify_flash_attention(
        int(dit.config.num_heads),
        int(dit.config.dim // dit.config.num_heads),
        [int(max_text_length), (int(resolution) // 16) ** 2 + int(max_text_length)],
        device,
        dtype,
    )
