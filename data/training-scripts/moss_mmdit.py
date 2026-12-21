"""MOSS-Image DiT 模型定义 — 从官方 pipeline 内联并加入训练钩子。

职责：逐字保留 OpenMOSS `MOSSImageTransformer` 的数值路径（RMSNorm、SwiGLU
变体 `_situ`、RoPE 频率、调制、SDPA 注意力、逐样本变长文本），并在其上增加
训练所需的梯度检查点、可选 cuDNN / flash-attn / xformers 注意力后端、
block swap 开关与可选在线残差正交旋转（`configure_residual_rotation`）。
上游没有独立的 modeling 文件，模型类定义在 `pipeline_moss_image.py` 内，
官方明确允许复制后正常导入。
输入输出：`hidden_states` 为 DiT latent（B, 128, h, w），`timestep` 为
[0,1000] 的流匹配时间（训练 1000σ；推理为 scheduler 时间步），
`encoder_hidden_states` 为 Qwen3.5 文本嵌入（B, S, 4096），
`encoder_attention_mask` 为 bool（True=有效）；返回 `noise - data` 速度场。
依赖：PyTorch、diffusers 的 ModelMixin/ConfigMixin 基类（仅为 `from_pretrained`
与配置注册服务，不依赖 diffusers 的 DiT 实现）；block swap 惰性导入
`lib.krea2_offloader`（复用既有 Params4bit 搬运合同）。
副作用：启用 block swap 时创建后台搬运线程池；梯度检查点仅在 `training=True`
且显式开启时生效；显式开启激活卸载后，checkpoint 输入会经 pinned CPU 往返；
显式切换到 cuDNN / flash-attn / xformers 后注意力数值与官方 SDPA 路径存在硬件相关差异；
batched 变长样本的 padding mask 在 cudnn/sdpa 下由 SDPA 处理，flash/xformers 不支持时
回退 SDPA 并告警一次；block swap 与 sequential 前向仅兼容 batch=1。
fp16 训练强制启用 fp32_residual 修复（bf16 可选开关）：residual 流全程 fp32，
norm 输出再降到计算精度；它不缩放权重或激活，LoRA 导出与未启用修复的底模保持同一参数化。
改动上游数值路径会破坏与官方权重的一致性，评审时按契约处理。
"""

from __future__ import annotations

import warnings
from typing import Optional

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_outputs import Transformer2DModelOutput
from diffusers.models.modeling_utils import ModelMixin
from torch import nn
from torch.nn import functional as F

from lib.moss_residual_rotation import apply_residual_rotation, normalize_residual_rotation_mode


class _RMSNorm(nn.Module):
    """MOSS 使用的 RMSNorm：fp32 归约后回到输入 dtype。"""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
        return y.to(x.dtype) * self.weight


def _situ(hidden: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """MOSS 的 SwiGLU 变体（官方实现，数值路径固定）。"""
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(hidden / 25.0))


def _weight_dtype(module: nn.Module) -> torch.dtype:
    """取模块的计算精度；NF4 打包权重的 .dtype 是 uint8，不能当激活精度。"""
    weight = module.weight
    quant_state = getattr(weight, "quant_state", None)
    compute_dtype = getattr(quant_state, "dtype", None)
    if isinstance(compute_dtype, torch.dtype):
        return compute_dtype
    storage_dtype = getattr(weight, "dtype", None)
    if not isinstance(storage_dtype, torch.dtype):
        raise TypeError(f"模块 {type(module).__name__} 的权重没有 dtype")
    return storage_dtype


def _validate_skip_layers(layers, depth: int, name: str = "skip_layers") -> frozenset[int]:
    """校验跳层索引；非法值直接报错，避免静默错误。"""
    layers = () if layers is None else tuple(layers)
    if any(type(index) is not int or not 0 <= index < depth for index in layers):
        raise ValueError(f"{name} must contain integer block indices in [0, {depth}).")
    return frozenset(layers)


def _rotate(x: torch.Tensor, rope: torch.Tensor) -> torch.Tensor:
    """按 RoPE 相位旋转 q/k。"""
    sin, cos = rope.chunk(2, -1)
    sin = torch.cat((sin, sin), -1).unsqueeze(-2)
    cos = torch.cat((cos, cos), -1).unsqueeze(-2)
    a, b = x.chunk(2, -1)
    return x * cos + torch.cat((-b, a), -1) * sin


_ATTENTION_BACKEND = "sdpa"
_XFORMERS_MEMORY_EFFICIENT = None
_FLASH_ATTN_FUNC = None
_FP16_FIX = "none"
_FP16_FIX_MODES = ("none", "fp32_residual")
_FORWARD_MODE = "sequential"
_FORWARD_MODES = ("sequential", "batched")
_RESIDUAL_ROTATION = "none"
_RESIDUAL_ROTATION_MODES = ("none", "hadamard")


def configure_forward_mode(mode: str) -> str:
    """配置多样本前向模式：sequential（逐样本串行，省显存，8 GiB 默认）或 batched（真 batch 并行）。"""
    global _FORWARD_MODE
    normalized = str(mode).strip().lower()
    if normalized not in _FORWARD_MODES:
        raise ValueError(f"未知前向模式: {mode!r}（支持 {' / '.join(_FORWARD_MODES)}）")
    _FORWARD_MODE = normalized
    return normalized


def configure_fp16_fix(mode: str) -> str:
    """配置 residual 精度修复；只有 fp32_residual 会改变前向精度路径。

    fp16（默认）与可选 bf16 的 residual 流会被逐层累加；把 residual 保持在 fp32，
    norm 输出再降到计算 dtype 交给 Linear，可避免累加溢出与舍入吞噬，
    同时保持 Linear 的低精度计算与 LoRA 参数化。
    """
    global _FP16_FIX
    normalized = str(mode).strip().lower()
    if normalized not in _FP16_FIX_MODES:
        raise ValueError(f"未知 fp16 修复模式: {mode!r}（支持 {' / '.join(_FP16_FIX_MODES)}）")
    _FP16_FIX = normalized
    return normalized


def configure_residual_rotation(mode: str) -> str:
    """配置残差流在线正交旋转：none（默认）或 hadamard。

    hadamard 时残差流维持旋转基，每个 block 在 norm 读出与 delta 写回处做
    Q^T / Q；精确算术下与未旋转模型完全等价，仅改变浮点坐标与峰值分布。
    """
    global _RESIDUAL_ROTATION
    normalized = normalize_residual_rotation_mode(mode)
    if normalized not in _RESIDUAL_ROTATION_MODES:
        raise ValueError(f"未知残差旋转模式: {mode!r}（支持 {' / '.join(_RESIDUAL_ROTATION_MODES)}）")
    _RESIDUAL_ROTATION = normalized
    return normalized


def _rotate_residual(x: torch.Tensor) -> torch.Tensor:
    if _RESIDUAL_ROTATION == "none":
        return x
    return apply_residual_rotation(x, inverse=False)


def _rms_norm_input(norm: _RMSNorm, x: torch.Tensor) -> torch.Tensor:
    if _RESIDUAL_ROTATION == "none":
        return norm(x)
    scale = torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    normalized = apply_residual_rotation(x.float() * scale, inverse=True)
    return normalized.to(x.dtype) * norm.weight


def _add_rotated_delta(x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    if _RESIDUAL_ROTATION == "none":
        return x + delta
    rotated_delta = apply_residual_rotation(delta.float(), inverse=False)
    return x + rotated_delta.to(x.dtype)


def configure_attention_backend(name: str) -> str:
    """选择注意力后端；sdpa 保持官方数值路径，cuDNN / flash-attn / xformers 为可选加速。

    cuDNN 由 PyTorch SDPA 提供，flash-attn 需单独安装，二者都只在 CUDA 上可用；
    启动期由调用方按真实形状探测；显式请求不可用后端时抛 RuntimeError，不静默回退。
    """
    global _ATTENTION_BACKEND, _XFORMERS_MEMORY_EFFICIENT, _FLASH_ATTN_FUNC
    backend = str(name).strip().lower()
    if backend == "sdpa":
        _ATTENTION_BACKEND = "sdpa"
        _XFORMERS_MEMORY_EFFICIENT = None
        _FLASH_ATTN_FUNC = None
        return "sdpa"
    if backend == "cudnn":
        if not hasattr(SDPBackend, "CUDNN_ATTENTION"):
            raise RuntimeError("当前 PyTorch 不支持 cuDNN attention")
        if torch.cuda.is_available():
            enable_cudnn = getattr(torch.backends.cuda, "enable_cudnn_sdp", None)
            if enable_cudnn is not None:
                enable_cudnn(True)
        _ATTENTION_BACKEND = "cudnn"
        _XFORMERS_MEMORY_EFFICIENT = None
        _FLASH_ATTN_FUNC = None
        return "cudnn"
    if backend == "flash":
        try:
            from flash_attn import flash_attn_func
        except ImportError as error:
            raise RuntimeError("flash-attn 注意力后端不可用，请先安装 flash-attn") from error
        _ATTENTION_BACKEND = "flash"
        _XFORMERS_MEMORY_EFFICIENT = None
        _FLASH_ATTN_FUNC = flash_attn_func
        return "flash"
    if backend == "xformers":
        try:
            from xformers.ops import memory_efficient_attention
        except ImportError as error:
            raise RuntimeError("xformers 注意力后端不可用，请先安装 xformers") from error
        _ATTENTION_BACKEND = "xformers"
        _XFORMERS_MEMORY_EFFICIENT = memory_efficient_attention
        return "xformers"
    raise ValueError(f"未知注意力后端: {name!r}（支持 sdpa / cudnn / flash / xformers）")


_MASK_FALLBACK_WARNED: set[str] = set()


def _warn_masked_backend_fallback(backend: str) -> None:
    """flash/xformers 不支持任意 padding mask 时只告警一次，避免逐层刷屏。"""
    if backend not in _MASK_FALLBACK_WARNED:
        _MASK_FALLBACK_WARNED.add(backend)
        warnings.warn(f"注意力后端 {backend} 不支持变长 padding mask，batched 变长样本回退 sdpa", RuntimeWarning, stacklevel=3)


def _sdpa_attention(q, k, v, attn_mask: Optional[torch.Tensor] = None):
    """按选定 SDPA 后端执行注意力，变长 mask 同样遵循 cudnn/sdpa 选择。"""
    qh = q.to(v.dtype).transpose(1, 2)
    kh = k.to(v.dtype).transpose(1, 2)
    vh = v.transpose(1, 2)
    if _ATTENTION_BACKEND == "cudnn":
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            return F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask)
    if attn_mask is not None and _ATTENTION_BACKEND in ("flash", "xformers"):
        _warn_masked_backend_fallback(_ATTENTION_BACKEND)
    return F.scaled_dot_product_attention(qh, kh, vh, attn_mask=attn_mask)


def _attention(q, k, v, rope, heads, attn_mask: Optional[torch.Tensor] = None):
    """多头注意力；无 mask 时走选定快路径，带 padding mask 时遵循 cudnn/sdpa。"""
    shape = (*q.shape[:2], heads, q.shape[-1] // heads)
    q = _rotate(q.reshape(shape), rope)
    k = _rotate(k.reshape(shape), rope)
    v = v.reshape(shape)
    if attn_mask is None and _XFORMERS_MEMORY_EFFICIENT is not None:
        # xformers 使用 [B, L, H, D]，正好是旋转后的布局，无需转置。
        return _XFORMERS_MEMORY_EFFICIENT(q.to(v.dtype), k.to(v.dtype), v).flatten(2)
    if attn_mask is None and _FLASH_ATTN_FUNC is not None:
        # flash-attn 同样使用 [B, L, H, D]；无因果掩码，与 MOSS 双向注意力一致。
        return _FLASH_ATTN_FUNC(q.to(v.dtype), k.to(v.dtype), v, causal=False).flatten(2)
    out = _sdpa_attention(q, k, v, attn_mask).transpose(1, 2)
    return out.flatten(2)


class _TextBlock(nn.Module):
    """文本精炼块；与主 block 共享 RoPE 但无调制。"""

    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = _RMSNorm(dim), _RMSNorm(dim)
        self.q_norm, self.k_norm = _RMSNorm(dim // heads), _RMSNorm(dim // heads)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ffn_gate, self.ffn_up = nn.Linear(dim, ffn_dim), nn.Linear(dim, ffn_dim)
        self.ffn_down = nn.Linear(ffn_dim, dim)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # fp32_residual：文本残差流不留在 fp16，避免逐层累加把文本分支推到 inf。
        if _FP16_FIX == "fp32_residual":
            x = x.float()
        # 归一化权重来自 checkpoint（BF16），fp16 激活乘 BF16 权重会提升为 fp32；
        # flash-attn 不参与 autocast，拿到 fp32 直接报错。主 block 在调制后做同样的
        # 转换；bf16 与 fp32 训练下这里是 no-op。
        dtype = _weight_dtype(self.qkv)
        q, k, v = self.qkv(self.norm1(x).to(dtype)).chunk(3, -1)
        q = self.q_norm(q.unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(k.unflatten(-1, (self.heads, -1))).flatten(2)
        attn_out = _attention(q, k, v, rope, self.heads) if attn_mask is None else _attention(q, k, v, rope, self.heads, attn_mask=attn_mask)
        x = x + self.proj(attn_out)
        y = self.norm2(x).to(dtype)
        return x + self.ffn_down(_situ(self.ffn_up(y), self.ffn_gate(y)))


class _TextProjection(nn.Module):
    """把 Qwen3.5 文本嵌入（text_dim）投到 DiT 宽度并做两层精炼。"""

    def __init__(self, text_dim: int, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.proj = nn.Linear(text_dim, dim)
        self.blocks = nn.ModuleList([_TextBlock(dim, ffn_dim, heads) for _ in range(2)])

    def forward(self, x: torch.Tensor, rope: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.proj(x.to(_weight_dtype(self.proj)))
        for block in self.blocks:
            x = block(x, rope, attn_mask=attn_mask)
        return x


class _Block(nn.Module):
    """主 DiT block：调制后的联合自注意力 + SwiGLU 变体 FFN。"""

    def __init__(self, dim: int, ffn_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = _RMSNorm(dim), _RMSNorm(dim)
        self.q_norm, self.k_norm = _RMSNorm(dim // heads), _RMSNorm(dim // heads)
        self.proj = nn.ModuleDict({name: nn.Linear(dim, dim, bias=False) for name in ("q", "k", "v", "o")})
        self.proj["ffn_up_gate"] = nn.Linear(dim, 2 * ffn_dim, bias=False)
        self.proj["ffn_down"] = nn.Linear(ffn_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, rope: torch.Tensor, modulation: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # fp32_residual：主 block 的残差流同样保持在 fp32；norm 输出再降到计算精度。
        if _FP16_FIX == "fp32_residual":
            x = x.float()
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
        y = _rms_norm_input(self.norm1, x) * (1 + scale_a[:, None]) + shift_a[:, None]
        dtype = _weight_dtype(self.proj["q"])
        y = y.to(dtype)
        q = self.q_norm(self.proj["q"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        k = self.k_norm(self.proj["k"](y).unflatten(-1, (self.heads, -1))).flatten(2)
        v = self.proj["v"](y)
        attn_out = _attention(q, k, v, rope, self.heads) if attn_mask is None else _attention(q, k, v, rope, self.heads, attn_mask=attn_mask)
        x = _add_rotated_delta(x, self.proj["o"](attn_out) * gate_a[:, None])
        y = _rms_norm_input(self.norm2, x) * (1 + scale_f[:, None]) + shift_f[:, None]
        hidden, gate = self.proj["ffn_up_gate"](y.to(dtype)).chunk(2, -1)
        return _add_rotated_delta(x, self.proj["ffn_down"](_situ(hidden, gate)) * gate_f[:, None])


class _RoPE(nn.Module):
    """四维坐标 (r, f, h, w) 的 RoPE；频率常量始终以 fp32 重建。"""

    def __init__(self, head_dim: int, base: float):
        super().__init__()
        self.num_bands = head_dim // 8
        self.base = base
        self.register_buffer("bands", self._default_bands(torch.device("cpu")))

    def _default_bands(self, device) -> torch.Tensor:
        # 与训练端 CPU fp32 构造一致，meta 初始化下也不会产生未初始化值。
        exponent = torch.arange(self.num_bands, device="cpu", dtype=torch.float32) / self.num_bands
        return (1 / (self.base**exponent)).to(device)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # .float() 无法还原已经被 bf16 舍入过的频率，因此每次设备/精度迁移后重建。
        self.bands = self._default_bands(self.bands.device)
        return self

    def _load_from_state_dict(self, *args, **kwargs):
        super()._load_from_state_dict(*args, **kwargs)
        # 频率是派生常量，保留键只为检查点兼容。
        self.bands = self._default_bands(self.bands.device)

    def forward(self, height: int, width: int, text_length: int, device) -> torch.Tensor:
        # Diffusers/Accelerate 可能直接安装张量，绕过 load hook。
        if self.bands.dtype != torch.float32:
            self.bands = self._default_bands(device)
        # 坐标顺序 (r, f, h, w)；序列顺序为 image 在前、text 在后。
        h, w = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
        image = torch.stack((torch.zeros_like(h), torch.full_like(h, text_length), h, w), -1).flatten(0, 1).float()
        image[:, 2] -= (height - 1) / 2
        image[:, 3] -= (width - 1) / 2
        text = torch.zeros(text_length, 4, device=device, dtype=torch.float32)
        text[:, 1] = torch.arange(text_length, device=device)
        phase = torch.cat((image, text), 0).unsqueeze(-1) * self.bands
        return torch.cat((phase.sin(), phase.cos()), -2).flatten(-2).unsqueeze(0)

    def forward_batch(self, height: int, width: int, valid_lengths: list[int], max_text_length: int, device) -> torch.Tensor:
        """为变长文本批生成 [B, H*W + max_text_length, D] RoPE。

        每张图的图像 token f 坐标保持为各自的有效文本长度 n_i（而非 padding 后的 max_n），
        确保与单样本 forward 数学等价；padding 位置由 attention mask 屏蔽。
        """
        if self.bands.dtype != torch.float32:
            self.bands = self._default_bands(device)
        batch = len(valid_lengths)
        h, w = torch.meshgrid(torch.arange(height, device=device), torch.arange(width, device=device), indexing="ij")
        h_flat = h.flatten().float() - (height - 1) / 2
        w_flat = w.flatten().float() - (width - 1) / 2
        video_len = height * width
        f_coords = torch.tensor(valid_lengths, device=device, dtype=torch.float32)[:, None].expand(batch, video_len)
        zeros = torch.zeros_like(f_coords)
        image = torch.stack((zeros, f_coords, h_flat[None, :].expand(batch, video_len), w_flat[None, :].expand(batch, video_len)), dim=-1)
        text = torch.zeros(batch, max_text_length, 4, device=device, dtype=torch.float32)
        text[:, :, 1] = torch.arange(max_text_length, device=device, dtype=torch.float32)[None, :]
        phase = torch.cat((image, text), dim=1).unsqueeze(-1) * self.bands
        return torch.cat((phase.sin(), phase.cos()), dim=-2).flatten(-2)


class MOSSImageTransformer(ModelMixin, ConfigMixin):
    """MOSS-Image 单流 DiT（42 层，dim 3072），带训练钩子。

    与官方 `pipeline_moss_image.py` 的差别只有四处：`self.gradient_checkpointing`
    与 `self.offloader` 字段、forward 主循环中的检查点/swap 调用、启用方法，
    以及 checkpoint 输入的 CPU 卸载（`save_on_cpu`）。
    权重键名、前向数值路径和 attention 掩蔽语义保持不变。
    """

    @register_to_config
    def __init__(
        self,
        dim: int = 3072,
        ffn_dim: int = 8192,
        num_heads: int = 24,
        num_layers: int = 42,
        text_dim: int = 4096,
        freq_dim: int = 256,
        latent_channels: int = 128,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        if dim % num_heads or (dim // num_heads) % 8 or freq_dim % 2:
            raise ValueError("Require dim divisible by heads, head_dim divisible by 8, and even freq_dim.")
        self.video_embedder = nn.Linear(latent_channels, dim)
        self.text_embedder = _TextProjection(text_dim, dim, ffn_dim, num_heads)
        self.rope = _RoPE(dim // num_heads, rope_base)
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.shared_block_modulation = nn.Linear(dim, 6 * dim)
        self.layers = nn.ModuleList([_Block(dim, ffn_dim, num_heads) for _ in range(num_layers)])
        self.final_norm_video = _RMSNorm(dim)
        self.final_linear_video = nn.Linear(dim, latent_channels, bias=False)
        self.video_head_modulation = nn.Linear(dim, 2 * dim)

        # 训练钩子默认关闭，推理/评测行为与上游完全一致。
        self.gradient_checkpointing = False
        self.activation_offload = False
        self.activation_offload_pin_memory = True
        self.blocks_to_swap = 0
        self.offloader = None

    def load_training_state_dict(self, state_dict, *, prefix: str = ""):
        """严格加载整合后的 raw/EMA 权重；不做静默丢键。"""
        if prefix:
            if any(not key.startswith(prefix) for key in state_dict):
                raise ValueError("All keys must start with the explicit prefix.")
            state_dict = {key[len(prefix) :]: value for key, value in state_dict.items()}
        return self.load_state_dict(state_dict, strict=True)

    # ── 训练钩子 ──
    def enable_gradient_checkpointing(self, cpu_offload: bool = False):
        """开启主 block 梯度检查点；cpu_offload 仅保留接口对齐，当前不支持。"""
        if cpu_offload:
            raise ValueError("MOSS 训练暂不支持 gradient checkpointing 的 cpu_offload")
        self.gradient_checkpointing = True

    def enable_activation_offload(self, enabled: bool = True, pin_memory: bool = True) -> None:
        """把 checkpoint 保存的张量卸载到 CPU；未开检查点时该开关无效。"""
        self.activation_offload = bool(enabled)
        self.activation_offload_pin_memory = bool(pin_memory)

    def disable_gradient_checkpointing(self):
        self.gradient_checkpointing = False

    def enable_block_swap(self, blocks_to_swap: int, device: torch.device):
        """创建 ModelOffloader 流式交换主 block 权重；上限为 num_layers-2。"""
        num_main_blocks = len(self.layers)
        if blocks_to_swap < 0 or blocks_to_swap > num_main_blocks - 2:
            raise ValueError(f"moss_blocks_to_swap 必须位于 [0, {num_main_blocks - 2}]，收到 {blocks_to_swap}")
        from lib.krea2_offloader import ModelOffloader

        self.blocks_to_swap = blocks_to_swap
        if blocks_to_swap > 0:
            self.offloader = ModelOffloader(self.layers, blocks_to_swap, device, supports_backward=True, debug=False)
            print(
                f"MOSS-Image: Block swap enabled. Swapping {blocks_to_swap} of {num_main_blocks} blocks to device {device}. Supports backward: True", flush=True
            )

    def move_to_device_except_swap_blocks(self, device: torch.device):
        """把模型移到 device，但 swap 窗口 block 保持原设备以压低峰值。"""
        if not self.blocks_to_swap:
            self.to(device)
            return
        saved_blocks = self.layers
        self.layers = nn.ModuleList()
        self.to(device)
        self.layers = saved_blocks

    def prepare_block_swap_before_forward(self):
        if not self.blocks_to_swap:
            return
        assert self.offloader is not None
        self.offloader.prepare_block_devices_before_forward(self.layers)

    def switch_block_swap_for_inference(self):
        if self.blocks_to_swap:
            assert self.offloader is not None
            self.offloader.set_forward_only(True)
            self.prepare_block_swap_before_forward()

    def switch_block_swap_for_training(self):
        if self.blocks_to_swap:
            assert self.offloader is not None
            self.offloader.set_forward_only(False)
            self.prepare_block_swap_before_forward()

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        skip_layers=None,
    ):
        """官方前向路径 + 检查点/block swap；逐样本处理变长文本。"""
        skip_layers = _validate_skip_layers(skip_layers, len(self.layers))
        if self.blocks_to_swap:
            # offloader 的 wait/submit 必须逐块推进；跳过整层会让队列错位，
            # 下一次 forward 把未换入的 block 当成就绪。swap 激活时禁用跳层。
            skip_layers = ()
        if hidden_states.ndim != 4 or hidden_states.shape[1] != self.config.latent_channels:
            raise ValueError("hidden_states must be [B, latent_channels, H, W].")
        batch, _, height, width = hidden_states.shape
        if encoder_hidden_states.ndim != 3 or encoder_hidden_states.shape[0] != batch:
            raise ValueError("encoder_hidden_states must be [B, S, text_dim].")
        mask = encoder_attention_mask
        if mask is None:
            mask = torch.ones(encoder_hidden_states.shape[:2], dtype=torch.bool, device=hidden_states.device)
        if mask.shape != encoder_hidden_states.shape[:2] or not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("encoder_attention_mask must be a binary [B, S] mask.")
        times = torch.as_tensor(timestep, device=hidden_states.device, dtype=torch.float32).reshape(-1)
        times = times.expand(batch)
        # 训练端正弦在 float64 计算、float32 送入 MLP。
        half = self.config.freq_dim // 2
        freq = 10000 ** (-torch.arange(half, device=times.device, dtype=torch.float64) / half)
        phase = times.double()[:, None] * freq
        embedding = torch.cat((phase.cos(), phase.sin()), -1).float()
        time = self.time_embedding(embedding.to(self.time_embedding[0].weight.dtype)).float()
        mod = self.shared_block_modulation(time.to(self.shared_block_modulation.weight.dtype)).view(batch, 6, -1)
        head = self.video_head_modulation(time.to(self.video_head_modulation.weight.dtype)).view(batch, 2, -1)
        video_len = height * width
        if batch > 1 and self.blocks_to_swap and _FORWARD_MODE == "sequential":
            raise ValueError("MOSS block swap 与 sequential 前向不兼容 batch>1，请改用 moss_forward_mode='batched' 或 batch_size=1")
        if batch == 1 or _FORWARD_MODE == "sequential":
            outputs = []
            for index in range(batch):
                context = encoder_hidden_states[index : index + 1, mask[index].bool()]
                if context.shape[1] == 0:
                    raise ValueError("Each sample needs at least one valid text token.")
                video = hidden_states[index : index + 1].flatten(2).transpose(1, 2)
                video = self.video_embedder(video.to(self.video_embedder.weight.dtype).contiguous())
                rope = self.rope(height, width, context.shape[1], hidden_states.device).to(video.dtype)
                text = self.text_embedder(context, rope[:, video_len:])
                x = torch.cat((video, text), 1)
                if _FP16_FIX == "fp32_residual":
                    x = x.float()
                x = _rotate_residual(x)
                modulation = mod[index : index + 1]
                for layer_index, layer in enumerate(self.layers):
                    if layer_index in skip_layers:
                        continue
                    if self.blocks_to_swap:
                        self.offloader.wait_for_block(layer_index)
                    if self.gradient_checkpointing and self.training:
                        if self.activation_offload:
                            with torch.autograd.graph.save_on_cpu(pin_memory=self.activation_offload_pin_memory):
                                x = torch.utils.checkpoint.checkpoint(layer, x, rope, modulation, use_reentrant=False)
                        else:
                            x = torch.utils.checkpoint.checkpoint(layer, x, rope, modulation, use_reentrant=False)
                    else:
                        x = layer(x, rope, modulation)
                    if self.blocks_to_swap:
                        self.offloader.submit_move_blocks(self.layers, layer_index)
                x = _rms_norm_input(self.final_norm_video, x[:, :video_len].to(self.final_norm_video.weight.dtype))
                x = x * (1 + head[index : index + 1, 1, None]) + head[index : index + 1, 0, None]
                x = self.final_linear_video(x.to(self.final_linear_video.weight.dtype))
                outputs.append(x.transpose(1, 2).reshape(1, -1, height, width))
            sample = torch.cat(outputs)
            return Transformer2DModelOutput(sample=sample) if return_dict else (sample,)

        valid_lengths: list[int] = []
        valid_parts: list[torch.Tensor] = []
        for index in range(batch):
            part = encoder_hidden_states[index, mask[index].bool()]
            if part.shape[0] == 0:
                raise ValueError("Each sample needs at least one valid text token.")
            valid_lengths.append(int(part.shape[0]))
            valid_parts.append(part)
        max_n = max(valid_lengths)
        context = torch.zeros(batch, max_n, encoder_hidden_states.shape[-1], device=encoder_hidden_states.device, dtype=encoder_hidden_states.dtype)
        for index, part in enumerate(valid_parts):
            context[index, : part.shape[0]] = part
        has_padding = any(length != max_n for length in valid_lengths)
        if has_padding:
            text_bool = torch.zeros(batch, max_n, device=hidden_states.device, dtype=torch.bool)
            for index, length in enumerate(valid_lengths):
                text_bool[index, :length] = True
            text_mask: Optional[torch.Tensor] = text_bool[:, None, None, :]
            full_bool = torch.ones(batch, video_len + max_n, device=hidden_states.device, dtype=torch.bool)
            full_bool[:, video_len:] = text_bool
            full_mask: Optional[torch.Tensor] = full_bool[:, None, None, :]
        else:
            text_mask = None
            full_mask = None
        video = hidden_states.flatten(2).transpose(1, 2)
        video = self.video_embedder(video.to(self.video_embedder.weight.dtype).contiguous())
        rope = self.rope.forward_batch(height, width, valid_lengths, max_n, hidden_states.device).to(video.dtype)
        text = self.text_embedder(context, rope[:, video_len:], attn_mask=text_mask)
        x = torch.cat((video, text), 1)
        if _FP16_FIX == "fp32_residual":
            x = x.float()
        x = _rotate_residual(x)
        modulation = mod
        for layer_index, layer in enumerate(self.layers):
            if layer_index in skip_layers:
                continue
            if self.blocks_to_swap:
                self.offloader.wait_for_block(layer_index)
            if self.gradient_checkpointing and self.training:
                if self.activation_offload:
                    with torch.autograd.graph.save_on_cpu(pin_memory=self.activation_offload_pin_memory):
                        x = torch.utils.checkpoint.checkpoint(layer, x, rope, modulation, full_mask, use_reentrant=False)
                else:
                    x = torch.utils.checkpoint.checkpoint(layer, x, rope, modulation, full_mask, use_reentrant=False)
            else:
                x = layer(x, rope, modulation, attn_mask=full_mask)
            if self.blocks_to_swap:
                self.offloader.submit_move_blocks(self.layers, layer_index)
        x = _rms_norm_input(self.final_norm_video, x[:, :video_len].to(self.final_norm_video.weight.dtype))
        x = x * (1 + head[:, 1, None]) + head[:, 0, None]
        x = self.final_linear_video(x.to(self.final_linear_video.weight.dtype))
        sample = x.transpose(1, 2).reshape(batch, -1, height, width)
        return Transformer2DModelOutput(sample=sample) if return_dict else (sample,)
