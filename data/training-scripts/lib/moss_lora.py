"""MOSS-Image LoRA 注入与保存 — PEFT / LyCORIS 双后端。

职责：按训练算法把适配器注入主 block 的 6 个投影
（q/k/v/o/ffn_up_gate/ffn_down）以及可选的根组（video_embedder、
text_embedder、时间/调制、首尾投影），冻结 NF4/BF16 底模，只训练适配器参数：
  - 常规 LoRA 与 LoRA/LoCon + DoRA 走 PEFT 原地注入（DoRA 使用 PEFT 原生
    `use_dora`），NF4 低显存路径不依赖 LyCORIS；
  - LoCon / LoHa / LoKR / DyLoRA 与 LoHa/LoKR DoRA 走 LyCORIS，按扫描路径精确
    注入；NF4 底模显式启用 LyCORIS bypass，避免读取打包 uint8 底模权重，并由
    `lib.moss_lycoris_fast` 为 LoCon/LoHa/LoKR/DyLoRA 绑定融合 bypass 前向；LoHa/LoKR
    DoRA 在 NF4 bypass 下修正 dora_scale 初始化、恢复被 LyCORIS 迁到 CPU 的
    quant_state 设备并走等价旁路幅度分解；
  - 统一导出 kohya 兼容的 `.lora_down.weight` / `.lora_up.weight` 键与逐层 alpha，
    DoRA 额外导出 fp32 `.dora_scale`（形状 `[out, 1]`）；
  - 可选 `enable_fast_lora_forward` 在保留 fp32 主权重的前提下让 PEFT 前向
    LoRA 分支走 autocast 计算精度，关闭 PEFT 冗余的输入 dtype cast，并用
    `torch.addmm` 融合单适配器 vanilla LoRA 的缩放与加回底模输出；PEFT DoRA 由
    `lib.moss_peft_dora` 复用按参数版本缓存的行范数并融合加回，降低 rank×dim 的
    fp32 matmul、输出拷贝与逐元素 kernel 开销；
  - `invalidate_runtime_cache` 清理 PEFT/LyCORIS DoRA 的行范数缓存，在 optimizer step、
    加载权重、切换 multiplier 与 dtype 转换后调用；
  - 分层续训：参数组名是 lr 倍率的语义键，加载优化器前校验组名序列，
    加载后按组名恢复倍率并保持调度进度；PEFT 完整续训先校验键集合、alpha 与形状。
输入输出：已扫描的 `MossScanResult` + 底模 + `[network]` 配置 + 可选分层规格
（`MossLayeredSpec`）→ 网络对象；分层启用时锁定层不注入、逐层 rank/alpha 走
PEFT `rank_pattern`/`alpha_pattern`，优化器按 lr 倍率拆组；
`lora_state_dict()` → kohya 状态字典；仅加载权重兼容历史下划线后缀检查点。
依赖：PyTorch、PEFT 0.18+、LyCORIS（仅非 PEFT 算法）；`lib.moss_support` 的
拓扑扫描与分层规格。
副作用：原地给底模的 Linear 挂上 forward 补丁（PEFT 为替换层，LyCORIS 为
forward 包装）；训练时额外分配适配器参数与梯度；`sync_resume_lr` 原地修改
optimizer.param_groups 的 lr 与 scheduler.base_lrs。
"""

from __future__ import annotations

import contextlib
import math
import re

import torch
from torch import nn
from peft import LoraConfig, inject_adapter_in_model

from lib.moss_lycoris_dora import clear_weight_norm_cache, prepare_lycoris_dora_bypass
from lib.moss_lycoris_fast import bind_lycoris_fast_bypass
from lib.moss_peft_dora import clear_peft_dora_cache, fused_peft_dora_forward
from lib.moss_support import MOSS_BLOCK_TARGETS, MossLayeredSpec, MossScanResult, MossSupportError

LORA_PREFIX = "lora_unet_"
_ADAPTER_NAME = "default"
LORA_ALGOS = frozenset({"lora", "locon", "loha", "lokr", "dylora"})
DORA_ALGOS = frozenset({"lora", "locon", "loha", "lokr"})
# MOSS 目标全是线性层，locon + DoRA 等价普通 LoRA + DoRA；两者走 PEFT 原生
# use_dora。LoHa/LoKR DoRA 由 LyCORIS 提供，NF4 下由旁路 DoRA 补全量化权重修正。
PEFT_DORA_ALGOS = frozenset({"lora", "locon"})


def _validate_network_args(network_dim: int, network_alpha: float, multiplier: float, dropout: float) -> tuple[int, int, float, float]:
    """校验两个后端共用的 rank / alpha / multiplier / dropout 约束。"""
    if int(network_dim) <= 0:
        raise MossSupportError(f"LoRA rank 必须为正整数，收到 {network_dim}")
    alpha = float(network_alpha)
    if not math.isfinite(alpha) or alpha <= 0:
        raise MossSupportError(f"LoRA alpha 必须为正有限数，收到 {network_alpha}")
    if not alpha.is_integer():
        raise MossSupportError(f"LoRA alpha 必须是整数，收到 {network_alpha}")
    if not math.isfinite(float(multiplier)):
        raise MossSupportError(f"multiplier 必须是有限数，收到 {multiplier}")
    if float(dropout) < 0:
        raise MossSupportError(f"dropout 不能为负数，收到 {dropout}")
    return int(network_dim), int(alpha), float(multiplier), float(dropout)


def _lora_weights(module: nn.Module) -> tuple[nn.Parameter, nn.Parameter]:
    """取出 PEFT 注入后的 lora_A / lora_B 权重。

    PEFT 的 lora_A 形状为 [rank, in]、lora_B 为 [out, rank]，与 kohya 的
    lora_down / lora_up 一致，因此保存时不需要转置。
    """
    lora_a = getattr(module, "lora_A", None)
    lora_b = getattr(module, "lora_B", None)
    if not isinstance(lora_a, nn.ModuleDict) or not isinstance(lora_b, nn.ModuleDict):
        raise MossSupportError(f"目标模块未注入 PEFT LoRA: {type(module).__name__}")
    if _ADAPTER_NAME not in lora_a or _ADAPTER_NAME not in lora_b:
        raise MossSupportError(f"PEFT LoRA 适配器 {_ADAPTER_NAME!r} 不存在")
    down = lora_a[_ADAPTER_NAME].weight
    up = lora_b[_ADAPTER_NAME].weight
    if not isinstance(down, nn.Parameter) or not isinstance(up, nn.Parameter):
        raise MossSupportError("PEFT LoRA 权重不是 Parameter")
    return down, up


def _dora_magnitude(module: nn.Module) -> nn.Parameter:
    """取出 PEFT DoRA 的幅度向量参数 `lora_magnitude_vector.default.weight`。"""
    vectors = getattr(module, "lora_magnitude_vector", None)
    if not isinstance(vectors, nn.ModuleDict) or _ADAPTER_NAME not in vectors:
        raise MossSupportError(f"目标模块未注入 PEFT DoRA: {type(module).__name__}")
    dora_layer = vectors[_ADAPTER_NAME]
    weight = getattr(dora_layer, "weight", None)
    if not isinstance(weight, nn.Parameter):
        raise MossSupportError("PEFT DoRA 幅度向量不是 Parameter")
    return weight


def _fused_peft_lora_forward(module: nn.Module, x: torch.Tensor) -> torch.Tensor | None:
    """尝试融合单适配器 vanilla PEFT LoRA 尾部；不适用时返回 None 走原前向。

    原前向在低秩矩阵乘后还要对完整输出做 `* scaling` 与 `+ base` 两次逐元素
    kernel；`torch.addmm` 把缩放和加回融合进 GEMM epilogue。只处理单适配器、
    无 bias、无 variant、无额外参数的 `nn.Linear` 分支，其余形态保持 PEFT 行为。
    """
    if not isinstance(x, torch.Tensor) or x.numel() == 0:
        return None
    if getattr(module, "disable_adapters", False) or getattr(module, "merged", False):
        return None
    base_layer = getattr(module, "base_layer", None)
    lora_a_layers = getattr(module, "lora_A", None)
    lora_b_layers = getattr(module, "lora_B", None)
    lora_dropouts = getattr(module, "lora_dropout", None)
    scalings = getattr(module, "scaling", None)
    if base_layer is None or not isinstance(lora_a_layers, nn.ModuleDict) or not isinstance(lora_b_layers, nn.ModuleDict):
        return None
    if not isinstance(lora_dropouts, nn.ModuleDict) or not isinstance(scalings, dict):
        return None
    active_adapters = getattr(module, "active_adapters", None)
    if not isinstance(active_adapters, (list, tuple)) or len(active_adapters) != 1:
        return None
    adapter = active_adapters[0]
    if adapter not in lora_a_layers or adapter not in lora_b_layers:
        return None
    variants = getattr(module, "lora_variant", None)
    if variants is not None and adapter in variants:
        return None
    try:
        lora_a = lora_a_layers[adapter]
        lora_b = lora_b_layers[adapter]
        dropout = lora_dropouts[adapter]
        scaling_value = scalings[adapter]
    except (KeyError, TypeError):
        return None
    if not isinstance(lora_a, nn.Linear) or not isinstance(lora_b, nn.Linear):
        return None
    if not isinstance(dropout, nn.Module) or not callable(dropout):
        return None
    if lora_a.bias is not None or lora_b.bias is not None:
        return None
    if not isinstance(scaling_value, (int, float)) or isinstance(scaling_value, bool):
        return None
    scaling = float(scaling_value)
    if not math.isfinite(scaling):
        return None
    a_weight = lora_a.weight
    b_weight = lora_b.weight
    if a_weight.ndim != 2 or b_weight.ndim != 2 or b_weight.shape[1] != a_weight.shape[0]:
        return None
    base = base_layer(x)
    if not isinstance(base, torch.Tensor) or base.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return None
    out_features = int(b_weight.shape[0])
    if base.shape[-1] != out_features:
        return None
    h = torch.nn.functional.linear(dropout(x), a_weight)
    h_2d = h.reshape(-1, int(a_weight.shape[0]))
    if h_2d.dtype != base.dtype:
        h_2d = h_2d.to(base.dtype)
    weight_t = b_weight.t().to(dtype=base.dtype)
    base_2d = base.reshape(-1, out_features)
    out = torch.addmm(base_2d, h_2d, weight_t, beta=1.0, alpha=scaling)
    return out.view(base.shape)


def _get_path_module(root: nn.Module, path: str) -> nn.Module:
    """按点分路径取模块；数字段优先按 Sequential/ModuleList 下标解析。"""
    module = root
    for part in path.split("."):
        if part.isdigit() and not hasattr(module, part):
            module = module[int(part)]
        else:
            module = getattr(module, part)
    return module


class MossLoraNetwork(nn.Module):
    """用 PEFT 原地注入 MOSS LoRA，并暴露训练/保存接口。"""

    def __init__(
        self,
        dit: nn.Module,
        scan: MossScanResult,
        network_dim: int,
        network_alpha: float,
        multiplier: float = 1.0,
        dropout: float = 0.0,
        include_root: bool = False,
        layered: MossLayeredSpec | None = None,
        algo: str = "lora",
        dora: bool = False,
    ):
        super().__init__()
        algo = str(algo).strip().lower()
        if algo not in PEFT_DORA_ALGOS:
            raise MossSupportError(f"PEFT DoRA 仅支持 lora/locon，收到 {algo}")
        dim, alpha, multiplier, dropout = _validate_network_args(network_dim, network_alpha, multiplier, dropout)
        self.dit = dit
        self.scan = scan
        self.backend = "peft"
        self.algo = algo
        self.dora = bool(dora)
        self.network_dim = dim
        self.network_alpha = alpha
        self.multiplier = multiplier
        self.dropout = dropout
        self.include_root = bool(include_root)
        self.layered = layered or MossLayeredSpec(enabled=False)
        self.modules_by_path: dict[str, nn.Module] = {}
        self.groups_by_path: dict[str, str] = {}
        self.lr_ratio_by_path: dict[str, float] = {}
        self.block_index_by_path: dict[str, int] = {}
        self._group_ratios: dict[str, float] = {}
        self._inject()

    def _targets(self) -> list[tuple[str, str]]:
        """列出要注入的目标；分层启用时跳过锁定 block 并记录倍率与 block 下标。"""
        targets: list[tuple[str, str]] = []
        for index in sorted(self.scan.blocks):
            if self.layered.enabled and self.layered.is_locked(index):
                continue
            for name in MOSS_BLOCK_TARGETS:
                path = self.scan.blocks[index][name]
                targets.append((path, "blocks"))
                self.block_index_by_path[path] = index
                self.lr_ratio_by_path[path] = self.layered.lr_multiplier_for_block(index) if self.layered.enabled else 1.0
        if self.include_root:
            for path in self.scan.root_paths():
                targets.append((path, "root"))
                self.lr_ratio_by_path[path] = 1.0
        if not targets:
            raise MossSupportError("LoRA 目标为空；请检查 include_root 与分层配置")
        return targets

    def _rank_alpha_for_path(self, path: str) -> tuple[int, float]:
        """该目标路径生效的 (rank, alpha)；根组与关闭分层时沿用全局值。"""
        index = self.block_index_by_path.get(path)
        if not self.layered.enabled or index is None:
            return self.network_dim, float(self.network_alpha)
        return self.layered.rank_alpha_for_block(index, self.network_dim, self.network_alpha)

    def _inject(self) -> None:
        targets = self._targets()
        rank_pattern: dict[str, int] = {}
        alpha_pattern: dict[str, float] = {}
        if self.layered.enabled and self.layered.has_rank_alpha_override():
            weights_by_path = {path: index for index, modules in self.scan.blocks.items() for path in modules.values()}
            for path, index in weights_by_path.items():
                rank, alpha = self.layered.rank_alpha_for_block(index, self.network_dim, self.network_alpha)
                if rank != self.network_dim:
                    rank_pattern[re.escape(path)] = rank
                if alpha != self.network_alpha:
                    alpha_pattern[re.escape(path)] = alpha
        config = LoraConfig(
            r=self.network_dim,
            lora_alpha=self.network_alpha,
            target_modules=[path for path, _ in targets],
            lora_dropout=self.dropout,
            bias="none",
            task_type=None,
            use_dora=self.dora,
            # PEFT 0.21.2 的 _create_and_replace 无条件调用 .keys()，
            # 传 None 会 AttributeError；空 dict 与默认值等价。
            rank_pattern=rank_pattern,
            alpha_pattern=alpha_pattern,
        )
        # 原地注入：保持 dit 对象与 block swap 路径不变，便于训练循环继续用 dit。
        self.dit = inject_adapter_in_model(config, self.dit)
        for path, group in targets:
            module = _get_path_module(self.dit, path)
            _, up = _lora_weights(module)  # 立即校验适配器存在，避免训练到一半才失败。
            if self.dora:
                magnitude = _dora_magnitude(module)
                if magnitude.ndim != 1 or magnitude.shape[0] != up.shape[0]:
                    raise MossSupportError(f"PEFT DoRA 幅度向量形状不匹配: {path}，期望 ({up.shape[0]},)，收到 {tuple(magnitude.shape)}")
            self.modules_by_path[path] = module
            self.groups_by_path[path] = group
        if len(self.modules_by_path) != len(targets):
            raise MossSupportError(f"LoRA 注入数量不符: {len(self.modules_by_path)} / {len(targets)}")
        self.set_multiplier(self.multiplier)

    def trainable_parameters(self):
        for module in self.modules_by_path.values():
            yield from _lora_weights(module)
            if self.dora:
                yield _dora_magnitude(module)

    def lr_ratios(self) -> dict[str, float]:
        """最近一次 prepare_optimizer_params 的组名 → lr 倍率，供训练日志与监控。"""
        return dict(self._group_ratios)

    def prepare_optimizer_params(self, default_lr: float) -> list[dict]:
        """按倍率分组：倍率 1 的 block 合并为 blocks，其余各自成组。"""
        groups: dict[str, list[nn.Parameter]] = {}
        ratios: dict[str, float] = {}
        for path, module in self.modules_by_path.items():
            ratio = self.lr_ratio_by_path.get(path, 1.0)
            index = self.block_index_by_path.get(path)
            if self.layered.enabled and ratio != 1.0 and index is not None:
                group_name = f"blk_{index}"
            else:
                group_name = "root" if self.groups_by_path[path] == "root" else "blocks"
            module_params = list(_lora_weights(module))
            if self.dora:
                module_params.append(_dora_magnitude(module))
            groups.setdefault(group_name, []).extend(module_params)
            ratios[group_name] = ratio if group_name.startswith("blk_") else 1.0
        self._group_ratios = ratios
        param_groups = []
        for group_name, params in groups.items():
            if not params:
                continue
            group_lr = float(default_lr) * ratios.get(group_name, 1.0)
            param_groups.append({"params": params, "lr": group_lr, "initial_lr": group_lr, "group_name": group_name})
            print(f"[INFO] LoRA 参数组 {group_name}: {sum(p.numel() for p in params)} 参数, lr={group_lr}", flush=True)
        return param_groups

    def lora_state_dict(self, prefix: str = LORA_PREFIX) -> dict[str, torch.Tensor]:
        """输出 ComfyUI/kohya 兼容键；未缩放权重必须配套逐层 alpha。"""
        state: dict[str, torch.Tensor] = {}
        for path, module in self.modules_by_path.items():
            down, up = _lora_weights(module)
            _, alpha = self._rank_alpha_for_path(path)
            base = prefix + path.replace(".", "_")
            state[f"{base}.lora_down.weight"] = down.detach().cpu()
            state[f"{base}.lora_up.weight"] = up.detach().cpu()
            state[f"{base}.alpha"] = torch.tensor(alpha, dtype=torch.float32)
            if self.dora:
                magnitude = _dora_magnitude(module)
                state[f"{base}.dora_scale"] = magnitude.detach().to(torch.float32).reshape(-1, 1).cpu()
        return state

    def validate_full_resume(self, state_dict: dict) -> None:
        """完整续训必须匹配所有适配器和 alpha，且在复制任何权重前完成校验。"""
        expected = set()
        for path in self.modules_by_path:
            base = LORA_PREFIX + path.replace(".", "_")
            standard = (f"{base}.lora_down.weight", f"{base}.lora_up.weight")
            legacy = (f"{base}_lora_down.weight", f"{base}_lora_up.weight")
            pair = legacy if not any(key in state_dict for key in standard) else standard
            expected.update(pair)
            if self.dora:
                expected.add(f"{base}.dora_scale")
            alpha_key = f"{base}.alpha"
            expected.add(alpha_key)
            alpha = state_dict.get(alpha_key)
            if not isinstance(alpha, torch.Tensor) or alpha.numel() != 1:
                raise MossSupportError(f"完整续训缺少键或无效 alpha: {alpha_key}；旧权重可使用仅加载权重模式")
            saved_alpha = float(alpha.item())
            _, current_alpha = self._rank_alpha_for_path(path)
            expected_alpha = float(torch.tensor(current_alpha, dtype=torch.float32).item())
            if not math.isfinite(saved_alpha) or saved_alpha != expected_alpha:
                raise MossSupportError(f"完整续训 alpha 不匹配: {alpha_key}，检查点={saved_alpha}，当前={current_alpha}")
        actual = {key for key in state_dict if key.startswith(LORA_PREFIX)}
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise MossSupportError(f"完整续训 LoRA 键集合不匹配: 缺少={missing[:3]}，多余={extra[:3]}")

    def load_lora_weights(self, state_dict: dict, multiplier: float = 1.0) -> list[str]:
        """恢复标准或历史下划线键；训练 alpha 仍取续训配置，multiplier 折算保存缩放。"""
        if not math.isfinite(float(multiplier)) or float(multiplier) <= 0:
            raise MossSupportError(f"multiplier 必须为正有限数，收到 {multiplier}")
        loaded: list[str] = []
        pending: list[tuple[str, nn.Parameter, nn.Parameter, torch.Tensor, torch.Tensor, nn.Parameter | None, torch.Tensor | None]] = []
        for path, module in self.modules_by_path.items():
            down, up = _lora_weights(module)
            base = LORA_PREFIX + path.replace(".", "_")
            down_key = f"{base}.lora_down.weight"
            up_key = f"{base}.lora_up.weight"
            # 仅在标准键完全不存在时读旧格式，避免残缺的新格式混用旧权重。
            if down_key not in state_dict and up_key not in state_dict:
                down_key = f"{base}_lora_down.weight"
                up_key = f"{base}_lora_up.weight"
            if down_key not in state_dict or up_key not in state_dict:
                raise MossSupportError(f"LoRA 权重缺少键: {down_key} / {up_key}")
            saved_down, saved_up = state_dict[down_key], state_dict[up_key]
            for key, saved, target in ((down_key, saved_down, down), (up_key, saved_up, up)):
                if not isinstance(saved, torch.Tensor) or saved.shape != target.shape:
                    shape = tuple(saved.shape) if isinstance(saved, torch.Tensor) else type(saved).__name__
                    raise MossSupportError(f"LoRA 权重形状不匹配: {key}，期望 {tuple(target.shape)}，收到 {shape}；请恢复检查点的逐层 Rank 配置")
            magnitude: nn.Parameter | None = None
            saved_scale: torch.Tensor | None = None
            if self.dora:
                magnitude = _dora_magnitude(module)
                scale_key = f"{base}.dora_scale"
                saved_scale = state_dict.get(scale_key)
                valid_shape = isinstance(saved_scale, torch.Tensor) and (saved_scale.shape == magnitude.shape or saved_scale.shape == (magnitude.numel(), 1))
                if not valid_shape:
                    shape = tuple(saved_scale.shape) if isinstance(saved_scale, torch.Tensor) else type(saved_scale).__name__
                    raise MossSupportError(f"DoRA 权重缺少键或形状不匹配: {scale_key}，期望 ({magnitude.numel()}, 1)，收到 {shape}")
            pending.append((path, down, up, saved_down, saved_up, magnitude, saved_scale))
        for path, down, up, saved_down, saved_up, magnitude, saved_scale in pending:
            down.data.copy_(saved_down.to(down.device, down.dtype))
            up.data.copy_(saved_up.to(up.device, up.dtype) / float(multiplier))
            if magnitude is not None and saved_scale is not None:
                magnitude.data.copy_(saved_scale.to(device=magnitude.device, dtype=magnitude.dtype).reshape_as(magnitude))
            loaded.append(path)
        if len(loaded) != len(self.modules_by_path):
            raise MossSupportError(f"LoRA 权重只恢复 {len(loaded)} / {len(self.modules_by_path)} 个模块")
        self.invalidate_runtime_cache()
        return loaded

    def _retarget_weights(self, fn) -> None:
        for module in self.modules_by_path.values():
            down, up = _lora_weights(module)
            down.data = fn(down.data)
            up.data = fn(up.data)
            if self.dora:
                magnitude = _dora_magnitude(module)
                magnitude.data = fn(magnitude.data)

    def invalidate_runtime_cache(self) -> None:
        """权重经 optimizer step、恢复或 dtype 转换后清空 PEFT DoRA 行范数缓存。"""
        if not self.dora:
            return
        for module in self.modules_by_path.values():
            clear_peft_dora_cache(module)

    def apply_lora_dtype(self, dtype: torch.dtype) -> None:
        """NF4 下只转换 LoRA 参数；底模是打包 uint8，整网 to(dtype) 会破坏量化。"""
        self._retarget_weights(lambda tensor: tensor.to(dtype))
        self.invalidate_runtime_cache()

    def enable_fast_lora_forward(self, compute_dtype: torch.dtype) -> bool:
        """保留 fp32 LoRA 主权重，只在前向分支内用 autocast 计算精度执行 LoRA。

        PEFT 默认把输入激活 cast 到 lora_A 的 fp32 权重再算两次 fp32 matmul；
        在 bf16/fp16 训练中这会把低秩分支从 Tensor Core 路径拉走，且通用
        Linear 层在 autocast 外仍会做一次 bf16→fp32→bf16 的冗余转换。这里包住
        目标模块 forward、关闭 PEFT 输入 dtype cast：单适配器 vanilla LoRA 且无额外
        参数时用 `torch.addmm` 融合 `base + B(A(dropout(x))) * scaling`；DoRA 走
        `lib.moss_peft_dora` 的旁路前向与行范数缓存（按参数版本复用，optimizer
        step、加载或 dtype 转换后失效）；其他带 `lora_variant` 的适配器回退 PEFT
        原前向，主权重、优化器状态与导出键名均不变。
        """
        if compute_dtype not in (torch.bfloat16, torch.float16):
            return False
        enabled = 0
        for module in self.modules_by_path.values():
            if getattr(module, "_moss_fast_lora_forward", False):
                enabled += 1
                continue
            parameter = next(module.parameters(), None)
            device_type = parameter.device.type if parameter is not None else "cuda"
            if device_type == "cpu" and compute_dtype == torch.float16:
                continue
            original_forward = module.forward
            use_dora = self.dora

            def forward(*args, _module=module, _original=original_forward, _device_type=device_type, _dtype=compute_dtype, _use_dora=use_dora, **kwargs):
                with torch.autocast(device_type=_device_type, dtype=_dtype):
                    if len(args) == 1 and not kwargs:
                        fused = fused_peft_dora_forward(_module, args[0]) if _use_dora else _fused_peft_lora_forward(_module, args[0])
                        if fused is not None:
                            return fused
                    return _original(*args, **kwargs)

            object.__setattr__(module, "forward", forward)
            if hasattr(module, "cast_input_dtype_enabled"):
                object.__setattr__(module, "cast_input_dtype_enabled", False)
            object.__setattr__(module, "_moss_fast_lora_forward", True)
            enabled += 1
        return enabled == len(self.modules_by_path)

    def set_multiplier(self, multiplier: float) -> None:
        """设置全局 multiplier；每层按自己的 alpha/rank 重算 PEFT 缩放。

        逐层 rank/alpha 覆盖后不能用全局 network_alpha / network_dim，
        否则训练缩放与导出 alpha 声明的推理缩放不一致。
        """
        if not math.isfinite(float(multiplier)):
            raise MossSupportError(f"multiplier 必须是有限数，收到 {multiplier}")
        self.multiplier = float(multiplier)
        for path, module in self.modules_by_path.items():
            rank, alpha = self._rank_alpha_for_path(path)
            scaling = getattr(module, "scaling", None)
            if isinstance(scaling, dict):
                scaling[_ADAPTER_NAME] = alpha / rank * self.multiplier
        self.invalidate_runtime_cache()


_LYCORIS_PREFIX = LORA_PREFIX.rstrip("_")


@contextlib.contextmanager
def _lycoris_target_override(targets: list[str]):
    """临时把 LyCORIS 的目标改成 MOSS 的精确路径，退出时恢复类级配置。"""
    from lycoris.wrapper import LycorisNetwork

    original = (
        LycorisNetwork.__dict__.get("apply_preset"),
        list(LycorisNetwork.TARGET_REPLACE_MODULE),
        list(LycorisNetwork.TARGET_REPLACE_NAME),
        list(getattr(LycorisNetwork, "TARGET_EXCLUDE_NAME", [])),
        LycorisNetwork.LORA_PREFIX,
    )
    try:
        LycorisNetwork.apply_preset = classmethod(lambda cls, preset: cls)
        LycorisNetwork.TARGET_REPLACE_MODULE = []
        LycorisNetwork.TARGET_REPLACE_NAME = list(targets)
        LycorisNetwork.TARGET_EXCLUDE_NAME = []
        LycorisNetwork.LORA_PREFIX = _LYCORIS_PREFIX
        yield
    finally:
        preset, replace_modules, replace_names, exclude_names, prefix = original
        if preset is not None:
            LycorisNetwork.apply_preset = preset
        LycorisNetwork.TARGET_REPLACE_MODULE = replace_modules
        LycorisNetwork.TARGET_REPLACE_NAME = replace_names
        LycorisNetwork.TARGET_EXCLUDE_NAME = exclude_names
        LycorisNetwork.LORA_PREFIX = prefix


def _load_dylora_state(module: nn.Module, state: dict, path: str) -> None:
    """DyLoRA 的 load_state_dict 是空实现，按 block 拆分拼接保存的权重。"""
    up = state.get("lora_up.weight")
    down = state.get("lora_down.weight")
    if up is None or down is None:
        raise MossSupportError(f"DyLoRA 权重缺少 lora_up/lora_down: {path}")
    rank = int(module.lora_dim)
    block = int(module.block_size)
    if up.shape[1] != rank or down.shape[0] != rank:
        raise MossSupportError(f"DyLoRA 权重 rank 不匹配: {path}（期望 {rank}，收到 {up.shape[1]}/{down.shape[0]}）")
    for index in range(int(module.block_count)):
        start, end = index * block, (index + 1) * block
        module.up_list[index].data.copy_(up[:, start:end])
        module.down_list[index].data.copy_(down[start:end])
    if "alpha" in state:
        module.alpha.copy_(state["alpha"])


class MossLycorisNetwork(nn.Module):
    """LyCORIS 后端：LoCon / LoHa / LoKR / DyLoRA / DoRA，按扫描路径精确注入。"""

    backend = "lycoris"

    def __init__(
        self,
        dit: nn.Module,
        scan: MossScanResult,
        network_dim: int,
        network_alpha: float,
        algo: str,
        dora: bool = False,
        multiplier: float = 1.0,
        dropout: float = 0.0,
        include_root: bool = False,
        block_size: int = 4,
        layered: MossLayeredSpec | None = None,
        bypass_mode: bool = False,
    ):
        super().__init__()
        algo = str(algo).strip().lower()
        if algo not in LORA_ALGOS:
            raise MossSupportError(f"不支持的 MOSS LoRA 算法: {algo}")
        if dora and algo not in DORA_ALGOS:
            raise MossSupportError(f"{algo} 不支持 DoRA")
        dim, alpha, multiplier, dropout = _validate_network_args(network_dim, network_alpha, multiplier, dropout)
        self.dit = dit
        self.scan = scan
        self.algo = algo
        self.dora = bool(dora)
        self.network_dim = dim
        self.network_alpha = alpha
        self.multiplier = multiplier
        self.dropout = dropout
        self.include_root = bool(include_root)
        self.block_size = int(block_size)
        self.layered = layered or MossLayeredSpec(enabled=False)
        self.bypass_mode = bool(bypass_mode)
        self.modules_by_path: dict[str, nn.Module] = {}
        self.groups_by_path: dict[str, str] = {}
        self.lr_ratio_by_path: dict[str, float] = {}
        self.block_index_by_path: dict[str, int] = {}
        self._group_ratios: dict[str, float] = {}
        self.network: nn.Module | None = None
        self._inject()

    def _targets(self) -> list[tuple[str, str]]:
        """列出要注入的目标；分层启用时跳过锁定 block 并记录倍率与 block 下标。"""
        targets: list[tuple[str, str]] = []
        for index in sorted(self.scan.blocks):
            if self.layered.enabled and self.layered.is_locked(index):
                continue
            for name in MOSS_BLOCK_TARGETS:
                path = self.scan.blocks[index][name]
                targets.append((path, "blocks"))
                self.block_index_by_path[path] = index
                self.lr_ratio_by_path[path] = self.layered.lr_multiplier_for_block(index) if self.layered.enabled else 1.0
        if self.include_root:
            for path in self.scan.root_paths():
                targets.append((path, "root"))
                self.lr_ratio_by_path[path] = 1.0
        if not targets:
            raise MossSupportError("LoRA 目标为空；请检查 include_root 与分层配置")
        return targets

    def _inject(self) -> None:
        try:
            from lycoris.wrapper import create_lycoris
        except ImportError as error:
            raise MossSupportError("MOSS 的 LoCon/LoHa/LoKR/DyLoRA/DoRA 需要 lycoris-lora") from error
        targets = self._targets()
        kwargs = {"algo": self.algo, "dropout": self.dropout, "dora_wd": self.dora}
        if self.algo == "dylora":
            kwargs["block_size"] = self.block_size
        if self.bypass_mode:
            # LyCORIS wrapper 默认传 bypass_mode=False，会覆盖非 nn.Linear 量化层
            # 的自动探测；NF4 必须显式走 bypass 才能只算低秩增量而不解包底模权重。
            kwargs["bypass_mode"] = True
        with _lycoris_target_override([path for path, _ in targets]):
            network = create_lycoris(self.dit, self.multiplier, linear_dim=self.network_dim, linear_alpha=self.network_alpha, **kwargs)
        if isinstance(network, tuple):
            network = network[0]
        network.apply_to()
        by_name = {module.lora_name: module for module in network.loras}
        for path, group in targets:
            name = f"{_LYCORIS_PREFIX}_{path.replace('.', '_')}"
            module = by_name.get(name)
            if module is None:
                raise MossSupportError(f"LyCORIS 未注入目标: {path}")
            self.modules_by_path[path] = module
            self.groups_by_path[path] = group
        if len(self.modules_by_path) != len(targets):
            raise MossSupportError(f"LoRA 注入数量不符: {len(self.modules_by_path)} / {len(targets)}")
        if self.bypass_mode:
            bind_lycoris_fast_bypass(self.modules_by_path.values(), self.algo)
        if self.dora and self.algo in {"loha", "lokr"} and self.bypass_mode:
            for module in self.modules_by_path.values():
                prepare_lycoris_dora_bypass(module)
        self.network = network

    def trainable_parameters(self):
        for module in self.modules_by_path.values():
            yield from (p for p in module.parameters() if p.requires_grad)

    def lr_ratios(self) -> dict[str, float]:
        """最近一次 prepare_optimizer_params 的组名 → lr 倍率，供训练日志与监控。"""
        return dict(self._group_ratios)

    def prepare_optimizer_params(self, default_lr: float) -> list[dict]:
        """按倍率分组：倍率 1 的 block 合并为 blocks，其余各自成组。"""
        groups: dict[str, list[nn.Parameter]] = {}
        ratios: dict[str, float] = {}
        for path, module in self.modules_by_path.items():
            ratio = self.lr_ratio_by_path.get(path, 1.0)
            index = self.block_index_by_path.get(path)
            if self.layered.enabled and ratio != 1.0 and index is not None:
                group_name = f"blk_{index}"
            else:
                group_name = "root" if self.groups_by_path[path] == "root" else "blocks"
            groups.setdefault(group_name, []).extend(p for p in module.parameters() if p.requires_grad)
            ratios[group_name] = ratio if group_name.startswith("blk_") else 1.0
        self._group_ratios = ratios
        param_groups = []
        for group_name, params in groups.items():
            if not params:
                continue
            group_lr = float(default_lr) * ratios.get(group_name, 1.0)
            param_groups.append({"params": params, "lr": group_lr, "initial_lr": group_lr, "group_name": group_name})
            print(f"[INFO] LoRA 参数组 {group_name}: {sum(p.numel() for p in params)} 参数, lr={group_lr}", flush=True)
        return param_groups

    def lora_state_dict(self, prefix: str = LORA_PREFIX) -> dict[str, torch.Tensor]:
        """输出 kohya 兼容键；LyCORIS 后端固定使用 lora_unet_ 前缀。"""
        if prefix != LORA_PREFIX:
            raise MossSupportError("LyCORIS 后端固定使用 lora_unet_ 前缀")
        if self.network is None:
            raise MossSupportError("LyCORIS 网络尚未初始化")
        return {key: value.detach().cpu().contiguous() for key, value in self.network.state_dict().items() if isinstance(value, torch.Tensor)}

    def load_lora_weights(self, state_dict: dict, multiplier: float = 1.0) -> list[str]:
        """从 kohya 状态字典恢复；multiplier 只支持 1.0（训练保存的未缩放权重）。"""
        if float(multiplier) != 1.0:
            raise MossSupportError("LyCORIS 后端恢复暂不支持 multiplier != 1")
        loaded: list[str] = []
        for path, module in self.modules_by_path.items():
            base = f"{_LYCORIS_PREFIX}_{path.replace('.', '_')}."
            module_state = {key[len(base) :]: value for key, value in state_dict.items() if key.startswith(base)}
            if not module_state:
                raise MossSupportError(f"LoRA 权重缺少前缀: {base}")
            if self.algo == "dylora":
                _load_dylora_state(module, module_state, path)
            else:
                try:
                    module.load_state_dict(module_state, strict=True)
                except (RuntimeError, KeyError) as error:
                    raise MossSupportError(f"LoRA 权重与 {path} 不匹配: {error}") from error
            loaded.append(path)
        if len(loaded) != len(self.modules_by_path):
            raise MossSupportError(f"LoRA 权重只恢复 {len(loaded)} / {len(self.modules_by_path)} 个模块")
        self.invalidate_runtime_cache()
        return loaded

    def invalidate_runtime_cache(self) -> None:
        """权重经 optimizer step、恢复或 dtype 转换后清空 DoRA 行范数缓存。"""
        for module in self.modules_by_path.values():
            clear_weight_norm_cache(module)

    def apply_lora_dtype(self, dtype: torch.dtype) -> None:
        """只转换适配器参数；底模量化状态不受影响。"""
        if self.network is None:
            raise MossSupportError("LyCORIS 网络尚未初始化")
        for parameter in self.network.parameters():
            parameter.data = parameter.data.to(dtype)
        self.invalidate_runtime_cache()

    def set_multiplier(self, multiplier: float) -> None:
        if not math.isfinite(float(multiplier)):
            raise MossSupportError(f"multiplier 必须是有限数，收到 {multiplier}")
        self.multiplier = float(multiplier)
        if self.network is not None:
            self.network.set_multiplier(self.multiplier)


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def create_moss_network(
    dit: nn.Module, scan: MossScanResult, network_cfg: dict, net_args: dict | None = None, quant: str = "nf4", layered: MossLayeredSpec | None = None
):
    """按 [network] 配置选择 PEFT 或 LyCORIS 后端。

    常规 LoRA 与 LoRA/LoCon + DoRA 走 PEFT（DoRA 用原生 use_dora，支持 NF4）；
    其余 LoRA 族算法与 LoHa/LoKR DoRA 走 LyCORIS（NF4 下 bypass DoRA 走旁路
    等价公式）。LyCORIS 与 DoRA 的逐层 Rank/Alpha 暂不支持：在导入 lycoris 之前
    就拒绝，避免先付出导入与注入代价再失败。
    """
    args = dict(net_args or {})
    network_dim = int(network_cfg.get("rank", network_cfg.get("network_dim", 8)) or 8)
    network_alpha = float(network_cfg.get("alpha", network_cfg.get("network_alpha", network_dim)) or network_dim)
    dropout = float(network_cfg.get("dropout", 0.0) or 0.0)
    multiplier = float(network_cfg.get("multiplier", 1.0) or 1.0)
    include_root = _as_bool(args.get("moss_lora_include_root", network_cfg.get("moss_lora_include_root", False)))
    algo = str(args.get("algo", "lora") or "lora").strip().lower()
    dora = _as_bool(args.get("dora_wd", False))
    if algo not in LORA_ALGOS:
        raise MossSupportError(f"不支持的 MOSS LoRA 算法: {algo}（可选 {sorted(LORA_ALGOS)}）")
    if dora and algo not in DORA_ALGOS:
        raise MossSupportError(f"{algo} 不支持 DoRA")
    quant_name = str(quant).strip().lower()
    peft_dora = dora and algo in PEFT_DORA_ALGOS
    if layered is not None and layered.enabled and (algo != "lora" or dora):
        if layered.has_rank_alpha_override():
            raise MossSupportError(f"逐模块 Rank/Alpha 仅支持普通 LoRA（PEFT）；当前算法 {algo}{' + DoRA' if dora else ''} 暂不支持按层设置 rank")
    if algo == "lora" and not dora:
        return MossLoraNetwork(
            dit, scan, network_dim=network_dim, network_alpha=network_alpha, multiplier=multiplier, dropout=dropout, include_root=include_root, layered=layered
        )
    if peft_dora:
        return MossLoraNetwork(
            dit,
            scan,
            network_dim=network_dim,
            network_alpha=network_alpha,
            multiplier=multiplier,
            dropout=dropout,
            include_root=include_root,
            layered=layered,
            algo=algo,
            dora=True,
        )
    block_size = 4 if network_dim % 4 == 0 else 1
    if algo == "dylora":
        requested = int(args.get("block_size", block_size) or block_size)
        if 1 <= requested <= network_dim and network_dim % requested == 0:
            block_size = requested
    return MossLycorisNetwork(
        dit,
        scan,
        network_dim=network_dim,
        network_alpha=network_alpha,
        algo=algo,
        dora=dora,
        multiplier=multiplier,
        dropout=dropout,
        include_root=include_root,
        block_size=block_size,
        layered=layered,
        bypass_mode=quant_name == "nf4",
    )


def log_moss_lora_scan(network) -> None:
    """打印注入摘要；零注入必须显式报错。"""
    created = len(network.modules_by_path)
    params = sum(p.numel() for p in network.trainable_parameters())
    label = f"{network.algo}{' + DoRA' if getattr(network, 'dora', False) else ''}"
    print(
        f"[INFO] MOSS {getattr(network, 'backend', 'peft')} {label}: {created} 个模块, "
        f"rank={network.network_dim}, alpha={network.network_alpha}, 可训练参数={params}",
        flush=True,
    )
    if created <= 0:
        print("[ERROR] MOSS LoRA 未注入任何模块", flush=True)


def _optimizer_group_names(optimizer) -> list[str]:
    """按位置读取参数组名；group_name 是分层倍率的语义键。"""
    return [str(group.get("group_name", "")) for group in optimizer.param_groups]


def assert_resume_group_names(optimizer, saved_optimizer_state) -> None:
    """加载 optimizer state 前比对参数组名序列。

    组数/形状相同但组名不同的检查点能通过 `load_state_dict` 的结构校验，
    随后 lr 按检查点组名回落 1.0、Adam 动量按位置错配；必须在加载前拒绝。
    结构本身异常（缺 param_groups）留给 `load_state_dict` 报错。
    """
    if not isinstance(saved_optimizer_state, dict):
        return
    saved_groups = saved_optimizer_state.get("param_groups")
    if not isinstance(saved_groups, list):
        return
    saved_names = [str(group.get("group_name", "")) if isinstance(group, dict) else "" for group in saved_groups]
    current_names = _optimizer_group_names(optimizer)
    if saved_names != current_names:
        raise ValueError(f"分层倍率组与检查点不一致：检查点组名 {saved_names}，当前配置组名 {current_names}；请恢复上次的逐层倍率/锁层配置后再续训")


def sync_resume_lr(optimizer, scheduler, default_lr: float, lr_ratios: dict[str, float] | None = None, saved_optimizer_state: dict | None = None) -> None:
    """resume 后按组倍率对齐基础学习率，保留已恢复的调度进度。

    `lr_ratios` 是本次配置的组名 → 倍率表，必须与优化器组名一一对应：
    `load_state_dict` 会用检查点里的组名覆盖当前组名，未命中若回落 1.0，
    用户配置的倍率会静默失效，因此未知组名直接报错而不是回退。
    """
    ratios = lr_ratios or {}
    if saved_optimizer_state is not None:
        # 旧量化动量重置时 optimizer 没有 load_state_dict，仍须核对检查点的组语义。
        assert_resume_group_names(optimizer, saved_optimizer_state)
    group_names = _optimizer_group_names(optimizer)
    if ratios:
        missing_ratios = [name for name in group_names if name not in ratios]
        unknown_ratios = sorted(name for name in ratios if name not in group_names)
        if missing_ratios or unknown_ratios:
            raise ValueError(f"续训学习率组名与当前分层配置不一致: optimizer={group_names}, ratios={sorted(ratios)}")
    base = getattr(scheduler, "scheduler", scheduler)
    target_lrs = [default_lr * float(ratios.get(name, 1.0)) for name in group_names]
    if isinstance(base, torch.optim.lr_scheduler.LambdaLR):
        # 构造时为每组保存了 lambda；仅求值，不调用 step，不推进 last_epoch。
        current_lrs = [lr * fn(base.last_epoch) for lr, fn in zip(target_lrs, base.lr_lambdas, strict=True)]
        base.base_lrs[:] = target_lrs
        for group, initial in zip(optimizer.param_groups, target_lrs, strict=True):
            group["initial_lr"] = initial
    elif isinstance(base, torch.optim.lr_scheduler.ReduceLROnPlateau):
        current_lrs = list(base.get_last_lr())
        saved_groups = saved_optimizer_state["param_groups"] if saved_optimizer_state is not None else optimizer.param_groups
        for index, (group, target) in enumerate(zip(optimizer.param_groups, target_lrs, strict=True)):
            initial = saved_groups[index].get("initial_lr")
            if initial is None:
                # 历史 Plateau 检查点未记录基准，不能把已衰减 lr 当成基准反推。
                group.pop("initial_lr", None)
                print(
                    f"[WARN] 参数组 {group_names[index]} 的旧 Plateau 检查点缺少 initial_lr；保留已恢复的学习率与下限，变更基准需使用仅加载权重模式", flush=True
                )
                continue
            if not math.isfinite(float(initial)) or float(initial) <= 0:
                raise ValueError("Plateau 检查点 initial_lr 必须是正有限数")
            factor = target / float(initial)
            current_lrs[index] *= factor
            base.min_lrs[index] *= factor
            group["initial_lr"] = target
    else:
        raise ValueError(f"不支持恢复学习率的调度器: {type(base).__name__}")
    base._last_lr = current_lrs
    for group, lr in zip(optimizer.param_groups, current_lrs, strict=True):
        group["lr"] = lr


__all__ = [
    "DORA_ALGOS",
    "LORA_ALGOS",
    "LORA_PREFIX",
    "PEFT_DORA_ALGOS",
    "MossLoraNetwork",
    "MossLycorisNetwork",
    "assert_resume_group_names",
    "create_moss_network",
    "log_moss_lora_scan",
    "sync_resume_lr",
]
