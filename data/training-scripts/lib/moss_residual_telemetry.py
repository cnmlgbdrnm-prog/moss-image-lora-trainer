"""MOSS-Image 残差稳定性遥测 — 配置解析、逐层残差统计与固定格式日志。

职责：解析 `[training]` 中的 BF16 残差修复开关与遥测采样间隔；通过 42 个主 block 的
forward hook 在目标优化器步只读收集残差峰值、crest 与通道能量集中度，并格式化
3 行 `[MOSS residual]` 日志。
输入输出：training 配置字典 → `MossResidualConfig`；`dit.layers` → 42 个 hook；
逐层残差张量 → `ResidualLayerMetrics`（标量统计，不保留计算图）；采样摘要 →
固定格式日志文本。
依赖：仅 PyTorch 与标准库；不导入训练入口或模型定义。py3.10+，无持久副作用。
副作用：`attach` 注册 forward hooks，必须配对 `close()` 移除；`active=True` 时会把
每个样本的残差按 token 分块转为 float32 做只读统计（不修改输出张量）。
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch

MOSS_RESIDUAL_DEFAULT_INTERVAL = 50
MOSS_RESIDUAL_INTERVAL_MAX = 10000
MOSS_RESIDUAL_HOT_CREST = 100.0
MOSS_RESIDUAL_HOT_MEDIAN_FACTOR = 1.5
MOSS_RESIDUAL_CHUNK_TOKENS = 256
_MAP_RATIO_THRESHOLDS = ((0.5, "·"), (0.8, "▂"), (1.25, "▄"), (1.5, "▆"))


@dataclass(frozen=True)
class MossResidualConfig:
    """解析后的残差修复与遥测配置。"""

    fp32_residual_in_bf16: bool = False
    telemetry_interval: int = MOSS_RESIDUAL_DEFAULT_INTERVAL
    warnings: tuple[str, ...] = ()


def _parse_residual_bool(value: object, warnings: list[str]) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    warnings.append(f"[WARN] moss_fp32_residual_in_bf16 非布尔值 {value!r}，回退 False")
    return False


def _parse_residual_interval(value: object, warnings: list[str]) -> int:
    if value is None:
        return MOSS_RESIDUAL_DEFAULT_INTERVAL
    if isinstance(value, bool) or not isinstance(value, int):
        warnings.append(f"[WARN] moss_residual_telemetry_interval 非整数 {value!r}，回退 {MOSS_RESIDUAL_DEFAULT_INTERVAL}")
        return MOSS_RESIDUAL_DEFAULT_INTERVAL
    if value < 0:
        warnings.append(f"[WARN] moss_residual_telemetry_interval={value} 为负数，回退 {MOSS_RESIDUAL_DEFAULT_INTERVAL}")
        return MOSS_RESIDUAL_DEFAULT_INTERVAL
    if value > MOSS_RESIDUAL_INTERVAL_MAX:
        warnings.append(f"[WARN] moss_residual_telemetry_interval={value} 超过上限，夹取到 {MOSS_RESIDUAL_INTERVAL_MAX}")
        return MOSS_RESIDUAL_INTERVAL_MAX
    return value


def parse_moss_residual_config(training_cfg: object) -> MossResidualConfig:
    """从 training 配置段读取两个键并归一化；非法值回退并记入 warnings。"""
    cfg: dict[str, object] = {str(key): value for key, value in training_cfg.items()} if isinstance(training_cfg, dict) else {}
    warnings: list[str] = []
    fp32_residual_in_bf16 = _parse_residual_bool(cfg.get("moss_fp32_residual_in_bf16"), warnings)
    telemetry_interval = _parse_residual_interval(cfg.get("moss_residual_telemetry_interval"), warnings)
    return MossResidualConfig(fp32_residual_in_bf16=fp32_residual_in_bf16, telemetry_interval=telemetry_interval, warnings=tuple(warnings))


@dataclass
class ResidualLayerMetrics:
    """单层多样本聚合后的只读统计。"""

    abs_max: float | None = None
    crest: float | None = None
    top8_share: float | None = None
    nonfinite: bool = False

    def merge_sample(self, *, abs_max: float | None, crest: float | None, top8_share: float | None, nonfinite: bool) -> None:
        if nonfinite:
            self.nonfinite = True
        if abs_max is None or crest is None or top8_share is None:
            return
        self.abs_max = abs_max if self.abs_max is None else max(self.abs_max, abs_max)
        self.crest = crest if self.crest is None else max(self.crest, crest)
        self.top8_share = top8_share if self.top8_share is None else max(self.top8_share, top8_share)


def _sample_residual_stats(output: object) -> tuple[float | None, float | None, float | None, bool]:
    """计算单层单样本统计：返回 (abs_max, crest, top8_share, nonfinite)。"""
    if not isinstance(output, torch.Tensor) or output.numel() == 0:
        return None, None, None, True
    tensor = output.detach()
    channels = int(tensor.shape[-1])
    if channels <= 0:
        return None, None, None, True
    flat = tensor.reshape(-1, channels)
    tokens = int(flat.shape[0])
    abs_max_t = torch.zeros((), dtype=torch.float32, device=tensor.device)
    sum_sq_t = torch.zeros((), dtype=torch.float32, device=tensor.device)
    channel_sum = torch.zeros(channels, dtype=torch.float32, device=tensor.device)
    all_finite = torch.ones((), dtype=torch.bool, device=tensor.device)
    for start in range(0, tokens, MOSS_RESIDUAL_CHUNK_TOKENS):
        chunk = flat[start : start + MOSS_RESIDUAL_CHUNK_TOKENS].to(torch.float32)
        all_finite = all_finite & torch.isfinite(chunk).all()
        abs_max_t = torch.maximum(abs_max_t, chunk.abs().amax())
        sq = chunk.square()
        sum_sq_t = sum_sq_t + sq.sum()
        channel_sum = channel_sum + sq.sum(dim=0)
    if not bool(all_finite.item()) or not bool(torch.isfinite(abs_max_t).item() and torch.isfinite(sum_sq_t).item()):
        return None, None, None, True
    abs_max = float(abs_max_t.item())
    rms = math.sqrt(float(sum_sq_t.item()) / float(tokens * channels) + 1e-12)
    crest = abs_max / rms if rms > 0 else 0.0
    channel_energy = channel_sum / float(tokens)
    total_energy = float(channel_energy.sum().item())
    if total_energy <= 0.0 or not math.isfinite(total_energy):
        top8_share = 0.0
    else:
        top_count = min(8, channels)
        top_energy = float(torch.topk(channel_energy, top_count).values.sum().item())
        top8_share = top_energy / total_energy
    return abs_max, crest, top8_share, False


class MossResidualTelemetry:
    """注册到 42 个主 block 的只读遥测；active 只覆盖一次 dit forward。"""

    def __init__(self) -> None:
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._layers: list[ResidualLayerMetrics] = []
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    @property
    def layer_count(self) -> int:
        return len(self._layers)

    def attach(self, dit: object) -> int:
        """为 dit.layers 注册 forward hooks；重复调用先清理旧 hook。"""
        self.close()
        layers = getattr(dit, "layers", None)
        if layers is None or len(layers) == 0:
            raise ValueError("dit 缺少可挂载的非空 layers")
        self._layers = [ResidualLayerMetrics() for _ in range(len(layers))]
        for index, layer in enumerate(layers):
            if not isinstance(layer, torch.nn.Module):
                self.close()
                raise TypeError(f"dit.layers[{index}] 不是 nn.Module")
        for index, layer in enumerate(layers):
            self._hooks.append(layer.register_forward_hook(self._make_hook(index)))
        return len(self._layers)

    def _make_hook(self, index: int) -> Callable[[torch.nn.Module, tuple[object, ...], object], None]:
        def hook(_module: torch.nn.Module, _inputs: tuple[object, ...], output: object) -> None:
            if not self._active:
                return
            abs_max, crest, top8_share, nonfinite = _sample_residual_stats(output)
            self._layers[index].merge_sample(abs_max=abs_max, crest=crest, top8_share=top8_share, nonfinite=nonfinite)

        return hook

    def set_active(self, active: bool) -> None:
        if active:
            self._layers = [ResidualLayerMetrics() for _ in range(len(self._layers))]
        self._active = bool(active)

    def take_summary(self, step: int, fp32_residual: bool) -> str:
        """关闭采样并格式化摘要；清空本轮统计。"""
        self._active = False
        text = format_moss_residual_log(step=step, fp32_residual=fp32_residual, layers=self._layers)
        self._layers = [ResidualLayerMetrics() for _ in range(len(self._layers))]
        return text

    def close(self) -> None:
        self._active = False
        for handle in self._hooks:
            handle.remove()
        self._hooks = []
        self._layers = []

    def __enter__(self) -> "MossResidualTelemetry":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


def _map_char(metrics: ResidualLayerMetrics, median_crest: float | None) -> str:
    if metrics.nonfinite:
        return "!"
    if metrics.crest is None or not math.isfinite(metrics.crest):
        return "·"
    if median_crest is None:
        return "·"
    if median_crest <= 0.0:
        return "█" if metrics.crest > 0.0 else "·"
    ratio = metrics.crest / median_crest
    for threshold, char in _MAP_RATIO_THRESHOLDS:
        if ratio < threshold:
            return char
    return "█"


def _merge_ranges(indices: list[int], *, with_count: bool = False) -> str:
    if not indices:
        return "none"
    parts: list[str] = []
    start = prev = indices[0]
    for index in indices[1:] + [indices[-1] + 2]:
        if index == prev + 1:
            prev = index
            continue
        if with_count:
            count = prev - start + 1
            parts.append(f"L{start}({count})" if start == prev else f"L{start}-L{prev}({count})")
        else:
            parts.append(f"L{start}" if start == prev else f"L{start}-L{prev}")
        start = prev = index
    return ",".join(parts)


def _format_max_k(value: float) -> str:
    if value >= 1000.0:
        return f"{value / 1000.0:.0f}k"
    return f"{value:.0f}"


def _top3_text(layers: Sequence[ResidualLayerMetrics]) -> str:
    ranked = [(index, metrics) for index, metrics in enumerate(layers) if metrics.nonfinite or metrics.crest is not None]
    if not ranked:
        return "none"
    ranked.sort(key=lambda item: (0 if item[1].nonfinite else 1, -(item[1].crest if item[1].crest is not None else 0.0), item[0]))
    parts: list[str] = []
    for index, metrics in ranked[:3]:
        if metrics.nonfinite:
            parts.append(f"L{index}(NONFINITE, max=N/A, top8=N/A)")
        else:
            parts.append(f"L{index}({metrics.crest:.0f}x, max={_format_max_k(metrics.abs_max or 0.0)}, top8={(metrics.top8_share or 0.0) * 100.0:.0f}%)")
    return " ".join(parts)


def format_moss_residual_log(*, step: int, fp32_residual: bool, layers: Sequence[ResidualLayerMetrics]) -> str:
    """生成 3 行固定格式日志：摘要、42 层 map、Top-3。"""
    nonfinite_indices = [index for index, metrics in enumerate(layers) if metrics.nonfinite]
    finite_crests = [metrics.crest for metrics in layers if not metrics.nonfinite and metrics.crest is not None and math.isfinite(metrics.crest)]
    median_crest = float(statistics.median(finite_crests)) if finite_crests else None
    median_text = f"{median_crest:.1f}" if median_crest is not None else "N/A"
    hot_threshold = MOSS_RESIDUAL_HOT_CREST
    if median_crest is not None and median_crest > 0.0:
        hot_threshold = max(hot_threshold, median_crest * MOSS_RESIDUAL_HOT_MEDIAN_FACTOR)
    hot_indices = [
        index
        for index, metrics in enumerate(layers)
        if metrics.nonfinite or (metrics.crest is not None and math.isfinite(metrics.crest) and metrics.crest >= hot_threshold)
    ]
    summary = (
        f"[MOSS residual] step={step} fp32_residual={fp32_residual} "
        f"hot={len(hot_indices)}/{len(layers)} med={median_text} "
        f"hot_layers={_merge_ranges(hot_indices)} "
        f"nonfinite={_merge_ranges(nonfinite_indices, with_count=True)}"
    )
    chars: list[str] = []
    for index, metrics in enumerate(layers):
        if index > 0 and index % 10 == 0:
            chars.append("|")
        chars.append(_map_char(metrics, median_crest))
    map_line = f"[MOSS residual] map 00-41: {''.join(chars)}  (×med ·<0.5 ▂≥0.5 ▄≥0.8 ▆≥1.25 █≥1.5 !=NaN/Inf)"
    return "\n".join((summary, map_line, f"[MOSS residual] top3: {_top3_text(layers)}"))
