"""MOSS-Image 训练噪声调度 — sigma 混合采样、Clean-end 进度曲线、自适应限幅与日志统计。

职责：集中实现截断 logit-normal + 1% uniform 的基础 sigma 采样、Clean-end 低噪声分量混合、
training 配置解析与回退、四段进度目标曲线与按 epoch 循环曲线、呼吸回拉、auto_adaptive 翻滚窗口和日志行格式化。
输入输出：batch 大小/设备/随机数生成器/可选目标占比 → sigma 张量；training 配置 →
`MossSigmaScheduleConfig`；步数/总步数与用户区间 → 目标占比与呼吸状态；逐样本 loss/sigma →
自适应 bias 与窗口统计；日志字段 → "[MOSS sigma]" 摘要行。
依赖：仅 PyTorch 与标准库；不导入训练入口或其他模型支持模块。
副作用：无持久副作用；采样消耗传入 generator 的随机流，tracker 会把张量搬回 CPU float64 统计。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

MOSS_SIGMA_MU = -1.09
MOSS_SIGMA_S = 0.95
MOSS_SIGMA_CUTOFF = 0.95
MOSS_SIGMA_UNIFORM = 0.01
MOSS_SIGMA_MIN = 1e-6
# 纯截断 logit-normal（不含 1% uniform）的 P(sigma<=0.5)；叠加 1% uniform 后约 0.1118。
MOSS_NATIVE_CLEAN_END_SHARE = 0.1079
MOSS_CLEAN_END_MIN_SIGMA = 0.02
MOSS_CLEAN_END_MAX_SIGMA = 0.50
MOSS_CLEAN_END_ALPHA = 1.8
MOSS_CLEAN_END_BETA = 1.4
MOSS_CLEAN_END_CLEAN_THRESHOLD = 0.5
MOSS_CLEAN_END_SHARE_FLOOR = 0.11
MOSS_CLEAN_END_SHARE_CEIL = 0.48
MOSS_CLEAN_END_DEFAULT_MIN = 0.12
MOSS_CLEAN_END_DEFAULT_MAX = 0.38
MOSS_CLEAN_END_COOL_SHARE = 0.28
MOSS_CLEAN_END_BREATHE_SHARE = 0.15
MOSS_CLEAN_END_SHORT_TRAIN_STEPS = 200
MOSS_CLEAN_END_CYCLE_EPOCHS_DEFAULT = 2
MOSS_CLEAN_END_CYCLE_EPOCHS_MAX = 100
# 单轮循环内占比：结构 10% → 抬升 15% → 精修 55% → 冷却 20%，冷却回到 r_min 衔接下一轮。
MOSS_CLEAN_END_CYCLE_STRUCTURE_END = 0.10
MOSS_CLEAN_END_CYCLE_RAMP_END = 0.25
MOSS_CLEAN_END_CYCLE_DETAIL_END = 0.80
MOSS_CLEAN_END_BREATHE_MIN_STEPS = 150
MOSS_CLEAN_END_BREATHE_MIN_EXPOSURES = 1200
MOSS_CLEAN_END_ADAPTIVE_WINDOW = 16
MOSS_CLEAN_END_ADAPTIVE_BIAS_LIMIT = 0.08
MOSS_CLEAN_END_ADAPTIVE_STEP_UP = 0.015
MOSS_CLEAN_END_ADAPTIVE_STEP_DOWN = 0.02
MOSS_CLEAN_END_ADAPTIVE_EMA_ALPHA = 0.95
MOSS_CLEAN_END_ADAPTIVE_NOISY_REBOUND = 0.05
MOSS_CLEAN_END_ADAPTIVE_SLOW_GAP = 0.03
MOSS_SIGMA_SCHEDULE_MODES = ("native", "auto_progress", "auto_adaptive")


def _sample_moss_logit_normal(size: int, device: torch.device | str, generator: torch.Generator | None = None) -> torch.Tensor:
    """纯截断 logit-normal（不含 1% uniform 分支）：只消耗一次随机数（分位点）。"""
    z_max = (math.log(MOSS_SIGMA_CUTOFF / (1.0 - MOSS_SIGMA_CUTOFF)) + MOSS_SIGMA_MU) / MOSS_SIGMA_S
    p_max = 0.5 * (1.0 + math.erf(z_max / math.sqrt(2.0)))
    quantile = torch.rand(size, device=device, generator=generator, dtype=torch.float32) * p_max
    normal = torch.special.ndtri(quantile)
    return torch.sigmoid(normal * MOSS_SIGMA_S - MOSS_SIGMA_MU) / MOSS_SIGMA_CUTOFF


def _sample_moss_clean_sigmas(size: int, device: torch.device | str, generator: torch.Generator | None = None) -> torch.Tensor:
    """Kumaraswamy(a=1.8, b=1.4) 映射到 [0.02, 0.50] 的低噪声分量（闭式、可复现）。"""
    uniform = torch.rand(size, device=device, generator=generator, dtype=torch.float32)
    inner = torch.pow(torch.clamp(1.0 - uniform, min=0.0), 1.0 / MOSS_CLEAN_END_BETA)
    x = torch.pow(torch.clamp(1.0 - inner, min=0.0), 1.0 / MOSS_CLEAN_END_ALPHA)
    span = MOSS_CLEAN_END_MAX_SIGMA - MOSS_CLEAN_END_MIN_SIGMA
    return MOSS_CLEAN_END_MIN_SIGMA + span * x


def sample_moss_sigmas(
    batch_size: int, device: torch.device | str, generator: torch.Generator | None = None, clean_end_share: float | None = None
) -> torch.Tensor:
    """按 MOSS 技术报告采样训练 sigma：截断 logit-normal + 1% 均匀混合。

    设计口径（来源 O6 Table 6 / C3）：sigma = sigmoid(s·z − mu) / cutoff，
    z ~ N(0, 1) 截断在 z_max = (logit(cutoff) + mu) / s，即 sigma ∈ (0, 1]；
    mu=-1.09 时中位数 sigma≈0.79，多数步骤落在高噪声端。每步 1% 样本替换为
    U(0,1)。注意 mu 前的负号：把 mu 当正号会把分布整体翻到低噪声端。

    clean_end_share 非 None 且大于原生纯洁占比时，按闭式两分量混合抬高
    P(sigma<=0.5) 目标；1% 均匀混合始终只在最外层叠加一次。
    clean_end_share=None 时随机数抽取顺序保持 [quantile, uniform_mask, uniform]，
    结果与旧实现逐元素一致。
    """
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size 必须为正整数，收到 {batch_size!r}")
    size = int(batch_size)
    sigmas = _sample_moss_logit_normal(size, device, generator)
    if clean_end_share is not None:
        share = float(clean_end_share)
        if not math.isfinite(share):
            raise ValueError(f"clean_end_share 必须是有限数值，收到 {clean_end_share!r}")
        if share > MOSS_NATIVE_CLEAN_END_SHARE:
            q = (share - MOSS_NATIVE_CLEAN_END_SHARE) / (1.0 - MOSS_NATIVE_CLEAN_END_SHARE)
            q = min(1.0, max(0.0, q))
            clean = _sample_moss_clean_sigmas(size, device, generator)
            mix_mask = torch.rand(size, device=device, generator=generator, dtype=torch.float32) < q
            sigmas = torch.where(mix_mask, clean, sigmas)
    uniform_mask = torch.rand(size, device=device, generator=generator, dtype=torch.float32) < MOSS_SIGMA_UNIFORM
    uniform = torch.rand(size, device=device, generator=generator, dtype=torch.float32)
    return torch.where(uniform_mask, uniform, sigmas).clamp(min=MOSS_SIGMA_MIN, max=1.0)


@dataclass(frozen=True)
class MossSigmaScheduleConfig:
    """training 配置段解析后的 Clean-end 噪声调度参数与告警。"""

    mode: str = "native"
    clean_end_min: float = MOSS_CLEAN_END_DEFAULT_MIN
    clean_end_max: float = MOSS_CLEAN_END_DEFAULT_MAX
    breathe_enabled: bool = True
    clean_end_cycle_epochs: int = MOSS_CLEAN_END_CYCLE_EPOCHS_DEFAULT
    warnings: tuple[str, ...] = ()


def _parse_clean_end_share(value, default: float, name: str, warnings: list[str]) -> float:
    """解析单个占比配置：非数值/非有限回退默认，越界夹取到 [0.11, 0.48]。"""
    if value is None:
        return default
    if isinstance(value, bool):
        warnings.append(f"[WARN] {name} 不是数值 {value!r}，回退 {default:.2f}")
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        warnings.append(f"[WARN] {name} 非数值 {value!r}，回退 {default:.2f}")
        return default
    if not math.isfinite(parsed):
        warnings.append(f"[WARN] {name} 非有限数值 {value!r}，回退 {default:.2f}")
        return default
    clamped = min(MOSS_CLEAN_END_SHARE_CEIL, max(MOSS_CLEAN_END_SHARE_FLOOR, parsed))
    if clamped != parsed:
        warnings.append(f"[WARN] {name}={parsed} 超出 [{MOSS_CLEAN_END_SHARE_FLOOR}, {MOSS_CLEAN_END_SHARE_CEIL}]，已夹取到 {clamped}")
    return clamped


def _parse_schedule_bool(value, default: bool, name: str, warnings: list[str]) -> bool:
    """解析布尔开关；无法解析时告警并回退默认。"""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    warnings.append(f"[WARN] {name} 无法解析为布尔值 {value!r}，回退 {default}")
    return default


def _parse_cycle_epochs(value, default: int, name: str, warnings: list[str]) -> int:
    """解析循环 epoch 数：0 表示旧单次曲线；非整数回退默认，越界夹到 [0, 100]。"""
    if value is None:
        return default
    if isinstance(value, bool):
        warnings.append(f"[WARN] {name} 不是整数 {value!r}，回退 {default}")
        return default
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        warnings.append(f"[WARN] {name} 非整数 {value!r}，回退 {default}")
        return default
    if not math.isfinite(parsed) or not parsed.is_integer():
        warnings.append(f"[WARN] {name} 非整数 {value!r}，回退 {default}")
        return default
    epochs = int(parsed)
    clamped = min(MOSS_CLEAN_END_CYCLE_EPOCHS_MAX, max(0, epochs))
    if clamped != epochs:
        warnings.append(f"[WARN] {name}={epochs} 超出 [0, {MOSS_CLEAN_END_CYCLE_EPOCHS_MAX}]，已夹取到 {clamped}")
    return clamped


def parse_moss_sigma_schedule_config(training_cfg: object) -> MossSigmaScheduleConfig:
    """从 training 配置段读取 5 个 Clean-end 调度键并归一化；非法值回退并记入 warnings。"""
    cfg: dict[str, object] = {str(key): value for key, value in training_cfg.items()} if isinstance(training_cfg, dict) else {}
    warnings: list[str] = []
    raw_mode = cfg.get("moss_sigma_schedule", "native")
    if raw_mode is None:
        raw_mode = "native"
    mode = raw_mode.strip().lower() if isinstance(raw_mode, str) else ""
    if mode not in MOSS_SIGMA_SCHEDULE_MODES:
        warnings.append(f"[WARN] moss_sigma_schedule 非法值 {raw_mode!r}，回退 native")
        mode = "native"
    clean_end_min = _parse_clean_end_share(cfg.get("moss_clean_end_min"), MOSS_CLEAN_END_DEFAULT_MIN, "moss_clean_end_min", warnings)
    clean_end_max = _parse_clean_end_share(cfg.get("moss_clean_end_max"), MOSS_CLEAN_END_DEFAULT_MAX, "moss_clean_end_max", warnings)
    if clean_end_min > clean_end_max:
        warnings.append(f"[WARN] moss_clean_end_min={clean_end_min} 大于 max={clean_end_max}，已互换")
        clean_end_min, clean_end_max = clean_end_max, clean_end_min
    breathe_enabled = _parse_schedule_bool(cfg.get("moss_clean_end_breathe"), True, "moss_clean_end_breathe", warnings)
    cycle_epochs = _parse_cycle_epochs(cfg.get("moss_clean_end_cycle_epochs"), MOSS_CLEAN_END_CYCLE_EPOCHS_DEFAULT, "moss_clean_end_cycle_epochs", warnings)
    return MossSigmaScheduleConfig(
        mode=mode,
        clean_end_min=clean_end_min,
        clean_end_max=clean_end_max,
        breathe_enabled=breathe_enabled,
        clean_end_cycle_epochs=cycle_epochs,
        warnings=tuple(warnings),
    )


def _schedule_boundaries(total_steps: int) -> tuple[float, float, float]:
    """返回 (warmup_end, detail_start, detail_end)；短训 (<200 步) 压缩前两段。"""
    if int(total_steps) < MOSS_CLEAN_END_SHORT_TRAIN_STEPS:
        return 0.15, 0.35, 0.90
    return 0.30, 0.55, 0.90


def _cosine_schedule(p: float, p0: float, p1: float, r0: float, r1: float) -> float:
    """余弦插值 [p0, p1]：r0 → r1，防止阶段切换阶跃。"""
    if p1 <= p0:
        return r1
    u = min(1.0, max(0.0, (p - p0) / (p1 - p0)))
    return r0 + (r1 - r0) * (1.0 - math.cos(math.pi * u)) / 2.0


def _resolve_cycle_position(global_step: int, total_steps: int, cycle_epochs: int, max_epochs: int) -> tuple[float, float, int, int]:
    """返回 (全局进度, 当前循环内进度[0,1], 单循环步数, 循环内步号)。

    cycle_epochs>0 时按 total_steps/max_epochs 换算单轮步数，轮内进度在每轮末尾归零；
    max_epochs 缺省时把整段训练视为一轮，仅用于无 epoch 信息的直接调用。
    """
    total = max(1, int(total_steps))
    step = max(0, int(global_step))
    p_global = min(1.0, max(0.0, float(step) / total))
    cycles = int(cycle_epochs)
    epochs = int(max_epochs) if int(max_epochs) > 0 else cycles
    cycle_steps = max(1, int(round(total * cycles / max(1, epochs))))
    local_step = step % cycle_steps
    p_local = min(1.0, local_step / float(cycle_steps))
    return p_global, p_local, cycle_steps, local_step


def _resolve_cycle_share(p_local: float, r_min: float, r_max: float) -> float:
    """循环曲线：结构期 r_min → 余弦抬升 → 精修期 r_max → 余弦冷却回 r_min。"""
    if p_local < MOSS_CLEAN_END_CYCLE_STRUCTURE_END:
        return r_min
    if p_local < MOSS_CLEAN_END_CYCLE_RAMP_END:
        return _cosine_schedule(p_local, MOSS_CLEAN_END_CYCLE_STRUCTURE_END, MOSS_CLEAN_END_CYCLE_RAMP_END, r_min, r_max)
    if p_local < MOSS_CLEAN_END_CYCLE_DETAIL_END:
        return r_max
    return _cosine_schedule(p_local, MOSS_CLEAN_END_CYCLE_DETAIL_END, 1.0, r_max, r_min)


def resolve_moss_clean_end_share(
    global_step: int, total_steps: int, clean_end_min: float, clean_end_max: float, *, cycle_epochs: int = 0, max_epochs: int = 0
) -> float:
    """主曲线的目标低噪声占比 r_base。

    cycle_epochs>0（默认训练配置为 2）按 epoch 周期重复 10%/15%/55%/20% 四阶段；
    cycle_epochs<=0 保留旧单次四段曲线（常规 0.30/0.55/0.90，短训 <200 步 0.15/0.35/0.90）。
    """
    total = max(1, int(total_steps))
    r_min = float(clean_end_min)
    r_max = float(clean_end_max)
    if int(cycle_epochs) > 0:
        _, p_local, _, _ = _resolve_cycle_position(global_step, total, int(cycle_epochs), max_epochs)
        return _resolve_cycle_share(p_local, r_min, r_max)
    p = min(1.0, max(0.0, float(global_step) / total))
    warmup_end, detail_start, detail_end = _schedule_boundaries(total)
    r_cool = min(r_max, max(r_min, MOSS_CLEAN_END_COOL_SHARE))
    if p < warmup_end:
        return r_min
    if p < detail_start:
        return _cosine_schedule(p, warmup_end, detail_start, r_min, r_max)
    if p < detail_end:
        return r_max
    return _cosine_schedule(p, detail_end, 1.0, r_max, r_cool)


def resolve_step_clean_end(
    global_step: int,
    total_steps: int,
    clean_end_min: float,
    clean_end_max: float,
    *,
    cycle_epochs: int = 0,
    max_epochs: int = 0,
    breathe_enabled: bool = False,
    effective_batch: float = 1.0,
    bias: float = 0.0,
) -> tuple[float, bool, float]:
    """单步调度入口：返回 (target, breathe_active, 全局进度 p)。

    循环模式（cycle_epochs>0）按每轮内进度判定结构/抬升/精修/冷却，旧模式按全局进度；
    breathe 仅在精修主期且满足步数/看图量门槛时生效（循环模式按单轮步数计算周期）；
    自适应偏置先夹到 ±0.08，只在抬升期与精修主期生效，结构期与冷却期保持曲线本身；
    生效后加到基础目标再夹进用户 [r_min, r_max]。
    """
    total = max(1, int(total_steps))
    p = min(1.0, max(0.0, float(global_step) / total))
    r_min = float(clean_end_min)
    r_max = float(clean_end_max)
    if int(cycle_epochs) > 0:
        _, phase_p, window_steps, window_offset_step = _resolve_cycle_position(global_step, total, int(cycle_epochs), max_epochs)
        base = _resolve_cycle_share(phase_p, r_min, r_max)
        warmup_end = MOSS_CLEAN_END_CYCLE_STRUCTURE_END
        detail_start = MOSS_CLEAN_END_CYCLE_RAMP_END
        detail_end = MOSS_CLEAN_END_CYCLE_DETAIL_END
    else:
        base = resolve_moss_clean_end_share(global_step, total, r_min, r_max)
        phase_p = p
        window_steps = total
        window_offset_step = int(global_step)
        warmup_end, detail_start, detail_end = _schedule_boundaries(total)
    breathe_active = False
    if breathe_enabled and detail_start <= phase_p < detail_end:
        exposures_ok = total >= MOSS_CLEAN_END_BREATHE_MIN_STEPS or (total * float(effective_batch) >= MOSS_CLEAN_END_BREATHE_MIN_EXPOSURES)
        if exposures_ok:
            period = max(20, int(window_steps * 0.15))
            length = max(4, int(window_steps * 0.04))
            offset = window_offset_step - int(detail_start * window_steps)
            if offset >= 0 and offset % period >= period - length:
                base = min(r_max, max(r_min, MOSS_CLEAN_END_BREATHE_SHARE))
                breathe_active = True
    if warmup_end <= phase_p < detail_end:
        bounded_bias = min(MOSS_CLEAN_END_ADAPTIVE_BIAS_LIMIT, max(-MOSS_CLEAN_END_ADAPTIVE_BIAS_LIMIT, float(bias)))
        target = min(r_max, max(r_min, base + bounded_bias))
    else:
        target = base
    return target, breathe_active, p


class MossAdaptiveCleanEndState:
    """auto_adaptive 的翻滚窗口状态：分桶未加权 loss、相对变化率与限幅 bias。

    两桶各自累计到 >=16 个有限样本才结算一次；首窗只建基线；bias 硬限幅 ±0.08；
    日志 EMA 按每个有限样本更新，只用于展示。
    """

    def __init__(self) -> None:
        self.bias = 0.0
        self.window_clean_sum = 0.0
        self.window_clean_count = 0
        self.window_noisy_sum = 0.0
        self.window_noisy_count = 0
        self.prev_clean: float | None = None
        self.prev_noisy: float | None = None
        self.ema_clean: float | None = None
        self.ema_noisy: float | None = None
        self.settled_windows = 0

    def reset(self) -> None:
        """恢复默认状态（断点续训/重新开始时归零）。"""
        self.__init__()

    def observe(self, per_sample_loss: torch.Tensor, sigmas: torch.Tensor) -> bool:
        """收纳一个 micro-batch 的逐样本未加权 loss 与 sigma；返回是否完成窗口结算。"""
        losses = per_sample_loss.detach().to("cpu", torch.float64).reshape(-1).tolist()
        sigma_values = sigmas.detach().to("cpu", torch.float64).reshape(-1).tolist()
        return self._observe_values(losses, sigma_values)

    def _observe_values(self, losses: list[float], sigma_values: list[float]) -> bool:
        """已搬到 CPU float64 的列表入口，供 tracker 复用避免二次转换。"""
        if len(losses) != len(sigma_values):
            raise ValueError("per_sample_loss 与 sigmas 的样本数必须一致")
        for loss_value, sigma in zip(losses, sigma_values, strict=True):
            if not (math.isfinite(loss_value) and math.isfinite(sigma)):
                continue
            if sigma <= MOSS_CLEAN_END_CLEAN_THRESHOLD:
                self.window_clean_sum += loss_value
                self.window_clean_count += 1
                self.ema_clean = self._ema(self.ema_clean, loss_value)
            else:
                self.window_noisy_sum += loss_value
                self.window_noisy_count += 1
                self.ema_noisy = self._ema(self.ema_noisy, loss_value)
        return self._maybe_settle()

    @staticmethod
    def _ema(current: float | None, value: float) -> float:
        if current is None:
            return value
        alpha = MOSS_CLEAN_END_ADAPTIVE_EMA_ALPHA
        return alpha * current + (1.0 - alpha) * value

    def _maybe_settle(self) -> bool:
        if self.window_clean_count < MOSS_CLEAN_END_ADAPTIVE_WINDOW or self.window_noisy_count < MOSS_CLEAN_END_ADAPTIVE_WINDOW:
            return False
        mean_clean = self.window_clean_sum / self.window_clean_count
        mean_noisy = self.window_noisy_sum / self.window_noisy_count
        if self.prev_clean is None or self.prev_noisy is None:
            self.prev_clean = mean_clean
            self.prev_noisy = mean_noisy
        else:
            rel_clean = (mean_clean - self.prev_clean) / max(self.prev_clean, 1e-6)
            rel_noisy = (mean_noisy - self.prev_noisy) / max(self.prev_noisy, 1e-6)
            if rel_noisy > MOSS_CLEAN_END_ADAPTIVE_NOISY_REBOUND:
                self.bias -= MOSS_CLEAN_END_ADAPTIVE_STEP_DOWN
            elif rel_clean - rel_noisy > MOSS_CLEAN_END_ADAPTIVE_SLOW_GAP:
                self.bias += MOSS_CLEAN_END_ADAPTIVE_STEP_UP
            self.bias = min(MOSS_CLEAN_END_ADAPTIVE_BIAS_LIMIT, max(-MOSS_CLEAN_END_ADAPTIVE_BIAS_LIMIT, self.bias))
            self.prev_clean = mean_clean
            self.prev_noisy = mean_noisy
        self.window_clean_sum = 0.0
        self.window_clean_count = 0
        self.window_noisy_sum = 0.0
        self.window_noisy_count = 0
        self.settled_windows += 1
        return True


class MossCleanEndTracker:
    """日志统计：有限样本的 actual 占比窗口 + 分桶 loss EMA（仅展示，不参与自适应判据）。"""

    def __init__(self, adaptive_state: MossAdaptiveCleanEndState | None = None) -> None:
        self.adaptive_state = adaptive_state
        self.window_samples = 0
        self.window_clean = 0
        self._ema_clean: float | None = None
        self._ema_noisy: float | None = None

    @property
    def ema_clean(self) -> float | None:
        if self.adaptive_state is not None:
            return self.adaptive_state.ema_clean
        return self._ema_clean

    @property
    def ema_noisy(self) -> float | None:
        if self.adaptive_state is not None:
            return self.adaptive_state.ema_noisy
        return self._ema_noisy

    def record(self, sigmas: torch.Tensor, per_sample_loss: torch.Tensor) -> bool:
        sigma_values = sigmas.detach().to("cpu", torch.float64).reshape(-1)
        loss_values = per_sample_loss.detach().to("cpu", torch.float64).reshape(-1)
        if int(sigma_values.numel()) != int(loss_values.numel()):
            raise ValueError("per_sample_loss 与 sigmas 的样本数必须一致")
        finite_mask = torch.isfinite(sigma_values) & torch.isfinite(loss_values)
        valid_sigmas = sigma_values[finite_mask]
        self.window_samples += int(valid_sigmas.numel())
        self.window_clean += int((valid_sigmas <= MOSS_CLEAN_END_CLEAN_THRESHOLD).sum().item())
        sigma_list = sigma_values.tolist()
        loss_list = loss_values.tolist()
        if self.adaptive_state is not None:
            return self.adaptive_state._observe_values(loss_list, sigma_list)
        for loss_value, sigma in zip(loss_list, sigma_list, strict=True):
            if not (math.isfinite(loss_value) and math.isfinite(sigma)):
                continue
            if sigma <= MOSS_CLEAN_END_CLEAN_THRESHOLD:
                self._ema_clean = MossAdaptiveCleanEndState._ema(self._ema_clean, loss_value)
            else:
                self._ema_noisy = MossAdaptiveCleanEndState._ema(self._ema_noisy, loss_value)
        return False

    def actual_share(self) -> float:
        if self.window_samples <= 0:
            return 0.0
        return self.window_clean / self.window_samples

    def reset_window(self) -> None:
        self.window_samples = 0
        self.window_clean = 0


def format_moss_sigma_log(
    *,
    step: int,
    total_steps: int,
    epoch: int,
    progress: float,
    mode: str,
    target: float,
    actual: float,
    breathe: bool,
    bias: float,
    l_clean: float | None,
    l_noisy: float | None,
) -> str:
    """格式化 [MOSS sigma] 摘要行；缺失/非有限桶 loss 打印 N/A。"""

    def format_loss(value: float | None) -> str:
        if value is None or not math.isfinite(value):
            return "N/A"
        return f"{value:.4f}"

    return (
        f"[MOSS sigma] step={step}/{total_steps} epoch={epoch} p={progress:.3f} mode={mode} "
        f"target={target:.3f} actual={actual:.3f} breathe={breathe} bias={bias:+.3f} "
        f"L_clean={format_loss(l_clean)} L_noisy={format_loss(l_noisy)}"
    )
