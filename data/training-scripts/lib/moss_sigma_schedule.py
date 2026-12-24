"""MOSS-Image 训练噪声调度 — sigma 混合采样、Clean-end 进度曲线、自适应限幅与日志统计。

职责：集中实现截断 logit-normal + 1% uniform 的基础 sigma 采样、Clean-end 低噪声分量混合与分量 mask、
training 配置解析与回退、四段进度目标曲线与按 epoch 循环曲线、呼吸回拉、auto_adaptive v2 分桶窗口/置信度门控/带死区与衰减的阈值化 z-score 增量控制器和日志行格式化。
输入输出：batch 大小/设备/随机数生成器/可选目标占比 → sigma 张量与可选低噪声分量 mask；training 配置 →
`MossSigmaScheduleConfig`；步数/总步数与用户区间 → 目标占比与呼吸状态；逐样本 loss/sigma/mask →
自适应 bias、窗口充分统计量与日志；日志字段 → "[MOSS sigma]" 与 "[MOSS adaptive]" 摘要行。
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
MOSS_CLEAN_END_ADAPTIVE_STEP_UP = 0.015
MOSS_CLEAN_END_ADAPTIVE_STEP_DOWN = 0.02
MOSS_CLEAN_END_ADAPTIVE_EMA_ALPHA = 0.95
# v2 信号在 log(loss) 空间比较：效果量门槛沿用约 5% / 3pp 的原始语义，
# 另加统计置信度 z 门槛与每窗口衰减，避免小样本噪声把 bias 推成随机游走。
MOSS_CLEAN_END_ADAPTIVE_NOISY_REBOUND = 0.05
MOSS_CLEAN_END_ADAPTIVE_SLOW_GAP = 0.03
MOSS_CLEAN_END_ADAPTIVE_Z_THRESHOLD = 2.0
MOSS_CLEAN_END_ADAPTIVE_Z_GAIN = 0.01
MOSS_CLEAN_END_ADAPTIVE_DECAY = 0.95
MOSS_CLEAN_END_ADAPTIVE_LOG_EPS = 1e-8
MOSS_CLEAN_END_ADAPTIVE_SE_FLOOR = 1e-6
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
    batch_size: int,
    device: torch.device | str,
    generator: torch.Generator | None = None,
    clean_end_share: float | None = None,
    *,
    return_mixture_mask: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """按 MOSS 技术报告采样训练 sigma：截断 logit-normal + 1% 均匀混合。

    设计口径（来源 O6 Table 6 / C3）：sigma = sigmoid(s·z − mu) / cutoff，
    z ~ N(0, 1) 截断在 z_max = (logit(cutoff) + mu) / s，即 sigma ∈ (0, 1]；
    mu=-1.09 时中位数 sigma≈0.79，多数步骤落在高噪声端。每步 1% 样本替换为
    U(0,1)。注意 mu 前的负号：把 mu 当正号会把分布整体翻到低噪声端。

    clean_end_share 非 None 且大于原生纯洁占比时，按闭式两分量混合抬高
    P(sigma<=0.5) 目标；1% 均匀混合始终只在最外层叠加一次。
    clean_end_share=None 时随机数抽取顺序保持 [quantile, uniform_mask, uniform]，
    结果与旧实现逐元素一致。

    return_mixture_mask=True 时返回 (sigmas, mixture_mask)，mask 标记最终样本是否来自
    低噪声 Kumaraswamy 分量；最外层 1% uniform 改写样本时清除对应 mask，不改变任何随机数
    抽取次数或顺序，默认 False 保持旧返回类型。
    """
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size 必须为正整数，收到 {batch_size!r}")
    size = int(batch_size)
    sigmas = _sample_moss_logit_normal(size, device, generator)
    mixture_mask = torch.zeros(size, device=device, dtype=torch.bool)
    if clean_end_share is not None:
        share = float(clean_end_share)
        if not math.isfinite(share):
            raise ValueError(f"clean_end_share 必须是有限数值，收到 {clean_end_share!r}")
        if share > MOSS_NATIVE_CLEAN_END_SHARE:
            q = (share - MOSS_NATIVE_CLEAN_END_SHARE) / (1.0 - MOSS_NATIVE_CLEAN_END_SHARE)
            q = min(1.0, max(0.0, q))
            clean = _sample_moss_clean_sigmas(size, device, generator)
            mixture_mask = torch.rand(size, device=device, generator=generator, dtype=torch.float32) < q
            sigmas = torch.where(mixture_mask, clean, sigmas)
    uniform_mask = torch.rand(size, device=device, generator=generator, dtype=torch.float32) < MOSS_SIGMA_UNIFORM
    uniform = torch.rand(size, device=device, generator=generator, dtype=torch.float32)
    result = torch.where(uniform_mask, uniform, sigmas).clamp(min=MOSS_SIGMA_MIN, max=1.0)
    if return_mixture_mask:
        return result, mixture_mask & ~uniform_mask
    return result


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
    自适应偏置不设硬限幅，只在抬升期与精修主期生效，结构期与冷却期保持曲线本身；
    生效后加到基础目标，不再按用户 [r_min, r_max] 夹取，只夹到可达区间
    [MOSS_NATIVE_CLEAN_END_SHARE, 1.0]，让精修期向上、抬升期向下都能真正改变目标。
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
        target = min(1.0, max(MOSS_NATIVE_CLEAN_END_SHARE, base + float(bias)))
    else:
        target = base
    return target, breathe_active, p


@dataclass(frozen=True)
class MossAdaptiveWindowStats:
    """auto_adaptive 单窗口充分统计量与本次控制动作，供日志与离线回放校准。"""

    window_index: int
    native_clean_count: int
    native_clean_mean: float
    native_clean_var: float
    mix_clean_count: int
    mix_clean_mean: float | None
    mix_clean_var: float
    noisy_count: int
    noisy_mean: float
    noisy_var: float
    z_lag: float | None
    z_rebound: float | None
    action: str
    bias_before: float
    bias_after: float


class MossAdaptiveCleanEndState:
    """auto_adaptive v2 的翻滚窗口状态：固定分布分桶 log loss + 置信度门控 + 带衰减的阈值化增量控制器。

    三个固定分布桶：原生 clean（sigma<=0.5 且非低噪声分量）、混合 clean（低噪声分量且
    最终 sigma<=0.5）、noisy（sigma>0.5）。控制信号只使用原生 clean 与 noisy：混合 clean
    占比随目标占比 r 变化，若并入 clean 会引入组成混杂；它仍累计充分统计量用于诊断和回放。
    原生 clean 与 noisy 各累计到 >=16 个有限样本才结算；首窗只建基线；后续窗口对
    log(loss) 变化做 Welch 标准误估计，要求同时超过效应量门槛与 z 置信度门槛；bias 每窗
    先乘 decay 再叠加置信度加权的步长，不设硬限幅，目标只夹可达区间。
    """

    def __init__(
        self,
        *,
        window_min_samples: int = MOSS_CLEAN_END_ADAPTIVE_WINDOW,
        step_up_max: float = MOSS_CLEAN_END_ADAPTIVE_STEP_UP,
        step_down_max: float = MOSS_CLEAN_END_ADAPTIVE_STEP_DOWN,
        z_threshold: float = MOSS_CLEAN_END_ADAPTIVE_Z_THRESHOLD,
        z_gain: float = MOSS_CLEAN_END_ADAPTIVE_Z_GAIN,
        decay: float = MOSS_CLEAN_END_ADAPTIVE_DECAY,
        rebound_effect: float = MOSS_CLEAN_END_ADAPTIVE_NOISY_REBOUND,
        lag_effect: float = MOSS_CLEAN_END_ADAPTIVE_SLOW_GAP,
    ) -> None:
        self.window_min_samples = max(1, int(window_min_samples))
        self.step_up_max = max(0.0, float(step_up_max))
        self.step_down_max = max(0.0, float(step_down_max))
        self.z_threshold = float(z_threshold)
        self.z_gain = max(0.0, float(z_gain))
        self.decay = min(1.0, max(0.0, float(decay)))
        self.rebound_effect = float(rebound_effect)
        self.lag_effect = float(lag_effect)
        self.reset()

    def reset(self) -> None:
        """恢复默认状态（断点续训/重新开始时归零），保留构造时的控制器参数。"""
        self.bias = 0.0
        self.ema_clean: float | None = None
        self.ema_noisy: float | None = None
        self.settled_windows = 0
        self.prev_native_clean_mean: float | None = None
        self.prev_native_clean_var = 0.0
        self.prev_native_clean_count = 0
        self.prev_noisy_mean: float | None = None
        self.prev_noisy_var = 0.0
        self.prev_noisy_count = 0
        self.last_window: MossAdaptiveWindowStats | None = None
        self.window_native_count = 0
        self.window_native_log_sum = 0.0
        self.window_native_log_sq_sum = 0.0
        self.window_mix_count = 0
        self.window_mix_log_sum = 0.0
        self.window_mix_log_sq_sum = 0.0
        self.window_noisy_count = 0
        self.window_noisy_log_sum = 0.0
        self.window_noisy_log_sq_sum = 0.0

    @property
    def window_clean_count(self) -> int:
        """当前窗口 clean 总样本数（原生 clean + 混合 clean，供诊断与兼容读取）。"""
        return self.window_native_count + self.window_mix_count

    def observe(self, per_sample_loss: torch.Tensor, sigmas: torch.Tensor, mixture_mask: torch.Tensor | None = None) -> bool:
        """收纳一个 micro-batch 的逐样本未加权 loss、sigma 与可选低噪声分量 mask；返回是否完成窗口结算。"""
        losses = per_sample_loss.detach().to("cpu", torch.float64).reshape(-1).tolist()
        sigma_values = sigmas.detach().to("cpu", torch.float64).reshape(-1).tolist()
        if mixture_mask is None:
            mixture_values = [False] * len(losses)
        else:
            mask_values = mixture_mask.detach().to("cpu", torch.bool).reshape(-1)
            if int(mask_values.numel()) != len(losses):
                raise ValueError("per_sample_loss 与 mixture_mask 的样本数必须一致")
            mixture_values = mask_values.tolist()
        return self._observe_values(losses, sigma_values, mixture_values)

    def _observe_values(self, losses: list[float], sigma_values: list[float], mixture_values: list[bool]) -> bool:
        """已搬到 CPU 的列表入口，供 tracker 复用避免二次转换。"""
        if len(losses) != len(sigma_values) or len(losses) != len(mixture_values):
            raise ValueError("per_sample_loss、sigmas 与 mixture_mask 的样本数必须一致")
        for loss_value, sigma, is_mixture in zip(losses, sigma_values, mixture_values, strict=True):
            if not (math.isfinite(loss_value) and math.isfinite(sigma)):
                continue
            log_loss = math.log(max(float(loss_value), MOSS_CLEAN_END_ADAPTIVE_LOG_EPS))
            if sigma <= MOSS_CLEAN_END_CLEAN_THRESHOLD:
                # 展示用 raw loss EMA：同时累计 native 与 mix clean；控制判据只使用 native 桶的 log loss。
                self.ema_clean = self._ema(self.ema_clean, float(loss_value))
                if is_mixture:
                    self.window_mix_count += 1
                    self.window_mix_log_sum += log_loss
                    self.window_mix_log_sq_sum += log_loss * log_loss
                else:
                    self.window_native_count += 1
                    self.window_native_log_sum += log_loss
                    self.window_native_log_sq_sum += log_loss * log_loss
            else:
                self.ema_noisy = self._ema(self.ema_noisy, float(loss_value))
                self.window_noisy_count += 1
                self.window_noisy_log_sum += log_loss
                self.window_noisy_log_sq_sum += log_loss * log_loss
        return self._maybe_settle()

    @staticmethod
    def _ema(current: float | None, value: float) -> float:
        if current is None:
            return value
        alpha = MOSS_CLEAN_END_ADAPTIVE_EMA_ALPHA
        return alpha * current + (1.0 - alpha) * value

    @staticmethod
    def _mean_and_var(count: int, total: float, total_sq: float) -> tuple[float | None, float]:
        if count <= 0:
            return None, 0.0
        mean = total / count
        if count <= 1:
            return mean, 0.0
        variance = (total_sq - count * mean * mean) / (count - 1)
        return mean, max(0.0, variance)

    def _settle_bias_update(self, native_mean: float, native_var: float, noisy_mean: float, noisy_var: float) -> tuple[float | None, float | None, str, float]:
        """返回 (z_lag, z_rebound, action, 新 bias)；首窗只建基线。"""
        if self.prev_native_clean_mean is None or self.prev_noisy_mean is None:
            return None, None, "baseline", self.bias
        se_native = math.sqrt(
            self.prev_native_clean_var / max(1, self.prev_native_clean_count)
            + native_var / max(1, self.window_native_count)
            + MOSS_CLEAN_END_ADAPTIVE_SE_FLOOR**2
        )
        se_noisy = math.sqrt(
            self.prev_noisy_var / max(1, self.prev_noisy_count) + noisy_var / max(1, self.window_noisy_count) + MOSS_CLEAN_END_ADAPTIVE_SE_FLOOR**2
        )
        delta_native = native_mean - self.prev_native_clean_mean
        delta_noisy = noisy_mean - self.prev_noisy_mean
        gap = delta_native - delta_noisy
        z_rebound = delta_noisy / se_noisy
        z_lag = gap / math.sqrt(se_native * se_native + se_noisy * se_noisy)
        decayed_bias = self.decay * self.bias
        if delta_noisy > self.rebound_effect and z_rebound > self.z_threshold:
            magnitude = min(self.step_down_max, self.z_gain * (z_rebound - self.z_threshold))
            return z_lag, z_rebound, "down", decayed_bias - magnitude
        if gap > self.lag_effect and z_lag > self.z_threshold:
            magnitude = min(self.step_up_max, self.z_gain * (z_lag - self.z_threshold))
            return z_lag, z_rebound, "up", decayed_bias + magnitude
        return z_lag, z_rebound, "hold", decayed_bias

    def _maybe_settle(self) -> bool:
        if self.window_native_count < self.window_min_samples or self.window_noisy_count < self.window_min_samples:
            return False
        native_mean, native_var = self._mean_and_var(self.window_native_count, self.window_native_log_sum, self.window_native_log_sq_sum)
        noisy_mean, noisy_var = self._mean_and_var(self.window_noisy_count, self.window_noisy_log_sum, self.window_noisy_log_sq_sum)
        mix_mean, mix_var = self._mean_and_var(self.window_mix_count, self.window_mix_log_sum, self.window_mix_log_sq_sum)
        if native_mean is None or noisy_mean is None:
            return False
        bias_before = self.bias
        z_lag, z_rebound, action, new_bias = self._settle_bias_update(native_mean, native_var, noisy_mean, noisy_var)
        self.bias = new_bias
        self.last_window = MossAdaptiveWindowStats(
            window_index=self.settled_windows + 1,
            native_clean_count=self.window_native_count,
            native_clean_mean=native_mean,
            native_clean_var=native_var,
            mix_clean_count=self.window_mix_count,
            mix_clean_mean=mix_mean,
            mix_clean_var=mix_var,
            noisy_count=self.window_noisy_count,
            noisy_mean=noisy_mean,
            noisy_var=noisy_var,
            z_lag=z_lag,
            z_rebound=z_rebound,
            action=action,
            bias_before=bias_before,
            bias_after=new_bias,
        )
        self.prev_native_clean_mean = native_mean
        self.prev_native_clean_var = native_var
        self.prev_native_clean_count = self.window_native_count
        self.prev_noisy_mean = noisy_mean
        self.prev_noisy_var = noisy_var
        self.prev_noisy_count = self.window_noisy_count
        self.window_native_count = 0
        self.window_native_log_sum = 0.0
        self.window_native_log_sq_sum = 0.0
        self.window_mix_count = 0
        self.window_mix_log_sum = 0.0
        self.window_mix_log_sq_sum = 0.0
        self.window_noisy_count = 0
        self.window_noisy_log_sum = 0.0
        self.window_noisy_log_sq_sum = 0.0
        self.settled_windows += 1
        return True


class MossCleanEndTracker:
    """日志统计：有限样本的 actual 占比窗口 + 分桶 raw loss EMA（仅展示，不参与自适应判据）。

    adaptive_state 存在时，record(..., defer_adaptive=True) 只更新展示计数并把已搬运到 CPU 的
    样本暂存到 pending；训练循环在梯度累积组确认可更新后 commit_pending_adaptive() 提交窗口，
    整组被跳过时 discard_pending_adaptive() 丢弃，避免非有限梯度组污染控制统计。
    """

    def __init__(self, adaptive_state: MossAdaptiveCleanEndState | None = None) -> None:
        self.adaptive_state = adaptive_state
        self.window_samples = 0
        self.window_clean = 0
        self._ema_clean: float | None = None
        self._ema_noisy: float | None = None
        self._pending_adaptive: list[tuple[list[float], list[float], list[bool]]] = []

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

    def record(self, sigmas: torch.Tensor, per_sample_loss: torch.Tensor, mixture_mask: torch.Tensor | None = None, *, defer_adaptive: bool = False) -> bool:
        sigma_values = sigmas.detach().to("cpu", torch.float64).reshape(-1)
        loss_values = per_sample_loss.detach().to("cpu", torch.float64).reshape(-1)
        if int(sigma_values.numel()) != int(loss_values.numel()):
            raise ValueError("per_sample_loss 与 sigmas 的样本数必须一致")
        if mixture_mask is None:
            mixture_values = [False] * int(sigma_values.numel())
        else:
            mask_values = mixture_mask.detach().to("cpu", torch.bool).reshape(-1)
            if int(mask_values.numel()) != int(sigma_values.numel()):
                raise ValueError("per_sample_loss 与 mixture_mask 的样本数必须一致")
            mixture_values = mask_values.tolist()
        finite_mask = torch.isfinite(sigma_values) & torch.isfinite(loss_values)
        valid_sigmas = sigma_values[finite_mask]
        self.window_samples += int(valid_sigmas.numel())
        self.window_clean += int((valid_sigmas <= MOSS_CLEAN_END_CLEAN_THRESHOLD).sum().item())
        sigma_list = sigma_values.tolist()
        loss_list = loss_values.tolist()
        if self.adaptive_state is not None:
            if defer_adaptive:
                self._pending_adaptive.append((loss_list, sigma_list, mixture_values))
                return False
            return self.adaptive_state._observe_values(loss_list, sigma_list, mixture_values)
        for loss_value, sigma in zip(loss_list, sigma_list, strict=True):
            if not (math.isfinite(loss_value) and math.isfinite(sigma)):
                continue
            if sigma <= MOSS_CLEAN_END_CLEAN_THRESHOLD:
                self._ema_clean = MossAdaptiveCleanEndState._ema(self._ema_clean, loss_value)
            else:
                self._ema_noisy = MossAdaptiveCleanEndState._ema(self._ema_noisy, loss_value)
        return False

    def commit_pending_adaptive(self) -> list[MossAdaptiveWindowStats]:
        """提交累积组暂存样本到自适应状态，返回本次结算出的窗口统计（通常 0 或 1 个）。"""
        if self.adaptive_state is None:
            self._pending_adaptive.clear()
            return []
        pending, self._pending_adaptive = self._pending_adaptive, []
        settled: list[MossAdaptiveWindowStats] = []
        for loss_list, sigma_list, mixture_values in pending:
            if self.adaptive_state._observe_values(loss_list, sigma_list, mixture_values):
                if self.adaptive_state.last_window is not None:
                    settled.append(self.adaptive_state.last_window)
        return settled

    def discard_pending_adaptive(self) -> int:
        """丢弃当前累积组暂存样本（梯度非有限跳过更新时使用），返回丢弃的 micro-batch 数。"""
        discarded = len(self._pending_adaptive)
        self._pending_adaptive.clear()
        return discarded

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


def format_moss_adaptive_window_log(stats: MossAdaptiveWindowStats) -> str:
    """格式化 auto_adaptive v2 的 [MOSS adaptive] 单窗口充分统计量日志，供离线回放校准。"""

    def format_value(value: float | None, digits: int = 4) -> str:
        if value is None or not math.isfinite(value):
            return "N/A"
        return f"{value:.{digits}f}"

    def format_z(value: float | None) -> str:
        if value is None or not math.isfinite(value):
            return "N/A"
        return f"{value:+.2f}"

    return (
        f"[MOSS adaptive] window={stats.window_index} "
        f"n_native={stats.native_clean_count} mean_native={format_value(stats.native_clean_mean)} "
        f"var_native={format_value(stats.native_clean_var)} "
        f"n_mix={stats.mix_clean_count} mean_mix={format_value(stats.mix_clean_mean)} "
        f"var_mix={format_value(stats.mix_clean_var)} "
        f"n_noisy={stats.noisy_count} mean_noisy={format_value(stats.noisy_mean)} "
        f"var_noisy={format_value(stats.noisy_var)} "
        f"z_lag={format_z(stats.z_lag)} z_rebound={format_z(stats.z_rebound)} "
        f"action={stats.action} bias={stats.bias_before:+.3f}->{stats.bias_after:+.3f}"
    )
