r"""训练指标输出与速度统计 — 为 Electron 训练 UI 提供稳定日志格式。

职责：收集学习率分组、格式化训练日志、计算滑动平均速度，并允许调用方排除保存/采样耗时。
数据链路：优化器状态与训练步时间 → 指标文本 → Electron 的训练日志解析器。
依赖：Python 标准库；副作用：读取单调时钟、向 stdout/stderr 输出日志。

Output format MUST match the regexes in trainingMetrics.js parseTrainingMetrics():
  - /\bstep[:\s#]*(\d+)/i
  - /epoch[:\s]*(\d+)(?:\/(\d+))?/i
  - /loss[:\s]*([0-9.eE+\-]+)/i
  - /(?:^|[,\s])lr[:=\s]+([0-9.eE+\-]+)/i
  - /grad[_\s]?norm[:\s]*([0-9.eE+\-]+)/i
  - /speed[:\s]*([0-9.eE+\-]+)/i
  - /unet[_\s]?loss[:\s]*([0-9.eE+\-]+)/i  or  /dit[_\s]?loss[:\s]*([0-9.eE+\-]+)/i
  - /te[_\s]?loss[:\s]*([0-9.eE+\-]+)/i
  - /eff_lr[:\s]+([0-9.eE+\-]+)/i （eff_lr_min / eff_lr_max 同形）
"""

import logging
import math
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Optional


def collect_optimizer_lr_groups(optimizer) -> dict:
    """从 optimizer.param_groups 收集当前实时学习率（含分组名称），保持参数组顺序。

    名称优先取 param_group["group_name"]（分层训练注入），缺失时回退 group_0/group_1/...；
    支持 get_learning_rates() 的特殊优化器（Prodigy 等）按参数组索引对齐。
    只读 param_groups 当前值，不从配置对象读取初始值。
    """
    get_rates = getattr(optimizer, "get_learning_rates", None)
    rates = None
    if callable(get_rates):
        try:
            rates = list(get_rates())
        except Exception:
            rates = None
    groups = {}
    for idx, group in enumerate(optimizer.param_groups):
        lr = group.get("lr")
        if lr is None and rates is not None and idx < len(rates):
            lr = rates[idx]
        if lr is None:
            continue
        name = group.get("group_name") or f"group_{idx}"
        groups[name] = float(lr)
    return groups


def _muon_adjusted_lr(base_lr: float, shape: tuple, use_adjusted_lr: bool = False) -> float:
    """复刻 pytorch_optimizer Muon 的 get_adjusted_lr，保持与实际 step 同一公式。

    默认（use_adjusted_lr=False）按 0.2·√max(行,列) 放大；Moonlight 变体按
    √max(1, 行/列) 放大。只在 2D 及以上矩阵参数上调用。
    """
    output_shape = float(shape[0])
    input_shape = float(math.prod(shape[1:]))
    ratio = (
        math.sqrt(max(1.0, output_shape / input_shape))
        if use_adjusted_lr
        else 0.2 * math.sqrt(max(output_shape, input_shape))
    )
    return base_lr * ratio


def collect_muon_effective_lr(optimizer) -> Optional[dict]:
    """汇总 Muon 矩阵参数的实际逐步学习率。

    Muon 的 update 在内部按参数形状乘 0.2·√max(行,列)，同一参数组里的 A/B 矩阵
    实际步长不同，因此这里按参数量加权平均，并给出最小/最大值。
    只统计 use_muon=True 的组；1D/标量参数走 Muon 内部 AdamW 分支，不参与该汇总。
    非 Muon 优化器返回 None，调用方据此决定是否输出 eff_lr 字段。
    """
    muon_groups = [group for group in optimizer.param_groups if group.get("use_muon")]
    if not muon_groups:
        return None

    total_numel = 0
    weighted_sum = 0.0
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    for group in muon_groups:
        base_lr = float(group.get("lr", 0.0))
        use_adjusted_lr = bool(group.get("use_adjusted_lr", False))
        for parameter in group.get("params", []):
            shape = tuple(getattr(parameter, "shape", ()))
            if len(shape) < 2:
                continue
            numel = int(parameter.numel())
            if numel <= 0:
                continue
            effective = _muon_adjusted_lr(base_lr, shape, use_adjusted_lr)
            total_numel += numel
            weighted_sum += effective * numel
            minimum = effective if minimum is None else min(minimum, effective)
            maximum = effective if maximum is None else max(maximum, effective)

    if total_numel <= 0 or minimum is None or maximum is None:
        return None
    return {"avg": weighted_sum / total_numel, "min": minimum, "max": maximum}


def log_optimizer_groups(optimizer, network_args=None):
    """优化器创建后只打印一次参数组确认：组名、初始学习率与真实参数数量；未启用分层时跳过。"""
    if not (network_args or {}).get("layered_training_groups"):
        return
    print(f"[optimizer_groups] count={len(optimizer.param_groups)}", flush=True)
    for idx, group in enumerate(optimizer.param_groups):
        name = group.get("group_name") or f"group_{idx}"
        params_count = sum(p.numel() for p in group["params"])
        print(f"[optimizer_groups] {name}: lr={group.get('lr', 0):.2e} params={params_count}", flush=True)


def log_metrics(
    step: int,
    total_steps: int,
    epoch: int = 0,
    total_epochs: int = 0,
    loss: float = 0.0,
    lr: float = 0.0,
    grad_norm: float = 0.0,
    speed: float = 0.0,
    dit_loss: Optional[float] = None,
    unet_loss: Optional[float] = None,
    te_loss: Optional[float] = None,
    lr_groups: Optional[dict] = None,
    muon_effective_lr: Optional[dict] = None,
):
    """格式化输出一行训练指标到 stdout，flush 确保实时推送到 Electron。

    muon_effective_lr 由 collect_muon_effective_lr 生成，含 avg/min/max 三个键；
    非 Muon 优化器传 None，日志不出现 eff_lr 字段。
    """
    speed_str = f"{1/speed:.1f}s/it" if 0 < speed < 1 else f"{speed:.2f}it/s"
    if lr_groups:
        lr_text = "lr[" + ", ".join(f"{name}={value:.2e}" for name, value in lr_groups.items()) + "]"
    else:
        lr_text = f"lr: {lr:.2e}"
    parts = [
        f"step {step}/{total_steps}",
        f"epoch {epoch}/{total_epochs}",
        f"loss: {loss:.6f}",
        lr_text,
        f"grad_norm: {grad_norm:.4f}",
        f"speed: {speed_str}",
    ]
    if dit_loss is not None:
        parts.append(f"dit_loss: {dit_loss:.6f}")
    if unet_loss is not None:
        parts.append(f"unet_loss: {unet_loss:.6f}")
    if te_loss is not None:
        parts.append(f"te_loss: {te_loss:.6f}")
    if muon_effective_lr:
        parts.append(f"eff_lr: {muon_effective_lr['avg']:.6e}")
        parts.append(f"eff_lr_min: {muon_effective_lr['min']:.6e}")
        parts.append(f"eff_lr_max: {muon_effective_lr['max']:.6e}")

    line = ", ".join(parts)
    print(line, flush=True)


class SpeedTracker:
    """按优化步跟踪滑动平均速度 (it/s)，可排除非训练操作的耗时。"""

    def __init__(self, window: int = 20):
        self._window = window
        self._times: list[float] = []
        self._excluding_time = False

    def tick(self) -> float:
        """记录一次迭代，返回当前速度 (it/s)。"""
        now = time.monotonic()
        self._times.append(now)
        if len(self._times) > self._window + 1:
            self._times = self._times[-(self._window + 1):]
        if len(self._times) < 2:
            return 0.0
        elapsed = self._times[-1] - self._times[0]
        return (len(self._times) - 1) / elapsed if elapsed > 0 else 0.0

    @contextmanager
    def exclude_time(self) -> Iterator[None]:
        """排除保存/采样区间；保留历史平均与恢复后真实训练耗时，嵌套时只计一次。"""
        if self._excluding_time:
            yield
            return
        self._excluding_time = True
        started_at = time.monotonic()
        try:
            yield
        finally:
            excluded = time.monotonic() - started_at
            self._times = [recorded_at + excluded for recorded_at in self._times]
            self._excluding_time = False

    def reset(self):
        self._times.clear()


class MetricsLogHandler(logging.Handler):
    """拦截 kohya-ss 的日志，提取训练指标并按我们的格式重新输出。

    用于 train_network.py 和 fine_tune.py 适配器脚本。
    """

    STEP_RE = re.compile(r"\bstep[:\s#]*(\d+)", re.IGNORECASE)
    EPOCH_RE = re.compile(r"epoch[:\s]*(\d+)(?:/(\d+))?", re.IGNORECASE)
    LOSS_RE = re.compile(r"loss[:\s]*([0-9.eE+\-]+)", re.IGNORECASE)
    LR_RE = re.compile(r"(?:lr|learning.?rate)[:\s]*([0-9.eE+\-]+)", re.IGNORECASE)
    GRAD_RE = re.compile(r"grad(?:ient)?[_\s]?norm[:\s]*([0-9.eE+\-]+)", re.IGNORECASE)
    SPEED_RE = re.compile(r"([0-9.eE+\-]+)\s*it/s", re.IGNORECASE)

    def __init__(self, total_steps, total_epochs):
        super().__init__()
        self.total_steps = total_steps
        self.total_epochs = total_epochs

    def emit(self, record):
        try:
            msg = self.format(record)
            print(msg, file=sys.stderr, flush=True)

            step_m = self.STEP_RE.search(msg)
            epoch_m = self.EPOCH_RE.search(msg)
            if not step_m and not epoch_m:
                return

            step = int(step_m.group(1)) if step_m else 0
            epoch = int(epoch_m.group(1)) if epoch_m else 0
            total_epochs = int(epoch_m.group(2)) if epoch_m and epoch_m.group(2) else self.total_epochs

            loss_m = self.LOSS_RE.search(msg)
            lr_m = self.LR_RE.search(msg)
            grad_m = self.GRAD_RE.search(msg)

            if loss_m or lr_m or grad_m:
                loss = float(loss_m.group(1)) if loss_m else 0.0
                lr = float(lr_m.group(1)) if lr_m else 0.0
                grad_norm = float(grad_m.group(1)) if grad_m else 0.0
                speed_m = self.SPEED_RE.search(msg)
                speed = float(speed_m.group(1)) if speed_m else 0.0

                step_str = f"step {step}/{self.total_steps}" if self.total_steps > 0 else f"step {step}"
                print(
                    f"{step_str}, epoch {epoch}/{total_epochs}, "
                    f"loss: {loss:.6f}, lr: {lr:.2e}, grad_norm: {grad_norm:.4f}, speed: {speed:.2f}it/s",
                    flush=True,
                )
        except Exception as e:
            print(f"[WARN] MetricsLogHandler: {e}", file=sys.stderr, flush=True)
