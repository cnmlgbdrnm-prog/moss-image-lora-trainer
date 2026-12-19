"""MOSS-Image 8 GiB 显存守卫 — 启动门槛、降级顺序与每步红线。

职责：把 8 GiB 目标固化成可执行逻辑：
  1) 训练前进程内空闲显存 ≥ 7000 MiB（设计文档的 7300 MiB 是 `nvidia-smi`
     口径；进程内读数天然少约 187 MiB CUDA 上下文占用，故换算为 7000）；
  2) 训练中目标峰值 ≤ 7168 MiB（7.0 GiB，至少留 1.0 GiB），红线 7373 MiB
     （7.2 GiB，至少留 0.8 GiB）。
当请求配置的估算峰值超过目标时，按固定顺序降级：batch → max_seq → rank →
8-bit AdamW → 分辨率 → NF4+block swap；全部降级仍不达标就抛可诊断错误，
不允许“先跑起来再说”。
输入输出：`TrainingPlan` + 空闲显存 → 可执行的 `TrainingPlan`；每步结束读
设备总占用（总量−空闲）与 torch 分配峰值，总占用越过红线立即中止。
依赖：PyTorch（仅 CUDA 查询函数需要可用 GPU）；其余为纯逻辑，可在 CPU 测试。
副作用：`StepVramMonitor.start_step` 会重置 CUDA 峰值统计；不做任何释放动作。
数值口径：权重用 NF4 流式加载实测常驻 2624 MiB；激活由 768²/1024² 实测增量
反推 512² 基值约 320 MiB；LoRA 由 rank32−rank8 实测约 215 MiB 反推每 rank
约 9 MiB；CUDA 上下文约 512 MiB。分辨率 ≥1536 另加 1.35 保守系数（8GB 实测
会触发共享内存换页），实测值由每步日志记录。目标/红线/启动门槛按设备总量缩放：
8 GiB 及以下保持 7168/7373/7000，更大显存按总量减去固定保留量。
"""

from __future__ import annotations

from dataclasses import dataclass, replace

MIB = 1024 ** 2
DEFAULT_TARGET_MIB = 7168
DEFAULT_REDLINE_MIB = 7373
# nvidia-smi 7300 MiB 对应进程内 7113 MiB（CUDA 上下文约 187 MiB）；
# 门槛取 7000 以容纳上下文抖动，同时仍高于 512²/rank8 的 6162 MiB 预算。
DEFAULT_START_FREE_MIB = 7000
DEFAULT_RESERVE_MIB = 1024
DEFAULT_REDLINE_RESERVE_MIB = 819
DEFAULT_START_RESERVE_MIB = 1192
DEFAULT_TOTAL_MIB = 8192
CUDA_OVERHEAD_MIB = 512
# NF4 流式加载后常驻权重（2026-10-19 实测 263 层 / 463 键 2624 MiB）。
MOSS_NF4_WEIGHT_MIB = 2624
MOSS_BF16_WEIGHT_MIB = 9697
# 512² 激活基值：由 768²→1024² 的 allocated 增量（558 MiB）反推。
MOSS_ACTIVATION_512_MIB = 320
# rank 每增加 1 的 LoRA 权重+梯度+优化器状态；由 rank32−rank8 实测约 215 MiB 反推。
MOSS_LORA_MIB_RANK8 = 72
MOSS_LORA_MIB_PER_RANK = MOSS_LORA_MIB_RANK8 / 8
MOSS_LORA_INCLUDE_ROOT_FACTOR = 1.1
# 1536² 在 8GB 上实测会触发共享内存换页；>1024 时对激活预算加保守系数。
HIGH_RES_ACTIVATION_THRESHOLD = 1024
HIGH_RES_ACTIVATION_FACTOR = 1.55


def resolve_guard_thresholds(total_mib: int) -> tuple[int, int, int]:
    """按设备总量返回 (目标, 红线, 启动空闲门槛)。

    8 GiB 及以下保持原有 7168 / 7373 / 7000；更大显存按总量减去固定保留量，
    让 12/16/24GB 卡能用到自己的预算，而不是被 8GB 目标线锁死。
    """
    total = max(1, int(total_mib))
    if total <= DEFAULT_TOTAL_MIB:
        return DEFAULT_TARGET_MIB, DEFAULT_REDLINE_MIB, DEFAULT_START_FREE_MIB
    return (
        total - DEFAULT_RESERVE_MIB,
        total - DEFAULT_REDLINE_RESERVE_MIB,
        total - DEFAULT_START_RESERVE_MIB,
    )


def _plan_size(plan: TrainingPlan) -> tuple[int, int]:
    """训练画布 (宽, 高)；未提供高度时按方形处理。"""
    width = max(1, int(plan.resolution))
    height = max(1, int(plan.resolution_h if plan.resolution_h is not None else plan.resolution))
    return width, height


def estimate_peak_mib(plan: TrainingPlan) -> int:
    """按实测校准的预算估算峰值显存；只用于启动前规划。

    激活按宽×高面积缩放：非方形画布不再按长边方形高估。
    """
    weights = MOSS_NF4_WEIGHT_MIB if plan.nf4 else MOSS_BF16_WEIGHT_MIB
    width, height = _plan_size(plan)
    resolution_scale = (width / 512) * (height / 512)
    text_scale = 0.85 + 0.15 * (max(1, int(plan.max_text_length)) / 512)
    batch = max(1, int(plan.batch_size))
    activations = int(MOSS_ACTIVATION_512_MIB * resolution_scale * text_scale * batch)
    if max(width, height) > HIGH_RES_ACTIVATION_THRESHOLD:
        activations = int(activations * HIGH_RES_ACTIVATION_FACTOR)
    lora = int(round(MOSS_LORA_MIB_PER_RANK * max(1, int(plan.rank))))
    if plan.include_root:
        lora = int(round(lora * MOSS_LORA_INCLUDE_ROOT_FACTOR))
    return weights + activations + lora + CUDA_OVERHEAD_MIB


class VramGuardError(RuntimeError):
    """显存门槛或红线不满足时的可诊断错误。"""


@dataclass(frozen=True)
class TrainingPlan:
    """影响显存占用的训练配置子集。"""

    resolution: int = 512
    # 非方形训练画布的高度；None 表示方形（与 resolution 相同）。
    resolution_h: int | None = None
    rank: int = 8
    alpha: int = 8
    optimizer: str = "adamw8bit"
    max_text_length: int = 512
    nf4: bool = True
    blocks_to_swap: int = 0
    batch_size: int = 1
    include_root: bool = False


@dataclass(frozen=True)
class VramReading:
    """一步结束时的显存读数（MiB）。"""

    allocated_peak_mib: int
    device_free_mib: int
    device_total_mib: int
    status: str


def _scaled_alpha(alpha: int, old_rank: int, new_rank: int) -> int:
    """降 rank 时保持 alpha/rank 缩放不变；四舍五入后至少为 1。"""
    old_rank = max(1, int(old_rank))
    return max(1, int(round(int(alpha) * int(new_rank) / old_rank)))


def _degrade_steps(plan: TrainingPlan):
    """按固定顺序产出下一档配置；生成器只在需要时推进。

    分辨率阈值按长边判断；一旦降级，画布固定为方形。
    """
    width, height = _plan_size(plan)
    edge = max(width, height)
    if plan.batch_size > 1:
        yield replace(plan, batch_size=1), "batch→1"
    if plan.max_text_length > 256:
        yield replace(plan, max_text_length=256), "max_seq 512→256"
    if plan.rank > 8:
        yield replace(
            plan, rank=8, alpha=_scaled_alpha(plan.alpha, plan.rank, 8)
        ), "rank >8→8"
    if plan.rank > 4:
        yield replace(
            plan, rank=4, alpha=_scaled_alpha(plan.alpha, plan.rank, 4)
        ), "rank 8→4"
    if plan.optimizer.lower() not in {"adamw8bit", "pagedadamw8bit", "lion8bit", "pagedlion8bit"}:
        yield replace(plan, optimizer="adamw8bit"), "optimizer→AdamW 8-bit"
    if edge > 1280:
        yield replace(plan, resolution=1280, resolution_h=1280), "resolution →1280"
    if edge > 1024:
        yield replace(plan, resolution=1024, resolution_h=1024), "resolution →1024"
    if edge > 768:
        yield replace(plan, resolution=768, resolution_h=768), "resolution →768"
    if edge > 512:
        yield replace(plan, resolution=512, resolution_h=512), "resolution →512"
    if edge > 384:
        yield replace(plan, resolution=384, resolution_h=384), "resolution 512→384"
    if not plan.nf4:
        yield replace(plan, nf4=True), "启用 NF4"
    if edge > 256:
        yield replace(plan, resolution=256, resolution_h=256), "resolution 384→256"
    if plan.rank > 2:
        yield replace(
            plan, rank=2, alpha=_scaled_alpha(plan.alpha, plan.rank, 2)
        ), "rank 4→2"


def fit_plan(
    requested: TrainingPlan,
    *,
    free_mib: int,
    target_mib: int = DEFAULT_TARGET_MIB,
    start_free_mib: int = DEFAULT_START_FREE_MIB,
    total_mib: int = DEFAULT_TOTAL_MIB,
) -> TrainingPlan:
    """返回满足目标峰值的配置；不满足启动门槛或无法降级时抛错。"""
    if free_mib < start_free_mib:
        raise VramGuardError(
            f"训练前空闲显存 {free_mib} MiB < 门槛 {start_free_mib} MiB；"
            f"请关闭占用显存的应用后重试（进程内读数比 nvidia-smi 少约 CUDA 上下文占用；"
            f"当前总量 {int(total_mib)} MiB）"
        )
    plan = requested
    attempts: list[str] = []
    # 先生成下一档、再回到循环顶部评估：最后一档降级也会被真正评估，
    # 不会出现「生成了却因次数上限直接抛错」。候选不变时退出，防死循环。
    while True:
        peak = estimate_peak_mib(plan)
        if peak <= target_mib:
            if attempts:
                print("[INFO] 显存降级已应用: " + "; ".join(attempts), flush=True)
            return plan
        next_step = next(_degrade_steps(plan), None)
        if next_step is None:
            break
        candidate, reason = next_step
        if candidate == plan:
            break
        plan = candidate
        attempts.append(reason)
    raise VramGuardError(
        f"显存预算无法满足: 请求 {requested}，最后一次估算峰值 {estimate_peak_mib(plan)} MiB "
        f"> 目标 {target_mib} MiB；已尝试: {attempts or '无可用降级'}"
    )


def probe_vram() -> tuple[int, int]:
    """返回 (total_mib, free_mib)；无 CUDA 时抛错而不是返回假值。"""
    import torch

    if not torch.cuda.is_available():
        raise VramGuardError("显存守卫需要 CUDA；当前环境不可用")
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    return int(total_bytes // MIB), int(free_bytes // MIB)


class StepVramMonitor:
    """每步显存监控：目标线只告警，红线直接中止。"""

    def __init__(
        self,
        *,
        target_mib: int = DEFAULT_TARGET_MIB,
        redline_mib: int = DEFAULT_REDLINE_MIB,
        enabled: bool = True,
    ):
        if redline_mib <= target_mib:
            raise VramGuardError(
                f"红线 {redline_mib} MiB 必须高于目标 {target_mib} MiB"
            )
        self.target_mib = int(target_mib)
        self.redline_mib = int(redline_mib)
        self.enabled = bool(enabled)

    def start_step(self) -> None:
        if not self.enabled:
            return
        import torch

        if not torch.cuda.is_available():
            raise VramGuardError("显存监控已启用但 CUDA 不可用")
        torch.cuda.reset_peak_memory_stats()

    def end_step(self, step: int) -> VramReading:
        if not self.enabled:
            return VramReading(0, 0, 0, "disabled")
        import torch

        allocated = int(torch.cuda.max_memory_allocated() // MIB)
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        free_mib = int(free_bytes // MIB)
        total_mib = int(total_bytes // MIB)
        return evaluate_step_reading(
            step=step,
            allocated_peak_mib=allocated,
            device_used_mib=total_mib - free_mib,
            device_free_mib=free_mib,
            device_total_mib=total_mib,
            target_mib=self.target_mib,
            redline_mib=self.redline_mib,
        )


def evaluate_step_reading(
    *,
    step: int,
    allocated_peak_mib: int,
    device_used_mib: int,
    device_free_mib: int,
    device_total_mib: int,
    target_mib: int,
    redline_mib: int,
) -> VramReading:
    """按设备总占用判红线；进程分配峰值只作为诊断信息。

    桌面其他进程占用也计入设备总占用，因此不能用 torch 的进程分配峰值
    去对比 7.0/7.2 GiB 绝对值，否则别的应用占用越多，守卫越容易漏报。
    """
    if device_used_mib > redline_mib:
        raise VramGuardError(
            f"step {step} 设备总占用 {device_used_mib} MiB 越过红线 {redline_mib} MiB"
            f"（设备空闲 {device_free_mib}/{device_total_mib} MiB；"
            f"本进程分配峰值 {allocated_peak_mib} MiB）；请降低分辨率/rank 或启用 block swap"
        )
    status = "warn" if device_used_mib > target_mib else "ok"
    if status == "warn":
        print(
            f"[WARN] step {step} 设备总占用 {device_used_mib} MiB 超过目标 {target_mib} MiB"
            f"（设备空闲 {device_free_mib} MiB；本进程分配峰值 {allocated_peak_mib} MiB）",
            flush=True,
        )
    return VramReading(allocated_peak_mib, device_free_mib, device_total_mib, status)


def describe_plan(plan: TrainingPlan) -> str:
    """一行描述，用于日志与错误信息。"""
    width, height = _plan_size(plan)
    return (
        f"resolution={width}x{height} rank={plan.rank} optimizer={plan.optimizer} "
        f"max_seq={plan.max_text_length} nf4={plan.nf4} blocks_to_swap={plan.blocks_to_swap}"
        f" 估算峰值={estimate_peak_mib(plan)} MiB"
    )
