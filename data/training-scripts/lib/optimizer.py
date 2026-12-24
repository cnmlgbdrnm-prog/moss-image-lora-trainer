"""
优化器与 LR 调度器工厂（Anima、Krea2、MOSS 原生训练后端共用）

职责：create_optimizer 按 [optimizer] 段构造优化器（含 bitsandbytes/Lion/Adafactor/
      Muon/AdamW4bit 等回退链，自适应算法失败时停止，避免继承其大倍率 LR）；
      Muon 在 CUDA 上优先使用 lib.batched_muon.BatchedMuon 批量 Newton-Schulz；
      build_muon_param_groups 把参数按矩阵/非矩阵拆分并写入 use_muon，
      pytorch_optimizer 的 Muon 要求每个参数组显式声明该键；create_scheduler 按 [lr_scheduler] 段构造 LR 调度器，支持
      constant/linear/polynomial/cosine 系列/one_cycle/inverse_sqrt/WSD/
      piecewise_constant/plateau，piecewise 与 Diffusers 上游语义逐字对齐；
      step_scheduler 统一驱动（ReduceLROnPlateau 需每步传 loss，解包
      Accelerate 的 AcceleratedScheduler）；paged_optimizer_state_requires_reset
      检测旧版量化状态；repair_bnb_second_moment 修复 bitsandbytes 8-bit Adam
      被块量化清零的二阶矩（含 PagedAdamW8bit 的分页状态）。
输入输出：config dict（TOML 段）→ torch 优化器/调度器实例。
依赖：torch；可选 bitsandbytes/lion_pytorch/transformers/pytorch_optimizer/
      prodigyopt/dadaptation。
副作用：构造调度器时设置优化器初始学习率；打印配置或回退警告，无法安全构造时抛异常。
"""

import math

import torch
from torch.optim.lr_scheduler import LambdaLR


PAGED_ADAMW_STABLE_MIN_8BIT_SIZE = 262144
# 二阶矩修复的批大小：16384 块 × 256 元素 = 4.19M 元素；两个 bool 中间量
# 加掩码约 12.6 MiB，避免对整张大表物化临时张量。
BNB_REPAIR_CHUNK_BLOCKS = 16384


def paged_optimizer_state_requires_reset(optimizer_state: dict) -> bool:
    """Detect legacy quantized states that should now use FP32 moments."""
    for state in (optimizer_state or {}).get("state", {}).values():
        if not isinstance(state, dict):
            continue
        packed = state.get("__bnb_optimizer_quant_state__")
        candidates = packed if isinstance(packed, dict) else state
        state1 = candidates.get("state1") if isinstance(candidates, dict) else None
        if isinstance(state1, torch.Tensor) and state1.dtype == torch.uint8 and state1.numel() < PAGED_ADAMW_STABLE_MIN_8BIT_SIZE:
            return True
    return False


def repair_bnb_second_moment(optimizer) -> int:
    """修复 bitsandbytes 8-bit Adam 被块量化清零的二阶矩。

    背景：bnb 的 state2 以 256 个元素为一块、每块一个 absmax 做 uint8 量化，
    udynamic 码表最小正步长是 3.25e-7 * absmax2。块内一旦出现大梯度把 absmax2
    撑大，块内小 v 元素就会舍入成 code 0；kernel 每步都从 0 重新累加
    (1-beta2)*g^2，长期二阶矩永久丢失，分母退化成 sqrt(1-beta2)*|g|，更新量
    可放大 20-31.6 倍。这里把 code 0 且一阶矩非零的元素恢复成 code 1，给 v
    一个最小量子作为方差下限。

    注意：这是方差下限，不是恢复被破坏的历史；必须在每个已应用的更新之后调用，
    resume 载入优化器状态后也要调用一次。码表里 0 的索引由 qmap1 现算，不写死。
    兼容 PagedAdamW8bit：分页状态的 state1/state2 在 CPU 托管内存，absmax 在
    GPU；逐块把 absmax 移到状态设备再比较，避免跨设备原地运算崩溃。只处理连续
    布局；非连续状态跳过（bnb 状态按 preserve_format 分配，LoRA 权重连续）。

    输入：torch 优化器或 accelerate 的 AcceleratedOptimizer（只读 .state）。
    输出：本次修复的元素数；非 bnb 8-bit 状态返回 0。
    副作用：原地修改 bnb state2 的 uint8 码与（可能的）嵌套量化状态。
    """
    state = getattr(optimizer, "state", None)
    if not state:
        return 0
    block_size = 256
    map_cache = {}
    repaired_total = 0
    for entry in state.values():
        if not isinstance(entry, dict):
            continue
        packed = entry.get("__bnb_optimizer_quant_state__")
        candidate = packed if isinstance(packed, dict) else entry
        state1 = candidate.get("state1")
        state2 = candidate.get("state2")
        absmax1 = candidate.get("absmax1")
        absmax2 = candidate.get("absmax2")
        qmap1 = candidate.get("qmap1")
        qmap2 = candidate.get("qmap2")
        if not (torch.is_tensor(state1) and torch.is_tensor(state2) and torch.is_tensor(absmax1) and torch.is_tensor(absmax2)):
            continue
        if state1.dtype != torch.uint8 or state2.dtype != torch.uint8:
            continue
        if not torch.is_tensor(qmap1) or absmax1.ndim != 1 or absmax2.ndim != 1:
            continue
        if absmax2.numel() != absmax1.numel():
            continue
        if not (state1.is_contiguous() and state2.is_contiguous()):
            continue
        map_key = ("state1", qmap1.device, qmap1.data_ptr())
        zero_code = map_cache.get(map_key)
        if zero_code is None:
            zero_positions = (qmap1 == 0).nonzero()
            zero_code = int(zero_positions[0].item()) if zero_positions.numel() else -1
            map_cache[map_key] = zero_code
        if zero_code < 0:
            continue
        # udynamic 码表：state2 初始化为 0，只有 qmap2[0]==0 时它才表示零方差；
        # 写 code 1 前必须确认 qmap2[1] 是最小正量子，否则可能解码成负值。
        if not torch.is_tensor(qmap2) or qmap2.numel() < 2:
            continue
        qmap2_key = ("state2", qmap2.device, qmap2.data_ptr())
        valid_qmap2 = map_cache.get(qmap2_key)
        if valid_qmap2 is None:
            valid_qmap2 = float(qmap2[0]) == 0.0 and float(qmap2[1]) > 0.0
            map_cache[qmap2_key] = valid_qmap2
        if not valid_qmap2:
            continue
        flat1 = state1.reshape(-1)
        flat2 = state2.reshape(-1)
        total = flat1.numel()
        if flat2.numel() != total:
            continue
        blocks = (total + block_size - 1) // block_size
        if blocks != absmax1.numel():
            continue
        main = (total // block_size) * block_size
        entry_counts = None
        for start in range(0, main, BNB_REPAIR_CHUNK_BLOCKS * block_size):
            end = min(start + BNB_REPAIR_CHUNK_BLOCKS * block_size, main)
            block_start = start // block_size
            block_end = end // block_size
            view1 = flat1[start:end].view(-1, block_size)
            view2 = flat2[start:end].view(-1, block_size)
            block_absmax1 = absmax1[block_start:block_end]
            block_absmax2 = absmax2[block_start:block_end]
            if block_absmax1.device != state2.device:
                # 分页状态：state 在 CPU、absmax 在 GPU；每个分块 16384 个
                # float（约 64 KiB），搬到状态设备再比较，避免跨设备原地运算。
                block_absmax1 = block_absmax1.to(state2.device)
            if block_absmax2.device != state2.device:
                block_absmax2 = block_absmax2.to(state2.device)
            block_absmax1 = block_absmax1.view(-1, 1)
            block_absmax2 = block_absmax2.view(-1, 1)
            mask = (view2 == 0) & (view1 != zero_code)
            # absmax 为 0 的块解码后仍为 0，写最小量子不会产生方差。
            mask &= block_absmax1 != 0
            mask &= block_absmax2 != 0
            view2[mask] = 1
            count = mask.sum()
            entry_counts = count if entry_counts is None else entry_counts + count
        if main < total:
            tail_block = main // block_size
            if float(absmax1[tail_block]) != 0.0 and float(absmax2[tail_block]) != 0.0:
                tail1 = flat1[main:]
                tail2 = flat2[main:]
                mask = (tail2 == 0) & (tail1 != zero_code)
                tail2[mask] = 1
                count = mask.sum()
                entry_counts = count if entry_counts is None else entry_counts + count
        if entry_counts is not None:
            # 每个参数状态只做一次 .item()，避免跨设备累加与逐块同步。
            repaired_total += int(entry_counts.item())
    return repaired_total


def build_muon_param_groups(params, learning_rate: float, weight_decay: float):
    """把参数拆成 Muon 矩阵组与 AdamW 兜底组。

    pytorch_optimizer 的 Muon 要求每个参数组显式带 use_muon：True 走
    Newton-Schulz 正交化，False 走内部 AdamW 分支。这里按二维性路由，
    1D bias/norm 与高维卷积核交给 AdamW，不把非矩阵参数展平后正交化。
    每个组都写入 lr/weight_decay，避免落到 Muon 的 adamw_lr 默认值。
    输入：参数列表（Tensor 或 param-group dict）→ 新参数组列表。
    """
    entries = list(params)
    if entries and isinstance(entries[0], dict):
        groups = []
        for entry in entries:
            base = dict(entry)
            matrix = []
            other = []
            for parameter in base.pop("params"):
                (matrix if getattr(parameter, "ndim", 0) == 2 else other).append(parameter)
            base.setdefault("lr", learning_rate)
            base.setdefault("weight_decay", weight_decay)
            if matrix:
                groups.append({**base, "params": matrix, "use_muon": True})
            if other:
                groups.append({**base, "params": other, "use_muon": False})
        return groups
    matrix = []
    other = []
    for parameter in entries:
        (matrix if getattr(parameter, "ndim", 0) == 2 else other).append(parameter)
    groups = []
    if matrix:
        groups.append({"params": matrix, "lr": learning_rate, "weight_decay": weight_decay, "use_muon": True})
    if other:
        groups.append({"params": other, "lr": learning_rate, "weight_decay": weight_decay, "use_muon": False})
    return groups


def create_optimizer(params, config: dict):
    """根据配置创建优化器。

    config 来自 TOML 的 [optimizer] 段:
        type = "AdamW8bit"
        learning_rate = 1e-4
    """
    opt_type = config.get("type", "AdamW").lower()
    lr = float(config.get("learning_rate", "1e-4"))
    weight_decay = float(config.get("weight_decay", 0.01))

    if opt_type == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    if opt_type == "adamw8bit":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
        except Exception as e:
            print(f"[WARN] bitsandbytes AdamW8bit 不可用 ({e})，回退到 AdamW")
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    if opt_type in ("adamw4bit", "adamw_4bit"):
        try:
            from torchao.optim import AdamW4bit

            print("[INFO] AdamW4bit: 首次 step 会触发 torch.compile 编译，可能耗时 1-2 分钟")
            return AdamW4bit(params, lr=lr, weight_decay=weight_decay)
        except Exception as e:
            print(f"[WARN] torchao AdamW4bit 不可用 ({e})，回退到 AdamW8bit/AdamW")
            try:
                import bitsandbytes as bnb

                return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
            except Exception:
                return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    if opt_type in ("pagedadamw8bit", "paged_adamw8bit"):
        try:
            import bitsandbytes as bnb

            kwargs = {"lr": lr, "weight_decay": weight_decay, "min_8bit_size": PAGED_ADAMW_STABLE_MIN_8BIT_SIZE}
            # bitsandbytes 0.50 起移除了 block_wise 参数（默认按块更新）；
            # 旧版本仍需要显式打开，否则大张量会被整块量化。
            try:
                print(f"[INFO] PagedAdamW8bit 稳定参数: min_8bit_size={PAGED_ADAMW_STABLE_MIN_8BIT_SIZE}, block_wise=True")
                return bnb.optim.PagedAdamW8bit(params, block_wise=True, **kwargs)
            except TypeError:
                print(f"[INFO] PagedAdamW8bit 稳定参数: min_8bit_size={PAGED_ADAMW_STABLE_MIN_8BIT_SIZE}（当前 bitsandbytes 无 block_wise）")
                return bnb.optim.PagedAdamW8bit(params, **kwargs)
        except Exception as e:
            print(f"[WARN] PagedAdamW8bit 不可用 ({e})，回退到 AdamW8bit/AdamW")
            try:
                import bitsandbytes as bnb

                return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay)
            except Exception:
                return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    if opt_type == "lion":
        try:
            import bitsandbytes as bnb

            if hasattr(bnb.optim, "Lion"):
                return bnb.optim.Lion(params, lr=lr, weight_decay=weight_decay)
        except Exception as exc:
            print(f"[WARN] bitsandbytes Lion 不可用 ({exc})，尝试回退到 lion_pytorch")
        try:
            from lion_pytorch import Lion

            return Lion(params, lr=lr, weight_decay=weight_decay)
        except Exception as e:
            print(f"[WARN] Lion 不可用 ({e})，回退到 AdamW")
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    if opt_type == "lion8bit":
        try:
            import bitsandbytes as bnb

            return bnb.optim.Lion8bit(params, lr=lr, weight_decay=weight_decay)
        except Exception as e:
            print(f"[WARN] Lion8bit 不可用 ({e})，回退到 Lion/AdamW")
            try:
                from lion_pytorch import Lion

                return Lion(params, lr=lr, weight_decay=weight_decay)
            except Exception:
                return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    if opt_type in ("pagedlion8bit", "paged_lion8bit"):
        try:
            import bitsandbytes as bnb

            return bnb.optim.PagedLion8bit(params, lr=lr, weight_decay=weight_decay)
        except Exception as e:
            print(f"[WARN] PagedLion8bit 不可用 ({e})，回退到 Lion8bit/Lion/AdamW")
            try:
                import bitsandbytes as bnb

                return bnb.optim.Lion8bit(params, lr=lr, weight_decay=weight_decay)
            except Exception:
                try:
                    from lion_pytorch import Lion

                    return Lion(params, lr=lr, weight_decay=weight_decay)
                except Exception:
                    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    if opt_type == "adafactor":
        try:
            from transformers.optimization import Adafactor

            return Adafactor(params, lr=lr, scale_parameter=False, relative_step=False, warmup_init=False, weight_decay=weight_decay)
        except Exception as e:
            print(f"[WARN] transformers Adafactor 不可用 ({e})，回退到 AdamW")
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    if opt_type == "muon":
        try:
            from pytorch_optimizer import Muon
        except Exception as e:
            raise RuntimeError("Muon 优化器不可用，请修复 pytorch-optimizer 依赖后重新启动训练") from e
        groups = build_muon_param_groups(params, lr, weight_decay)
        matrix_groups = sum(1 for group in groups if group["use_muon"])
        print(f"[INFO] Muon 参数组: 矩阵 {matrix_groups}, AdamW 兜底 {len(groups) - matrix_groups}, lr={lr}, weight_decay={weight_decay}")
        try:
            from lib.batched_muon import BatchedMuon
        except ImportError:
            BatchedMuon = Muon
        try:
            return BatchedMuon(groups, lr=lr, weight_decay=weight_decay)
        except Exception as e:
            raise RuntimeError(f"Muon 构造失败: {e}") from e

    if opt_type == "came":
        try:
            from pytorch_optimizer import CAME

            # CAME's beta3=0.9999 default amplifies the first update by about 10x.
            # LoRA up matrices start at zero, so use a faster confidence EMA to keep
            # the first effective update close to the configured learning rate.
            betas = (0.9, 0.999, 0.99)
            print(f"[INFO] CAME LoRA 稳定参数: betas={betas}")
            return CAME(params, lr=lr, betas=betas, weight_decay=weight_decay)
        except Exception as e:
            print(f"[WARN] pytorch-optimizer CAME 不可用 ({e})，回退到 AdamW")
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    if opt_type == "prodigy":
        try:
            from prodigyopt import Prodigy

            return Prodigy(params, lr=lr, weight_decay=weight_decay, decouple=True, use_bias_correction=True)
        except Exception as e:
            raise RuntimeError("Prodigy 优化器不可用，请修复 prodigyopt 依赖后重新启动训练") from e

    if opt_type in ("dadaptation", "dadaptadam"):
        try:
            from dadaptation import DAdaptAdam

            return DAdaptAdam(params, lr=lr, weight_decay=weight_decay, decouple=True)
        except Exception as e:
            raise RuntimeError("DAdaptAdam 优化器不可用，请修复 dadaptation 依赖后重新启动训练") from e

    if opt_type in ("dadapt_lion", "dadaptlion"):
        try:
            from dadaptation import DAdaptLion

            return DAdaptLion(params, lr=lr, weight_decay=weight_decay)
        except Exception as e:
            raise RuntimeError("DAdaptLion 优化器不可用，请修复 dadaptation 依赖后重新启动训练") from e

    if opt_type in ("prodigyplus", "prodigy_plus"):
        try:
            from prodigyplus import ProdigyPlusScheduleFree

            return ProdigyPlusScheduleFree(params, lr=lr, weight_decay=weight_decay)
        except Exception as e:
            raise RuntimeError("ProdigyPlus 优化器不可用，请修复 prodigy-plus-schedule-free 依赖后重新启动训练") from e

    raise ValueError(f"未知优化器 '{opt_type}'，请重新选择优化器")


def create_scheduler(optimizer, config: dict, num_training_steps: int, warmup_steps: int = 0):
    """根据配置创建 LR scheduler。

    config 来自 TOML 的 [lr_scheduler] 段:
        type = "cosine"
    """
    sched_type = config.get("type", "cosine").lower()
    if callable(getattr(optimizer, "train", None)) and callable(getattr(optimizer, "eval", None)):
        if sched_type != "constant":
            print(f"[WARN] Schedule-free 优化器不使用外部 {sched_type} scheduler，已改为 constant")
        sched_type = "constant"
    num_cycles = float(config.get("num_cycles", 1) or 1)
    power = float(config.get("power", 1))
    min_lr_ratio = float(config.get("min_lr_ratio", 0) or 0)
    decay_steps = int(config.get("decay_steps", 0) or 0)

    if sched_type == "constant":
        return LambdaLR(optimizer, lambda _: 1.0)

    if sched_type == "constant_with_warmup":

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            return 1.0

        return LambdaLR(optimizer, lr_lambda)

    if sched_type == "linear":

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            return max(0.0, (num_training_steps - step) / max(1, num_training_steps - warmup_steps))

        return LambdaLR(optimizer, lr_lambda)

    if sched_type == "polynomial":

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            if step >= num_training_steps:
                return 0.0
            progress = (step - warmup_steps) / max(1, num_training_steps - warmup_steps)
            return max(0.0, (1.0 - progress) ** power)

        return LambdaLR(optimizer, lr_lambda)

    if sched_type == "cosine_with_restarts":
        # Continuous cosine restarts (matches diffusers, not HF's hard restart with annealing)
        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            if step >= num_training_steps:
                return min_lr_ratio
            progress = (step - warmup_steps) / max(1, num_training_steps - warmup_steps)
            factor = 0.5 * (1.0 + math.cos(math.pi * ((num_cycles * progress) % 1.0)))
            return min_lr_ratio + (1.0 - min_lr_ratio) * factor

        return LambdaLR(optimizer, lr_lambda)

    if sched_type == "one_cycle":
        # 与 PyTorch 两阶段 OneCycleLR 对齐；保留 LambdaLR 状态结构，兼容原生续训。
        pct_start = max(0.0, min(1.0, float(config.get("pct_start", 0.3))))
        div_factor = max(1.0, float(config.get("div_factor", 25) or 25))
        final_div_factor = max(1.0, float(config.get("final_div_factor", 10000) or 10000))
        anneal_strategy = str(config.get("anneal_strategy", "cos") or "cos").lower()
        start_mult = 1.0 / div_factor
        end_mult = start_mult / final_div_factor
        last_step = max(0, num_training_steps - 1)
        rise_end = min(pct_start * num_training_steps - 1, last_step - 1)

        def anneal(start, end, progress):
            if anneal_strategy == "linear":
                return start + (end - start) * progress
            return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress))

        def lr_lambda(step):
            if step >= last_step:
                return end_mult
            if rise_end > 0 and step <= rise_end:
                return anneal(start_mult, 1.0, step / rise_end)
            return anneal(1.0, end_mult, (step - rise_end) / max(1.0, last_step - rise_end))

        return LambdaLR(optimizer, lr_lambda)

    if sched_type == "cosine_with_min_lr":

        def lr_lambda(step):
            if step < warmup_steps:
                return step / max(1, warmup_steps)
            if step >= num_training_steps:
                return min_lr_ratio
            progress = (step - warmup_steps) / max(1, num_training_steps - warmup_steps)
            factor = 0.5 * (1.0 + math.cos(math.pi * num_cycles * progress))
            factor = factor * (1 - min_lr_ratio) + min_lr_ratio
            return max(0.0, factor)

        return LambdaLR(optimizer, lr_lambda)

    if sched_type == "cosine_warmup_with_min_lr":
        # transformers 语义：warmup 从 warmup_lr_rate×lr 线性升到 lr，再余弦退火到 min_lr_ratio×lr
        warmup_lr_rate = float(config.get("warmup_lr_rate", 0) or 0)

        def lr_lambda(step):
            if step < warmup_steps:
                if warmup_steps <= 0:
                    return 1.0
                return warmup_lr_rate + (1.0 - warmup_lr_rate) * (step / warmup_steps)
            if step >= num_training_steps:
                return min_lr_ratio
            progress = (step - warmup_steps) / max(1, num_training_steps - warmup_steps)
            factor = 0.5 * (1.0 + math.cos(math.pi * num_cycles * progress))
            factor = factor * (1 - min_lr_ratio) + min_lr_ratio
            return max(0.0, factor)

        return LambdaLR(optimizer, lr_lambda)

    if sched_type == "inverse_sqrt":
        # timescale 控制衰减速度；未配置时保持 warmup_steps/10000 的旧行为
        timescale = float(config.get("timescale", 0) or 0)
        if timescale <= 0:
            timescale = warmup_steps if warmup_steps > 0 else 10000

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            # Standard inverse sqrt decay: lr_mult = sqrt(timescale / step)
            return math.sqrt(timescale / max(1, step))

        return LambdaLR(optimizer, lr_lambda)

    if sched_type == "warmup_stable_decay":
        if decay_steps <= 0:
            decay_steps = max(1, num_training_steps // 10)  # 默认总步数的 10%
        num_stable_steps = max(0, num_training_steps - warmup_steps - decay_steps)

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            if step < warmup_steps + num_stable_steps:
                return 1.0
            if step >= num_training_steps:
                return min_lr_ratio
            decay_progress = float(step - warmup_steps - num_stable_steps) / float(max(1, decay_steps))
            factor = 0.5 * (1.0 + math.cos(math.pi * num_cycles * decay_progress))
            return max(0.0, factor * (1.0 - min_lr_ratio) + min_lr_ratio)

        return LambdaLR(optimizer, lr_lambda)

    if sched_type == "piecewise_constant":
        # Diffusers get_piecewise_constant_schedule 语义：
        # "1:10,0.1:20,0.01:30,0.005" → 前 10 步 ×1.0，10-20 步 ×0.1，20-30 步 ×0.01，
        # 超过最后一个 milestone 后用尾部纯 factor（×0.005）。
        # rule_func 返回第一个满足 step < milestone 的 factor；全部不满足 → 尾部默认。
        rules_dict = {}
        last_lr_multiple = 1.0
        rule_parts = [p.strip() for p in str(config.get("step_rules", "") or "").split(",") if p.strip()]
        if not rule_parts:
            print("[WARN] piecewise_constant 缺少合法 step_rules，使用恒定 LR")
        else:
            for rule_str in rule_parts[:-1]:
                if ":" not in rule_str:
                    continue
                try:
                    value_str, steps_str = rule_str.split(":")
                    rules_dict[int(steps_str)] = float(value_str)
                except ValueError:
                    continue
            try:
                last_lr_multiple = float(rule_parts[-1])
            except ValueError:
                last_lr_multiple = 1.0

        def lr_lambda(step):
            for milestone in sorted(rules_dict.keys()):
                if step < milestone:
                    return rules_dict[milestone]
            return last_lr_multiple

        return LambdaLR(optimizer, lr_lambda)

    if sched_type in ("reduce_lr_on_plateau", "reduce_on_plateau"):
        # Plateau：loss 停滞 patience 步后按 factor 降 LR。与 LambdaLR 不同，
        # 需要训练循环每步传入 loss——用 step_scheduler() 驱动，不能裸调 scheduler.step()
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(config.get("plateau_factor", 0.1) or 0.1),
            patience=int(config.get("plateau_patience", 10)),
            threshold=float(config.get("plateau_threshold", 1e-4)),
            cooldown=int(config.get("plateau_cooldown", 0) or 0),
            min_lr=[float(group["lr"]) * min_lr_ratio for group in optimizer.param_groups],
        )

    # cosine (默认，未知类型也回退到此)
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        if step >= num_training_steps:
            return min_lr_ratio
        progress = (step - warmup_steps) / max(1, num_training_steps - warmup_steps)
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * factor

    if sched_type not in ("cosine",):
        print(f"[WARN] 未知 scheduler '{sched_type}'，回退到 cosine")
    return LambdaLR(optimizer, lr_lambda)


def step_scheduler(scheduler, loss=None):
    """驱动 LR scheduler 前进一步。

    ReduceLROnPlateau 必须接收当前 loss；其他 LambdaLR 系忽略 loss。
    Accelerate 的 prepare 会包一层 AcceleratedScheduler（.scheduler 指向原对象），
    这里先解包再按类型分派，避免 isinstance 判断落空。
    """
    base = getattr(scheduler, "scheduler", scheduler)
    if isinstance(base, torch.optim.lr_scheduler.ReduceLROnPlateau):
        base.step(loss)
    else:
        base.step()
