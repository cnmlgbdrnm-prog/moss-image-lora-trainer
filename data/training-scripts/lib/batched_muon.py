"""Muon 批量正交化步进 — 与 pytorch_optimizer.Muon 数学等价的 CUDA 快速路径。

职责：按参数形状分组，把同形状 LoRA 权重的动量更新堆叠成 batched 矩阵，
      用 batched bfloat16 Newton-Schulz 一次完成正交化，并以 foreach 完成权重
      衰减、动量和参数写回；非 CUDA、混合精度或非矩阵组回退父类逐步实现。
输入输出：继承 pytorch_optimizer.Muon，接收相同 param_groups / state；
          step() 原地更新参数并返回 closure 的 loss。
依赖：torch；pytorch_optimizer（Muon 与 Newton-Schulz 系数表）。
副作用：修改参数、动量缓冲与梯度（与父类一致）；不改变超参数语义与状态键。
"""

from __future__ import annotations

import math

import torch
from pytorch_optimizer import Muon
from pytorch_optimizer.optimizer.shampoo_utils import get_newton_schulz_weights

# 每批参与 Newton-Schulz 的最大元素数：约 16 MiB bf16 输入，控制峰值显存。
_MUON_CHUNK_ELEMENTS = 8_000_000


def _batched_newton_schulz(x: torch.Tensor, coeff_sequence: list[tuple[float, float, float]]) -> torch.Tensor:
    """对 [B, M, N] 的 bf16 矩阵批量执行与 Muon 相同的 quintic Newton-Schulz。"""
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    x = x.contiguous()
    stable_norm = x.norm(2, dim=(-2, -1), keepdim=True).clamp_min(1e-7)
    x = x / stable_norm
    a = torch.empty((*x.shape[:-1], x.size(-2)), device=x.device, dtype=x.dtype)
    b = torch.empty_like(a)
    c = torch.empty_like(x)
    for w0, w1, w2 in coeff_sequence:
        torch.baddbmm(a, x, x.mT, beta=0.0, alpha=1.0, out=a)
        torch.baddbmm(a, a, a, beta=w1, alpha=w2, out=b)
        torch.baddbmm(x, b, x, beta=w0, alpha=1.0, out=c)
        x, c = c, x
    return x.mT if transpose else x


def _adjusted_lr(base_lr: float, shape: tuple[int, ...], use_adjusted_lr: bool) -> float:
    """复刻 pytorch_optimizer Muon 的 get_adjusted_lr。"""
    output_shape = float(shape[0])
    input_shape = float(math.prod(shape[1:]))
    ratio = math.pow(max(1.0, output_shape / input_shape), 0.5) if use_adjusted_lr else 0.2 * math.sqrt(max(output_shape, input_shape))
    return base_lr * ratio


class BatchedMuon(Muon):
    """Muon 的批量 fast path：同形状参数合并 Newton-Schulz，减少小 kernel 启动数。"""

    @torch.no_grad()
    def step(self, closure=None):
        if not self._can_use_batched_path():
            return super().step(closure)
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            self.init_group(group)
            group["step"] += 1
            params = [p for p in group["params"] if p.grad is not None]
            if not params:
                continue
            grads = [p.grad for p in params]
            if self.maximize:
                torch._foreach_neg_(grads)
            self._apply_weight_decay(params, grads, group)
            if group["use_muon"]:
                self._apply_muon_update(params, grads, group)
            else:
                self._apply_adamw_update(params, grads, group)
        return loss

    def _can_use_batched_path(self) -> bool:
        """仅堆叠 CUDA 上同 dtype 的参数/梯度；其它设备或混合精度回退父类逐参数实现。"""
        seen_device = None
        seen_dtype = None
        for group in self.param_groups:
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                if parameter.device.type != "cuda" or grad.device != parameter.device:
                    return False
                if grad.dtype != parameter.dtype:
                    return False
                if seen_device is None:
                    seen_device = parameter.device
                    seen_dtype = parameter.dtype
                elif parameter.device != seen_device or parameter.dtype != seen_dtype:
                    return False
        return seen_device is not None

    @staticmethod
    def _apply_weight_decay(params: list[torch.Tensor], grads: list[torch.Tensor], group: dict) -> None:
        weight_decay = group["weight_decay"]
        if group["weight_decouple"]:
            factor = 1.0 - weight_decay * group["lr"]
            if factor != 1.0:
                torch._foreach_mul_(params, factor)
        elif weight_decay > 0.0:
            torch._foreach_add_(grads, params, alpha=weight_decay)

    def _apply_adamw_update(self, params: list[torch.Tensor], grads: list[torch.Tensor], group: dict) -> None:
        # 非 Muon 组通常是少量 1D 参数；逐参数复刻父类 AdamW 分支。
        beta1, beta2 = group["betas"]
        bias_correction1 = 1.0 - math.pow(beta1, group["step"])
        bias_correction2_sq = math.sqrt(1.0 - math.pow(beta2, group["step"]))
        for parameter, grad in zip(params, grads, strict=True):
            state = self.state[parameter]
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            exp_avg.lerp_(grad, weight=1.0 - beta1)
            exp_avg_sq.lerp_(grad.square(), weight=1.0 - beta2)
            de_nom = exp_avg_sq.sqrt().add_(group["eps"]).div_(bias_correction2_sq)
            parameter.addcdiv_(exp_avg / bias_correction1, de_nom, value=-group["lr"])

    def _apply_muon_update(self, params: list[torch.Tensor], grads: list[torch.Tensor], group: dict) -> None:
        buffers = [self.state[p]["momentum_buffer"] for p in params]
        momentum = group["momentum"]
        torch._foreach_lerp_(buffers, grads, 1.0 - momentum)
        if group["nesterov"]:
            torch._foreach_lerp_(grads, buffers, momentum)
            updates = grads
        else:
            updates = buffers
        weight_schedule = get_newton_schulz_weights(group["ns_coeffs"])
        num_steps = group["ns_steps"]
        coeff_sequence = [weight_schedule[min(index, len(weight_schedule) - 1)] for index in range(num_steps)]
        by_shape: dict[tuple[int, ...], list[int]] = {}
        for index, parameter in enumerate(params):
            by_shape.setdefault(tuple(parameter.shape), []).append(index)
        for shape, indices in by_shape.items():
            base_lr = group["lr"]
            use_adjusted_lr = group["use_adjusted_lr"]
            alpha = -_adjusted_lr(base_lr, shape, use_adjusted_lr)
            chunk: list[int] = []
            chunk_elements = 0
            for index in indices:
                normalized = updates[index].reshape(shape[0], -1) if len(shape) > 2 else updates[index]
                chunk.append(index)
                chunk_elements += normalized.numel()
                if chunk_elements >= _MUON_CHUNK_ELEMENTS:
                    self._flush_muon_chunk(params, updates, chunk, shape, alpha, coeff_sequence)
                    chunk = []
                    chunk_elements = 0
            if chunk:
                self._flush_muon_chunk(params, updates, chunk, shape, alpha, coeff_sequence)

    @staticmethod
    def _flush_muon_chunk(
        params: list[torch.Tensor],
        updates: list[torch.Tensor],
        chunk: list[int],
        shape: tuple[int, ...],
        alpha: float,
        coeff_sequence: list[tuple[float, float, float]],
    ) -> None:
        matrices = [updates[index].reshape(shape[0], -1) if len(shape) > 2 else updates[index] for index in chunk]
        # 预分配 bf16 输出并批量拷贝，避免逐张量 cast 后再 stack 的临时拷贝与新分配。
        stacked = torch.empty((len(matrices), matrices[0].size(0), matrices[0].size(1)), device=matrices[0].device, dtype=torch.bfloat16)
        torch._foreach_copy_(list(stacked.unbind(0)), matrices)
        orthogonalized = _batched_newton_schulz(stacked, coeff_sequence)
        updated = [orthogonalized[offset].reshape(shape) for offset in range(len(chunk))]
        torch._foreach_add_([params[index] for index in chunk], updated, alpha=alpha)
