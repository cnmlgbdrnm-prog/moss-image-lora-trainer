# 06 动态 Clean-end 噪声调度设计

实现：`data/training-scripts/lib/moss_sigma_schedule.py`；接线：`moss_train_network.py` 训练循环；测试：`tests/python/test_moss_sigma_schedule.py`。

## 1. 目标与边界

MOSS 原生 sigma 分布（截断 logit-normal + 1% uniform）偏向高噪声，低噪声精修区占比低。Clean-end 调度在不改变原生高噪声主干的前提下，按训练进度把 `P(σ ≤ 0.5)` 从原生约 0.1118 提升到用户设定的目标占比，用于细节精修。

自动模式默认按 epoch 循环（每 2 个 epoch 一轮），让早停或未跑满 20 epoch 的训练也能在前几轮经历完整“结构 → 精修 → 冷却”周期；`moss_clean_end_cycle_epochs=0` 保留旧的单次四段曲线用于 A/B 对照。

本文档只覆盖训练端噪声调度；上一级 Electron UI/TOML 构建器不在独立源码包内，但配置键与取值约束一致（UI 提供循环周期输入，默认 2，可调 0–100）。

## 2. 基础 sigma 采样（`sample_moss_sigmas`）

### 原生分布

```text
z ~ N(0,1) 截断在 z_max = (logit(cutoff) + mu) / s
σ = sigmoid(s * z - mu) / cutoff
mu = -1.09, s = 0.95, cutoff = 0.95
```

- 默认中位数 `σ ≈ 0.79`；1% 样本在最外层替换为 `U(0,1)`；最终 `clamp(1e-6, 1.0)`。
- 注意 `mu` 前的负号：把 `-mu` 写成 `+mu` 会把分布翻到低噪声端。
- 纯截断 logit-normal 的 `P(σ ≤ 0.5) ≈ 0.1079`（`MOSS_NATIVE_CLEAN_END_SHARE`）；叠加 1% uniform 后约 `0.1118`。
- 向后兼容：`clean_end_share=None` 时随机数抽取顺序严格保持 `[quantile, uniform_mask, uniform]`，结果与旧实现逐元素一致。

### Clean-end 混合（`clean_end_share` 非 None）

当 `share > 0.1079` 时：

```text
q = clamp((share - 0.1079) / (1 - 0.1079), 0, 1)
clean 分量：Kumaraswamy(a=1.8, b=1.4) 映射到 [0.02, 0.50]
    u ~ U(0,1)
    x = (1 - (1-u)^(1/1.4))^(1/1.8)
    σ_clean = 0.02 + 0.48 * x
mix_mask ~ U(0,1) < q
σ = where(mix_mask, σ_clean, σ_native)
最外层统一叠加一次 1% uniform 并 clamp
```

- 闭式实现只用 `torch.rand(..., generator=...)`（`torch.distributions.Beta` 不接受 generator），CPU/CUDA 一致且可复现。
- 示例：`share=0.12 → q≈1.36%`；`0.38 → q≈30.5%`；`0.48 → q≈41.7%`。
- 低噪声分量峰值约 `σ≈0.356`、均值约 `0.296`；下界 0.02 避开几乎无噪声的尖锐区。
- 实际 `P(σ≤0.5) ≈ 0.99*share + 0.005`（如 0.38 → 0.3812）。
- `clean_end_share` 非有限 → `ValueError`；`batch_size <= 0` → `ValueError`。

## 3. 进度定义

- `total_steps = max_train_steps if >0 else mini_batches_total // gradient_accumulation_steps`
- `global_step` 仅在 `accelerator.sync_gradients` 后自增；**单步调度使用自增前的 `global_step`**，首步 `p=0.0`。
- `p = clamp(global_step / max(1, total_steps), 0, 1)`（全局进度，用于日志与旧曲线）。
- 同一梯度累积组内所有 micro-batch 复用同一个目标（训练入口用 `last_schedule_step` 缓存，`bias` 只在下一个更新步生效）。
- stage 切换点对齐总看图量：`total_steps` 与 `effective_batch = batch_size * grad_accum * num_processes` 成反比，因此阶段边界对应的 image exposures 不随 bs/ga 改变（仅有整除导致的 ±1 步误差）。

### 循环进度（`cycle_epochs > 0`）

```text
cycle_steps = max(1, round(total_steps * cycle_epochs / max_epochs))
local_step  = global_step % cycle_steps
p_local     = clamp(local_step / cycle_steps, 0, 1)
```

- `max_epochs` 来自训练入口的 `max_train_epochs`（仅给步数时由 `resolve_max_epochs` 展开）；直接调用且未传 `max_epochs` 时退化为整段训练一轮，便于单测。
- 默认 `cycle_epochs=2`：20 epoch / 2499 步时单轮约 250 步，约 10 轮；每轮结构 25 步、抬升 ~37 步、精修 ~138 步、冷却 50 步。
- 循环进度只依赖 `global_step`、`total_steps`、`max_epochs` 与 `cycle_epochs`，不引入额外状态，续训可无缝接着当前轮内阶段。

## 4. 主曲线（`resolve_moss_clean_end_share`）

### 循环模式（默认 `cycle_epochs > 0`）

| 阶段 | 轮内进度 `p_local` | 基础目标 `r_base(p_local)` |
|---|---|---|
| 结构期（structure） | `[0, 0.10)` | `r_min`（默认 0.12） |
| 抬升期（ramp） | `[0.10, 0.25)` | 余弦 `r_min → r_max` |
| 精修主期（detail） | `[0.25, 0.80)` | `r_max`（默认 0.38） |
| 冷却期（cooldown） | `[0.80, 1.0]` | 余弦 `r_max → r_min` |

- 冷却终点回到 `r_min`，与下一轮结构期无缝衔接；阶段比例为固定 10% / 15% / 55% / 20%，不区分长短训。
- 余弦插值：`u = clamp((p_local-p0)/(p1-p0), 0, 1)`，`r = r0 + (r1-r0)*(1-cos(pi*u))/2`；边界退化时返回 `r1`。

### 旧单次曲线（`cycle_epochs = 0`，A/B 对照）

常规 `total_steps >= 200`：

| 阶段 | 全局进度 p | 基础目标 `r_base(p)` |
|---|---|---|
| warmup 结构期 | `[0, 0.30)` | `r_min`（默认 0.12） |
| ramp 抬升期 | `[0.30, 0.55)` | 余弦 `r_min → r_max` |
| detail 精修主期 | `[0.55, 0.90)` | `r_max`（默认 0.38） |
| cooldown 收尾 | `[0.90, 1.0]` | 余弦 `r_max → r_cool` |

短训 `total_steps < 200`：`warmup_end=0.15`，`detail_start=0.35`，`detail_end=0.90`。

- `r_cool = clamp(0.28, r_min, r_max)`（配置区间可能把 0.28 夹到边界）。

## 5. 呼吸回拉（Breathe）

目的：避免精修期长期只看低噪声导致高噪声构图漂移。

- 启用条件：`moss_clean_end_breathe=true` 且当前阶段进度 `phase_p` 落在 `[detail_start, detail_end)` 且满足
  `total_steps >= 150` 或 `total_steps * effective_batch >= 1200`。
- 参数：
  - `window_steps`：循环模式为 `cycle_steps`，旧曲线为 `total_steps`
  - `period = max(20, int(window_steps * 0.15))`
  - `length = max(4, int(window_steps * 0.04))`
  - `r_breathe = clamp(0.15, r_min, r_max)`
  - `offset = window_offset_step - int(detail_start * window_steps)`（循环模式 `window_offset_step=local_step`，旧曲线为 `global_step`）
- 触发：`offset >= 0` 且 `offset % period >= period - length`。
- 触发时把 `base` 设为 `r_breathe`，返回 `breathe=True`。
- 注意 `detail_start * window_steps` 用浮点再截断取整，与阶段边界 `p < detail_start` 在极端步数可能相差 1 步，属可接受离散化。
- 循环模式下冷却期本身会回落到 `r_min`，breathe 仍保留为精修主期内的可选短回拉（UI 可关闭）。

## 6. `auto_adaptive` 闭环偏置

状态类 `MossAdaptiveCleanEndState`：

- 入桶样本：`sigma_tracker.record(sigmas, per_sample_loss)` 传入的是 `conditional_loss(...).mean(dim=1..)` 之后、乘 `weighting` **之前**的逐样本 loss；sigma 与 loss 任一非有限的样本直接丢弃。
- 分桶：`σ ≤ 0.5` → clean，否则 noisy。
- 翻滚窗口：两桶各自累计 `(sum, count)`；只有**两桶样本数都 >= 16** 时结算一次：
  - 首窗：仅写入 `prev_clean/prev_noisy` 基线，不调 bias。
  - 后续窗：
    - `rel_clean = (m_clean - prev_clean) / max(prev_clean, 1e-6)`
    - `rel_noisy = (m_noisy - prev_noisy) / max(prev_noisy, 1e-6)`
    - `rel_noisy > 0.05` → `bias -= 0.02`
    - 否则 `rel_clean - rel_noisy > 0.03` → `bias += 0.015`
    - 否则不变
  - 更新 `prev_*` 并清零两桶窗口，`settled_windows += 1`。
  - 每次调整后 `bias = clamp(bias, -0.08, +0.08)`。
- 日志 EMA：`ema_clean/ema_noisy` 按每个有限样本更新（`α=0.95`，首样本直接赋值）；只用于日志展示，不参与判据。非 adaptive 模式下 tracker 也有同公式的独立 EMA。
- 偏置生效范围：**只在当前模式的 ramp + detail 生效**；循环模式为 `p_local ∈ [0.10, 0.80)`，旧曲线为 `p ∈ [0.30, 0.90)`。结构期固定 `r_min`，cooldown 保持曲线本身，偏置不泄漏到这两段。
- 生效时 `target = clamp(base + bias, r_min, r_max)`；`base` 已含 breathe 回拉。因此 breathe 激活时会以回拉值叠加 bias 再夹取，而非固定 `r_breathe`。

## 7. 日志统计与格式

`MossCleanEndTracker.record`：

- `actual` 占比 = 窗口内 `σ ≤ 0.5` 的样本数 / 窗口内样本数，但**只统计 sigma 与 unweighted loss 均为有限的样本**；非有限样本既不计入分母也不计 clean，避免 NaN 样本把 actual 拉低。
- `reset_window()` 在每次打印日志后清零（EMA 与 adaptive 状态不清）。

日志触发：每 `max(50, total_steps // 10)` 个优化步 + 每个 epoch 结束。输出：

```text
[MOSS sigma] step=600/1000 epoch=1 p=0.600 mode=auto_progress target=0.380 actual=0.376 breathe=False bias=+0.000 L_clean=0.0412 L_noisy=0.0685
```

- 缺失或非有限的桶 loss 显示 `N/A`；`bias` 始终带符号三位小数。
- 训练入口开头打印 `[INFO] sigma schedule: mode=..., min=..., max=..., breathe=..., cycle_epochs=...`。

## 8. 配置解析（`parse_moss_sigma_schedule_config`）

读取 `[training]` 五个键：

| 键 | 默认 | 解析规则 |
|---|---|---|
| `moss_sigma_schedule` | `native` | 大小写/空白归一；只接受 `native`/`auto_progress`/`auto_adaptive`，非法值/非字符串告警回退 `native` |
| `moss_clean_end_min` | `0.12` | `None` 默认；bool/不可转 float/非有限告警回退默认；夹取 `[0.11, 0.48]` 并告警 |
| `moss_clean_end_max` | `0.38` | 同上 |
| `moss_clean_end_cycle_epochs` | `2` | 整数 `0..100`；`0` = 旧单次四段曲线，正整数 = 自动模式每 N 个 epoch 循环一轮；bool/非整数/非有限告警回退默认；越界夹取并告警 |
| `moss_clean_end_breathe` | `true` | bool 原样；字符串 `1/true/yes/on` / `0/false/no/off`；其余告警回退默认 |

- `clean_end_min > clean_end_max`：告警并互换。
- 返回 `MossSigmaScheduleConfig(mode, clean_end_min, clean_end_max, breathe_enabled, clean_end_cycle_epochs, warnings)`；入口逐条打印 warnings。
- `auto_progress` 与 `auto_adaptive` 都使用循环主曲线；`auto_adaptive` 只在此基础上叠加限幅 bias。

## 9. 随机流与续训语义

- 训练循环调用 `sample_moss_sigmas(bsz, device, clean_end_share=target)` 不显式传 generator，使用 PyTorch 全局 RNG；checkpoint sidecar 的 `random_state` 捕获/恢复 Python/NumPy/Torch/CUDA RNG（见 09）。
- `native` 与 `auto_progress` 续训可逐 bit 复现采样流；`auto_adaptive` 的 `adaptive_state` 与 tracker 不写入 checkpoint，续训从 `bias=0`、空窗口、空 EMA 重新开始，因此轨迹会与不中断训练略有差异。
- 续训扩大 `max_train_steps` 时 `p = global_step / total_steps` 会回落，与 cosine LR 行为一致；循环模式下单轮步数 `round(total_steps * cycle_epochs / max_epochs)` 也会随 `total_steps` 改变，因此阶段位置会按新总步数重算。日志同时打印 `step/total_steps` 与 `p` 便于判断。

## 10. 已知取舍与限制

- 循环比例 `10%/15%/55%/20%`、默认周期 2 epoch、`0.12/0.38`、Kumaraswamy 参数与 adaptive 阈值均为工程先验值；单测验证的是算法不变量（比例、阶段、周期、窗口、边界、丢弃非有限），**训练效果仍需 A/B 验证**：
  - 对照组 `native`、旧单次曲线（`cycle_epochs=0`）与循环 `auto_progress`（默认 2），固定数据/种子/LR/rank/batch/epoch；比较固定验证 prompt 的视觉结果与 `L_clean`/`L_noisy` 趋势（总 loss 会因分布变化漂移，不能直接比较）。
  - 循环周期过短（如 1 epoch）会让结构/冷却只占极少步数、低噪声精修频繁重置；过长则接近旧单次曲线，早停仍看不到精修。默认 2 epoch 是 20 epoch 训练下 10 轮全周期与早停覆盖之间的折中。
- `auto_adaptive` 在 bs=1 时凑满每桶 16 个样本约需 ~133 步，窗口均值方差大，3pp/5% 阈值可能被随机波动触发；应视为实验性，优先 `auto_progress`。
- 强制混合低噪声分量会放大极低噪声区概率（目标 0.38 时 `P(σ≤0.2)` 相对原生约提升一个数量级），过度训练可能偏锐/过拟合，靠 `r_max`、循环冷却与 breathe 缓解。

## 11. 测试覆盖（`tests/python/test_moss_sigma_schedule.py`）

- 采样：形状/范围/确定性、原生分布高噪声、纯 logit-normal 占比、Kumaraswamy 区间与统计、1% uniform 单次叠加、`None` 向后兼容、非法参数。
- 配置：默认值（含 `clean_end_cycle_epochs=2`）、非法模式/布尔回退、数值夹取、循环周期 0/正整数/字符串/非整数/越界夹取、非有限回退、`min > max` 互换、告警内容。
- 曲线：循环模式 10%/15%/55%/20% 分段、余弦中值、周期性（`step` 与 `step+cycle_steps` 相等）、自定义 min/max；旧曲线 `cycle_epochs=0` 常规/短训分段、余弦连续性、cooldown 夹取、`p` 边界。
- 单步/呼吸：启用门槛（步数或看图量）、循环内区间限制、单轮周期与长度、跨轮重复触发、`r_breathe` 夹取、bias 限幅、先加后夹、循环模式 bias 只在抬升/精修期生效。
- 自适应：两桶 >=16 才结算、首窗建基线、noisy 反弹降 bias、clean 进步慢升 bias、EMA 样本级更新、非有限样本丢弃。
- Tracker/日志：actual 只统计有限样本、窗口清零、缺失桶 `N/A`、格式字段。
- 训练入口集成：`tests/python/test_moss_train_network.py` 验证 `auto_progress` / `auto_adaptive` 在 `cycle_epochs=1` 时目标按步交替 `0.12/0.38`、`cycle_epochs=0` 回到旧曲线、日志打印 `cycle_epochs`、同一梯度累积组内目标恒定。
