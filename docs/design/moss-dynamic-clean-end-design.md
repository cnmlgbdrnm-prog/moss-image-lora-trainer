# 06 动态 Clean-end 噪声调度设计

实现：`data/training-scripts/lib/moss_sigma_schedule.py`；接线：`moss_train_network.py` 训练循环；测试：`tests/python/test_moss_sigma_schedule.py`。

## 1. 目标与边界

MOSS 原生 sigma 分布（截断 logit-normal + 1% uniform）偏向高噪声，低噪声精修区占比低。Clean-end 调度在不改变原生高噪声主干的前提下，按训练进度把 `P(σ ≤ 0.5)` 从原生约 0.1118 提升到用户设定的目标占比，用于中后期细节精修。

本文档只覆盖训练端噪声调度；上一级 Electron UI/TOML 构建器不在独立源码包内，但配置键与取值约束一致。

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
- `p = clamp(global_step / max(1, total_steps), 0, 1)`。
- 同一梯度累积组内所有 micro-batch 复用同一个目标（训练入口用 `last_schedule_step` 缓存，`bias` 只在下一个更新步生效）。
- stage 切换点对齐总看图量：`total_steps` 与 `effective_batch = batch_size * grad_accum * num_processes` 成反比，因此阶段边界对应的 image exposures 不随 bs/ga 改变（仅有整除导致的 ±1 步误差）。

## 4. 四段主曲线（`resolve_moss_clean_end_share`）

常规 `total_steps >= 200`：

| 阶段 | 进度区间 p | 基础目标 `r_base(p)` |
|---|---|---|
| warmup 结构期 | `[0, 0.30)` | `r_min`（默认 0.12） |
| ramp 抬升期 | `[0.30, 0.55)` | 余弦 `r_min → r_max` |
| detail 精修主期 | `[0.55, 0.90)` | `r_max`（默认 0.38） |
| cooldown 收尾 | `[0.90, 1.0]` | 余弦 `r_max → r_cool` |

短训 `total_steps < 200`：`warmup_end=0.15`，`detail_start=0.35`，`detail_end=0.90`。

- `r_cool = clamp(0.28, r_min, r_max)`（配置区间可能把 0.28 夹到边界）。
- 余弦插值：`u = clamp((p-p0)/(p1-p0), 0, 1)`，`r = r0 + (r1-r0)*(1-cos(pi*u))/2`；边界退化时返回 `r1`。

## 5. 呼吸回拉（Breathe）

目的：避免精修期长期只看低噪声导致高噪声构图漂移。

- 启用条件：`moss_clean_end_breathe=true` 且 `p ∈ [detail_start, detail_end)` 且满足
  `total_steps >= 150` 或 `total_steps * effective_batch >= 1200`。
- 参数：
  - `period = max(20, int(total_steps * 0.15))`
  - `length = max(4, int(total_steps * 0.04))`
  - `r_breathe = clamp(0.15, r_min, r_max)`
  - `offset = global_step - int(detail_start * total_steps)`
- 触发：`offset >= 0` 且 `offset % period >= period - length`。
- 触发时把 `base` 设为 `r_breathe`，返回 `breathe=True`。
- 注意 `detail_start * total_steps` 用浮点再截断取整，与阶段边界 `p < detail_start` 在极端步数可能相差 1 步，属可接受离散化。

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
- 偏置生效范围：**只在 `warmup_end <= p < detail_end`（ramp + detail）生效**；`warmup`（结构期）固定 `r_min`，`cooldown` 保持曲线本身，偏置不泄漏到这两段。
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
- 训练入口开头打印 `[INFO] sigma schedule: mode=..., min=..., max=..., breathe=...`。

## 8. 配置解析（`parse_moss_sigma_schedule_config`）

读取 `[training]` 四个键：

| 键 | 默认 | 解析规则 |
|---|---|---|
| `moss_sigma_schedule` | `native` | 大小写/空白归一；只接受 `native`/`auto_progress`/`auto_adaptive`，非法值/非字符串告警回退 `native` |
| `moss_clean_end_min` | `0.12` | `None` 默认；bool/不可转 float/非有限告警回退默认；夹取 `[0.11, 0.48]` 并告警 |
| `moss_clean_end_max` | `0.38` | 同上 |
| `moss_clean_end_breathe` | `true` | bool 原样；字符串 `1/true/yes/on` / `0/false/no/off`；其余告警回退默认 |

- `clean_end_min > clean_end_max`：告警并互换。
- 返回 `MossSigmaScheduleConfig(mode, clean_end_min, clean_end_max, breathe_enabled, warnings)`；入口逐条打印 warnings。

## 9. 随机流与续训语义

- 训练循环调用 `sample_moss_sigmas(bsz, device, clean_end_share=target)` 不显式传 generator，使用 PyTorch 全局 RNG；checkpoint sidecar 的 `random_state` 捕获/恢复 Python/NumPy/Torch/CUDA RNG（见 09）。
- `native` 与 `auto_progress` 续训可逐 bit 复现采样流；`auto_adaptive` 的 `adaptive_state` 与 tracker 不写入 checkpoint，续训从 `bias=0`、空窗口、空 EMA 重新开始，因此轨迹会与不中断训练略有差异。
- 续训扩大 `max_train_steps` 时 `p = global_step / total_steps` 会回落，与 cosine LR 行为一致；日志同时打印 `step/total_steps` 与 `p` 便于判断。

## 10. 已知取舍与限制

- `0.30/0.55/0.90`、`0.12/0.38`、Kumaraswamy 参数与 adaptive 阈值均为工程先验值；单测验证的是算法不变量（比例、阶段、窗口、边界、丢弃非有限），**训练效果仍需 A/B 验证**：
  - 对照组 `native` vs 实验组 `auto_progress`，固定数据/种子/LR/rank/batch/epoch；比较固定验证 prompt 的视觉结果与 `L_clean`/`L_noisy` 趋势（总 loss 会因分布变化漂移，不能直接比较）。
- `auto_adaptive` 在 bs=1 时凑满每桶 16 个样本约需 ~133 步，窗口均值方差大，3pp/5% 阈值可能被随机波动触发；应视为实验性，优先 `auto_progress`。
- 强制混合低噪声分量会放大极低噪声区概率（目标 0.38 时 `P(σ≤0.2)` 相对原生约提升一个数量级），过度训练可能偏锐/过拟合，靠 `r_max`、breathe 与 cooldown 缓解。

## 11. 测试覆盖（`tests/python/test_moss_sigma_schedule.py`）

- 采样：形状/范围/确定性、原生分布高噪声、纯 logit-normal 占比、Kumaraswamy 区间与统计、1% uniform 单次叠加、`None` 向后兼容、非法参数。
- 配置：默认值、非法模式/布尔回退、数值夹取、非有限回退、`min > max` 互换、告警内容。
- 曲线：常规/短训分段、余弦连续性、cooldown 夹取、`p` 边界。
- 单步/呼吸：启用门槛（步数或看图量）、区间限制、周期与长度、`r_breathe` 夹取、bias 限幅与先加后夹。
- 自适应：两桶 >=16 才结算、首窗建基线、noisy 反弹降 bias、clean 进步慢升 bias、EMA 样本级更新、非有限样本丢弃。
- Tracker/日志：actual 只统计有限样本、窗口清零、缺失桶 `N/A`、格式字段。
