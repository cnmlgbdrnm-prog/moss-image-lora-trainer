# MOSS 动态 Clean-end 噪声调度与采样方案（方案 1 + 2）

> [!NOTE]
> 本文档覆盖 **方案 1（自动进度调度）** 与 **方案 2（低噪声混合采样分布）** 的**全链路实现**（Renderer UI → Main TOML 构建器 → Python 训练端 → 全层单测）。
> 残差通道极度不均衡/爆炸治理（原方案 3）将单独设计，不在本次改动范围内。

## 1. 背景与目标

当前 [moss_support.py](file:///d:/新建文件夹/services/data/training-scripts/lib/moss_support.py#L410-L434) 的 `sample_moss_sigmas` 写死了技术报告常量（`mu=-1.09, s=0.95, cutoff=0.95, uniform=0.01`）：

- `P(σ ≤ 0.2) ≈ 0.58%`
- `P(σ ≤ 0.5) ≈ 11.18%`（低噪声精修区严重不足）
- 中位数 `σ ≈ 0.79`

相比 Fizgig 写死 epoch 节点的 Slide（`11:7:40:8:3`），本方案的目标是：

1. **自动对齐任意数据集与轮次**：无论 `1 ep × 1000 步` 还是 `20 ep × 20 步`，都按优化器进度 $p = \text{global\_step} / \text{total\_steps}$ 平滑推进。
2. **对 `batch_size` / `gradient_accumulation_steps` 不变**：阶段切换点严格对应相同的总看图量（image exposures）。
3. **保留原生高噪声骨架**：不破坏 `MOSS_SIGMA_MU` 符号和构图先验，同时把低噪声占比精确抬升到目标值。
4. **调度确定性与向后兼容**：函数级严格支持 `torch.Generator`；训练级调度曲线确定、续训从当前 `p` 平滑续接，不破坏现有调用和测试。

---

## 2. 方案 1：动态 Clean-end 进度调度

### 2.1 模式划分

| 模式 | 行为说明 | 适用场景 |
|------|----------|----------|
| `native`（**默认，向后兼容**） | 保持原生分布（`P(σ ≤ 0.5) ≈ 11.18%`） | 默认配置、旧 TOML 升级、既有 run 续训、A/B 基线 |
| `auto_progress` | 纯由 `global_step`、`total_steps`、`effective_batch` 决定目标比例，无额外状态 | 显式启用、日常新训练、调度确定（续训从当前 `p` 平滑续接） |
| `auto_adaptive`（实验性可选） | 在 `auto_progress` 基线上叠加严格限幅的 loss-bucket 闭环偏置 | 仅作进阶实验（小 batch 方差较大，建议先用 `auto_progress`） |

> [!IMPORTANT]
> **默认值说明**：UI 生成的 TOML 目前不包含这些新键。默认取 `native` 可确保升级后**不静默改变任何现有训练或续训的噪声分布**；新训练由用户在配置或 UI 中显式开启 `auto_progress` / `auto_adaptive`。

### 2.2 四段主曲线（基于优化器更新步）

统一使用 [moss_train_network.py](file:///d:/新建文件夹/services/data/training-scripts/moss_train_network.py#L1018-L1020) 已有的优化器步口径：

- `total_steps = max_train_steps if max_train_steps > 0 else mini_batches_total // gradient_accum_steps`
- `global_step` 仅在 `accelerator.sync_gradients` 时 `+1`；**`p` 统一使用自增前的 `global_step`**（首步 `p = 0.0`，同一梯度累积步内的所有 micro-batch 看到完全相同的 `p` 和 `r_target`）
- `p = clamp(global_step / max(1, total_steps), 0.0, 1.0)`

默认分段（常规训练 `total_steps >= 200`）：

| 阶段 | 进度区间 $p$ | 目标占比 $r_{\text{base}}(p)$ | 作用 |
|------|--------------|-------------------------------|------|
| 结构期（warmup） | `[0.00, warmup_end]`（默认 `0.30`） | 固定 `r_min = 0.12` | 先把构图、姿态、服装、光影学稳 |
| 抬升期（ramp） | `[warmup_end, detail_start]`（默认 `0.30 → 0.55`） | 余弦平滑 `r_min → r_max` | 避免阶跃切换引发梯度抖动 |
| 精修主期（detail） | `[detail_start, detail_end]`（默认 `0.55 → 0.90`） | 固定 `r_max = 0.38`（可叠加呼吸回拉） | 主攻五官、眼神、材质、细节相似度 |
| 收尾冷却（cooldown） | `[detail_end, 1.00]`（默认 `0.90 → 1.00`） | 余弦平滑 `r_max → r_cool` | 配合末尾 LR 衰减，防过拟合/过锐 |

其中 `r_cool = clamp(0.28, r_min, r_max)`。

余弦插值公式：

$$u = \frac{p - p_0}{p_1 - p_0}, \quad r(p) = r_0 + (r_1 - r_0)\cdot \frac{1 - \cos(\pi u)}{2}$$

短训自动压缩（`total_steps < 200`）：

- 将 `warmup_end` 从 `0.30` 压到 `0.15`，`detail_start`（原 `ramp_end`）从 `0.55` 压到 `0.35`，`detail_end` 保持 `0.90`。

### 2.3 对 `bs` / `grad_accum` 的不变性

以 **120 张图 × 10 epoch = 1200 次看图** 为例：

| 配置 | `total_steps` | 阶段切换步（0.30 / 0.55 / 0.90） | 实际看图数 |
|------|---------------|----------------------------------|------------|
| `bs=1, ga=1`（等效 1） | 1200 | 360 / 660 / 1080 | 360 / 660 / 1080 张 |
| `bs=3, ga=2`（等效 6） | 200 | 60 / 110 / 180 | **360 / 660 / 1080 张** |

（仅存在 `mini_batches_total // grad_accum` 整除导致的最多 ±1 步误差。）

### 2.4 周期“呼吸回拉”（Breathe）

避免精修主期长期只看低噪声导致高噪声构图漂移，**不再依赖 `num_epochs >= 6`**，改为兼容少轮次与大 batch 的统一规则：

- **等效 batch 定义**：`effective_batch = batch_size * gradient_accum_steps * max(1, accelerator.num_processes)`。
- **启用门槛**：`moss_clean_end_breathe = true` 且满足 **`total_steps >= 150` 或 `total_steps * effective_batch >= 1200`**。
- **生效区间**：仅在精修主期 **`p ∈ [detail_start, detail_end)`** 内触发（短训为 `[0.35, 0.90)`，常规为 `[0.55, 0.90)`，与 §2.2 严格对齐）。
- **步数周期**：
  - `breathe_period = max(20, int(total_steps * 0.15))`
  - `breathe_len = max(4, int(total_steps * 0.04))`
  - `r_breathe = clamp(0.15, r_min, r_max)`（先夹在用户区间内，不会突破用户设定的 `r_min` / `r_max`）
  - 令 `offset = global_step - int(detail_start * total_steps)`，当 `offset >= 0` 且 `offset % breathe_period >= breathe_period - breathe_len` 时，将目标设为 `r_breathe`。

### 2.5 `auto_adaptive` 闭环限幅（可选模式，可编码口径）

在 `auto_progress` 基线上叠加受控偏置 `bias`（初始 `0.0`）：

- **入桶口径（唯一定义）**：取 `conditional_loss(...).mean(dim=1..)` 之后的**逐样本未加权有限 loss**（在乘 `weighting` 之前；非有限 `NaN`/`Inf` 样本一律丢弃，不进任何桶或均值）。
  - `σ <= 0.5` → `clean` 桶
  - `σ > 0.5` → `noisy` 桶
- **翻滚窗口（解决 `bs=1` 饿死）**：两桶各维护当前窗口累计值 `(sum, count)`，**不按固定 100 步强评**，而是等**两桶样本数均 `>= 16`** 时触发一次窗口结算：
  - 计算当前窗口均值 `m_clean`, `m_noisy`。
  - **首个完成窗口**：仅写入基线 `prev_clean = m_clean`, `prev_noisy = m_noisy`，不调 `bias`。
  - **后续窗口**：计算各自相对上一窗口的变化率（绝不直接比两桶绝对值）：
    - `rel_clean = (m_clean - prev_clean) / max(prev_clean, 1e-6)`
    - `rel_noisy = (m_noisy - prev_noisy) / max(prev_noisy, 1e-6)`
    - 若 `rel_noisy > 0.05`（高噪声桶反弹 > 5%）→ `bias -= 0.02`
    - 否则若 `rel_clean - rel_noisy > 0.03`（低噪声桶改善率比高噪声桶慢 > 3 个百分点）→ `bias += 0.015`
    - 否则 `bias` 不变
  - 结算后：更新 `prev_clean ← m_clean`, `prev_noisy ← m_noisy`，并将两桶当前窗口 `(sum, count)` **清零重置**。
- **日志 EMA**：另维护 `L_clean_ema` / `L_noisy_ema`（`α = 0.95`），**按每个有限样本依次更新**（首样本直接赋值初始化，不做 0 起步冷偏置），对任意 `batch_size` / `grad_accum` 保持一致平滑尺度；**仅用于日志平滑展示**，不参与判据。
- **夹取顺序与硬边界**（先加 `bias`，再夹到用户区间；偏置只在抬升期与精修主期 `[warmup_end, detail_end)` 生效，结构期固定 `r_min` 与收尾冷却保持曲线本身）：
  - `bias = clamp(bias, -0.08, +0.08)`
  - `r_target = clamp(r_base + bias, r_min, r_max)`（`r_min` / `r_max` 已在解析阶段夹取至 `[0.11, 0.48]`，故同时满足用户边界与全局硬边界）
- 断点续训时 `bias` 与窗口状态归零，从当前 `auto_progress` 基线平滑续接；`native` / `auto_progress` 的 sigma 抽样流随 checkpoint sidecar 的 `random_state`（`lib/saver.py:265` 保存，`moss_train_network.py:1156` 恢复）一并还原，续训可逐 bit 复现，只有 `auto_adaptive` 因 bias 归零会与打断前的原定轨迹略有差异。另注意小 batch 如 `bs=1` 下凑满 16 个 clean 样本约需 `~133` 步，窗口均值方差较大，`3pp / 5%` 阈值可能被随机波动触发，因此 UI 标注为“实验性”，A/B 优先用 `auto_progress`。

---

## 3. 方案 2：Kumaraswamy(1.8, 1.4) 两分量混合采样

### 3.1 为什么不改 `MOSS_SIGMA_MU` / `MOSS_SIGMA_S`

修改 `mu` 或翻转符号会整体扭曲高噪声端形状。采用**两分量混合**可以精确控制低噪声占比，同时 100% 保留原生高噪声分布。

### 3.2 闭式混合公式

设纯截断 logit-normal（不含 1% uniform）在低噪声区的固有概率为 $r_0 \approx 0.1079$（常量 `MOSS_NATIVE_CLEAN_END_SHARE = 0.1079`）；最外层再叠加 1% uniform 后的 native 总占比为 `0.99×0.1079 + 0.01×0.5 ≈ 0.1118`，即 §1 背景中的 11.18%。

给定目标比例 $r_{\text{target}}$：

1. **拆出纯截断 logit-normal 辅助采样 `_sample_moss_logit_normal`**（**不含** 1% 均匀分支，避免双重 uniform 叠加成 `1 - 0.99×0.99 ≈ 1.99%`）。`clean_end_share=None` 路径的随机数抽取顺序必须保持 `[quantile, uniform_mask, uniform]` 不变，新增的 clean 分支与混合掩码只能在非 `None` 路径里抽取，才能保持与旧实现逐元素一致。
2. 当 `clean_end_share is not None` 且 $r_{\text{target}} > r_0$ 时，计算替换概率：
   $$q = \text{clamp}\left(\frac{r_{\text{target}} - r_0}{1 - r_0},\ 0,\ 1\right)$$
   - 示例：`r_target = 0.12` → `q ≈ 1.36%`；`r_target = 0.38` → `q ≈ 30.5%`；`r_target = 0.48` → `q ≈ 41.7%`。
3. 使用 **Kumaraswamy(a=1.8, b=1.4)** 映射到 `[0.02, 0.50]` 生成低噪声样本 `sigmas_clean`：
   $$u \sim \text{Uniform}(0, 1), \quad x = \left(1 - (1 - u)^{1/b}\right)^{1/a}, \quad \sigma_{\text{clean}} = 0.02 + 0.48 \cdot x$$
   - 形状与 `Beta(1.8, 1.4)` 接近，映射后**峰值在 `σ ≈ 0.356`，均值在 `σ ≈ 0.296`**（集中在五官/线条/肤质最有效区间）。
   - 下界 `0.02` 避开几乎无噪声、梯度最尖的无效区。
   - **纯 `torch.rand(..., generator=generator)` 闭式实现**，CPU / CUDA 行为一致，严格支持确定性复现。
4. 按 `torch.rand(..., generator=generator) < q` 混合 `sigmas_clean` 与纯 `sigmas_logit_normal`。
5. **在最外层统一叠加一次** `MOSS_SIGMA_UNIFORM = 0.01` 的 `U(0, 1)` 兜底混合 + `.clamp(MOSS_SIGMA_MIN, 1.0)`（原生与混合模式都严格保持 1% 均匀混合，兼容 `MOSS_SIGMA_UNIFORM = 1.0` 单测）。混合后的实际 `P(σ≤0.5)` 约为 `0.99·r_target + 0.005`（`r_target=0.38` → `0.3812`）。

> [!WARNING]
> **实际各区间抬升幅度比字面更猛**：目标 `r_target` 抬到 `0.38` 时，`P(σ ≤ 0.2)` 从 `0.58%` 抬到约 `7.44%`（**~13×**），`P(σ ≤ 0.3)` 从 `2.05%` 抬到约 `16.21%`（**~8×**），`P(σ ≤ 0.1)` 从 `0.12%` 抬到约 `1.78%`（**~15×**）。前 30% warmup 阶段 `r_min = 0.12` 与原生几乎一致，主要分布变化集中在后 70%，必须通过 §5.5 小规模 A/B 验证视觉收益。

---

## 4. 配置项与日志规范

### 4.1 最小配置集（位于 `[training]` 段，代码从 `config["training"]` 读取）

| 配置键 | 默认值 | 非法值回退与夹取规则 |
|--------|--------|----------------------|
| `moss_sigma_schedule` | `"native"` | 非 `"native"` / `"auto_progress"` / `"auto_adaptive"` → 打印 `[WARN]` 并回退 `"native"` |
| `moss_clean_end_min` | `0.12` | 非数值/非有限 → `0.12`；夹取到 `[0.11, 0.48]` |
| `moss_clean_end_max` | `0.38` | 非数值/非有限 → `0.38`；夹取到 `[0.11, 0.48]`；若 `min > max` 则互换 |
| `moss_clean_end_breathe` | `true` | 按布尔解析，无法解析时回退 `true` |

### 4.2 日志双触发（兼容少轮次训练）

- 触发时机：**每个 epoch 结束** + 每 **`max(50, total_steps // 10)` 个优化步**。
- 输出格式示例：

```text
[MOSS sigma] step=600/1000 epoch=1 p=0.600 mode=auto_progress target=0.380 actual=0.376 breathe=False bias=+0.000 L_clean=0.0412 L_noisy=0.0685
```

`actual` 占比只统计 sigma 与未加权 loss 均为有限的样本；非有限样本同时不进分母和 clean 计数。

> [!TIP]
> 切到高 `clean_end` 后，总 loss 均值会因采样分布改变而上下漂移；看训练趋势时请以分桶指标 `L_clean` 和 `L_noisy` 为准。

---

## 5. 全链路改动范围与验证计划

### 5.1 Python 训练端

1. [data/training-scripts/lib/moss_support.py](file:///d:/新建文件夹/services/data/training-scripts/lib/moss_support.py)
   - 新增常量 `MOSS_NATIVE_CLEAN_END_SHARE`（`0.1079`，纯 logit-normal 口径）、`MOSS_CLEAN_END_MIN_SIGMA`、`MOSS_CLEAN_END_MAX_SIGMA`、`MOSS_CLEAN_END_ALPHA`、`MOSS_CLEAN_END_BETA`
   - 新增纯函数 `_sample_moss_logit_normal(...)`、`parse_moss_sigma_schedule_config(training_cfg)`、`resolve_moss_clean_end_share(...)`、`resolve_step_clean_end(...)`（把单步调度计算与 breathe/adaptive 编排收敛为一个入口）
   - 新增轻量状态类 `MossAdaptiveCleanEndState`（仅 `auto_adaptive` 使用）
   - 扩展 `sample_moss_sigmas(batch_size, device, generator=None, clean_end_share=None)`（默认 `None` 保持 100% 向后兼容）
2. [data/training-scripts/moss_train_network.py](file:///d:/新建文件夹/services/data/training-scripts/moss_train_network.py)
   - 从 `config["training"]` 调用 `parse_moss_sigma_schedule_config` 读取 4 个配置项（非法模式打印 `[WARN]` 回退 `"native"`；数值 clamp 到 `[0.11, 0.48]` 且 `min > max` 互换）
   - 循环内只调 `resolve_step_clean_end(...)` 获取本步 `target_clean_end` 与 `breathe` 标记，再传入 `sample_moss_sigmas`
   - 使用 `conditional_loss(...).mean(dim=1..)` 之后的逐样本未加权有限 loss 分桶累计 `actual`、`L_clean`、`L_noisy`（非有限样本丢弃），按每 epoch 结束 + 每 `max(50, total_steps // 10)` 步双触发打印摘要
3. **新建 `tests/python/test_moss_sigma_schedule.py`**（避免现有 [test_moss_train_network.py](file:///d:/新建文件夹/services/tests/python/test_moss_train_network.py) 1035 行跨过 1100 行阻断线；不虚构整套训练循环 fake 夹具）
   - 直接单测 `sample_moss_sigmas`、`parse_moss_sigma_schedule_config`、`resolve_moss_clean_end_share`、`resolve_step_clean_end`、`MossAdaptiveCleanEndState`：确定性 / `P(σ ≤ 0.5)` 精度 / 下界 `>= 0.02` / 单次 1% uniform / `None` 向后兼容 / 4 阶段 / 短训 `[0.35, 0.90)` / `1 ep` 与 `20 ep` / 大 batch breathe 门槛 / `min > max` 互换 / `r_breathe` 夹取 / 翻滚窗口 `>= 16` / 首窗建基线 / 非有限丢弃 / 先加 `bias` 再夹用户区间 / 样本级 EMA / 非法配置回退。
   - `moss_train_network.py` 循环处仅做极薄接线，改动通过代码核对与既有 `test_moss_train_network.py` 回归保证。

### 5.2 Main TOML 构建器（信任边界）

1. [src/main/utils/ipc/mossTrainingConfig.ts](file:///d:/新建文件夹/services/src/main/utils/ipc/mossTrainingConfig.ts)
   - `MossAssetConfig` 新增 4 个可选字段：`sigmaSchedule`、`cleanEndMin`、`cleanEndMax`、`cleanEndBreathe`（默认未传时回落 `'native'` / `0.12` / `0.38` / `true`，保证旧调用方零破坏）
   - 遵循本模块信任边界契约：
     - `sigmaSchedule` 非 `'native' | 'auto_progress' | 'auto_adaptive'` → 返回 `{ success: false, error: ... }`
     - `cleanEndMin` / `cleanEndMax` 若传值但非有限数值或超出 `[0.11, 0.48]` → 返回 `{ success: false, error: ... }`
     - 若 `cleanEndMin > cleanEndMax` → 返回 `{ success: false, error: ... }`
   - 在 `[training]` 段输出：
     ```toml
     moss_sigma_schedule = "native"
     moss_clean_end_min = 0.12
     moss_clean_end_max = 0.38
     moss_clean_end_breathe = true
     ```
2. [src/main/utils/ipc/mossTrainingConfig.test.ts](file:///d:/新建文件夹/services/src/main/utils/ipc/mossTrainingConfig.test.ts)
   - 覆盖默认值输出（`native`）、合法自定义值序列化、以及越界 / 非法枚举 / `min > max` 拒绝路径。

### 5.3 Renderer UI 与状态归一化

1. [src/renderer/components/training/trainingTypes.ts](file:///d:/新建文件夹/services/src/renderer/components/training/trainingTypes.ts)
   - 新增 `export type MossSigmaSchedule = 'native' | 'auto_progress' | 'auto_adaptive';`
   - 在 `MossTrainingConfig` 上新增：
     - `sigmaSchedule: MossSigmaSchedule`
     - `cleanEndMin: number`
     - `cleanEndMax: number`
     - `cleanEndBreathe: boolean`
2. [src/renderer/components/training/mossParams.ts](file:///d:/新建文件夹/services/src/renderer/components/training/mossParams.ts)
   - 默认值：`sigmaSchedule: 'native'`, `cleanEndMin: 0.12`, `cleanEndMax: 0.38`, `cleanEndBreathe: true`
   - 在 `normalizeMossConfig` 中做防御性归一化（非法枚举回退 `'native'`，数值夹到 `[0.11, 0.48]`，`min > max` 互换，布尔 `!== false`）
3. **新建子组件 `src/renderer/components/training/MossSigmaScheduleSection.tsx`**（现有 [MossTrainingSection.tsx](file:///d:/新建文件夹/services/src/renderer/components/training/MossTrainingSection.tsx) 已有 286 行，遵循 300 行组件目标与既有 `MossLayeredTrainingSection` 拆分模式，父组件只做挂载）
   - 简洁的「噪声调度（Clean-end）」设置组（仅 `moss_image` 可见）：
     - 调度模式下拉：`原生分布（native）` / `自动进度（auto_progress）` / `自动进度 + 自适应（实验性，auto_adaptive）`
     - 当 `sigmaSchedule !== 'native'` 时展示：`结构期占比（min）`、`精修期占比（max）`、`精修期周期呼吸回拉` 开关
     - 简短辅助说明：默认保持原生分布以兼容旧配置；切换为自动进度后按总步数比例自动推进低噪声精修占比
4. 测试更新：
   - [src/renderer/components/training/mossParams.test.ts](file:///d:/新建文件夹/services/src/renderer/components/training/mossParams.test.ts)：默认值、非法枚举回退、区间夹取与互换
   - [src/renderer/components/training/trainingReducer.test.ts](file:///d:/新建文件夹/services/src/renderer/components/training/trainingReducer.test.ts)：补齐 `TrainingState['moss']` 字面量的 4 个必填字段（否则 `typecheck` 直接失败），并增加 `LOAD_CONFIG` 归一化断言
   - **新建 [src/renderer/components/training/MossSigmaScheduleSection.test.tsx](file:///d:/新建文件夹/services/src/renderer/components/training/MossSigmaScheduleSection.test.tsx)**：默认模式选 `native`、非 `native` 才展示 min/max/breathe、切换模式与输入触发 `onFieldChange('moss', ...)`、min/max 区间夹取
   - [src/renderer/components/training/MossTrainingSection.test.tsx](file:///d:/新建文件夹/services/src/renderer/components/training/MossTrainingSection.test.tsx)：确认父组件挂载新子组件且默认隐藏高级项

### 5.4 工程验证顺序

1. Python 单测（`tests/python/test_moss_sigma_schedule.py` + `tests/python/test_moss_support.py`）
2. Vitest 定向测试（`mossTrainingConfig.test.ts`、`mossParams.test.ts`、`trainingReducer.test.ts`、`MossTrainingSection.test.tsx`、`MossSigmaScheduleSection.test.tsx`）
3. `npm run typecheck`
4. 确认所有改动文件满足 `AGENTS.md`（无 `any`、中文模块说明准确、无残留调试代码）

### 5.5 效果验证计划（小规模 A/B，必做）

当前 `0.30/0.55/0.90`、`r_min=0.12 / r_max=0.38`、`Kumaraswamy(1.8, 1.4)` 均属工程先验值，单测无法证明训练效果提升。代码合入后必须执行一次小规模对照：

- **对照组 A**：`moss_sigma_schedule = "native"`
- **实验组 B**：`moss_sigma_schedule = "auto_progress"`（默认 `0.12 / 0.38 / breathe=true`）
- **控制变量**：同数据集、同种子、同 LR / rank / batch_size / epoch 数
- **观察指标**：
  1. 固定 3–5 组验证 prompt 在中后期 checkpoint 的视觉对比（五官 likeness、跨 epoch 构图稳定性、是否出现背景过锐/过拟合）；
  2. 日志中分桶 `L_clean` / `L_noisy` 的收敛趋势（不直接比较总 loss）；
  3. 仅当实验组 B 稳定优于对照组 A 时，再评估是否把 UI 默认模式从 `native` 切换为 `auto_progress` 或继续细调 `r_max` / 分段比例。

---

## 6. 已排查并确认的坑

1. **`torch.distributions.Beta` 不接受 `generator`**：改用 Kumaraswamy(1.8, 1.4) 闭式解 + `torch.rand(..., generator=generator)`。
2. **`MOSS_SIGMA_UNIFORM = 0.01` 的微小偏移**：`0.99 * 0.38 + 0.01 * 0.50 = 0.3812`（约 `0.12%`），保留 `uniform_mask` 在最外层以兼容现有单测，日志同时打印 `target` 和 `actual`。
3. **`compute_loss_weighting` 量纲核查（已排除）**：经源码核对，[anima_train_network.py](file:///d:/新建文件夹/services/data/training-scripts/anima_train_network.py#L744)、[krea2_train_network.py](file:///d:/新建文件夹/services/data/training-scripts/krea2_train_network.py#L685) 与 [moss_train_network.py](file:///d:/新建文件夹/services/data/training-scripts/moss_train_network.py#L1349) 传给 `compute_loss_weighting` 的全部是 `[0, 1]` 的 sigma，**无 bug**。
4. **总 loss 漂移误判**：通过分桶打印 `L_clean` / `L_noisy` 解决。
5. **续训修改 `max_epochs`**：若续训时扩大 `total_steps`，`p = global_step / total_steps` 会自然回落（与 cosine LR 一致），日志中显式打印 `step/total_steps` 和 `p`。
