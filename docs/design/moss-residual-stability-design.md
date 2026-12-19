# MOSS 残差通道稳定性与可观测性方案（方案 3）

> [!IMPORTANT]
> **能力边界说明**：在 **冻结底模的 LoRA 训练** 中，无法像 `KohakuBlueleaf/KohakuMossTrainer` 的离线 `annealed heal` 那样根治底模原有的残差峰值（仓库已有探针：无 LoRA 峰值 5.95e4、step537 LoRA 峰值 3.1e4，均为 fp32 残差流）。硬压反而迫使 LoRA 浪费 rank 做 cancellation。
> 本方案的目标是 **保护更新精度 + 暴露真实爆层位置**，不替代 heal 底模。

## 1. 与 KohakuMossTrainer 方案的取舍

| 机制 | 本次是否纳入 | 原因 |
|------|--------------|------|
| **BF16 下启用 `fp32_residual`** | ✅ 纳入（开关，默认关） | [moss_mmdit.py](file:///d:/新建文件夹/services/data/training-scripts/moss_mmdit.py#L191-L236) 已有完整路径，[moss_train_network.py#L894](file:///d:/新建文件夹/services/data/training-scripts/moss_train_network.py#L894) 目前只在 `fp16` 下启用；扩展到 `bf16` 不改 `moss_mmdit.py` 核心公式。代价主要是 checkpoint 保存的 42 份残差输入从 bf16 变 fp32，见 §2.1 显存估算 |
| **轻量 Top-3 残差遥测** | ✅ 纳入（默认每 50 个优化步采样 1 次，可关） | 只读统计、零数值副作用；定位 42 层中具体爆层，供现有 42 层分层训练使用，也能在 NaN 前提前看到 `crest` 是否上升 |
| **`OUTLIER_DECAY`** | ❌ 不纳入 | 针对底模权重内的稀疏 outlier；NF4 冻结底模 + 零初始化低秩 LoRA 不适用 |
| **完整 `annealed heal`** | ❌ 不纳入 | 属离线全参生产 heal 底模管线，超出 8 GiB NF4 LoRA 训练器边界；需根治请直接加载社区 heal 底模 |

---

## 2. 功能设计

### 2.1 `BF16` 保持 `FP32` 残差流开关

在 [moss_train_network.py#L894](file:///d:/新建文件夹/services/data/training-scripts/moss_train_network.py#L894) 扩展现有 `configure_fp16_fix` 调用（无需改动 `moss_mmdit.py` 核心公式）：

```python
use_fp32_residual = mixed_precision == "fp16" or (
    mixed_precision == "bf16" and fp32_residual_in_bf16
)
fp16_fix = configure_fp16_fix("fp32_residual" if use_fp32_residual else "none")
```

- **默认 `false`**：不改变现有 `8 GiB NF4` 用户的显存预算和默认数值路径。
- **开启前提**：仅 `mixed_precision == "bf16"` 时 UI 可交互（`fp16` 本就强制开启，显示为“fp16 下已强制启用”；`fp32` 无需开启）。MOSS 的 `fp8` 在 `applyMossConstraints` 已归一为 `bf16`，因此状态只需判断 `bf16/fp16/fp32`。
- **兼容性**：已核对 [moss_mmdit.py](file:///d:/新建文件夹/services/data/training-scripts/moss_mmdit.py)（`#L198`、`#L202`、`#L240`、`#L245`、`#L472`、`#L474`）均显式 `.to(dtype)` / `.to(weight.dtype)` 回转，`text_embedder`（`#L192`）亦同步进入 `fp32_residual`，无需改动 `moss_mmdit.py` 数值公式；但文件头注释和 `configure_fp16_fix` 的 docstring 仍只描述 fp16，实现时同步更新文案。
- **显存成本（估算，需真机验证）**：`mossTrainingConfig.ts` 固定 `gradient_checkpointing = true`；42 层的 checkpoint 输入 `x` 会从 bf16 变为 fp32，按 `token × 3072 × 2 bytes × 42 层` 估算额外占用（batch 1）：512² 约 **+281 MiB**、768² 约 **+0.66 GiB**、1024² 约 **+1.11 GiB**。`moss_activation_offload` 开启时转移到 CPU pinned 内存，同量增加。UI 文案必须提示会增加显存；8 GiB 用户按当前显存预算谨慎开启。
- **启动日志修正**：[moss_train_network.py#L896](file:///d:/新建文件夹/services/data/training-scripts/moss_train_network.py#L896) 现有文案写死 `MOSS fp16 修复`，需改为带 `{mixed_precision}` 的表述（如 `[INFO] MOSS 残差精度 ({mixed_precision}): fp32_residual（residual 流 fp32）`）。未启用时保持静默。

### 2.2 轻量 Top-3 残差遥测（`lib/moss_residual_telemetry.py`）

**独立新建模块** [data/training-scripts/lib/moss_residual_telemetry.py](file:///d:/新建文件夹/services/data/training-scripts/lib/moss_residual_telemetry.py)。当前 `moss_support.py` 已拆分为 591 行（Clean-end 调度在 `moss_sigma_schedule.py`），仍不往 `moss_support.py` 追加，保持单一职责。

#### 触发与开销控制
- **步数口径**：按 **优化器更新步** 触发，目标步号 `display_step = global_step + 1`（`global_step` 在 `accelerator.sync_gradients` 后才自增；`display_step` 与现有 `sigma_log_interval`、`empty_cache_interval` 的事后步号一致）。
- **累积组内只采一次**：`interval > 0` 且（`display_step == 1` 或 `display_step % interval == 0`）且 `display_step != last_telemetry_step` 时触发；采样结束后记录 `last_telemetry_step = display_step`。这样 `grad_accum > 1` 时同一累积组的前几个 micro-batch 即使 `global_step` 未变，也不会重复采样。例：`bs=3, grad_accum=2` 时每 50 次权重更新 = 100 个 micro-batch = 300 张图触发 1 次。
- **只包住一次 forward**：
  - 在 `dit(...)` 前 `telemetry.set_active(True)`；
  - **`dit(...)` 一返回就 `set_active(False)` 并 `take_summary(display_step, ...)`**，在 `try/finally` 中确保异常时也复位 active 并打印/清理；
  - **严禁用 `if torch.is_grad_enabled(): return` 去重**：仓库 `moss_mmdit.py#L461/L465` 使用 `checkpoint(..., use_reentrant=False)`；在 torch 2.14.1 实测，非重入 checkpoint 的初始 forward 和 backward 重算都在 `grad_enabled=True` 下运行（只有 `use_reentrant=True` 才是 forward `no_grad`）。用 grad 模式过滤会把初始前向也跳过，导致遥测永远为空。由于 `dit(...)` 返回后、backward 重算发生前 active 已为 False，两者都不会被计入。
- **逐样本循环**：[moss_mmdit.py#L439](file:///d:/新建文件夹/services/data/training-scripts/moss_mmdit.py#L439) 对 batch 内每张图执行一次 42 层循环；batch=3 时每层会在一次 forward 内触发 3 次 hook。`active=True` 期间聚合该 micro-batch 内**所有样本**（每层取各样本 `abs_max`/`crest`/`top8_share` 的最大值；任一样本非有限即标 `NONFINITE`），不得用 `if layer_index in stats: return` 丢弃后续样本。
- **只读与清理**：forward hook 内只读 `output.detach()`，在 `torch.no_grad()` 下计算，不保留计算图引用、不修改张量、不改变返回值；每个 hook 开头 `if not self._active: return`（active=False 时零统计计算）。结束训练或异常退出时通过 `try/finally` 调用 `handle.remove()` 清理全部 42 个 forward hooks。
- **临时显存控制**：1024²、batch 3 时单层单样本约 `4324 × 3072 = 13.3M` 元素，fp32 副本约 53 MB；不能同时保留多个全尺寸临时张量。实现采用分块（如按 token 分块）或复用缓冲计算通道能量与峰值，确保单次 hook 峰值临时显存受控；`.item()` 只汇总为标量后回传，不保留 GPU 张量。采样间隔默认 50，需在验收中实测量化开销。

#### 统计口径（逐层 `dit.layers[0..41]`）
对单层单样本残差输出 `x`（形状 `[1, T, C]`，`C = dim = 3072`），转 float32 后按 token 展平为 `flat = x.detach().float().reshape(-1, C)`（转 fp32 是为了精度，避免 bf16 仅 7 位尾数导致能量/RMS 误差，不是防平方溢出）：

- `abs_max = flat.abs().max()`
- `rms = sqrt(mean(flat.float() ** 2) + 1e-12)`（全局所有 token×channel 元素）
- `crest = abs_max / rms`（全局峰值系数；全零输入时 abs_max=0、crest=0）
- `channel_energy = mean(flat ** 2, dim=0)`（对 token 维求均值，长度 C）
- `top8_share = sum(topk(channel_energy, 8).values) / channel_energy.sum()`；总能量为 0 时定义 `top8_share = 0.0`；非有限层不计算数值统计
- `NONFINITE`：该层任一样本输出含任何 NaN/Inf 即置位；数值字段缺失时以 `N/A` 表示
- 某层多样本聚合：有限样本取对应指标最大值；若存在非有限样本则该层标记 NONFINITE，数值指标若仍有有限样本则保留有限样本最大值，否则为 `None`（显示 N/A）。

#### 日志输出格式（42 层热力图 + 全局摘要 + Top-3）
索引全程使用 **0 基 block index**（与 UI 分段 `0-13 / 14-27 / 28-41` 和 map `00-41` 一致；`L17` 指 `dit.layers[17]`）。

按 `NONFINITE` 优先、再按 `crest` 降序取前 3 层；同时输出 42 个字符的字符热力图，每 10 层一个 `|` 分隔（分段长度 `10|10|10|10|2`），`hot` 计数包含 `crest >= 100` 或 `NONFINITE` 的层：

```text
[MOSS residual] step=100 fp32_residual=True hot=5/42 med=41.2 hot_layers=L17-L18,L22-L24 nonfinite=none
[MOSS residual] map 00-41: ····▄·▂···|·······█▆·|··▆█▄·····|··········|··  (·<25 ▂≥25 ▄≥50 ▆≥100 █≥250 !=NaN/Inf)
[MOSS residual] top3: L17(503x, max=58k, top8=82%) L23(298x, max=31k, top8=71%) L18(211x, max=24k, top8=66%)
```

- 分级字符：`·`（`<25`）、`▂`（`25..49`）、`▄`（`50..99`）、`▆`（`100..249`）、`█`（`>=250`）、`!`（`NONFINITE`）。
- `hot_layers`：按 0 基升序合并连续区间（`L17-L18,L22-L24`），包含 NONFINITE 层；无 hot 层时写 `hot_layers=none`。
- `nonfinite`：无时写 `none`；有时按连续区间写 `L17-L41(25)`（括号内为总层数）。
- `med`：全部有限层的 `crest` 中位数，保留 1 位小数；没有有限层时写 `N/A`。
- top3 条目：有限层格式 `L{index}({crest:.0f}x, max={max_k}, top8={share_pct:.0f}%)`，`max_k` 用 k 后缀（如 `58k`，`<1000` 直接整数）；NONFINITE 条目格式 `L{index}(NONFINITE, max=N/A, top8=N/A)`。不足 3 层时按实际层数输出，全部无层数据时写 `top3: none`。
- 日志只打印一次 `map` 行与 `top3` 行；固定格式便于后续 UI 解析。

---

## 3. 配置项规范（位于 `[training]` 段）

| TOML 键 | TS 字段（`state.moss`） | 默认值 | 合法范围与回退 |
|---------|-------------------------|--------|----------------|
| `moss_fp32_residual_in_bf16` | `fp32ResidualInBf16` | `false` | Main 严格拒绝非布尔；Python 非布尔回退 `false` 并打 `[WARN]` |
| `moss_residual_telemetry_interval` | `residualTelemetryInterval` | `50` | Main 严格拒绝非整数（含布尔）、非有限、负数及 `>10000`，只接受 `0` 或 `1..10000`；Python `None`/非整数/非有限/负数回退 `50` 并 `[WARN]`，`>10000` 夹取到 `10000` 并 `[WARN]`，`0` 表示关闭 |

> [!NOTE]
> 旧 TOML / 旧持久化配置不含这两个键时，自动回落为 `fp32ResidualInBf16 = false` 与 `residualTelemetryInterval = 50`（遥测仅只读打印日志，零数值变更）。`fp16` 下 Python 强制启用 `fp32_residual`，忽略该开关；`fp32` 下忽略该开关（保持 `none`）。

---

## 4. 全链路改动范围与行数预算

### 4.1 Python 训练端
1. **新建 `data/training-scripts/lib/moss_residual_telemetry.py`**（预计 ~240 行）
   - `parse_moss_residual_config(training_cfg)`：解析并校验 2 个配置项（返回 dataclass + warnings）
   - `MossResidualTelemetry`：`attach(dit)` / `set_active(bool)` / `take_summary(step, fp32_residual)` / `close()`
   - `format_moss_residual_log(...)`：生成 3 行固定格式日志
2. [moss_train_network.py](file:///d:/新建文件夹/services/data/training-scripts/moss_train_network.py)
   - 第 894 行附近接入 `fp32_residual_in_bf16` 与启动日志
   - 训练循环外 `attach(dit)`，用 `try/finally` 包裹 `telemetry.close()`；循环内按上文规则打开一次采样、`dit()` 返回后立即关闭并打印摘要；
   - 需同步更新模块头说明与行号引用。
3. **新建 `tests/python/test_moss_residual_telemetry.py`**
   - 覆盖：统计精度与轴（含 top8 通道聚合、全零输入）、42 层热力图字符分级与 42 字符长度、`hot_layers` 区间合并、`nonfinite` 字段、`top3` 排序（NONFINITE 优先与 N/A 格式）、`batch_size=3` 仅第 3 张图 NaN 捕获、真实 `checkpoint(..., use_reentrant=False)` 下前向只计一次且关闭 active 后 backward 重算不计入、`display_step=1` 首步触发与 `display_step % 50 == 0`、同一 display_step 在梯度累积中只触发一次、`active=False` 零统计计算、hook `close()` 正常与异常清理、配置非法值回退/夹取、`bf16 + fp32_residual` 小模型前向 dtype 与有限性。
4. **部署与门禁接入**：
   - `.gitignore` 加 `!data/training-scripts/lib/moss_residual_telemetry.py`；
   - `scripts/run-training-python-tests.js` 的 `CPU_TEST_MODULES` 加 `test_moss_residual_telemetry`；
   - `src/main/utils/ipc/trainingEnvManager.ts` 的 `requiredRuntimeFiles` 加 `lib/moss_residual_telemetry.py`，提升 `TRAINING_SCRIPTS_REVISION`，同步 `trainingEnvManager.test.ts` 与 `trainingEnvManager.gaps.test.ts`。

### 4.2 Main TOML 构建器（信任边界）
1. [src/main/utils/ipc/mossTrainingConfig.ts](file:///d:/新建文件夹/services/src/main/utils/ipc/mossTrainingConfig.ts)
   - `MossAssetConfig` 新增 `fp32ResidualInBf16?: unknown`、`residualTelemetryInterval?: unknown`
   - 严格校验并序列化到 `[training]` 段：
     ```toml
     moss_fp32_residual_in_bf16 = false
     moss_residual_telemetry_interval = 50
     ```
   - 错误文案沿用 `describeRejectedValue` 风格，返回真实收到的值。
2. [src/main/utils/ipc/mossTrainingConfig.test.ts](file:///d:/新建文件夹/services/src/main/utils/ipc/mossTrainingConfig.test.ts)
   - 覆盖默认值、自定义合法值、边界（0/1/10000）、非法布尔（非 bool 值）与间隔拒绝路径（浮点/字符串/布尔/负数/超上限/NaN/Inf），以及旧配置缺键回落。

### 4.3 Renderer UI 与状态归一化
1. [src/renderer/components/training/trainingTypes.ts](file:///d:/新建文件夹/services/src/renderer/components/training/trainingTypes.ts)
   - `MossTrainingConfig` 新增 `fp32ResidualInBf16: boolean`、`residualTelemetryInterval: number`
2. [src/renderer/components/training/mossParams.ts](file:///d:/新建文件夹/services/src/renderer/components/training/mossParams.ts)
   - 默认值与 `normalizeMossConfig` 防御性归一化（`=== true`；非整数/非有限回退 50；负数回退 50；>10000 夹取 10000；`0` 保留）
3. **新建子组件 `src/renderer/components/training/MossResidualSection.tsx`**（保持 `MossTrainingSection.tsx` < 300 行目标）
   - 仅 `moss_image` 可见：
     - 开关：「BF16 保持 FP32 残差流」（非 `bf16` 时禁用并给出清晰状态说明：`fp16` 已强制启用、`fp32` 无需开启）
     - 输入：「残差爆层遥测间隔（优化器步）」（`0` 表示关闭，`1..10000`，默认 `50`）
     - 简短说明文案：用于缓解大残差通道精度损失并定位爆层，**不替代 heal 底模**；开启会额外占用显存
4. [src/renderer/components/training/MossTrainingSection.tsx](file:///d:/新建文件夹/services/src/renderer/components/training/MossTrainingSection.tsx)
   - 仅挂载 `<MossResidualSection />`（+2 行）
5. 测试更新（必改清单）：
   - `src/renderer/components/training/mossParams.test.ts`
   - `src/renderer/components/training/trainingReducer.test.ts`（补齐 `TrainingState['moss']` 字面量与 `LOAD_CONFIG` 断言；注意该文件存量已超 1100 行，只做最小增量）
   - `src/renderer/components/training/MossTrainingSection.test.tsx`
   - **新建 `src/renderer/components/training/MossResidualSection.test.tsx`**
6. 文档同步：
   - `data/training-scripts/README.md` 补 `[training]` 键说明与 bf16 `fp32_residual` 语义；
   - `docs/CHANGELOG.md` 按版本流程记录。

---

## 5. 验证计划

### 5.1 工程验证
1. `./data/training-env/Scripts/python.exe -m pytest tests/python/test_moss_residual_telemetry.py -q`（全量经 `npm run test:python` 跑，测试需自行插入 `data/training-scripts` 路径）
2. Vitest 定向测试（`mossTrainingConfig`、`mossParams`、`trainingReducer`、`MossTrainingSection`、`MossResidualSection`、`trainingEnvManager`、`run-training-python-tests`）
3. `npm run typecheck`、`npm run lint:python`、`npm run typecheck:python`、`npm run check:docs`
4. 变异/红灯证据：`npm run test:mutation:target -- src/main/utils/ipc/mossTrainingConfig.ts` 并产出/校验 `docs/mutation-evidence/mossTrainingConfig.ts.json`（配置拒绝属 security-gate）；Python 侧解析/夹取门槛按仓库「Python 无 Stryker」路径做手工注入红灯记录并更新 `docs/mutation-evidence/`。

### 5.2 真机观测 / A/B 验证
- 在 8 GiB NF4 + `bf16` 下对比 `fp32_residual = false` vs `true`（512² 与 768²，记录 `activation_offload` 开关）：
  1. 峰值显存（`allocated` / `reserved` / 设备 free MiB）与单步耗时增量，确认是否越过现有显存门槛；
  2. 同输入下输出 dtype/有限性与数值漂移；
  3. 首步 `[MOSS residual]` 日志输出是否能准确暴露最热的 Top-3 block 以及 `crest` / `top8_share` 是否随训练步数稳定；
  4. 遥测本身开销：`interval=50` vs `0` 的单步耗时增量、采样步临时显存峰值，验证 8 GiB 预算内可控。
