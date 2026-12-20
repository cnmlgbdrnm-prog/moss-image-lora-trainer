# 07 残差稳定性与可观测性设计

实现：`data/training-scripts/moss_mmdit.py`（残差精度路径）、`lib/moss_residual_telemetry.py`（配置解析/只读遥测/日志格式）；接线：`moss_train_network.py`；测试：`tests/python/test_moss_residual_telemetry.py`、`test_moss_mmdit.py`。

## 1. 能力边界

MOSS 底模的部分 block 残差流峰值极高（历史探针：无 LoRA 的 fp32 残差峰值约 5.95e4；step537 的 LoRA 残差峰值约 3.1e4）。LoRA 训练冻结底模，无法离线“根治”底模残差，也不应硬压（会迫使 LoRA 浪费 rank 做 cancelation）。

本功能只做两件事：

1. **保护更新精度**：可选地把残差流保持在 fp32，避免低精度累加溢出/舍入吞噬。
2. **暴露爆层位置**：每 N 个优化步只读采样 42 个主 block 的残差统计，输出固定格式日志。

不包含：`OUTLIER_DECAY`、离线 `annealed heal`、权重缩放。要根治底模残差请换用社区 heal 底模。

## 2. `fp32_residual` 残差精度修复

### 配置与生效

| 键 | 默认 | 说明 |
|---|---|---|
| `moss_fp32_residual_in_bf16` | `false` | 仅 bf16 时可选的开关；非布尔值告警回退 false |

入口计算：

```python
use_fp32_residual = mixed_precision == "fp16" or (
    mixed_precision == "bf16" and residual_cfg.fp32_residual_in_bf16
)
configure_fp16_fix("fp32_residual" if use_fp32_residual else "none")
```

- `fp16`：强制启用（GradScaler 不解决残差累加溢出）。
- `bf16`：仅显式开启；`fp32`/`no`：忽略开关，保持 none。
- 启用时入口打印 `[INFO] MOSS 残差精度 (bf16): fp32_residual（residual 流 fp32）`；未启用静默。

### 实现（`moss_mmdit.py`）

模块级 `_FP16_FIX` 由 `configure_fp16_fix` 校验（仅 `none`/`fp32_residual`）。启用时：

- 主 block `_Block.forward`：进入时 `x = x.float()`；`norm1(x) * (1+scale) + shift` 后转回 `_weight_dtype(proj["q"])` 再进入 Linear/attention；attention/FFN 输出加回 fp32 残差 `x`（加法结果 fp32）。
- 文本侧 `_TextBlock.forward`：进入时 `x = x.float()`；归一化后转回 QKV/FFN 的计算 dtype；残差加法保持 fp32。
- forward 拼接 video/text 后若启用修复，`x = x.float()`。
- 输出投影前按 `final_norm_video` / `final_linear_video` 权重的计算 dtype 转回，`final_linear_video` 输出 dtype 跟随后端；注意 `_RMSNorm` 本身在 fp32 归约后返回输入 dtype。
- **不缩放权重或激活**：LoRA 导出的参数化与未启用修复的底模一致；修复只改变中间舍入路径。

### 显存代价（估算，未计实测缓存）

启用后 42 层梯度检查点保存的残差输入从 bf16 变成 fp32（单样本）：

| 分辨率 | 额外占用估算（`token × 3072 × 2 bytes × 42`） |
|---|---|
| 512² | 约 +281 MiB |
| 768² | 约 +0.66 GiB |
| 1024² | 约 +1.11 GiB |

若同时开启 `moss_activation_offload`，这部分转到 CPU pinned 内存。8 GiB 用户在显存预算紧张时需谨慎开启；启动期显存守卫的公式尚未把该额外项单独计入，开启后应观察每步 `[INFO] step ... 显存` 读数。

## 3. 残差遥测（`lib/moss_residual_telemetry.py`）

### 3.1 触发时机

| 配置 | 默认 | 合法范围 |
|---|---|---|
| `moss_residual_telemetry_interval` | `50` | `0` 关闭，或 `1..10000`（优化器更新步） |

解析规则：`None` 默认 50；bool/非 int/负数告警回退 50；`>10000` 告警夹到 10000。

训练循环按目标优化器步 `display_step = global_step + 1`：

```text
sample = interval > 0
         and (display_step == 1 or display_step % interval == 0)
         and display_step != last_residual_step
```

- 同一梯度累积组内，只有 `global_step` 变化后的第一个 micro-batch 能拿到新的 `display_step`；`last_residual_step` 兜底防止重复。
- 采样只包住 **一次** `dit(...)` 前向：
  1. `telemetry.attach(unwrapped_dit)`（先清理旧 hook，给 `dit.layers` 每个 block 注册 forward hook）；
  2. `set_active(True)`（清空上一轮统计）；
  3. 调 `dit(...)`；
  4. 返回后立刻 `set_active(False)`、`take_summary(display_step, use_fp32_residual)`、`close()` 删除 hooks；
  5. 若 `dit(...)` 抛异常，`except` 里 `close()` 后重抛。
- backward 的梯度检查点重算发生在 hooks 移除之后，不会重复统计。
- 不要用 `torch.is_grad_enabled()` 过滤重算：`checkpoint(..., use_reentrant=False)` 的初始前向与重算都在 grad enabled 下运行；本实现靠时序窗口隔离。

### 3.2 只读统计口径

forward hook 收到每层残差输出（`[B, L, 3072]`，或 sequential 下 `[1, L, 3072]`）：

- 立即 `output.detach()`，不保留计算图，不修改返回值；`active=False` 时直接返回（零统计计算）。
- 按 token 维每 `MOSS_RESIDUAL_CHUNK_TOKENS = 256` 个 token 分块转 float32，控制临时显存；分块计算：
  - `all_finite`：所有元素有限；任一 NaN/Inf 则该层标记 `NONFINITE`，数值指标返回 `None`。
  - `abs_max = max(|x|)`
  - `rms = sqrt(sum(x²) / (tokens_total * channels) + 1e-12)`，其中 `tokens_total = B * L`（实现是 `reshape(-1, channels)` 后全部 token 展平）
  - `crest = abs_max / rms`（rms 为 0 时 0.0）
  - `channel_energy = mean(x², dim=token)`（长度 3072）
  - `top8_share = sum(topk(channel_energy, 8)) / sum(channel_energy)`；总能量 ≤0 或非有限时为 0.0。
- `merge_sample` 聚合：
  - `nonfinite` 取逻辑或；
  - 有限样本的 `abs_max`、`crest`、`top8_share` 取**最大值**；若某样本非有限则跳过其数值。
- 重要差异：sequential 模式下 batch 内每张图各触发一次 hook，因此每层聚合是“逐样本最坏值”；batched 模式下整批只触发一次 hook（`B` 维也进入 `reshape(-1, channels)`），统计是**整批 token 合并后的池化值**，不是逐样本最大值。比较两种模式的日志时需注意这一点。

### 3.3 相对中位数热力图与 hot 判据

所有刻度都基于本步有限层 `crest` 的中位数 `median_crest`（`statistics.median`）：

- `med`：中位数，保留 1 位小数；无有限层写 `N/A`。
- **hot 阈值**：`max(100.0, 1.5 * median_crest)`；`hot` 层 = `nonfinite` 或有限 `crest >= hot_threshold`。引入 `1.5×中位数` 使原生底模与 heal 后底模使用同一相对刻度，避免绝对值顶格。
- **字符热力图**（42 层，索引 0 基；每 10 层插 `|`，分段 `10|10|10|10|2`）：
  - 非有限 → `!`
  - `_map_char` 以 `ratio = crest / median_crest` 分档：
    `·` `<0.5`、`▂` `≥0.5`、`▄` `≥0.8`、`▆` `≥1.25`、`█` `≥1.5`
  - 缺失/非有限 crest 或中位数缺失 → `·`；中位数 `<=0` 时 `crest>0` 记 `█`，否则 `·`。
  - 分档用 `< threshold` 逐级判断，因此恰好等于阈值时落入更高一档。

### 3.4 日志格式（固定 3 行）

```text
[MOSS residual] step=100 fp32_residual=True hot=5/42 med=41.2 hot_layers=L17-L18,L22-L24 nonfinite=none
[MOSS residual] map 00-41: ····▄·▂···|·······█▆·|··▆█▄·····|··········|··  (×med ·<0.5 ▂≥0.5 ▄≥0.8 ▆≥1.25 █≥1.5 !=NaN/Inf)
[MOSS residual] top3: L17(503x, max=58k, top8=82%) L23(298x, max=31k, top8=71%) L18(211x, max=24k, top8=66%)
```

- 第 1 行：`step`、`fp32_residual`（本次是否启用了残差修复）、`hot=<数量>/<层数>`、`med`、`hot_layers`（0 基升序连续区间合并，无则 `none`）、`nonfinite`（连续区间，带每段层数如 `L17-L41(25)`，单层 `L17(1)`，无则 `none`）。
- 第 2 行：map 行固定表头 `00-41:` 与图例；只有 42 层时字符总长度为 42 + 4 个分隔符。
- 第 3 行：Top-3 排序：`NONFINITE` 优先，其次按 `crest` 降序，同值按层号升序；不足 3 层按实际数量；全无数据 `none`。
  - 有限层：`L{index}({crest:.0f}x, max={max_k}, top8={share_pct:.0f}%)`
  - `max_k`：`>=1000` 写 `{v/1000:.0f}k`，否则整数。
  - 非有限层：`L{index}(NONFINITE, max=N/A, top8=N/A)`。

## 4. 配置解析汇总

`parse_moss_residual_config(training_cfg)` 返回 `MossResidualConfig(fp32_residual_in_bf16, telemetry_interval, warnings)`：

- 非 dict 输入按空配置处理。
- 布尔：仅接受 Python `bool`，其余（含 `0/1`、字符串）告警回退 `False`。
- 间隔：仅接受非 bool 的 `int`；`None` 默认 50；非法/负数回退 50；>10000 夹取 10000。
- 所有告警由训练入口打印。

## 5. 与训练循环的接线

- 训练循环使用 `residual_telemetry = MossResidualTelemetry()` 创建一次；每个采样步 `attach/close`，长期不保留 hooks。
- `take_summary(display_step, use_fp32_residual)` 返回完整 3 行文本，入口 `print(..., flush=True)`。
- 遥测只读，不改变 forward 输出、不参与 loss/梯度；即使异常路径也保证 `close()`（训练循环 `except BaseException` 中关闭后重抛）。
- 日志只供人/后续工具解析；当前独立脚本没有自动根据 hot/nonfinite 降级或停止的逻辑；连续非有限 loss/梯度的兜底守卫在训练入口（见 01）。

## 6. 测试覆盖

`tests/python/test_moss_residual_telemetry.py`：

- 配置解析：默认值、非法布尔、非法/负数/超上限间隔、告警。
- 统计：通道/轴口径、全零输入、非有限检测、分块不影响结果、多样本合并（取最大、NONFINITE 优先）、`top8_share`。
- 遥测生命周期：`active=False` 零统计、attach/close 幂等与异常清理、`set_active` 清空统计、多次 `take_summary`。
- 格式：相对中位数分档与阈值边界、`hot_layers` 区间合并、`nonfinite` 带计数区间、Top-3 排序与格式、非有限条目、空层列表。
- 训练接线：`display_step=1` 触发、步间隔触发、梯度累积组只触发一次、真实 `checkpoint(use_reentrant=False)` 下只统计一次、batch 内非有限样本捕获。
- 数值：bf16 + fp32_residual 小模型残差 dtype 与输出有限性（`test_moss_mmdit.py` 中也覆盖主 block/text block fp32 残差与反向有限）。
