# MOSS-Image 分层训练 / 锁层训练设计

- 日期：2026-10-28
- 状态：已批准（会话内确认两档模式与 LyCORIS 限制）
- 风险等级：R3（renderer → IPC → TOML → Python 训练进程）

## 1. 背景

MOSS-Image LoRA 当前的层范围只有两种：全部 42 个 block × 6 个投影（252 个模块），加可选的 17 个根组模块（`moss_lora_include_root`）。无法冻结部分 block。仓库已有 K2（28 槽位）与 SDXL（23 槽位）两套「分层训练 / 锁层训练」先例，MOSS 缺同款。

## 2. 目标

1. 42 个 block 逐层启用/锁定：锁定层不注入 LoRA、不进优化器、不出现在导出文件。
2. 两档 UI：精简档（启用开关）与完整档（启用 + lr 倍率 + Rank/Alpha 覆盖）。
3. 完整档语义对齐 K2；LyCORIS 系算法动态禁用 Rank/Alpha 并明确拒绝非默认覆盖。
4. 总开关关闭时，生成的 TOML 与现状逐字节一致。
5. 根组粒度不变：仍由 `includeRoot` 整体控制。

## 3. 非目标

- attn/mlp 子组倍率：MOSS 每 block 只有 6 个投影，无对应结构。
- 训练中途动态锁层。
- 根组内逐路径开关。

## 4. 数据模型

```ts
export interface MossBlockConfig {
  enabled: boolean;
  lrMultiplier: number;          // 0.01..10
  rankOverride: number | null;   // 1..256，null = 默认
  alphaOverride: number | null;  // 1..1024，null = 默认
}

// TrainingState.moss 新增
layeredEnabled: boolean;   // 默认 false
layeredFullMode: boolean;  // 默认 false
blocks: MossBlockConfig[]; // 固定 42 项
```

默认值：全部 `{ enabled: true, lrMultiplier: 1, rankOverride: null, alphaOverride: null }`。

`normalizeMossConfig` 语义：

- 缺失 `layeredEnabled` / `layeredFullMode` → false。
- `blocks` 长度不等于 42 或非数组 → 整表回退默认。
- 单条非法 → 该条回退默认（对齐 `normalizeKrea2BlocksConfig`）。
- `lrMultiplier` 保留 0/负值供构建期报错，不静默修正。

## 5. UI

新增文件：

- `components/training/MossLayeredTrainingSection.tsx`（约 180 行）
- `components/training/MossBlockTable.tsx`（约 140 行）

挂载：`MossTrainingSection.tsx` 底部，只加导入与一行 JSX。

结构：

- 总开关「MOSS 分层训练 / 锁层训练」，默认关。
- 打开后：模式开关「完整模式」；批量按钮 全部启用 / 全部锁定 / 前段 / 中段 / 后段。
- 表格 42 行：Block / 启用（精简档）；完整档追加 lr 倍率 / Rank / Alpha。
- 分段：front 0-13、middle 14-27、back 28-41（42 层等分）。
- 训练类型为 LoCon / LoHa / LoKR / DyLoRA / DoRA 时，Rank/Alpha 列禁用并说明「LyCORIS 无逐模块 rank」；值保留，切回普通 LoRA 恢复。
- 校验错误就地展示，来源与预览共用 `buildMossNetworkArgs().errors`。
- 全启用 + 倍率全 1 + 无覆盖 + 完整档：显示「当前配置等价于未分层」提示；参数仍照发，判定逻辑与 K2 一致。

## 6. 参数协议

`buildMossNetworkArgs` 在 `layeredEnabled` 时追加：

| key | 精简档 | 完整档 | 格式 |
|---|---|---|---|
| `moss_layered_enabled` | `1` | `1` | 0/1 |
| `moss_lr_weights` | 42 个 0/1 | 42 个倍率（锁定 = 0） | 逗号分隔 |
| `moss_ranks` | 不发 | 42 个整数，0 = 默认 | 逗号分隔 |
| `moss_alphas` | 不发 | 42 个整数，0 = 默认 | 逗号分隔 |

锁定判定固定为 `lr_weights[i] <= 0`。`ranks[i] = 0` 只表示未指定、沿用全局 rank，不参与锁定判定（否则未指定 rank 的启用层会被误锁）。不引入额外阈值参数。

主进程 `utils/main/ipc/mossTrainingConfig.js` 的 `MOSS_NETWORK_ARG_VALIDATORS` 是白名单，必须新增四个校验器：

- `moss_layered_enabled`：0/1/true/false。
- `moss_lr_weights`：42 个有限浮点，0 或 0.01..10。
- `moss_ranks` / `moss_alphas`：42 个整数，0..256 / 0..1024。

## 7. Python 实现

`lib/moss_support.py` 新增：

```python
@dataclass
class MossLayeredSpec:
    lr_weights: list[float]      # 42，默认 1.0
    ranks: list[int]             # 42，0 = 默认
    alphas: list[float]          # 42，0 = 默认
    enabled: bool = False

    def is_locked(self, block_idx: int) -> bool
    def lr_multiplier_for_block(self, block_idx: int) -> float
    def rank_alpha_for_block(self, block_idx, default_dim, default_alpha) -> tuple[int, float]
```

`parse_moss_layered_spec(network_args, num_blocks=42)` 解析四个键，数量不符即 `MossSupportError`。

`lib/moss_lora.py`：

- `_targets()` 跳过 `spec.is_locked(index)` 的 block；根组不受影响。
- 构造函数新增 `layered: MossLayeredSpec`。
- PEFT：`LoraConfig(rank_pattern=..., alpha_pattern=...)`，键为 `re.escape(模块路径)`，避免 `.` 被当正则通配符误匹配。
- LyCORIS：存在非默认 rank/alpha 覆盖时抛 `MossSupportError`，明确拒绝，不静默忽略。
- `prepare_optimizer_params`：
  - 未启用分层：保持 `blocks` + `root` 两组，现状不变。
  - 启用分层：倍率 ≠ 1 的 block 各自成组 `blk_{i}`，倍率 = 1 的合并为 `blocks`，根组 `root`；组 lr = default_lr × 倍率。
  - 组名只用于日志（`collect_optimizer_lr_groups`），不参与调度器语义。

`moss_train_network.py`：

- 显存守卫之后解析 spec，用守卫后的 rank 作为默认值。
- `rankOverride > 最终 rank` → clamp 到最终 rank 并打印 `[WARN]`。
- 续训 `_sync_resume_lr`（`moss_train_network.py:448`，当前把所有组 lr 重置为 default_lr）必须改为按 group_name 恢复目标倍率，否则续训后分层 lr 失效。
- 导出元数据 `ss_network_args` 追加分层摘要。

## 8. 校验规则

TS 构建期与主进程校验器同源：

1. 至少启用一个 Block。
2. 全局 learningRate > 0。
3. 42 值数量严格匹配。
4. 启用层：rank 1..256、alpha 1..1024、lr 倍率 0.01..10。
5. 锁定层 rank/alpha 强制 0。
6. 完整档 + LyCORIS 算法 + 非默认 rank/alpha → 报错。
7. `rankOverride` 不超过当前全局 networkDim。

Python 侧独立复核信任边界：数量、范围、NaN/Inf、LyCORIS 覆盖。

## 9. 显存守卫与续训

- 守卫估算按全局 rank；per-block rank 不超过全局 rank，估算不会低估。
- 守卫降级 rank 后，覆盖值 clamp 并 WARN。
- 续训保留 `load_lora_weights` 的严格形状校验；改变层级 rank 后恢复会明确报错，不静默错位。

## 10. 测试

| 文件 | 覆盖 |
|---|---|
| `components/training/mossParams.test.ts` | 42 槽规范化、锁定掩码、参数拼接、精简不发 ranks、LyCORIS 报错、0 启用报错、数量校验 |
| `components/training/MossLayeredTrainingSection.test.tsx` | 总开关、精简/完整切换、批量按钮、算法切换禁用与值保留、错误展示 |
| `components/training/MossBlockTable.test.tsx` | 行列渲染、锁定行禁用、输入钳制 |
| `components/training/trainingReducer.test.ts` | moss 默认值与规范化联动 |
| `utils/main/ipc/mossTrainingConfig.test.ts` | 四个新 key 的白名单校验与越界拒绝 |
| `tests/python/test_moss_support.py` | spec 解析、锁层判定、数量/NaN 拒绝 |
| `tests/python/test_moss_lora.py` | 锁定层不注入、导出不含锁定层、PEFT rank_pattern 生效、LyCORIS 拒绝、续训形状不匹配 |
| `tests/python/test_moss_train_network.py` | 守卫 clamp、续训 lr 倍率恢复 |

## 11. 验收标准

- 总开关关闭：TOML 与当前 main 逐字节一致。
- 锁定 block 3：注入模块数 = 41×6（含根组则 +17），导出文件不含 `lora_unet_layers_3_*`。
- 完整档 rank 16：仅该层 lora_A 形状为 [16, in]。
- LyCORIS + rank 覆盖：TS 与 Python 两侧都报错。
- 续训：倍率组 lr 恢复为 default × 倍率。
- 定向测试、`npm run typecheck`、Python 合同测试全绿。

## 12. 风险

- PEFT `rank_pattern` 的键匹配依赖正则；用 `re.escape` 并加测试。
- 43 个参数组会放大 lr 日志；用「只拆倍率 ≠ 1 的层」控制。
- `_reset_lr_for_resume` 是分层 lr 的隐藏破坏点，必须有续训测试。
- LyCORIS 后端无逐模块 rank，UI 与参数层双重拦截。
