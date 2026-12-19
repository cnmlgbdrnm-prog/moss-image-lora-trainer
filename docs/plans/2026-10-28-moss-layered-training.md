# MOSS-Image 分层训练 / 锁层训练实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. 执行中回写「执行状态」段。

**Goal Contract**

- **Original Goal:** 「再冻结一下层数。」——为 MOSS-Image LoRA 训练增加逐层启用/锁定；会话确认提供精简与完整两档，完整档对齐 K2，LyCORIS 系算法按算法动态限制 Rank/Alpha。
- **Hard Constraints:**
  - 总开关关闭时，`moss_train_network.py` 收到的 TOML 与现状逐字节一致。
  - 42 个 block 固定；分段 front 0-13 / middle 14-27 / back 28-41。
  - LyCORIS 后端（LoCon/LoHa/LoKR/DyLoRA/DoRA）无逐模块 rank/alpha，禁止静默忽略；TS 与 Python 两侧都要报错。
  - 根组粒度不变：仍由 `includeRoot` 整体控制。
  - 锁定判定只用 `lr_weights[i] <= 0`；`ranks[i] = 0` 表示未指定，不参与锁定。
  - 单文件 ≤1000 行；React 组件目标 ≤300 行；TypeScript 禁止 `any`。
  - 新增/修改源码必须带准确中文模块说明。
  - 参数三层同源：renderer 预览、主进程 TOML 校验、Python 解析使用同一键名与格式。
  - 不覆盖工作区已有未提交修改；提交只 `git add` 本任务文件。
- **Acceptance Criteria:**
  - A1: `layeredEnabled=false` 时 `buildMossNetworkArgs` 输出与改动前一致，现有断言不改仍绿。
  - A2: 锁定 block 3 后注入模块数 = 41×6 = 246（2 层夹具为 6），导出不含 `lora_unet_layers_3_*`。
  - A3: 完整档 rank=16 → 该层 `lora_A` 形状为 `[16, 64]`（夹具 in=64）。
  - A4: LoHa + Rank 覆盖 → `buildMossNetworkArgs().errors` 与 Python `create_moss_network` 都报错。
  - A5: 续训后倍率组 `lr = default_lr × 倍率`。
  - A6: `npm run typecheck`、定向 vitest、`npm run test:python` 全绿。

**Architecture:** 在 renderer 增加 `MossBlockConfig[42]` 状态与两档表格组件，`mossParams` 生成 `moss_layered_enabled / moss_lr_weights / moss_ranks / moss_alphas` 四个 network_arg；主进程白名单校验后写入 TOML；Python 侧 `MossLayeredSpec` 在注入前过滤锁定层，PEFT 用官方 `rank_pattern/alpha_pattern`，LyCORIS 显式拒绝覆盖，优化器按倍率分组并在续训时恢复。

**Tech Stack:** React 19、TypeScript、Vitest、Testing Library、Node 主进程（CJS）、Python 3.10、PyTorch、PEFT 0.18、LyCORIS、pytest/unittest。

## 模块地图（ASCII）

**层级（包含关系）**

```
TrainingParamsSection（训练参数页）
└─ MossTrainingSection（MOSS 训练设置区，333 行）
   └─ MossLayeredTrainingSection（分层训练 / 锁层训练区，新建）
      └─ MossBlockTable（42 槽位表格，新建）
```

**调用（运行时触发）**

```
MossLayeredTrainingSection ──▶ buildMossLayeredArgs（校验 + 42 值串）
MossTrainingSection ──▶ buildMossNetworkArgs（预览与真实命令同源）
trainingLaunchParams ──▶ buildMossNetworkArgs ──▶ IPC ──▶ buildMossConfig（白名单校验 → TOML）
moss_train_network.py ──▶ parse_moss_layered_spec ──▶ create_moss_network（过滤锁定层 → 注入）
moss_train_network.py ──▶ _sync_resume_lr（续训按倍率恢复 lr）
```

**依赖（数据 / 契约来源）**

```
mossParams ⇠── trainingTypes（MossBlockConfig / MossTrainingConfig）
moss_lora ⇠── moss_support（MossScanResult / MossLayeredSpec）
mossTrainingConfig.js ⇠── mossParams（键名与 42 值格式）
MossBlockTable ⇠── mossParams（MOSS_BLOCK_SECTIONS / MOSS_BLOCK_COUNT）
```

## 执行状态（进度指针）

- 当前：已完成（T1–T8 completed，最终审查修复轮完成，最终验收 accepted）
- 下一动作：无；分支收尾由 `superpowers:finishing-a-development-branch` 处理
- 阻塞：无
- 已完成：T1、T2、T3、T4、T5、T6、T7、T8（d7ee7936）；终审修复轮（96181470）；最终验收 accepted（A1–A6）
- 最后更新：2026-10-28

---

### T1: 数据模型与规范化（MossBlockConfig / 42 槽位）

- **Depends on:** 无

**Files:**
- Modify: `components/training/trainingTypes.ts:178`（`MossTrainingConfig` 前后）
- Modify: `components/training/mossParams.ts:1-130`
- Test: `components/training/mossParams.test.ts`（追加 describe）

**Interfaces:**
- Produces:
  - `interface MossBlockConfig { enabled: boolean; lrMultiplier: number; rankOverride: number | null; alphaOverride: number | null }`
  - `MossTrainingConfig.layeredEnabled: boolean`、`.layeredFullMode: boolean`、`.blocks: MossBlockConfig[]`
  - `defaultMossBlocksConfig(): MossBlockConfig[]`（长度 42，全启用 / 1 / null / null）
  - `normalizeMossBlocksConfig(value: unknown): MossBlockConfig[]`
  - 常量 `MOSS_LR_MULTIPLIER_MIN = 0.01`、`MOSS_LR_MULTIPLIER_MAX = 10`、`MOSS_ALPHA_MAX = 1024`

- **验收:** `npx vitest run components/training/mossParams.test.ts` 通过，且现有 `normalizeMossConfig` 用例不改断言仍绿。

- **状态:** completed ｜ **证据:** commits 4edf9c31 + 6e3ceb08；mossParams 40/40、trainingReducer 191/191、`npx tsc --noEmit` exit 0；review Approved（spec ✅，3 minor 已记台账）

- [ ] **Step 1: 写失败测试**

在 `components/training/mossParams.test.ts` 追加：

```ts
describe('moss layered config', () => {
  it('默认 42 槽全部启用、倍率 1、无覆盖', () => {
    const blocks = defaultMossBlocksConfig();
    expect(blocks).toHaveLength(MOSS_BLOCK_COUNT);
    expect(
      blocks.every(block => block.enabled && block.lrMultiplier === 1
        && block.rankOverride === null && block.alphaOverride === null),
    ).toBe(true);
  });

  it('长度不是 42 时整表回退默认', () => {
    expect(normalizeMossBlocksConfig([{ enabled: false }])).toEqual(defaultMossBlocksConfig());
    expect(normalizeMossBlocksConfig(null)).toEqual(defaultMossBlocksConfig());
  });

  it('单条非法回退该条默认，其余保留', () => {
    const raw = defaultMossBlocksConfig();
    raw[0] = { enabled: false, lrMultiplier: 0.5, rankOverride: 16, alphaOverride: 16 };
    raw[1] = { enabled: true, lrMultiplier: Number.NaN, rankOverride: null, alphaOverride: null };
    const cfg = normalizeMossConfig({ blocks: raw });
    expect(cfg.blocks[0]).toEqual({ enabled: false, lrMultiplier: 0.5, rankOverride: 16, alphaOverride: 16 });
    expect(cfg.blocks[1]).toEqual({ enabled: true, lrMultiplier: 1, rankOverride: null, alphaOverride: null });
  });

  it('缺失分层字段回退关闭', () => {
    const cfg = normalizeMossConfig({});
    expect(cfg.layeredEnabled).toBe(false);
    expect(cfg.layeredFullMode).toBe(false);
    expect(cfg.blocks).toHaveLength(MOSS_BLOCK_COUNT);
  });
});
```

顶部导入补充 `defaultMossBlocksConfig`、`normalizeMossBlocksConfig`、`MOSS_BLOCK_COUNT`。

- [ ] **Step 2: 跑测试确认失败**

Run: `npx vitest run components/training/mossParams.test.ts`
Expected: FAIL，报 `defaultMossBlocksConfig is not a function`（或导入未定义）。

- [ ] **Step 3: 实现类型与规范化**

`components/training/trainingTypes.ts` 在 `MossTrainingConfig` 前加：

```ts
/** MOSS 单个 block 的分层配置；锁定层不注入 LoRA、不进优化器、不出现在导出。 */
export interface MossBlockConfig {
  enabled: boolean;
  /** 学习率倍率（0.01..10）；锁定层不参与 */
  lrMultiplier: number;
  /** 逐层 rank 覆盖；null = 使用全局 rank（仅普通 LoRA 后端支持） */
  rankOverride: number | null;
  /** 逐层 alpha 覆盖；null = 使用全局 alpha（仅普通 LoRA 后端支持） */
  alphaOverride: number | null;
}
```

`MossTrainingConfig` 末尾追加：

```ts
  /** 分层训练 / 锁层训练总开关；关闭时命令与未分层一致 */
  layeredEnabled: boolean;
  /** 完整档：暴露 lr 倍率 / Rank / Alpha 列 */
  layeredFullMode: boolean;
  /** 42 个 block 的分层配置 */
  blocks: MossBlockConfig[];
```

`components/training/mossParams.ts`：

```ts
import type { MossAttentionBackend, MossBlockConfig, MossLowVramPreset, MossTrainingConfig, TrainingState } from './trainingTypes';

export const MOSS_LR_MULTIPLIER_MIN = 0.01;
export const MOSS_LR_MULTIPLIER_MAX = 10;
export const MOSS_ALPHA_MAX = 1024;

export function defaultMossBlocksConfig(): MossBlockConfig[] {
  return Array.from({ length: MOSS_BLOCK_COUNT }, () => ({
    enabled: true,
    lrMultiplier: 1,
    rankOverride: null,
    alphaOverride: null,
  }));
}

/** 外部（旧配置/持久化）42 槽规范化；长度不符整表回退，单条非法回退该条默认。 */
export function normalizeMossBlocksConfig(value: unknown): MossBlockConfig[] {
  const fallback = defaultMossBlocksConfig();
  if (!Array.isArray(value) || value.length !== MOSS_BLOCK_COUNT) return fallback;
  return value.map(entry => {
    if (!isRecord(entry)) {
      return { enabled: true, lrMultiplier: 1, rankOverride: null, alphaOverride: null };
    }
    const lr = Number(entry.lrMultiplier);
    const rank = entry.rankOverride === null || entry.rankOverride === undefined ? null : Number(entry.rankOverride);
    const alpha = entry.alphaOverride === null || entry.alphaOverride === undefined ? null : Number(entry.alphaOverride);
    // 保留 0/负值供构建期报错（不允许配置静默失效），与 K2 语义一致。
    return {
      enabled: entry.enabled !== false,
      lrMultiplier: Number.isFinite(lr) ? lr : 1,
      rankOverride: rank !== null && Number.isFinite(rank) ? rank : null,
      alphaOverride: alpha !== null && Number.isFinite(alpha) ? alpha : null,
    };
  });
}
```

`defaultMossTrainingConfig()` 返回值追加：

```ts
    layeredEnabled: false,
    layeredFullMode: false,
    blocks: defaultMossBlocksConfig(),
```

`normalizeMossConfig()` 返回值追加：

```ts
    layeredEnabled: value.layeredEnabled === true,
    layeredFullMode: value.layeredFullMode === true,
    blocks: normalizeMossBlocksConfig(value.blocks),
```

同时更新文件头模块说明，补「分层训练 42 槽位与两档模式」。

- [ ] **Step 4: 跑测试确认通过**

Run: `npx vitest run components/training/mossParams.test.ts`
Expected: PASS（含全部既有用例）。

- [ ] **Step 5: Commit**

```bash
git add components/training/trainingTypes.ts components/training/mossParams.ts components/training/mossParams.test.ts
git commit -m "feat(moss): 增加分层训练 42 槽数据模型与规范化

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### T2: 参数构建与校验（buildMossLayeredArgs）

- **Depends on:** T1

**Files:**
- Modify: `components/training/mossParams.ts:193-260`
- Test: `components/training/mossParams.test.ts`（追加 describe）

**Interfaces:**
- Consumes: T1 的 `MossBlockConfig`、`defaultMossBlocksConfig`、`normalizeMossBlocksConfig`、常量、`mossLoraAlgorithm`
- Produces:
  - `interface MossLayeredArgs { enabled: boolean; lrWeights: string; ranks: string; alphas: string; errors: string[] }`
  - `buildMossLayeredArgs(state: TrainingState, moss: MossTrainingConfig, numBlocks?: number): MossLayeredArgs`
  - `buildMossNetworkArgs` 在 `layeredEnabled` 时追加 `moss_layered_enabled=1`、`moss_lr_weights=...`，`layeredFullMode` 时再追加 `moss_ranks=...`、`moss_alphas=...`

- **验收:** `npx vitest run components/training/mossParams.test.ts` 通过；默认配置 `args` 与改动前一致。

- **状态:** completed ｜ **证据:** commits dbc2b45f + 29e02536；mossParams 52/52、`npx tsc --noEmit` exit 0；review 发现精简档未按模式分流（plan-mandated）→ 老板裁决「切到哪个用哪个」→ fix round 1 复审全 ADDRESSED

- [ ] **Step 1: 写失败测试**

在 `components/training/mossParams.test.ts` 追加：

```ts
describe('buildMossLayeredArgs', () => {
  const layeredMoss = (overrides: Partial<MossTrainingConfig> = {}) =>
    makeMoss({
      layeredEnabled: true,
      blocks: defaultMossBlocksConfig(),
      ...overrides,
    });

  it('总开关关闭时为空且不产生错误', () => {
    const result = buildMossLayeredArgs(makeState(), makeMoss());
    expect(result).toEqual({ enabled: false, lrWeights: '', ranks: '', alphas: '', errors: [] });
  });

  it('精简档只生成 0/1 掩码', () => {
    const blocks = defaultMossBlocksConfig();
    blocks[3].enabled = false;
    blocks[5].lrMultiplier = 0.5;
    const result = buildMossLayeredArgs(makeState(), layeredMoss({ blocks }));
    expect(result.enabled).toBe(true);
    const weights = result.lrWeights.split(',').map(Number);
    expect(weights).toHaveLength(MOSS_BLOCK_COUNT);
    expect(weights[3]).toBe(0);
    expect(weights[5]).toBe(1);
    expect(weights.filter(value => value === 1)).toHaveLength(MOSS_BLOCK_COUNT - 1);
    expect(result.ranks.split(',').every(value => value === '0')).toBe(true);
  });

  it('精简档忽略隐藏的倍率与 rank（切回即不生效）', () => {
    const blocks = defaultMossBlocksConfig();
    blocks[5] = { ...blocks[5], lrMultiplier: 0.5, rankOverride: 16, alphaOverride: 16 };
    const result = buildMossLayeredArgs(
      makeState({ trainingType: 'loha' }),
      layeredMoss({ blocks, layeredFullMode: false }),
    );
    expect(result.enabled).toBe(true);
    expect(result.lrWeights.split(',')[5]).toBe('1');
    expect(result.ranks.split(',')[5]).toBe('0');
    expect(result.alphas.split(',')[5]).toBe('0');
    expect(result.errors).toEqual([]);
  });

  it('完整档保留倍率与逐层 rank/alpha', () => {
    const blocks = defaultMossBlocksConfig();
    blocks[5] = { enabled: true, lrMultiplier: 0.5, rankOverride: 16, alphaOverride: 16 };
    blocks[7] = { enabled: false, lrMultiplier: 2, rankOverride: 32, alphaOverride: 32 };
    const result = buildMossLayeredArgs(makeState(), layeredMoss({ blocks, layeredFullMode: true }));
    expect(result.lrWeights.split(',')[5]).toBe('0.5');
    expect(result.ranks.split(',')[5]).toBe('16');
    expect(result.alphas.split(',')[5]).toBe('16');
    expect(result.lrWeights.split(',')[7]).toBe('0');
    expect(result.ranks.split(',')[7]).toBe('0');
    expect(result.alphas.split(',')[7]).toBe('0');
  });

  it('至少启用一个 Block', () => {
    const blocks = defaultMossBlocksConfig().map(block => ({ ...block, enabled: false }));
    const result = buildMossLayeredArgs(makeState(), layeredMoss({ blocks }));
    expect(result.enabled).toBe(false);
    expect(result.errors.join('')).toContain('至少启用一个 Block');
  });

  it('倍率越界报错', () => {
    const blocks = defaultMossBlocksConfig();
    blocks[0] = { ...blocks[0], lrMultiplier: 0.001 };
    const result = buildMossLayeredArgs(makeState(), layeredMoss({ blocks, layeredFullMode: true }));
    expect(result.errors.join('')).toContain('学习率倍率');
  });

  it('Rank 覆盖不能超过全局 Rank', () => {
    const blocks = defaultMossBlocksConfig();
    blocks[2] = { ...blocks[2], rankOverride: 64 };
    const result = buildMossLayeredArgs(makeState({ networkDim: 32 }), layeredMoss({ blocks, layeredFullMode: true }));
    expect(result.errors.join('')).toContain('不能超过全局 Rank');
  });

  it('LyCORIS 算法拒绝 Rank/Alpha 覆盖', () => {
    const blocks = defaultMossBlocksConfig();
    blocks[1] = { ...blocks[1], rankOverride: 16 };
    const result = buildMossLayeredArgs(
      makeState({ trainingType: 'loha' }),
      layeredMoss({ blocks, layeredFullMode: true }),
    );
    expect(result.enabled).toBe(false);
    expect(result.errors.join('')).toContain('不支持逐模块 rank');
  });

  it('普通 LoRA + DoRA 同样拒绝逐层 Rank（走 LyCORIS 后端）', () => {
    const blocks = defaultMossBlocksConfig();
    blocks[1] = { ...blocks[1], rankOverride: 16 };
    const result = buildMossLayeredArgs(
      makeState({ trainingType: 'lora_dora' }),
      layeredMoss({ blocks, layeredFullMode: true }),
    );
    expect(result.errors.join('')).toContain('不支持逐模块 rank');
  });
});

describe('buildMossNetworkArgs layered args', () => {
  it('关闭分层时参数与注册顺序不变', () => {
    const result = buildMossNetworkArgs(makeState(), makeMoss({ blocksToSwap: 12, includeRoot: true }));
    expect(result.args).toEqual(['moss_blocks_to_swap=12', 'moss_lora_include_root=1']);
  });

  it('精简档追加 enabled 与 42 个倍率', () => {
    const blocks = defaultMossBlocksConfig();
    blocks[0].enabled = false;
    const result = buildMossNetworkArgs(makeState(), makeMoss({ layeredEnabled: true, blocks }));
    expect(result.args[0]).toBe('moss_layered_enabled=1');
    expect(result.args[1].startsWith('moss_lr_weights=')).toBe(true);
    expect(result.args.some(arg => arg.startsWith('moss_ranks='))).toBe(false);
  });

  it('完整档追加 ranks 与 alphas', () => {
    const result = buildMossNetworkArgs(
      makeState(),
      makeMoss({ layeredEnabled: true, layeredFullMode: true, blocks: defaultMossBlocksConfig() }),
    );
    expect(result.args.some(arg => arg.startsWith('moss_ranks='))).toBe(true);
    expect(result.args.some(arg => arg.startsWith('moss_alphas='))).toBe(true);
  });
});
```

- [ ] **Step 2: 跑测试确认失败**

Run: `npx vitest run components/training/mossParams.test.ts`
Expected: FAIL，`buildMossLayeredArgs is not a function` / 导入失败。

- [ ] **Step 3: 实现构建与校验**

在 `components/training/mossParams.ts` 的 `buildMossNetworkArgs` 之前加：

```ts
export interface MossLayeredArgs {
  /** 校验通过且启用时才为 true；错误存在时不发送任何分层参数 */
  enabled: boolean;
  /** 42 个 lr 倍率，锁定层为 0，逗号分隔 */
  lrWeights: string;
  /** 42 个 rank，0 = 默认（锁定层也为 0） */
  ranks: string;
  /** 42 个 alpha，0 = 默认（锁定层也为 0） */
  alphas: string;
  errors: string[];
}

function formatMossValues(values: readonly number[]): string {
  return values.join(',');
}

/**
 * 42 槽分层配置 → network_args 值串；预览与真实命令共用。
 * 锁定判定只看 lr 倍率是否为 0；rank/alpha 为 0 表示沿用全局值。
 */
export function buildMossLayeredArgs(
  state: TrainingState,
  moss: MossTrainingConfig,
  numBlocks: number = MOSS_BLOCK_COUNT,
): MossLayeredArgs {
  const empty: MossLayeredArgs = { enabled: false, lrWeights: '', ranks: '', alphas: '', errors: [] };
  if (!moss.layeredEnabled) return empty;

  const blocks = normalizeMossBlocksConfig(moss.blocks).slice(0, numBlocks);
  const errors: string[] = [];
  const baseLr = Number(state.learningRate);
  if (!Number.isFinite(baseLr) || baseLr <= 0) {
    errors.push('分层训练需要有效的全局学习率（learning_rate 必须大于 0）。');
  }
  if (!blocks.some(block => block.enabled)) {
    errors.push('至少启用一个 Block。');
  }
  // 精简档只用启用开关；倍率 / rank / alpha 只在完整档生效与校验（切模式即切换生效面）。
  const fullMode = moss.layeredFullMode === true;
  const trainingType = state.trainingType || 'lora';
  const { algo, dora } = mossLoraAlgorithm(trainingType);
  // DoRA 也走 LyCORIS 后端（create_moss_network 的判定），因此两者都无逐模块 rank。
  const usesPeft = algo === 'lora' && !dora;
  if (fullMode) {
    for (let index = 0; index < blocks.length; index += 1) {
      const block = blocks[index];
      if (!block.enabled) continue;
      if (!Number.isFinite(block.lrMultiplier)
        || block.lrMultiplier < MOSS_LR_MULTIPLIER_MIN
        || block.lrMultiplier > MOSS_LR_MULTIPLIER_MAX) {
        errors.push(`block ${index} 的学习率倍率必须在 ${MOSS_LR_MULTIPLIER_MIN}～${MOSS_LR_MULTIPLIER_MAX} 之间。`);
      }
      if (block.rankOverride !== null) {
        if (!Number.isInteger(block.rankOverride) || block.rankOverride < 1 || block.rankOverride > MOSS_RANK_MAX) {
          errors.push(`block ${index} 的 Rank 必须是 1～${MOSS_RANK_MAX} 的正整数。`);
        } else if (Number.isInteger(state.networkDim) && block.rankOverride > state.networkDim) {
          errors.push(`block ${index} 的 Rank 不能超过全局 Rank ${state.networkDim}。`);
        }
        if (!usesPeft) {
          errors.push(`block ${index} 设置了 Rank 覆盖；当前算法 ${trainingType} 不支持逐模块 rank（仅普通 LoRA 支持）。`);
        }
      }
      if (block.alphaOverride !== null) {
        if (!Number.isInteger(block.alphaOverride) || block.alphaOverride < 1 || block.alphaOverride > MOSS_ALPHA_MAX) {
          errors.push(`block ${index} 的 Alpha 必须是 1～${MOSS_ALPHA_MAX} 的正整数。`);
        }
        if (!usesPeft) {
          errors.push(`block ${index} 设置了 Alpha 覆盖；当前算法 ${trainingType} 不支持逐模块 alpha（仅普通 LoRA 支持）。`);
        }
      }
    }
  }
  const lrWeights = blocks.map(block => (block.enabled ? (fullMode ? block.lrMultiplier : 1) : 0));
  const ranks = blocks.map(block => (fullMode && block.enabled && block.rankOverride !== null ? block.rankOverride : 0));
  const alphas = blocks.map(block => (fullMode && block.enabled && block.alphaOverride !== null ? block.alphaOverride : 0));
  return {
    enabled: errors.length === 0,
    lrWeights: formatMossValues(lrWeights),
    ranks: formatMossValues(ranks),
    alphas: formatMossValues(alphas),
    errors,
  };
}
```

修改 `buildMossNetworkArgs`：

```ts
export function buildMossNetworkArgs(state: TrainingState, moss: MossTrainingConfig): MossNetworkArgs {
  const errors = [
    ...validateBlocksToSwap(moss),
    ...validateRank(state),
    ...validateMaxTextLength(moss),
  ];
  const algorithm = buildMossAlgorithmArgs(state, moss);
  const layered = buildMossLayeredArgs(state, moss);
  const args: string[] = [];
  const blocksToSwap = effectiveMossBlocksToSwap(moss);
  if (blocksToSwap > 0) args.push(`moss_blocks_to_swap=${blocksToSwap}`);
  if (moss.includeRoot) args.push('moss_lora_include_root=1');
  if (layered.enabled) {
    args.push('moss_layered_enabled=1');
    args.push(`moss_lr_weights=${layered.lrWeights}`);
    if (moss.layeredFullMode) {
      args.push(`moss_ranks=${layered.ranks}`);
      args.push(`moss_alphas=${layered.alphas}`);
    }
  }
  return {
    args: [...args, ...algorithm.args],
    errors: [...errors, ...algorithm.errors, ...layered.errors],
  };
}
```

- [ ] **Step 4: 跑测试确认通过**

Run: `npx vitest run components/training/mossParams.test.ts`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add components/training/mossParams.ts components/training/mossParams.test.ts
git commit -m "feat(moss): 生成分层训练 network_args 并校验

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### T3: 主进程 TOML 白名单校验

- **Depends on:** T2

**Files:**
- Modify: `utils/main/ipc/mossTrainingConfig.js:21-112`
- Test: `utils/main/ipc/mossTrainingConfig.test.ts`（追加用例）

**Interfaces:**
- Consumes: T2 的键名与 42 值逗号格式
- Produces: `MOSS_NETWORK_ARG_VALIDATORS` 接受 `moss_layered_enabled`、`moss_lr_weights`、`moss_ranks`、`moss_alphas`

- **验收:** `npx vitest run utils/main/ipc/mossTrainingConfig.test.ts` 通过；未知键与越界值仍报错。

- **状态:** completed ｜ **证据:** commits aa6cd566 + 064e1329 + c4261009；用例 50→128 全绿、`npm run typecheck` exit 0；变异 940 体、Killed 839 / Survived 95 / NoCoverage 6（89.26%），101 条分类 equivalent 81 / irrelevant 2 / tool-false-negative 18 / test-gap 0，`check:mutation-evidence` PASS；复审 4/4 ADDRESSED

- [ ] **Step 1: 写失败测试**

在 `utils/main/ipc/mossTrainingConfig.test.ts` 的 `it.each` 错误表（`buildMossConfig main boundary validation` describe）追加：

```ts
['分层权重数量不符', { mossNetworkArgs: { args: ['moss_lr_weights=1,1'], errors: [] } }, 'moss_lr_weights'],
['分层倍率越界', { mossNetworkArgs: { args: ['moss_lr_weights=' + new Array<string>(42).fill('11').join(',')], errors: [] } }, 'moss_lr_weights'],
['分层 rank 越界', { mossNetworkArgs: { args: ['moss_ranks=' + new Array<string>(42).fill('257').join(',')], errors: [] } }, 'moss_ranks'],
['分层 alpha 非整数', { mossNetworkArgs: { args: ['moss_alphas=' + new Array<string>(42).fill('1.5').join(',')], errors: [] } }, 'moss_alphas'],
```

再加一个正向用例（同一文件成功路径 describe 内）：

```ts
it('分层参数按 42 值格式写入 TOML', async () => {
  const weights = new Array<string>(42)
    .fill('1')
    .map((value, index) => (index === 0 ? '0' : value))
    .join(',');
  const { result, writes } = await build(baseParams({
    mossNetworkArgs: { args: ['moss_layered_enabled=1', `moss_lr_weights=${weights}`], errors: [] },
  }));
  expect(result.success).toBe(true);
  const toml = readToml(writes);
  expect(toml).toContain('moss_layered_enabled=1');
  expect(toml).toContain(`moss_lr_weights=${weights}`);
});
```

（该文件已有 `build(params)` 与 `readToml(writes)` helper，直接使用。）

- [ ] **Step 2: 跑测试确认失败**

Run: `npx vitest run utils/main/ipc/mossTrainingConfig.test.ts`
Expected: FAIL，报「不支持的 moss network_arg: moss_layered_enabled」。

- [ ] **Step 3: 实现校验器**

在 `utils/main/ipc/mossTrainingConfig.js` 常量区加：

```js
const MOSS_BLOCK_COUNT = 42;
const MOSS_LR_MULTIPLIER_MIN = 0.01;
const MOSS_LR_MULTIPLIER_MAX = 10;
const MOSS_ALPHA_MAX = 1024;
```

在 `MOSS_NETWORK_ARG_VALIDATORS` 中追加：

```js
  moss_layered_enabled(value) {
    return ['0', '1', 'true', 'false'].includes(value.toLowerCase())
      ? null
      : `moss_layered_enabled 必须是 0/1/true/false，收到 ${value}`;
  },
  moss_lr_weights(value) {
    const parts = String(value).split(',');
    if (parts.length !== MOSS_BLOCK_COUNT) {
      return `moss_lr_weights 必须是 ${MOSS_BLOCK_COUNT} 个逗号分隔数值，收到 ${parts.length} 个`;
    }
    for (const part of parts) {
      const parsed = Number(part);
      if (!Number.isFinite(parsed)) return `moss_lr_weights 包含非有限数值: ${part}`;
      if (parsed !== 0 && (parsed < MOSS_LR_MULTIPLIER_MIN || parsed > MOSS_LR_MULTIPLIER_MAX)) {
        return `moss_lr_weights 必须是 0 或 ${MOSS_LR_MULTIPLIER_MIN}～${MOSS_LR_MULTIPLIER_MAX}，收到 ${part}`;
      }
    }
    return null;
  },
  moss_ranks(value) {
    return validateIntegerList(value, 'moss_ranks', 0, MOSS_RANK_MAX);
  },
  moss_alphas(value) {
    return validateIntegerList(value, 'moss_alphas', 0, MOSS_ALPHA_MAX);
  },
```

并在常量区加辅助函数：

```js
/** 42 值整数列表校验；0 表示沿用默认。 */
function validateIntegerList(value, name, min, max) {
  const parts = String(value).split(',');
  if (parts.length !== MOSS_BLOCK_COUNT) {
    return `${name} 必须是 ${MOSS_BLOCK_COUNT} 个逗号分隔整数，收到 ${parts.length} 个`;
  }
  for (const part of parts) {
    const parsed = Number(part);
    if (!Number.isInteger(parsed) || parsed < min || parsed > max) {
      return `${name} 必须是 ${min}～${max} 的整数，收到 ${part}`;
    }
  }
  return null;
}
```

更新文件头模块说明，补「分层训练 42 值白名单校验」。

- [ ] **Step 4: 跑测试确认通过**

Run: `npx vitest run utils/main/ipc/mossTrainingConfig.test.ts`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add utils/main/ipc/mossTrainingConfig.js utils/main/ipc/mossTrainingConfig.test.ts
git commit -m "feat(moss): 主进程校验分层 training network_args

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### T4: UI 组件（表格 + 分层区）

- **Depends on:** T1、T2

**Files:**
- Create: `components/training/MossBlockTable.tsx`
- Create: `components/training/MossBlockTable.test.tsx`
- Create: `components/training/MossLayeredTrainingSection.tsx`
- Create: `components/training/MossLayeredTrainingSection.test.tsx`
- Modify: `components/training/MossTrainingSection.tsx:300-330`（挂载）
- Modify: `components/training/mossParams.ts`（新增 `MOSS_BLOCK_SECTIONS` 常量）
- Test: `components/training/MossTrainingSection.test.tsx`（挂载冒烟）

**Interfaces:**
- Consumes: `state.moss.blocks`、`buildMossLayeredArgs`、`mossLoraAlgorithm`
- Produces:
  - `MossBlockTable({ blocks, fullMode, rankAlphaDisabled, onChange })`
  - `MossLayeredTrainingSection({ state, onFieldChange })`
  - `MOSS_BLOCK_SECTIONS: readonly { label: string; start: number; end: number }[]`

- **验收:** `npx vitest run components/training/MossBlockTable.test.tsx components/training/MossLayeredTrainingSection.test.tsx components/training/MossTrainingSection.test.tsx` 通过；`npx tsc --noEmit` 通过。

- **状态:** completed ｜ **证据:** commit 1aea8675；三个 UI 套件 42 passed、mossParams 52 passed、typecheck exit 0；组件 161 / 128 行；review Approved（无 Critical/Important，10 条 Minor 已记台账）

- [ ] **Step 1: 写失败测试**

`components/training/MossBlockTable.test.tsx`：

```tsx
/**
 * MossBlockTable 测试 — 42 槽位渲染、完整档列、锁定行与输入钳制
 */
import React from 'react';
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import MossBlockTable from './MossBlockTable';
import { defaultMossBlocksConfig } from './mossParams';

describe('MossBlockTable', () => {
  it('精简档只渲染启用列，42 行', () => {
    render(<MossBlockTable blocks={defaultMossBlocksConfig()} fullMode={false} rankAlphaDisabled={false} onChange={vi.fn()} />);
    expect(screen.getAllByRole('row')).toHaveLength(43);
    expect(screen.queryByText('Rank')).toBeNull();
  });

  it('完整档渲染倍率 / Rank / Alpha 列', () => {
    render(<MossBlockTable blocks={defaultMossBlocksConfig()} fullMode rankAlphaDisabled={false} onChange={vi.fn()} />);
    expect(screen.getByText('lr 倍率')).toBeInTheDocument();
    expect(screen.getByText('Rank')).toBeInTheDocument();
    expect(screen.getByText('Alpha')).toBeInTheDocument();
  });

  it('Rank/Alpha 禁用时输入不可编辑且提示原因', () => {
    render(<MossBlockTable blocks={defaultMossBlocksConfig()} fullMode rankAlphaDisabled onChange={vi.fn()} />);
    expect(screen.getByText(/LyCORIS/)).toBeInTheDocument();
    expect(screen.getByLabelText('block 0 Rank')).toBeDisabled();
    expect(screen.getByLabelText('block 0 Alpha')).toBeDisabled();
  });

  it('切换启用回写 index 与 patch', () => {
    const onChange = vi.fn();
    render(<MossBlockTable blocks={defaultMossBlocksConfig()} fullMode={false} rankAlphaDisabled={false} onChange={onChange} />);
    fireEvent.click(screen.getByLabelText('block 3 启用'));
    expect(onChange).toHaveBeenCalledWith(3, { enabled: false });
  });

  it('倍率输入钳制到 0.01..10', () => {
    const onChange = vi.fn();
    render(<MossBlockTable blocks={defaultMossBlocksConfig()} fullMode rankAlphaDisabled={false} onChange={onChange} />);
    fireEvent.change(screen.getByLabelText('block 0 lr 倍率'), { target: { value: '99' } });
    expect(onChange).toHaveBeenCalledWith(0, { lrMultiplier: 10 });
  });
});
```

`components/training/MossLayeredTrainingSection.test.tsx`：

```tsx
/**
 * MossLayeredTrainingSection 测试 — 总开关、模式切换、批量按钮与错误展示
 */
import React from 'react';
import { describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen } from '@testing-library/react';
import MossLayeredTrainingSection from './MossLayeredTrainingSection';
import { defaultMossBlocksConfig, defaultMossTrainingConfig } from './mossParams';
import type { MossTrainingConfig, TrainingState } from './trainingTypes';

const makeState = (overrides: Partial<TrainingState> = {}, moss: Partial<MossTrainingConfig> = {}): TrainingState => ({
  moss: { ...defaultMossTrainingConfig(), ...moss },
  learningRate: '1e-4',
  networkDim: 8,
  networkAlpha: 8,
  trainingType: 'lora',
  ...overrides,
} as Partial<TrainingState> as TrainingState);

const renderSection = (state: TrainingState, onFieldChange = vi.fn()) =>
  render(<MossLayeredTrainingSection state={state} onFieldChange={onFieldChange} />);

describe('MossLayeredTrainingSection', () => {
  it('总开关关闭时不渲染表格', () => {
    renderSection(makeState());
    expect(screen.queryByRole('table')).toBeNull();
  });

  it('打开总开关渲染表格与模式开关', () => {
    renderSection(makeState({}, { layeredEnabled: true }));
    expect(screen.getByRole('table')).toBeInTheDocument();
    expect(screen.getByLabelText('完整模式')).toBeInTheDocument();
  });

  it('全部锁定写回 42 个 disabled', () => {
    const onFieldChange = vi.fn();
    renderSection(makeState({}, { layeredEnabled: true }), onFieldChange);
    fireEvent.click(screen.getByText('全部锁定'));
    const next = onFieldChange.mock.calls[0][1] as MossTrainingConfig;
    expect(next.blocks).toHaveLength(42);
    expect(next.blocks.every(block => !block.enabled)).toBe(true);
  });

  it('前段按钮只锁定 0-13', () => {
    const onFieldChange = vi.fn();
    renderSection(makeState({}, { layeredEnabled: true }), onFieldChange);
    fireEvent.click(screen.getByText('前段锁定'));
    const next = onFieldChange.mock.calls[0][1] as MossTrainingConfig;
    expect(next.blocks.slice(0, 14).every(block => !block.enabled)).toBe(true);
    expect(next.blocks.slice(14).every(block => block.enabled)).toBe(true);
  });

  it('LoHa 下 Rank/Alpha 列禁用', () => {
    renderSection(makeState({ trainingType: 'loha' }, { layeredEnabled: true, layeredFullMode: true }));
    expect(screen.getByText(/LyCORIS/)).toBeInTheDocument();
  });

  it('全部锁定时展示校验错误', () => {
    const blocks = defaultMossBlocksConfig().map(block => ({ ...block, enabled: false }));
    renderSection(makeState({}, { layeredEnabled: true, blocks }));
    expect(screen.getByText(/至少启用一个 Block/)).toBeInTheDocument();
  });
});
```

`components/training/MossTrainingSection.test.tsx` 追加冒烟：

```tsx
it('挂载分层训练入口', () => {
  renderSection(readyState());
  expect(screen.getByText('MOSS 分层训练 / 锁层训练')).toBeInTheDocument();
});
```

- [ ] **Step 2: 跑测试确认失败**

Run: `npx vitest run components/training/MossBlockTable.test.tsx components/training/MossLayeredTrainingSection.test.tsx`
Expected: FAIL，模块不存在。

- [ ] **Step 3: 实现组件**

`components/training/mossParams.ts` 追加：

```ts
/** 42 层三段批量选区（等分），UI 分组显示。 */
export const MOSS_BLOCK_SECTIONS: readonly { label: string; start: number; end: number }[] = [
  { label: '前段', start: 0, end: 14 },
  { label: '中段', start: 14, end: 28 },
  { label: '后段', start: 28, end: 42 },
];
```

`MossBlockTable.tsx` 结构（样式对齐 `Krea2TrainingSection.tsx` 的表格与 `text-[10px]` 字号）：

```tsx
/**
 * MOSS 分层训练 block 表格 — 42 槽位启用 / lr 倍率 / Rank / Alpha 编辑
 *
 * 职责：渲染固定 42 行表格；精简档只显示启用列，完整档追加三列；
 *      Rank/Alpha 在 LyCORIS 算法下禁用并显示原因。
 * 数据链路：父组件传入 blocks → 行内输入 → onChange(index, patch) → 父组件写回 state.moss.blocks。
 * 依赖：trainingTypes 的 MossBlockConfig；不依赖 React 之外的状态。
 * 副作用：无（受控组件）。
 */
interface MossBlockTableProps {
  blocks: MossBlockConfig[];
  fullMode: boolean;
  rankAlphaDisabled: boolean;
  onChange: (index: number, patch: Partial<MossBlockConfig>) => void;
}

const clampNumber = (raw: string, min: number, max: number, fallback: number): number => {
  const parsed = Number(raw);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(min, Math.min(max, parsed));
};
```

渲染：`<table>` 表头 `Block / 启用 / lr 倍率 / Rank / Alpha`，每行三个输入都带 `aria-label`（`block ${index} 启用`、`block ${index} lr 倍率`、`block ${index} Rank`、`block ${index} Alpha`）；锁定行输入置灰；`rankAlphaDisabled` 时 Rank/Alpha 输入 `disabled` 并在表头加 `LyCORIS 无逐模块 rank` 说明。

`MossLayeredTrainingSection.tsx`：

```tsx
/**
 * MOSS 分层训练 / 锁层训练设置区 — 总开关、精简/完整两档、批量选区与校验
 *
 * 职责：编辑 state.moss.layeredEnabled / layeredFullMode / blocks；
 *      按训练类型判断 Rank/Alpha 是否可用；就地展示 buildMossLayeredArgs 的校验错误。
 * 数据链路：onFieldChange('moss', next) → trainingReducer → 预览/启动参数（buildMossNetworkArgs）。
 * 依赖：mossParams（buildMossLayeredArgs / MOSS_BLOCK_SECTIONS / defaultMossBlocksConfig）、MossBlockTable。
 * 副作用：无（受控组件）。
 */
```

批量按钮实现：

```tsx
const moss = state.moss;
const setMoss = (patch: Partial<MossTrainingConfig>) =>
  onFieldChange('moss', { ...moss, ...patch });

const setAll = (enabled: boolean) =>
  setMoss({ blocks: moss.blocks.map(block => ({ ...block, enabled })) });
const setSection = (start: number, end: number) =>
  setMoss({
    blocks: moss.blocks.map((block, index) =>
      index >= start && index < end ? { ...block, enabled: false } : block),
  });
```

`MossTrainingSection.tsx` 在显存守卫那一排之后挂载：

```tsx
<MossLayeredTrainingSection state={state} onFieldChange={onFieldChange} />
```

- [ ] **Step 4: 跑测试与类型检查**

Run: `npx vitest run components/training/MossBlockTable.test.tsx components/training/MossLayeredTrainingSection.test.tsx components/training/MossTrainingSection.test.tsx`
Expected: PASS。

Run: `npm run typecheck`
Expected: 无错误。

- [ ] **Step 5: Commit**

```bash
git add components/training/MossBlockTable.tsx components/training/MossBlockTable.test.tsx components/training/MossLayeredTrainingSection.tsx components/training/MossLayeredTrainingSection.test.tsx components/training/MossTrainingSection.tsx components/training/MossTrainingSection.test.tsx components/training/mossParams.ts
git commit -m "feat(moss): 增加分层训练 UI 与 42 槽位表格

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### T5: Python 分层规格解析（MossLayeredSpec）

- **Depends on:** 无（协议来自 T2，代码独立）

**Files:**
- Modify: `data/training-scripts/lib/moss_support.py`（`MOSS_MAX_BLOCKS_TO_SWAP` 之后、`scan_moss_modules` 之前）
- Test: `tests/python/test_moss_support.py`（追加 TestCase）

**Interfaces:**
- Produces:
  - `MOSS_LR_MULTIPLIER_MIN = 0.01`、`MOSS_LR_MULTIPLIER_MAX = 10`
  - `@dataclass MossLayeredSpec(lr_weights, ranks, alphas, enabled)`
    - `is_locked(block_idx) -> bool`：仅 `lr_weights[block_idx] <= 0`
    - `lr_multiplier_for_block(block_idx) -> float`
    - `rank_alpha_for_block(block_idx, default_dim, default_alpha) -> tuple[int, float]`
    - `clamp_ranks(max_rank) -> list[int]`
  - `parse_moss_layered_spec(network_args: dict, num_blocks: int = MOSS_NUM_LAYERS) -> MossLayeredSpec`

- **验收:** `data/training-env/Scripts/python.exe -m pytest tests/python/test_moss_support.py -q` 通过。

- **状态:** completed ｜ **证据:** commits a18673b0 + 452ff365；test_moss_support 52 passed + 13 subtests、与 test_moss_lora 合并 76 passed；内存变异探针 9/9 killed；review Approved（无 Critical/Important，5 条 Minor 已记台账）

- [ ] **Step 1: 写失败测试**

在 `tests/python/test_moss_support.py` 追加：

```python
class MossLayeredSpecTest(unittest.TestCase):
    def test_locked_only_by_zero_lr(self):
        spec = MossLayeredSpec(enabled=True)
        self.assertFalse(spec.is_locked(0))
        spec.lr_weights[3] = 0.0
        self.assertTrue(spec.is_locked(3))

    def test_rank_zero_means_default_not_locked(self):
        spec = MossLayeredSpec(enabled=True)
        self.assertFalse(spec.is_locked(5))
        rank, alpha = spec.rank_alpha_for_block(5, default_dim=8, default_alpha=8)
        self.assertEqual(rank, 8)
        self.assertEqual(alpha, 8.0)

    def test_parse_requires_all_42_values(self):
        with self.assertRaises(MossSupportError):
            parse_moss_layered_spec({"moss_layered_enabled": "1", "moss_lr_weights": "1,1"})

    def test_parse_missing_key_disables(self):
        self.assertFalse(parse_moss_layered_spec({}).enabled)

    def test_parse_rejects_nan(self):
        payload = {
            "moss_layered_enabled": "1",
            "moss_lr_weights": ",".join(["nan"] * 42),
        }
        with self.assertRaises(MossSupportError):
            parse_moss_layered_spec(payload)

    def test_clamp_ranks_reports_indices(self):
        spec = MossLayeredSpec(enabled=True)
        spec.ranks[2] = 64
        spec.ranks[4] = 8
        clamped = spec.clamp_ranks(16)
        self.assertEqual(clamped, [2])
        self.assertEqual(spec.ranks[2], 16)
        self.assertEqual(spec.ranks[4], 8)
```

顶部导入补 `MossLayeredSpec, parse_moss_layered_spec`。

- [ ] **Step 2: 跑测试确认失败**

Run: `data/training-env/Scripts/python.exe -m pytest tests/python/test_moss_support.py -q`
Expected: FAIL，`ImportError: cannot import name 'MossLayeredSpec'`。

- [ ] **Step 3: 实现**

在 `lib/moss_support.py` 的 `MOSS_MAX_BLOCKS_TO_SWAP` 之后加：

```python
MOSS_LR_MULTIPLIER_MIN = 0.01
MOSS_LR_MULTIPLIER_MAX = 10.0


@dataclass
class MossLayeredSpec:
    """MOSS 分层规格：每 block 的 lr 乘数 / rank / alpha。

    锁定判定只看 lr 乘数是否为 0；rank/alpha 为 0 表示沿用全局值，
    因此未指定 rank 的启用层不会被误锁。
    """

    lr_weights: list[float] = field(default_factory=lambda: [1.0] * MOSS_NUM_LAYERS)
    ranks: list[int] = field(default_factory=lambda: [0] * MOSS_NUM_LAYERS)
    alphas: list[float] = field(default_factory=lambda: [0.0] * MOSS_NUM_LAYERS)
    enabled: bool = False

    def is_locked(self, block_idx: int) -> bool:
        return self.lr_weights[block_idx] <= 0

    def lr_multiplier_for_block(self, block_idx: int) -> float:
        return max(0.0, float(self.lr_weights[block_idx]))

    def rank_alpha_for_block(
        self, block_idx: int, default_dim: int, default_alpha: float
    ) -> tuple[int, float]:
        rank = self.ranks[block_idx] if self.ranks[block_idx] > 0 else default_dim
        alpha = self.alphas[block_idx] if self.alphas[block_idx] > 0 else default_alpha
        return int(rank), float(alpha)

    def has_rank_alpha_override(self) -> bool:
        """是否存在逐层 rank/alpha 覆盖；LyCORIS 后端用它决定是否拒绝。"""
        return any(value > 0 for value in self.ranks) or any(value > 0 for value in self.alphas)

    def clamp_ranks(self, max_rank: int) -> list[int]:
        """把超过显存守卫后全局 rank 的覆盖值夹回上限，返回被改动的下标。

        与 `moss_vram_guard._scaled_alpha` 同一不变量：降 rank 时按同比例缩放
        alpha，使该层生效缩放 alpha/rank 不变。alpha 为 0 表示沿用全局值，
        此时由调用方（守卫或外部配置）决定全局 alpha，这里不再额外缩放。
        """
        clamped: list[int] = []
        for index, value in enumerate(self.ranks):
            if value > max_rank:
                old_rank = value
                new_rank = int(max_rank)
                self.ranks[index] = new_rank
                if self.alphas[index] > 0:
                    self.alphas[index] = float(self.alphas[index]) * new_rank / old_rank
                clamped.append(index)
        return clamped


def _as_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _parse_float_list(raw, expected: int, name: str, default: float) -> list[float]:
    if raw is None:
        return [default] * expected
    parts = str(raw).split(",")
    if len(parts) != expected:
        raise MossSupportError(f"{name} 必须是 {expected} 个逗号分隔数值，收到 {len(parts)} 个")
    values: list[float] = []
    for part in parts:
        try:
            value = float(part)
        except ValueError as error:
            raise MossSupportError(f"{name} 包含非法数值: {part!r}") from error
        if not math.isfinite(value):
            raise MossSupportError(f"{name} 包含非有限数值: {part!r}")
        values.append(value)
    return values


def _parse_int_list(raw, expected: int, name: str) -> list[int]:
    if raw is None:
        return [0] * expected
    parts = str(raw).split(",")
    if len(parts) != expected:
        raise MossSupportError(f"{name} 必须是 {expected} 个逗号分隔整数，收到 {len(parts)} 个")
    values: list[int] = []
    for part in parts:
        try:
            value = int(part)
        except ValueError as error:
            raise MossSupportError(f"{name} 包含非法整数: {part!r}") from error
        values.append(value)
    return values


def parse_moss_layered_spec(network_args: dict, num_blocks: int = MOSS_NUM_LAYERS) -> MossLayeredSpec:
    """从 network_args 解析 42 槽分层规格；键与 mossParams.ts 输出一一对应。"""
    if not _as_bool(network_args.get("moss_layered_enabled")):
        return MossLayeredSpec(enabled=False)
    spec = MossLayeredSpec(enabled=True)
    spec.lr_weights = _parse_float_list(network_args.get("moss_lr_weights"), num_blocks, "moss_lr_weights", 1.0)
    spec.ranks = _parse_int_list(network_args.get("moss_ranks"), num_blocks, "moss_ranks")
    spec.alphas = _parse_float_list(network_args.get("moss_alphas"), num_blocks, "moss_alphas", 0.0)
    for value in spec.lr_weights:
        if value != 0 and not (MOSS_LR_MULTIPLIER_MIN <= value <= MOSS_LR_MULTIPLIER_MAX):
            raise MossSupportError(
                f"moss_lr_weights 必须是 0 或 {MOSS_LR_MULTIPLIER_MIN}～{MOSS_LR_MULTIPLIER_MAX}，收到 {value}"
            )
    return spec
```

`math`、`dataclass`、`field` 已在 `moss_support.py` 顶部导入；`_as_bool` 当前不存在，按上面的实现新增。

- [ ] **Step 4: 跑测试确认通过**

Run: `data/training-env/Scripts/python.exe -m pytest tests/python/test_moss_support.py -q`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add data/training-scripts/lib/moss_support.py tests/python/test_moss_support.py
git commit -m "feat(moss): 解析分层训练规格

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### T6: Python 注入过滤、逐层 rank 与优化器分组

- **Depends on:** T5

**Files:**
- Modify: `data/training-scripts/lib/moss_lora.py:84-230`（PEFT 类）、`281-449`（LyCORIS 类）、`456-514`（工厂）
- Test: `tests/python/test_moss_lora.py`（追加用例）

**Interfaces:**
- Consumes: T5 的 `MossLayeredSpec`
- Produces:
  - `MossLoraNetwork(..., layered: MossLayeredSpec | None = None)`、`MossLycorisNetwork(..., layered=...)`
  - `create_moss_network(dit, scan, network_cfg, net_args=None, quant="nf4", layered=None)`
  - 两个网络类的 `lr_ratios() -> dict[str, float]`（组名 → 倍率）

- **验收:** `data/training-env/Scripts/python.exe -m pytest tests/python/test_moss_lora.py -q` 通过。

- **状态:** completed │ **证据:** commit a9a67eaf；test_moss_lora 32 passed + 50 subtests、关联回归 152 passed；两处必要偏离已核实（PEFT 0.21 无条件 `.keys()`；逐层 rank 下训练缩放与导出 alpha 一致）；review Approved（无 Critical/Important，6 条 Minor 已记台账）

- [ ] **Step 1: 写失败测试**

在 `tests/python/test_moss_lora.py` 追加：

```python
class MossLayeredLoraTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = tiny_moss_model(num_layers=2).eval()
        self.scan = scan_moss_modules(self.model, num_layers=2)

    def _spec(self):
        spec = MossLayeredSpec(enabled=True)
        spec.ranks = [0, 0]
        spec.alphas = [0.0, 0.0]
        return spec

    def test_locked_block_not_injected(self):
        spec = self._spec()
        spec.lr_weights[0] = 0.0
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, layered=spec)
        self.assertEqual(len(network.modules_by_path), 6)
        self.assertNotIn("layers.0.proj.q", network.modules_by_path)

    def test_export_excludes_locked_block(self):
        spec = self._spec()
        spec.lr_weights[1] = 0.0
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, layered=spec)
        state = network.lora_state_dict()
        self.assertFalse(any(key.startswith("lora_unet_layers_1_") for key in state))

    def test_rank_override_applies_from_rank_pattern(self):
        spec = self._spec()
        spec.ranks[1] = 8
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, layered=spec)
        down = network.modules_by_path["layers.1.proj.q"].lora_A["default"].weight
        self.assertEqual(tuple(down.shape), (8, 64))

    def test_lr_ratios_split_only_changed_blocks(self):
        spec = self._spec()
        spec.lr_weights = [1.0, 0.5]
        network = MossLoraNetwork(self.model, self.scan, network_dim=4, network_alpha=4, layered=spec)
        groups = network.prepare_optimizer_params(1e-4)
        names = {group["group_name"]: group["lr"] for group in groups}
        self.assertEqual(names["blocks"], 1e-4)
        self.assertAlmostEqual(names["blk_1"], 5e-5)

    def test_lycoris_rejects_rank_override(self):
        spec = self._spec()
        spec.ranks[0] = 8
        with self.assertRaises(MossSupportError):
            create_moss_network(
                self.model, self.scan, {"rank": 4, "alpha": 4},
                {"algo": "loha"}, "bf16", layered=spec,
            )
```

顶部导入补 `MossLayeredSpec`、`MossSupportError`。

- [ ] **Step 2: 跑测试确认失败**

Run: `data/training-env/Scripts/python.exe -m pytest tests/python/test_moss_lora.py -q`
Expected: FAIL，构造函数不接受 `layered`。

- [ ] **Step 3: 实现**

`lib/moss_lora.py`：

1. 导入 `re`、`MOSS_BLOCK_TARGETS` 与 `MossLayeredSpec`：

```python
import re
from lib.moss_support import MOSS_BLOCK_TARGETS, MossLayeredSpec, MossScanResult, MossSupportError
```

2. `MossLoraNetwork.__init__` 增加参数并在 `self._inject()` 之前保存状态：

```python
        layered: MossLayeredSpec | None = None,
...
        self.layered = layered or MossLayeredSpec(enabled=False)
        self.lr_ratio_by_path: dict[str, float] = {}
        self.block_index_by_path: dict[str, int] = {}
        self._group_ratios: dict[str, float] = {}
        self._inject()
```

3. `_targets()` 过滤锁定层并记录倍率：

```python
    def _targets(self) -> list[tuple[str, str]]:
        targets: list[tuple[str, str]] = []
        for index in sorted(self.scan.blocks):
            if self.layered.enabled and self.layered.is_locked(index):
                continue
            for name in MOSS_BLOCK_TARGETS:
                path = self.scan.blocks[index][name]
                targets.append((path, "blocks"))
                self.block_index_by_path[path] = index
                self.lr_ratio_by_path[path] = (
                    self.layered.lr_multiplier_for_block(index) if self.layered.enabled else 1.0
                )
        if self.include_root:
            for path in self.scan.root_paths():
                targets.append((path, "root"))
                self.lr_ratio_by_path[path] = 1.0
        if not targets:
            raise MossSupportError("LoRA 目标为空；请检查 include_root 与分层配置")
        return targets
```

4. PEFT 注入增加 rank/alpha 覆盖：

```python
        rank_pattern: dict[str, int] = {}
        alpha_pattern: dict[str, float] = {}
        if self.layered.enabled and self.layered.has_rank_alpha_override():
            weights_by_path = {
                path: index for index, modules in self.scan.blocks.items() for path in modules.values()
            }
            for path, index in weights_by_path.items():
                rank, alpha = self.layered.rank_alpha_for_block(index, self.network_dim, self.network_alpha)
                if rank != self.network_dim:
                    rank_pattern[re.escape(path)] = rank
                if alpha != self.network_alpha:
                    alpha_pattern[re.escape(path)] = alpha
        config = LoraConfig(
            r=self.network_dim,
            lora_alpha=self.network_alpha,
            target_modules=[path for path, _ in targets],
            lora_dropout=self.dropout,
            bias="none",
            task_type=None,
            rank_pattern=rank_pattern or None,
            alpha_pattern=alpha_pattern or None,
        )
```

5. `prepare_optimizer_params` 按倍率分组：

```python
    def lr_ratios(self) -> dict[str, float]:
        return dict(self._group_ratios)

    def prepare_optimizer_params(self, default_lr: float) -> list[dict]:
        """按倍率分组：倍率 1 的 block 合并为 blocks，其余各自成组。"""
        groups: dict[str, list[nn.Parameter]] = {}
        ratios: dict[str, float] = {}
        for path, module in self.modules_by_path.items():
            ratio = self.lr_ratio_by_path.get(path, 1.0)
            index = self.block_index_by_path.get(path)
            if self.layered.enabled and ratio != 1.0 and index is not None:
                group_name = f"blk_{index}"
            else:
                group_name = "root" if self.groups_by_path[path] == "root" else "blocks"
            groups.setdefault(group_name, []).extend(_lora_weights(module))
            ratios[group_name] = ratio if group_name.startswith("blk_") else 1.0
        self._group_ratios = ratios
        param_groups = []
        for group_name, params in groups.items():
            if not params:
                continue
            group_lr = float(default_lr) * ratios.get(group_name, 1.0)
            param_groups.append({"params": params, "lr": group_lr, "group_name": group_name})
            print(
                f"[INFO] LoRA 参数组 {group_name}: {sum(p.numel() for p in params)} 参数, lr={group_lr}",
                flush=True,
            )
        return param_groups
```

注意：root 组的倍率固定 1；`blocks` 组混合了倍率 1 的 block。`ratios` 里只记录非 1 的组，其余查询返回 1。

6. `MossLycorisNetwork` 同样在构造函数接收 `layered`，并在 `self._inject()` 之前初始化 `lr_ratio_by_path` / `block_index_by_path` / `_group_ratios` 与 `lr_ratios()` 方法（`lr_ratios` 返回 `dict(self._group_ratios)`，与 PEFT 版相同）。`_targets()` 与 `prepare_optimizer_params` 的差异只在参数收集（`module.parameters()` 而非 `_lora_weights`）：

```python
    def _targets(self) -> list[tuple[str, str]]:
        targets: list[tuple[str, str]] = []
        for index in sorted(self.scan.blocks):
            if self.layered.enabled and self.layered.is_locked(index):
                continue
            for name in MOSS_BLOCK_TARGETS:
                path = self.scan.blocks[index][name]
                targets.append((path, "blocks"))
                self.block_index_by_path[path] = index
                self.lr_ratio_by_path[path] = (
                    self.layered.lr_multiplier_for_block(index) if self.layered.enabled else 1.0
                )
        if self.include_root:
            for path in self.scan.root_paths():
                targets.append((path, "root"))
                self.lr_ratio_by_path[path] = 1.0
        if not targets:
            raise MossSupportError("LoRA 目标为空；请检查 include_root 与分层配置")
        return targets

    def prepare_optimizer_params(self, default_lr: float) -> list[dict]:
        groups: dict[str, list[nn.Parameter]] = {}
        ratios: dict[str, float] = {}
        for path, module in self.modules_by_path.items():
            ratio = self.lr_ratio_by_path.get(path, 1.0)
            index = self.block_index_by_path.get(path)
            if self.layered.enabled and ratio != 1.0 and index is not None:
                group_name = f"blk_{index}"
            else:
                group_name = "root" if self.groups_by_path[path] == "root" else "blocks"
            groups.setdefault(group_name, []).extend(
                p for p in module.parameters() if p.requires_grad
            )
            ratios[group_name] = ratio if group_name.startswith("blk_") else 1.0
        self._group_ratios = ratios
        param_groups = []
        for group_name, params in groups.items():
            if not params:
                continue
            group_lr = float(default_lr) * ratios.get(group_name, 1.0)
            param_groups.append({"params": params, "lr": group_lr, "group_name": group_name})
            print(
                f"[INFO] LoRA 参数组 {group_name}: {sum(p.numel() for p in params)} 参数, lr={group_lr}",
                flush=True,
            )
        return param_groups
```

7. `create_moss_network` 加 `layered` 参数；在进入 LyCORIS 之前拒绝覆盖：

```python
    if layered is not None and layered.enabled and (algo != "lora" or dora):
        if layered.has_rank_alpha_override():
            raise MossSupportError(
                "逐模块 Rank/Alpha 仅支持普通 LoRA（PEFT）；"
                f"当前算法 {algo}{' + DoRA' if dora else ''} 使用 LyCORIS，无法按层设置 rank"
            )
```

并把它传给两个网络构造器。

- [ ] **Step 4: 跑测试确认通过**

Run: `data/training-env/Scripts/python.exe -m pytest tests/python/test_moss_lora.py -q`
Expected: PASS（含既有 PEFT 用例）。

- [ ] **Step 5: Commit**

```bash
git add data/training-scripts/lib/moss_lora.py tests/python/test_moss_lora.py
git commit -m "feat(moss): 锁定层不注入并支持逐层 rank 与 lr 分组

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### T7: Python 入口接入（守卫 clamp 与续训 lr）

- **Depends on:** T6

**Files:**
- Modify: `data/training-scripts/moss_train_network.py:448-457`（`_sync_resume_lr`）
- Modify: `data/training-scripts/moss_train_network.py:790-810`（spec 解析与工厂调用）
- Modify: `data/training-scripts/moss_train_network.py:1045`（续训调用）
- Modify: `data/training-scripts/lib/moss_support.py:107-114`（`clamp_ranks` 同步按比例缩放 alpha，镜像守卫 `_scaled_alpha`）
- Test: `tests/python/test_moss_train_network.py`（追加用例）

**Interfaces:**
- Consumes: T5 的 `parse_moss_layered_spec`、T6 的 `create_moss_network(..., layered=)` 与 `network.lr_ratios()`
- Produces: `_sync_resume_lr(optimizer, scheduler, default_lr, lr_ratios: dict[str, float] | None = None)`

- **验收:** `data/training-env/Scripts/python.exe -m pytest tests/python/test_moss_train_network.py -q` 通过。

- **状态:** completed │ **证据:** commits df11fbc4 + 96d7a29e；目标 54 条通过、三文件 139 passed + 63 subtests、相关 11 文件 277 passed；复审 4/4 ADDRESSED；alpha 随 rank 同比例缩放已端到端钉住（守卫 4→2、block 8→2、alpha 64→16、导出形状与 alpha 一致）

- [ ] **Step 1: 写失败测试**

在 `tests/python/test_moss_train_network.py` 追加：

```python
class SyncResumeLrTest(unittest.TestCase):
    def _optimizer(self):
        params = [torch.nn.Parameter(torch.zeros(1)) for _ in range(3)]
        return torch.optim.SGD([
            {"params": [params[0]], "lr": 1.0, "group_name": "blocks"},
            {"params": [params[1]], "lr": 1.0, "group_name": "blk_3"},
            {"params": [params[2]], "lr": 1.0, "group_name": "root"},
        ], lr=1.0)

    def test_ratios_restore_layered_lr(self):
        optimizer = self._optimizer()
        scheduler = SimpleNamespace(base_lrs=[1.0, 1.0, 1.0])
        _sync_resume_lr(optimizer, scheduler, 1e-4, {"blk_3": 0.5})
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1e-4)
        self.assertAlmostEqual(optimizer.param_groups[1]["lr"], 5e-5)
        self.assertAlmostEqual(optimizer.param_groups[2]["lr"], 1e-4)
        self.assertAlmostEqual(scheduler.base_lrs[1], 5e-5)

    def test_without_ratios_keeps_uniform_lr(self):
        optimizer = self._optimizer()
        scheduler = SimpleNamespace(base_lrs=[1.0, 1.0, 1.0])
        _sync_resume_lr(optimizer, scheduler, 2e-4)
        self.assertTrue(all(group["lr"] == 2e-4 for group in optimizer.param_groups))


class ClampLayeredRanksTest(unittest.TestCase):
    def test_clamp_uses_guard_rank(self):
        spec = MossLayeredSpec(enabled=True)
        spec.ranks[3] = 64
        clamped = spec.clamp_ranks(16)
        self.assertEqual(clamped, [3])
        self.assertEqual(spec.ranks[3], 16)
```

顶部导入补 `_sync_resume_lr`、`MossLayeredSpec`、`SimpleNamespace`、`torch`（若未导入）。

- [ ] **Step 2: 跑测试确认失败**

Run: `data/training-env/Scripts/python.exe -m pytest tests/python/test_moss_train_network.py -q`
Expected: FAIL，`_sync_resume_lr` 不接受第 4 个参数。

- [ ] **Step 3: 实现**

修改 `_sync_resume_lr`：

```python
def _sync_resume_lr(optimizer, scheduler, default_lr: float, lr_ratios: dict[str, float] | None = None) -> None:
    """resume 后把优化器与调度器对齐到当前配置学习率；分层启用时按组倍率恢复。"""
    ratios = lr_ratios or {}
    group_ratios: list[float] = []
    for group in optimizer.param_groups:
        ratio = float(ratios.get(group.get("group_name"), 1.0))
        group_ratios.append(ratio)
        group["lr"] = default_lr * ratio
    targets = (scheduler, getattr(scheduler, "scheduler", None))
    for target in targets:
        base_lrs = getattr(target, "base_lrs", None)
        if base_lrs is not None:
            for index in range(len(base_lrs)):
                ratio = group_ratios[index] if index < len(group_ratios) else 1.0
                base_lrs[index] = default_lr * ratio
```

在 `create_moss_network` 调用前（守卫之后）加：

```python
    layered_spec = parse_moss_layered_spec(net_args)
```

顶部 `from lib.moss_support import (...)` 的导入列表加入 `parse_moss_layered_spec`。

```python
    if layered_spec.enabled:
        clamped_blocks = layered_spec.clamp_ranks(int(rank))
        if clamped_blocks:
            print(
                f"[WARN] 逐层 Rank 覆盖超过全局上限 {int(rank)}；"
                f"以下 block 已 clamp（alpha 按同比例缩放）: {clamped_blocks}",
                flush=True,
            )
```

`clamp_ranks` 必须在夹紧 rank 的同时按 `new_rank / old_rank` 缩放该层 alpha（与 `lib/moss_vram_guard.py` 的 `_scaled_alpha` 同一不变量）：否则被 clamp 的层 `alpha/rank` 缩放会静默放大，错误 alpha 还会随权重写进导出文件。测试需断言 clamp 后 `alphas[i] * old_rank / new_rank` 等于原值。

工厂调用改为：

```python
    network = create_moss_network(dit, scan, effective_network_cfg, net_args, quant, layered=layered_spec)
```

续训调用改为：

```python
        _sync_resume_lr(optimizer, scheduler, default_lr, network.lr_ratios())
```

同时更新文件头模块说明，补「分层训练规格解析与续训 lr 倍率恢复」。

- [ ] **Step 4: 跑测试确认通过**

Run: `data/training-env/Scripts/python.exe -m pytest tests/python/test_moss_train_network.py -q`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add data/training-scripts/moss_train_network.py tests/python/test_moss_train_network.py
git commit -m "feat(moss): 接入分层规格、守卫 clamp 与续训 lr 恢复

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

### T8: 文档与全量验证

- **Depends on:** T1-T7

**Files:**
- Modify: `data/training-scripts/README.md`（MOSS LoRA 段后追加「分层训练 / 锁层训练」小节）
- Verify: 全仓定向与合同测试

**Interfaces:**
- Consumes: 全部前序任务
- Produces: 用户可查的参数说明与最终验证记录

- **验收:** `npm run typecheck`、`npm run test:python`、定向 vitest 全绿；README 参数表与实现一致。

- **状态:** completed │ **证据:** commit d7ee7936（README +14 行）；`npm run typecheck` exit 0；定向 vitest 6 文件 227 passed；`npm run test:python` 777 tests OK (skipped=1)；全量 `npm test` 25408/25408 用例通过但 109 个 worker-exit 错误、进程被整机内存看护于 1841s 终止，无 exit 0；review Approved（无 Critical/Important，6 条 Minor 记台账）

- [ ] **Step 1: 更新 README**

在 `data/training-scripts/README.md` 的「MOSS LoRA 族算法」小节之后追加：

```markdown
## MOSS 分层训练 / 锁层训练（`[network]` network_args）

| 键 | 语义 |
|---|---|
| `moss_layered_enabled=1` | 启用逐层控制；关闭时命令与未分层一致 |
| `moss_lr_weights` | 42 个逗号分隔倍率；0 = 锁定该 block（不注入 LoRA、不进优化器、不导出） |
| `moss_ranks` | 42 个整数；0 = 沿用全局 rank。仅普通 LoRA（PEFT）可用 |
| `moss_alphas` | 42 个整数；0 = 沿用全局 alpha。仅普通 LoRA（PEFT）可用 |

- 锁定判定只看 `moss_lr_weights` 是否为 0；`moss_ranks` 为 0 表示未指定，不会被误锁。
- LoCon / LoHa / LoKR / DyLoRA / DoRA 走 LyCORIS，没有逐模块 rank API；设置 Rank/Alpha 覆盖会在 TS 与 Python 两侧报错。
- 显存守卫降级全局 rank 时，超过上限的逐层 Rank 会被 clamp 并打印 `[WARN]`。
- 续训时按参数组名恢复 lr 倍率，分层 lr 不会在 resume 后被拉回全局值。
```

- [ ] **Step 2: 跑类型检查**

Run: `npm run typecheck`
Expected: exit 0。

- [ ] **Step 3: 跑定向前端测试**

Run: `npx vitest run components/training/mossParams.test.ts components/training/MossBlockTable.test.tsx components/training/MossLayeredTrainingSection.test.tsx components/training/MossTrainingSection.test.tsx components/training/trainingLaunchParams.test.ts utils/main/ipc/mossTrainingConfig.test.ts`
Expected: 全部 PASS。

- [ ] **Step 4: 跑 Python 合同测试**

Run: `npm run test:python`
Expected: 全部 PASS。

- [ ] **Step 5: 全量确认**

Run: `npm test`
Expected: 全绿；若出现与本次无关的存量红（如 proxy retry-after 抖动），单独复跑该文件确认并记录。

- [ ] **Step 6: Commit**

```bash
git add data/training-scripts/README.md
git commit -m "docs(moss): 说明分层训练参数与 LyCORIS 限制

Co-Authored-By: Claude Code <noreply@anthropic.com>"
```

---

## 最终验收

- 验收基线：`96181470`（终审修复轮 `d7ee7936..96181470`）
- 验收日期：2026-10-28
- **结论:** accepted

| AC | 判据 | 实测证据 | 结果 |
|---|---|---|---|
| A1 | `layeredEnabled=false` 时输出与改动前一致，现有断言不改仍绿 | `npx vitest run components/training/mossParams.test.ts -t "关闭分层时参数与注册顺序不变"` → 1 passed / 51 skipped | 通过 |
| A2 | 锁定 block 不注入、不导出（2 层夹具 6 模块） | `pytest tests/python/test_moss_lora.py -k "locked_block_not_injected or export_excludes_locked_block or rank_override_applies_from_rank_pattern or ratios_restore_layered_lr or lycoris_rejects_rank_override or lr_ratios_split_only_changed_blocks"` → 7 passed；断言 `len(modules_by_path)==6`、`layers.0.proj.q` 不注入、导出无 `lora_unet_layers_1_*` | 通过 |
| A3 | 完整档 rank=16 → 该层 `lora_A` 形状 `[16, 64]` | 训练环境 Python 探针（临时脚本，不入库）→ `RANK 16` / `SHAPE (16, 64)` / `SCALING 0.25` | 通过 |
| A4 | LoHa + Rank 覆盖，TS 与 Python 都报错 | vitest「LyCORIS 算法拒绝 Rank/Alpha 覆盖」1 passed；「普通 LoRA + DoRA 同样拒绝逐层 Rank」1 passed；`pytest -k lycoris_rejects_rank_override` 含在 7 passed 内 | 通过 |
| A5 | 续训后倍率组 lr = default_lr × 倍率 | `pytest tests/python/test_moss_lora.py -k ratios_restore_layered_lr` 通过（blk_3 → 5e-5）；`pytest tests/python/test_moss_train_network.py -k "resume_rejects_changed_layered_group_names or resume_rejects_unlocked_block"` → 2 passed（倍率组集合变化时显式拒绝续训） | 通过 |
| A6 | `npm run typecheck`、定向 vitest、`npm run test:python` 全绿 | typecheck EXIT=0；4 个 moss 测试文件 95 passed；`npm run test:python` → 788 tests OK (skipped=1) | 通过 |

说明：

- A2 的 42 层真实模型未实例化，按本 AC 自带的「2 层夹具为 6」口径验收；41×6=246 由同一 `_targets()` 过滤逻辑线性外推，不另测。
- A5 在「倍率组集合变化」时按终审 I1 修复后的语义显式拒绝续训，而不是静默回落 1×；`ratios_restore_layered_lr` 覆盖同配置下的 lr 恢复，两者合起来才是 A5 的完整口径。
- 全量 `npm test` 未取得干净 exit 0：25408/25408 用例通过，但 109 个 worker-exit 错误、进程在 1841s 被整机内存看护终止。该项如实记为未完成验证，不作为 A6 的证据。
