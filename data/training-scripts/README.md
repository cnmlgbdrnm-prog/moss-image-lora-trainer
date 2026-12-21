# data/training-scripts — Python 训练端（部署事实源）

本目录是模型训练脚本的部署来源。[训练环境管理器](../../src/main/utils/ipc/trainingEnvManager.ts)在开发和打包环境下都从这里部署，维护脚本时应编辑本目录。

## 目录边界（自研 vs 拉取）

| 路径 | 性质 | 维护规则 |
|---|---|---|
| 顶层 `anima_train.py` / `anima_train_concept.py` / `anima_train_network.py` | **自研**入口，应用 UI 直接驱动 | 按需修改，必须配套中文模块说明与合同测试 |
| 顶层 `moss_train_network.py` / `moss_mmdit.py` | **自研**入口 + 从官方 `pipeline_moss_image.py` 迁入的 DiT 定义 | 权重键名与 forward 契约必须与官方一致；量化、卸载、缓存改动必须配 Python 合同测试 |
| 顶层 `train_network.py` / `sdxl_train_network.py` / `fine_tune.py` | **自研改写版**（基于上游 kohya sd-scripts 改造，与上游已分叉） | 修改时勿回退上游风格；上游更新需人工合入 |
| `lib/` | **自研**共享数据层（dataset、optimizer、metrics、saver、resume、anima_network_support、moss_* 等） | 新共享逻辑优先放这里，避免在顶层脚本内重复实现 |
| `sd-scripts/` | **拉取**的上游仓库（原样保留，不随 git 跟踪） | 不修改内部文件；上游版本升级直接整体替换子目录 |
| [`diffusers-official/`](diffusers-official/README.md) | 基于上游 Diffusers 集成的训练入口和共享导出器，`UPSTREAM_COMMIT` 记录基线 | 保留应用的本地改动，更新时运行相关合同测试 |

## MOSS 训练低显存选项（`[training]` 段）

| 键 | 默认 | 说明 |
|---|---|---|
| `moss_activation_offload` | `true`（随 `gradient_checkpointing`） | 用 `torch.autograd.graph.save_on_cpu` 把每层 checkpoint 输入卸载到 pinned CPU；CUDA 实测前向逐位一致、梯度差 ≤1e-5 |
| `moss_empty_cache_interval` | NF4 `1`，BF16 `50` | 每 N 个优化步清一次 allocator 缓存；`gc.collect()` 仍固定每 50 步，避免逐 step 全堆扫描 |
| `moss_attention_backend` | `cudnn`（训练页可直接选择；不可用时启动期回退 `sdpa`） | `cudnn` 走 PyTorch cuDNN attention；1024² 25 步实测 **8.1 vs 11.1 s/it**，与 mem-efficient SDPA 的注意力输出差 **max 4.88e-4 / mean 6.4e-6**。显式 `sdpa` 保持官方数值路径；`xformers` 仍可选（需安装 xformers，仅 CUDA）但无收益；未知值直接报错。`flash` 为可选后端；训练环境安装器会按 CUDA 通道 + 已安装 torch + Python 标签自动选择并校验（SHA256）逐组合预编译轮子（cu124/126/128/130/132、cp310–cp314；cu118/cu121 无构建则跳过），仅 CUDA、fp16/bf16：1024² 25 步端到端 265→261 s、稳态 8.0→7.8 s/it，但 reserved 多约 180 MiB，故不作默认；缺失或探测失败时启动期回退 `cudnn`，再失败回退 `sdpa` |
| `moss_forward_mode` | `sequential` | `sequential` 逐样本串行；`batched` 一次前向处理整批，变长文本用 padding mask 屏蔽。两者在测试覆盖的变长文本、梯度检查点与 `fp32_residual` 下数值等价。block swap 激活且 `batch_size>1` 时 sequential 不兼容，训练入口自动切换 batched 并打印 `[WARN]`（直接调用模型会抛 `ValueError`）。batched 变长 mask 下 `cudnn`/`sdpa` 走选定 SDPA 内核；`flash`/`xformers` 不支持任意 mask，回退 SDPA 并告警一次。非法值 Python 回退 sequential，UI/Main 拒绝 |

NF4 block swap 的 Params4bit CUDA 交换复用 GPU 槽位与 pinned CPU 槽位，但只覆盖 `weight.data`，`quant_state` 仍逐次搬运；pinned 槽位随模块保留，模块驻留 GPU 时其中是旧副本。槽位复用前的 1024² 20 步实测为净负收益（swap8 比 swap0 多约 1.0 GiB reserved、慢 0.4 s/it；768² reserved 多约 0.9 GiB）；复用后的全模型显存/速度尚无落库基准，暂仍推荐 `[network] moss_blocks_to_swap = 0`。

## Loss 与 weighting（`[training]` 段）

MOSS 与 Krea2 共用 `resolve_flow_loss_settings` 解析以下键，Anima 沿用相同默认值；MOSS 与 Krea2 当前训练页不生成这些键，需在 TOML 手写时生效。

| 键 | 默认 | 说明 |
|---|---|---|
| `loss_type` | `l2` | `l2` / `l1` / `huber` / `smooth_l1`；未知值报错 |
| `huber_c` | `0.1` | Huber / smooth_l1 基准阈值，必须为正有限数；指数调度下等价于 `huber_c ** sigma` |
| `huber_scale` | `1.0` | 阈值缩放，必须为正有限数 |
| `huber_schedule` | `exponential` | `exponential`（兼容 `exp` 别名）/ `constant`；大小写与空白归一，其他值报错 |
| `weighting_scheme` | `uniform` | `uniform` / `sigma_sqrt` / `cosmap`；`sigma_sqrt` 将 sigma 下界夹到 `0.1`、权重上限 `100`，避免 MOSS 1% uniform 抽到极小 sigma 时 `sigma^-2` 放大到 `1e12` |

## MOSS Clean-end 噪声调度（`[training]` 段）

| 键 | 默认 | 说明 |
|---|---|---|
| `moss_sigma_schedule` | `native` | `native` 保持原生截断 logit-normal（含 1% uniform，`P(σ≤0.5)≈11.18%`）；`auto_progress` 按 `moss_clean_end_cycle_epochs` 循环推进四阶段（默认每 2 个 epoch 一轮：结构 10% 固定 min → 抬升 15% 余弦到 max → 精修 55% 固定 max → 冷却 20% 余弦回 min）；`cycle_epochs=0` 回退单次四段旧曲线（常规 `0.30/0.55/0.90`，短训 `<200` 步压缩前两段，冷却到 `0.28`）；`auto_adaptive` 在其上叠加 v2 自适应偏置（实验性）：按原生 clean / 低噪声混合 clean / noisy 三个固定分布桶累计未加权 log(loss) 充分统计量，控制信号只用原生 clean 与 noisy（各 `>=16` 个有限样本结算，避免目标占比改变 clean 桶组成造成混杂）；比较连续窗口 log loss 的 Welch 标准误，同时满足效应量（noisy 反弹 `>0.05` / clean 相对退步 `>0.03`）与 `z>2` 才更新；bias 每窗先乘 `0.95` 衰减再按置信度比例加减（单窗上限 `+0.015/-0.02`），硬限幅 `±0.08`；只在抬升期与精修主期生效，结构期与冷却期保持曲线本身。非法值打印 `[WARN]` 回退 `native` |
| `moss_clean_end_min` | `0.12` | 结构期低噪声目标占比；非数值/非有限回退默认，夹取到 `[0.11, 0.48]` |
| `moss_clean_end_max` | `0.38` | 精修期低噪声目标占比；同上夹取，`min > max` 自动互换 |
| `moss_clean_end_cycle_epochs` | `2` | 自动进度循环周期（epoch），整数 `0..100`；`0` = 关闭循环回退单次四段旧曲线；单轮步数按 `round(total_steps * cycle_epochs / max_epochs)` 换算；非整数回退默认，越界夹取并告警 |
| `moss_clean_end_breathe` | `true` | 精修主期周期回拉（`period=max(20, 15% 窗口步数)`、`len=max(4, 4%)`，门槛 `total_steps>=150` 或 `total_steps*effective_batch>=1200`；循环模式下窗口步数为单轮步数） |

低噪声分量用 Kumaraswamy(1.8, 1.4) 映射到 `[0.02, 0.50]`，按闭式概率 `q=(r_target-0.1079)/(1-0.1079)` 替换原生样本，最外层仍只叠加一次 1% uniform；`sample_moss_sigmas(..., return_mixture_mask=True)` 额外返回低噪声分量 mask（不改变随机流），供 `auto_adaptive` 分桶。调度与训练日志每 `max(50, total_steps//10)` 步及每个 epoch 结束打印 `[MOSS sigma] step=... target=... actual=... L_clean=... L_noisy=...`；分桶 loss 取乘 weighting 之前的逐样本未加权值，非有限样本丢弃。`auto_adaptive` 每完成一个控制窗口额外打印 `[MOSS adaptive] window=... n_native=... mean_native=... var_native=... n_mix=... mean_mix=... var_mix=... n_noisy=... mean_noisy=... var_noisy=... z_lag=... z_rebound=... action=... bias=...->...`（count/mean/var 为 log loss 充分统计量，供离线回放校准）。训练页「噪声调度（Clean-end）」默认选 `native`，切到自动模式后才展示占比、循环周期与呼吸回拉；启动日志 `[INFO] sigma schedule` 同步打印 `cycle_epochs`。

## MOSS 残差稳定性（`[training]` 段）

| 键 | 默认 | 说明 |
|---|---|---|
| `moss_fp32_residual_in_bf16` | `false` | BF16 下是否把 42 层 residual 流保持为 fp32（fp16 始终强制启用，fp32 忽略）。开启会让 checkpoint 保存的残差输入从 bf16 变 fp32，估算额外占用约 281 MiB（512²）至 1.11 GiB（1024²）；非布尔值回退 false 并告警 |
| `moss_residual_rotation` | `none` | `none` / `hadamard`。`hadamard` 时残差流保持在 $Q=(Q_3\otimes H_{\text{block}})\operatorname{diag}(s)P$ 旋转基，每个 block 做两次 $Q^\top$（norm 读出）与两次 $Q$（两个 delta 写回）；精确算术下与未旋转模型等价，只改变坐标峰值与浮点舍入。支持 `dim=2^k` 或 `3×2^k`（3072 走 `Q3⊗H1024`）；非法模式回退 `none` 并告警，非法维数报错 |
| `moss_residual_telemetry_interval` | `50` | 残差爆层遥测间隔（优化器更新步），`0` 关闭，合法 `1..10000`；Python 负值/非整数回退 50，超过 10000 夹取并 `[WARN]` |

遥测在目标步只包住一次 DiT forward，batch 内逐样本聚合每层 `abs_max`、`crest`、`top8_share` 与 NONFINITE 标记，并输出 3 行 `[MOSS residual]` 日志：摘要（hot/med/hot_layers/nonfinite）、42 字符热力图（0 基 block index，`10|10|10|10|2`）与 Top-3 层。开启 `moss_residual_rotation=hadamard` 时 hook 观测到的是旋转基下的残差输出，因此日志中的 `abs_max`/`crest`/`top8_share` 反映旋转后的坐标分布；需要原基指标时关闭旋转或对保存张量做逆变换。热力图按各层 `crest / 本步有限层中位数` 分档（`·<0.5 ▂≥0.5 ▄≥0.8 ▆≥1.25 █≥1.5`），原生底模与 heal 后底模使用同一套相对刻度，避免绝对值顶格；`hot` 判定为 `crest ≥ max(100, 1.5×中位数)` 或 NONFINITE。检查点重算阶段已关闭采样，不会重复统计；采样结束立即移除 forward hooks。

MOSS 日志的 `speed` 是最近 20 个优化步的平均训练速度，包含梯度累积；按步/按 epoch 的 checkpoint 保存、旧文件清理和预览采样不计入该指标，任务总耗时仍包含这些操作。采样结束后保留历史窗口，并继续计入下一步的真实训练耗时，避免一次长采样让后续 20 步虚报变慢。该计时修复在下次启动训练或断点续训时生效。

## MOSS 数值精度与非有限更新

- bf16 是默认精度；fp16 可直接选择，Python 入口会强制启用 `fp32_residual`；bf16 可通过 `moss_fp32_residual_in_bf16` 可选启用：每个 block 的残差流保持 fp32，norm 输出再降到计算精度交给 NF4 Linear，文本精炼分支的残差也不再留在低精度。真实 5B DiT 探针（step537 LoRA、128×64×48 latent、228 token、flash、fp16）里 fp16 张量最大 **1846**，残差流为 fp32（**3.1e4**）；同一输入开/关修复的四个 sigma 输出峰值逐项相同（4.469 / 5.062 / 5.656 / 5.031），说明修复只改变舍入路径，不改数值。修复不缩放权重或激活，LoRA 导出与未启用修复的底模保持同一参数化；`fp8` 没有对应修复路径，UI/TOML/Python 三层归一到 bf16，fp32 保留。
- 早期无 LoRA 探针的 block 激活峰值 **5.95e4**（128×64×48 latent、228 token、sigma=0.6、flash 后端）是 **fp32 残差流**，不在 fp16 张量列表里；它本来就不会按 fp16 溢出。第 618 步崩溃的具体越界张量没有在 537 权重上复现，非有限 loss/梯度守卫保留为兜底，告警会打印触发样本的文件名。
- LoRA 适配器始终使用 fp32：bf16 在权重 0.2 附近的 ULP 约 1e-3，与 7e-4 学习率同阶，bf16 主权重会丢失更新；fp16 主权重则需要 GradScaler。`save_precision` 仍按用户设置单独生效。
- 非有限 loss 不做 backward，直接跳过该 batch；非有限梯度跳过该次更新。同一梯度累积组内任一 micro-batch 非有限时整组梯度都会被丢弃；连续 10 次更新非有限才终止训练，告警会打印触发样本的文件名。跳过的步不计入 epoch 平均 loss。
- fp16 下非有限 loss 不 backward，因此 GradScaler 不会因这组 NaN 降 scale：loss scale 只作用于 backward，前向产生的 NaN 无法靠降低 scale 恢复；梯度溢出仍走 `unscale_gradients` → `optimizer.step()` 让 scaler 减半的标准路径。两者都在连续 10 次非有限后终止。
- **AdamW8bit 二阶矩零码修复**：bitsandbytes 的 `state2` 以 256 元素一块、每块一个 absmax 做 uint8 量化，udynamic 码表最小正步长是 `3.25e-7 * absmax2`。块内出现大梯度把 absmax2 撑大后，块内小 v 元素会被舍入成 code 0，kernel 每步从 0 重新累加 `(1-beta2)*g^2`，长期二阶矩永久丢失，分母从 `sqrt(EMA g^2)` 退化成 `sqrt(1-beta2)*|g|`，更新量放大约 20–31.6 倍。2026-10-22 的 `纸绘2` 崩溃就是这个机制：`lora_unet_layers_0_proj_ffn_up_gate_lora_up` 的权重在 104 次更新里从 0.0175 涨到 2.0215（超过 Adam 数学上界约 5 倍），前向随后 NaN。训练循环现在在每个已应用更新之后调用 `lib.optimizer.repair_bnb_second_moment`，把 code 0 且一阶矩非零的元素恢复成 code 1（最小正量子），resume 载入优化器状态后也执行一次；它只给方差下限，不恢复被破坏的历史，也不改变精度、优化器类型或学习率。`PagedAdamW8bit` 的分页状态 state1/state2 在 CPU 托管内存、absmax 在 GPU，修复时逐块把 absmax 移到状态设备再比较，避免跨设备原地运算在训练首步崩溃。

## MOSS LoRA 族算法（`[network]` 段）

`[network] type = "moss_lora"` 固定，具体算法由 `network_args` 的 `algo` 与 `dora_wd` 决定：

| 训练类型 | `algo` | `dora_wd` | 后端 |
|---|---|---|---|
| LoRA / LoRA+DoRA | `lora` | DoRA 时为 `true` | PEFT（无 DoRA）/ LyCORIS（DoRA） |
| LoCon / LoCon+DoRA | `locon` | 同上 | LyCORIS；MOSS 没有卷积目标，效果等同 LoRA |
| LoHa / LoHa+DoRA | `loha` | 同上 | LyCORIS |
| LoKR / LoKR+DoRA | `lokr` | 同上 | LyCORIS |
| DyLoRA | `dylora` | `false` | LyCORIS；`block_size` 取 4（rank 可被 4 整除）否则 1 |

- 常规 LoRA 走 PEFT，NF4 低显存路径不变；其余算法按扫描到的路径精确注入 LyCORIS，导出 `lora_unet_*` 键。
- **DoRA 只允许 BF16 底模**：NF4 的 `Linear4bit` 在 LyCORIS 中会强制 bypass，幅度分解被静默跳过，因此配置构建器与 Python 入口都直接拒绝该组合。
- LoHa / LoKR / DyLoRA 在 NF4 下走 LyCORIS bypass，只计算低秩增量，不重建底模权重；DyLoRA 的 `load_state_dict` 在 LyCORIS 中是空实现，恢复时按 block 拆分拼接权重。
- 保存元数据：PEFT 路径写 `ss_network_module = networks.lora`，LyCORIS 路径写 `lycoris.kohya`，`ss_network_args` 带 `algo` / `dora_wd`。

## MOSS 分层训练 / 锁层训练（`[network]` network_args）

| 键 | 语义 |
|---|---|
| `moss_layered_enabled=1` | 启用逐层控制；关闭时命令与未分层一致 |
| `moss_lr_weights` | 42 个逗号分隔倍率；0 = 锁定该 block（不注入 LoRA、不进优化器、不导出）；非 0 必须位于 0.01–10 |
| `moss_ranks` | 42 个逗号分隔整数；0 = 沿用全局 rank，其余 1–256。仅普通 LoRA（PEFT）可用；UI/TS 侧另要求不超过当前全局 rank |
| `moss_alphas` | 42 个逗号分隔数值；0 = 沿用全局 alpha，其余 0–1024。UI/TS 侧按整数编辑，Python 接受浮点。仅普通 LoRA（PEFT）可用 |

- 锁定判定只看 `moss_lr_weights` 是否为 0；`moss_ranks` 为 0 表示未指定，不会被误锁。
- UI 分两档：精简档只下发启用掩码（`moss_lr_weights` 的 0/1）；完整档才追加 lr 倍率与逐层 Rank/Alpha 覆盖。关闭总开关时不发送任何分层键。
- LoCon / LoHa / LoKR / DyLoRA / DoRA 走 LyCORIS，没有逐模块 rank API；设置 Rank/Alpha 覆盖会在 TS 与 Python 两侧报错（Python 侧在 `create_moss_network` 创建网络时拒绝，发生在 DiT 加载之后）。
- 逐层 Rank 覆盖超过**生效的**全局 rank（守卫降级后的 rank；不是只在守卫实际降级时才 clamp）就会被 clamp 并打印 `[WARN]`；显式 alpha 按同比例缩放以保持该层缩放，继承全局的 alpha 不单独缩放。
- MOSS 梯度累积的 loss 只由 Accelerate 缩放一次。PEFT 完整续训在载入前校验逐模块 alpha 和目标键集合；旧文件缺少 alpha 或配置不匹配时可用仅加载权重模式，不能作为完整续训。导出的 alpha 保持 FP32，LoRA 权重仍遵循保存精度。
- 续训时按参数组名恢复 lr 倍率；检查点与当前配置的「非 1 倍率 block 集合」不一致（组名序列不同）、或解锁了训练时锁定的 block（LoRA 缺键）都会被显式拒绝，不会静默按位置错配 lr 或动量。
- Prodigy / DAdaptAdam / DAdaptLion 只允许所有有效参数组使用相同学习率：纯锁层可用；完整档若启用层倍率不同则在 renderer、主进程及 Python 预检拒绝。根组固定倍率 1，也参与比较；不会静默更换优化器或抹平倍率。
- 续训保留预热/余弦等调度进度，修改基准学习率后仍使用当前步对应的倍率；Plateau 按检查点 `initial_lr` 同比例调整当前 lr 与下限。旧 Plateau 检查点缺少该基准时保留已恢复的 lr/下限并告警，不能可靠调整基准，需要改用仅加载权重模式。
- PEFT 加载会先检查所有目标权重的形状，全部通过后再复制；改变逐层 Rank（含 Rank 1 的广播情况）在完整续训和仅加载权重模式均明确拒绝。
- 部署修订以 [`TRAINING_SCRIPTS_REVISION`](../../src/main/utils/ipc/trainingEnvManager.ts) 为准。更新后重启应用，再启动或恢复训练。已运行的 Python 进程继续使用启动时加载的脚本。
- 导出元数据不记录分层摘要；锁定层只表现为导出文件里缺少对应键。

## 优化器（`[optimizer]` 段）

- `lib/optimizer.py:create_optimizer` 是 Anima、Krea2、MOSS 原生后端的唯一优化器工厂；`Muon` 与 `AdamW4bit` 只在自研入口和 Diffusers 两个脚本里实现。
- `Muon` 由 pytorch_optimizer 提供，要求每个参数组显式带 `use_muon`；`build_muon_param_groups` 按二维性拆分参数，1D bias/norm 与高维卷积核进 `use_muon=False` 的内部 AdamW 分支，组内保留原有 lr/weight_decay。学习率不做额外缩放。
- `AdamW4bit` 由 `torchao.optim` 提供，依赖 `torch.compile` 生成融合内核（64×64 首步实测 9 秒）；torchao 缺失或构造失败时回退 `AdamW8bit`/`AdamW`。状态元素少于 4096 的参数会回退 FP32，LoRA 小矩阵的显存收益有限。
- 两个选项在 kohya 后端（SD1.5/SDXL、概念编辑、ControlNet）不可用，`trainingConfigBuilder` 在写配置前拒绝并提示改用 AdamW。

## 学习率调度器（`[lr_scheduler]` 段）

- [`lrSchedulerToml.ts`](../../src/main/utils/ipc/lrSchedulerToml.ts)负责把训练页的调度器选项写入 `[lr_scheduler]`。原生后端通过 [`lib/optimizer.py`](lib/optimizer.py)创建调度器。应用集成的 Kohya 入口还通过 [`lib/kohya_scheduler.py`](lib/kohya_scheduler.py)转接参数，兼容层按调度器类型选择调用原生工厂或上游实现。
- `one_cycle`、`piecewise_constant`、`reduce_lr_on_plateau` 自行管理 warmup，`warmup_steps` 不会写入；`piecewise_constant` 缺省或空白 `step_rules` 回退 `1:10,0.1:20,0.01:30,0.005`。
- MOSS 训练页不再展示采样器与 LoRA 强度：采样固定走内置 flow-match Euler 调度与满强度 LoRA，这两个值不会写入 TOML。

## MOSS 预览采样（`[training]` 段）

- `sample_prompts` 是字符串数组，**每行一个提示词**，按 kohya 语义解析：`#` 开头行与空行跳过；行内可带 `--w` / `--h`（必须是 16 的正倍数）、`--s`（步数）、`--d`（种子）、`--g` 或 `--l`（CFG）、`--n`（负向提示词）；非法取值打 `[WARN]` 并忽略该项，不中断训练。`--ss` / `--fs` 等其它选项 MOSS 不支持，汇总告警一次。
- 提示词文本在启动期随 caption 一起预缓存（文本编码器随后释放）；训练中修改提示词**需要重启训练**才能生效。
- `sample_runtime.json`（UI 训练中可调）每次采样前重读：`sample_every_n_steps` / `sample_every_n_epochs` 每个 batch 生效，`sample_steps`、`seed`、`sample_guidance_scale` 在下一次采样生效（`seed = -1` 时每次采样随机）；提示词无法实时生效，首次检测到变更时在训练日志告警一次。训练页对 MOSS 只展示上述实时字段，采样器与 LoRA 强度不渲染（内置调度固定）。旧 runtime 文件里若残留 `sample_sampler` / `sample_lora_strength`，同样只告警一次并被忽略。行内 `--w/--h/--s/--d/--g/--n` 优先于实时配置。
- 采样期间每个去噪步轮询停止标志文件；收到停止请求抛 `SamplingInterrupted`，跳过本次预览保存并回到训练循环，避免被主进程超时强杀。
- latent 缓存只保存规范朝向（不翻转、中心裁剪），模板版本 `moss-v2`；升级会自动清空旧缓存。`random_crop` 对 MOSS 固定关闭；`flip_aug` 由训练侧按 2×2 patch 通道序做真实镜像（`flip_dit_latents`），不再烘进缓存。
- 数据集 caption 若把 JSON 结构写进 `.txt`/`.json`（如 `{"caption":{"long":...}}`），加载器按 `long → medium → short` 提取文本；纯文本与非法 JSON 保持原文。

训练环境安装器在 cu126 / cu130 / cu132 通道固定安装 PyTorch 2.14.1 + torchvision 0.29.1；cu118 / cu121 / cu124 / cu128 没有 2.14.1 轮子，保持安装各索引上的最新可用版本。

训练环境同时安装 `triton-windows`（官方 `triton` 没有 Windows 轮子），版本按已装 torch 的 minor 固定：2.14 → `3.8.0.post29`，2.13 / 2.12 → `3.7.1.post27`，2.11 / 2.10 → `3.6.0.post26`，2.9 → `3.5.1.post24`；兼容表未覆盖的组合保留裸包名。cu118 / cu121 / cu124 / cu128 没有固定 torch，新建环境时在 torch 装完后现场探针读实际版本再钉。依赖状态会比对已装 Triton 与 torch 的 minor，不匹配（如切换 CUDA 通道后）会标为损坏并允许点击修复；兼容表未覆盖的 torch 版本不判坏。Triton 首次 launch 要用自带 TinyCC 编译 `cuda_utils.c`，需要 venv 内 `Scripts/Include/Python.h` 与 `triton/backends/nvidia/lib/python3XX.lib`；训练环境由 embeddable Python 创建，不带这两项，安装器在装完 `triton-windows` 后自动补齐：优先复制同 minor 的完整 Python 安装，找不到再从 python.org 的 NuGet 完整包取 `tools/include` 与 `tools/libs`（不执行包内解释器）。补齐失败会让本次依赖安装或环境创建明确失败。

## Anima 注意力后端（`[training]` 段）

训练页「Anima 注意力后端」写入 `attn_mode`：`sdpa`（默认，loader 映射为 `torch`）、`xformers`（自动启用 `split_attn`）、`flash`（需训练环境安装 flash-attn，仅 CUDA、BF16/FP16）。字段缺失时保留旧 `sdpa` / `xformers` 开关语义，避免旧调用方被默认值改写。

MOSS 分辨率在 UI 与主进程上上限 **2048**，不再按本机显存锁死；显存守卫按设备总量缩放门槛（8GB 保持 7168/7373/7000，更大显存按总量减固定保留量）。8GB 实测 1024² rank32 可跑（守卫估算 4608，实际 allocated 4400 MiB），1536² 会被降级到 1280。

## 归一化规则

- **同名冲突一律保留自研版本**：顶层自研脚本与 `sd-scripts/` 内同名文件并存是预期行为（自研版在顶层、上游原样在子目录），不得互相覆盖。
- **自研没有的才保留拉取**：需要新脚本时，先确认上游 `sd-scripts/` 是否已有；没有才自研，有则优先复用上游（改动用子类/包装，不直接改上游文件）。
- 部署以本目录整体为准（含未跟踪文件）；新增顶层或 `lib/` 文件若需入库，在根 `.gitignore` 补充 `!` 允许规则。
