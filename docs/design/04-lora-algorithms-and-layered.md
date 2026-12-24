# 04 LoRA 算法、目标拓扑与分层训练

相关文件：`lib/moss_support.py`（拓扑扫描/分层规格）、`lib/moss_lora.py`（PEFT/LyCORIS 注入、参数组、导出、续训校验）、`lib/moss_peft_dora.py`（PEFT DoRA 行范数缓存与融合前向）、`lib/moss_lycoris_dora.py`（LyCORIS NF4 DoRA 旁路与行范数缓存）、`lib/moss_lycoris_fast.py`（LyCORIS LoCon/LoHa/LoKR/DyLoRA 融合 bypass）、`lib/optimizer.py`（优化器/调度器/二阶矩修复）、`moss_train_network.py`（编排）。

## 1. 可训练目标拓扑（固定契约）

`scan_moss_modules(model)` 遍历所有 `nn.Linear` / `is_quantized_weight` 模块，要求每个目标都被明确归类，任何未知 Linear 直接抛 `MossSupportError`（拒绝静默跳过）。

- 主 block（42 个，`layers.<0..41>.proj.<target>`），每个 6 个投影：
  - `q`、`k`、`v`、`o`：`Linear(3072, 3072, bias=False)`
  - `ffn_up_gate`：`Linear(3072, 16384, bias=False)`（输出 chunk 为 hidden/gate）
  - `ffn_down`：`Linear(8192, 3072, bias=False)`
- 根组（17 个，仅 `moss_lora_include_root=1/true` 时注入）：
  - `video_embedder`
  - `text_embedder.proj`
  - `text_embedder.blocks.{0,1}.{qkv,proj,ffn_gate,ffn_up,ffn_down}`
  - `time_embedding.0`、`time_embedding.2`
  - `shared_block_modulation`、`video_head_modulation`、`final_linear_video`
- 默认目标数：42×6 = 252；含根组 269。block 22 不做特殊排除（预览 CFG 的负分支才通过 `skip_layers=(22,)` 跳过它）。

## 2. 算法矩阵与后端

`[network]` 配置：`rank`（或 `network_dim`）、`alpha`（或 `network_alpha`，缺省 rank）、`dropout`、`multiplier`。具体算法由 `network_args` 中的 `algo` 与 `dora_wd` 决定：

| 训练类型 | `algo` | `dora_wd` | 后端 | 说明 |
|---|---|---|---|---|
| LoRA | `lora` | false | PEFT | NF4 低显存路径；单适配器融合前向 |
| LoRA + DoRA | `lora` | true | PEFT `use_dora` | NF4/BF16 均支持；导出 `lora_down`/`lora_up`/`alpha`/`dora_scale` |
| LoCon | `locon` | false | LyCORIS | MOSS 无卷积目标，效果等同 LoRA |
| LoCon + DoRA | `locon` | true | PEFT `use_dora` | MOSS 无卷积目标，等同 LoRA+DoRA |
| LoHa | `loha` | false | LyCORIS | 融合 bypass |
| LoHa + DoRA | `loha` | true | LyCORIS | NF4 走旁路等价 DoRA 与快速 bypass |
| LoKR | `lokr` | false | LyCORIS | 融合 bypass，补齐 `self.scale` 缩放 |
| LoKR + DoRA | `lokr` | true | LyCORIS | NF4 走旁路等价 DoRA 与快速 bypass |
| DyLoRA | `dylora` | false | LyCORIS | `block_size` 默认 4（rank 可被 4 整除时）否则 1；按激活子秩重塑并用 torch CPU RNG 抽样 |

通用校验（`_validate_network_args`）：

- rank 为正整数。
- alpha 为正有限且必须是整数（`alpha.is_integer()`）。
- multiplier 为有限数；dropout 非负。
- 未知 algo 报错；`dora_wd=true` 时 algo 必须在 `{lora, locon, loha, lokr}`。`lora`/`locon` + DoRA 走 PEFT 原生 `use_dora`；`loha`/`lokr` + DoRA 走 LyCORIS，NF4 下由旁路公式补齐 DoRA 幅度分解，入口、工厂不再拒绝 NF4 + DoRA。

### PEFT 路径（`MossLoraNetwork`）

- 使用 `peft.LoraConfig` + `inject_adapter_in_model` 原地注入，保留 `dit` 对象不变（block swap / 训练循环继续使用同一对象）。
- `target_modules` 为扫描出的精确点分路径列表。
- PEFT 的 `lora_A.weight` 形状 `[rank, in]` 对应 kohya `lora_down`，`lora_B.weight` `[out, rank]` 对应 `lora_up`，保存无需转置。
- `scaling[default] = alpha / rank * multiplier`；分层 rank/alpha 覆盖时每层按自己的 alpha/rank 重算。
- `apply_lora_dtype(dtype)` 只改适配器参数；NF4 底模是打包 uint8，禁止整网 `.to(dtype)`。
- DoRA（`lora`/`locon`）用 PEFT `use_dora=True`，导出 `dora_scale`（fp32，`[out, 1]`）；`lib/moss_peft_dora.py` 按输出行分块统计 `||W + scaling·ΔW||` 并按参数版本缓存，无 dropout 时把缩放与底模加回融合进 `torch.addmm`，训练带 dropout 时按 PEFT 语义对 dropout 后输入再跑底模层而不是反量化后完整密集 `F.linear`。
- 行范数缓存在 optimizer step、加载权重、切换 multiplier、`apply_lora_dtype` 与 `invalidate_runtime_cache()` 后失效，避免 bitsandbytes 原地更新参数绕过版本号。
- 注入后立即用 `_lora_weights(module)` 校验每个目标的 `lora_A/B` 存在，并核对注入数量，避免训练中途才失败。

### LyCORIS 路径（`MossLycorisNetwork`）

- 通过 `lycoris.wrapper.create_lycoris` 创建，再 `network.apply_to()`。
- 用 `_lycoris_target_override` 临时替换 `LycorisNetwork.TARGET_REPLACE_NAME` 等类级配置为 MOSS 的精确路径，并设置 `LORA_PREFIX = "lora_unet"`（无尾下划线）；退出上下文时恢复所有原值。
- 根据生成的 `module.lora_name` 反查每个目标是否注入，缺失即报错。
- `load_lora_weights` 读标准/历史键；DyLoRA 因 LyCORIS 的 `load_state_dict` 为空实现，由 `_load_dylora_state` 按 `block_size` 拆分 `lora_up`/`lora_down` 到 `up_list/down_list`。
- NF4 底模显式启用 LyCORIS bypass，避免读取打包 uint8 底模权重；`lib/moss_lycoris_fast.py` 为 LoCon/LoHa/LoKR/DyLoRA 绑定融合前向（`addmm`、合并标量缩放、LoKR 直接两次 GEMM 并补齐 `self.scale`），rank dropout/tucker/自定义形态回退原路径。
- `loha`/`lokr` + DoRA 使用 `lib/moss_lycoris_dora.py`：注入时恢复被 LyCORIS 迁到 CPU 的 `quant_state` 设备、重建 `dora_scale` 并缓存 `||W + D||`，NF4 bypass 前向拆成幅度乘与快速增量。
- LyCORIS 后端 `multiplier` 恢复只支持 `1.0`（保存的是未缩放权重）。

## 3. 分层训练 / 锁层训练

### 3.1 `network_args` 协议（42 槽，逗号分隔）

| 键 | 含义 | 合法值 |
|---|---|---|
| `moss_layered_enabled` | 总开关 | `1/true/yes/on` 启用；关闭时不读取其他分层键 |
| `moss_lr_weights` | 42 个 block 的 lr 倍率；**0 = 锁定** | 0 或 `0.01..10`（有限浮点） |
| `moss_ranks` | 42 个 block 的 rank 覆盖；0 = 沿用全局 rank | 0..256 整数 |
| `moss_alphas` | 42 个 block 的 alpha 覆盖；0 = 沿用全局 alpha | 0..1024 有限浮点 |

解析函数 `parse_moss_layered_spec(network_args)` 返回 `MossLayeredSpec(enabled, lr_weights, ranks, alphas)`：

- 列表缺省时 `lr_weights` 全 1.0、`ranks` 全 0、`alphas` 全 0。
- 数量不等于 42、非法数字、非有限值、越界值一律抛 `MossSupportError`（顺序：先解析数量，再校验 lr 范围，再校验 rank/alpha 范围）。
- `is_locked(i)` **只看 `lr_weights[i] <= 0`**；`ranks[i]==0` 只是“沿用全局”，不参与锁定判定。
- `lr_multiplier_for_block` 把负值夹为 0（正常配置不会走到，已是防御）。
- `rank_alpha_for_block(i, default_dim, default_alpha)`：覆盖值 >0 才生效，否则回退全局。
- 锁定层不注入适配器、不进优化器、不导出（导出文件里表现为缺少该层键）。

### 3.2 逐层 rank/alpha 覆盖的限制与 clamp

- 只有普通 LoRA（PEFT，无 DoRA）支持逐层 rank/alpha；`create_moss_network` 在导入 LyCORIS 之前检查：若分层启用且算法不是 `lora` 或带 DoRA 且 `has_rank_alpha_override()` 为真，直接报错。
- 显存守卫可能把全局 rank 降级；入口在守卫后解析 spec，并调用 `spec.clamp_ranks(effective_rank)`：
  - `ranks[i] > effective_rank` 时改为 effective_rank。
  - 若该层 `alphas[i] > 0`（显式覆盖），按 `new_rank / old_rank` 同比例缩放 alpha 以保持该层 `alpha/rank` 缩放不变。
  - 若 `alphas[i] <= 0`（继承全局），不额外缩放（守卫已缩放全局 alpha）。入口分别打印两类 WARN 下标。
- PEFT `rank_pattern`/`alpha_pattern` 的键使用 `re.escape(模块路径)`，避免 `.` 被当正则通配符误匹配其它层。
- 形状错误：续训载入前先检查所有目标权重的形状；全部通过后才复制。改变逐层 rank（含 rank=1 广播）在完整续训和仅加载权重模式都明确拒绝（见 09）。

### 3.3 优化器参数组

`prepare_optimizer_params(default_lr)`：

- 关闭分层：`blocks`（42×6 目标）与 `root`（可选根组，倍率 1.0）两组；如果 `include_root=false` 只有 `blocks`。
- 启用分层：
  - 倍率 ≠ 1 的 block 各自成组 `blk_<i>`，组 lr = `default_lr * ratio`，`initial_lr` 同值。
  - 倍率 = 1 的 block 合并为 `blocks`（ratio 1.0）。
  - 根组 `root` 始终 ratio 1.0。
  - 输出 `lr_ratios()`（组名 → 倍率）供续训恢复与校验。
- 组名是语义键，不是展示标签：`assert_resume_group_names` 在 `optimizer.load_state_dict` 前比较检查点与当前 `param_groups[].group_name` 序列，不一致直接拒绝（避免组数相同但倍率按位置错配）。
- `log_moss_lora_scan` 输出后端/算法/模块数/rank/alpha/可训练参数数；零注入报错。

### 3.4 自适应学习率优化器限制

预检 `moss_preflight_diagnostics` 对 `prodigy`、`dadaptation`、`dadaptadam`、`dadaptation`、`dadapt_lion`、`dadaptlion` 检查：若分层启用后存在多于一种启用的 lr 倍率（根组 1.0 也参与集合），直接报 `[ERROR]`。即：纯锁层（所有启用层同倍率）可用，完整档不同倍率不可用。

## 4. 导出格式与元数据

### 权重文件

`_save_lora` 写 `{output_name}[_step..._epoch...].safetensors`，先 `.tmp` 再 `os.replace`。保存精度 `save_precision`（bf16/fp16/fp32；非法值默认 bf16），但 `.alpha` 始终 fp32。

PEFT `lora_state_dict()` 键：

```text
lora_unet_<path with . -> _>.lora_down.weight
lora_unet_<path with . -> _>.lora_up.weight
lora_unet_<path with . -> _>.alpha
lora_unet_<path with . -> _>.dora_scale   # DoRA 时
```

例：`layers.0.proj.q` → `lora_unet_layers_0_proj_q.lora_down.weight`。`alpha` 值取该层生效 alpha（全局或分层覆盖）；DoRA 的 `dora_scale` 保持 fp32（形状 `[out, 1]`）。

LyCORIS `lora_state_dict()` 直接导出 `network.state_dict()` 中的张量键，固定使用 `lora_unet_` 前缀；DoRA 同样导出 fp32 `dora_scale`。

### Safetensors metadata（`_lora_metadata`）

| 键 | 值 |
|---|---|
| `ss_network_module` | PEFT 为 `networks.lora`；LyCORIS 为 `lycoris.kohya` |
| `ss_network_dim` / `ss_network_alpha` | 全局 rank / alpha（数值） |
| `ss_network_args` | `moss_include_root=<bool>`，algo 非 lora 时追加 `algo=<algo>`，DoRA 时追加 `dora_wd=true` |
| `ss_steps` / `ss_epoch` | 保存时步数/轮次 |
| `ss_training_comment` | `MOSS-Image <label> (NF4 low-VRAM)` 或 `MOSS-Image <label>` |
| `ss_scheduler` / `ss_optimizer` | 配置中的调度器/优化器类型字符串 |
| `ss_network_dropout` | dropout |
| `ss_num_train_images` | 数据集样本数（未乘 repeats） |

注意：分层摘要（锁了哪些层、逐层倍率/rank）**不写入 metadata**；锁定层只表现为导出文件缺少对应键。`multiplier` 也不写入 metadata，它已体现在加载后的权重缩放中。

## 5. 优化器与调度器（`lib/optimizer.py`）

### 优化器

`create_optimizer(params, config)` 支持：

- `adamw`：`torch.optim.AdamW`
- `adamw8bit`：bnb `AdamW8bit`，失败回退 AdamW
- `adamw4bit`/`adamw_4bit`：`torchao.optim.AdamW4bit`（首次 step 触发编译），失败回退 AdamW8bit/AdamW
- `pagedadamw8bit`/`paged_adamw8bit`：`bnb.optim.PagedAdamW8bit`，稳定参数 `min_8bit_size=262144`，优先 `block_wise=True`，旧 bnb 不接受该参数时去掉；失败回退 AdamW8bit/AdamW
- `lion`/`lion8bit`/`pagedlion8bit`：bnb 或 lion_pytorch，逐级回退
- `adafactor`：transformers Adafactor（固定 `scale_parameter=False, relative_step=False, warmup_init=False`），失败回退 AdamW
- `muon`：CUDA 上优先使用 `lib.batched_muon.BatchedMuon`（按形状分组批量 bf16 Newton-Schulz，非 CUDA/混合精度/非矩阵组回退父类），否则 `pytorch_optimizer.Muon`；用 `build_muon_param_groups` 把 2D 矩阵参数标 `use_muon=True`，1D/标量/高维标 `use_muon=False`（Muon 内部 AdamW 分支），并保留原参数组的 lr/weight_decay/group_name。依赖缺失直接 RuntimeError（不回退）
- `came`：`pytorch_optimizer.CAME`，LoRA 稳定 `betas=(0.9, 0.999, 0.99)`（避免默认 beta3=0.9999 放大第一次更新），失败回退 AdamW
- `prodigy`：`prodigyopt.Prodigy(decouple=True, use_bias_correction=True)`，依赖缺失直接报错
- `dadaptation`/`dadaptadam`：`DAdaptAdam(decouple=True)`，缺失报错
- `dadapt_lion`/`dadaptlion`：`DAdaptLion`，缺失报错
- `prodigyplus`/`prodigy_plus`：`ProdigyPlusScheduleFree`，缺失报错

未知优化器直接 `ValueError`。

### bnb 二阶矩零码修复（`repair_bnb_second_moment`）

背景：bitsandbytes 8-bit Adam 的 `state2` 以 256 元素为一块、每块一个 absmax 做 uint8 量化。块内大梯度把 absmax 撑大后，小二阶矩元素会被舍入为 code 0；kernel 从 0 重新累加，长期二阶矩丢失，更新量可放大 20–31.6 倍，最终前向 NaN。

实现：

- 只处理 state 中 `state1/state2` 为连续 uint8、`absmax1/absmax2` 等长、`qmap1` 可找到 0 码、`qmap2[0]==0` 且 `qmap2[1]>0` 的条目；其他状态跳过返回 0。
- 按 `BNB_REPAIR_CHUNK_BLOCKS = 16384` 块分块；对 `state2 == 0 and state1 != zero_code` 的元素写 code 1（最小正量子），但仅当对应 `absmax1/absmax2 != 0`（否则解码仍是 0）。
- 兼容 PagedAdamW8bit：分页状态的 `state1/state2` 在 CPU 而 absmax 在 GPU，逐块把 absmax 移到状态设备再比较。
- 训练循环在每次成功 `optimizer.step()` 后调用；resume 加载优化器状态后也调用一次并打印修复数量。日志每 100 步打印一次。
- 这只是给方差一个最小下限，不恢复被破坏的历史，也不改变优化器类型/学习率。

### 调度器

`create_scheduler(optimizer, config, num_training_steps, warmup_steps)` 支持 `constant`、`constant_with_warmup`、`linear`、`polynomial`、`cosine_with_restarts`、`one_cycle`、`cosine_with_min_lr`、`cosine_warmup_with_min_lr`、`inverse_sqrt`、`warmup_stable_decay`、`piecewise_constant`、`reduce_lr_on_plateau`/`reduce_on_plateau`、余弦（默认/未知类型告警回退）。

- Schedule-free 优化器（带 `train`/`eval` 方法，如 ProdigyScheduleFree/ProdigyPlus）强制 `constant`，其它 scheduler 只告警不生效。
- `step_scheduler` 兼容 Accelerate 包装与 `ReduceLROnPlateau`（传 loss）。
- 精确续训时的 lr 恢复见 09。

## 6. 测试覆盖

- `test_moss_support.py`：拓扑扫描计数/未知 Linear 报错/缺层报错、分层解析全字段与边界/NaN/计数、只锁 lr=0、rank=0 不锁、rank clamp 与 alpha 同比例、分层优化器兼容性预检。
- `test_moss_lora.py`：默认/含根组注入数量、零初始化恒等、kohya 导出可重建、新旧键兼容、不完整标准键不混用旧键、续训键/alpha/形状校验、分层锁层/rank/alpha/lr 组、LyCORIS 拒绝逐层 rank、续训 lr 倍率与调度进度、Plateau/旧检查点、分层预检在加载模型前拒绝、PEFT/DoRA 快速前向。
- `test_moss_peft_dora.py`：PEFT DoRA 融合前向与参考实现等价（dropout/评估）、multiplier、行范数缓存复用与各失效点。
- `test_moss_lycoris_dora.py`：LyCORIS NF4 DoRA 旁路注入、quant_state 设备恢复与范数缓存。
- `test_moss_lycoris_fast.py`：LoCon/LoHa/LoKR/DyLoRA 快速 bypass 数值与梯度等价、LoKR `self.scale`、回退路径、DyLoRA RNG、NF4 DoRA 非单位缩放。
- `test_moss_optimizer_state_repair.py`：uint8 二阶矩零码修复的各分支与分页状态。
- `test_moss_train_network.py`：分层参数分组的端到端、rank clamp 告警、续训拒绝解锁层/改变组名、每次更新后与续训后修复二阶矩。
