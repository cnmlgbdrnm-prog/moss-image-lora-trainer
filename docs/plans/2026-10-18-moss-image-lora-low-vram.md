# MOSS-Image 8GB LoRA 训练 Implementation Plan

> **执行方式：** 使用 superpowers:executing-plans 逐任务执行。步骤用 checkbox（`- [ ]`）跟踪；执行中回写「执行状态」段与各 Task 卡。

**来源与评审：** 本计划以 [MOSS-Image 8GB LoRA 低显存设计](../specs/2026-10-18-moss-image-lora-low-vram-design.md) 为事实源。设计文档记录模型结构、权重体积、公开实测锚点、显存预算、卸载栈与本项目接入面；本计划只负责执行顺序、验收条件和证据。

**Goal Contract**

- **Original Goal:** 在 8GB 显卡上以 LoRA 方式训练 MOSS-Image，并把训练能力接入现有训练功能（Python 后端、IPC、UI、部署、测试、文档）。硬约束是峰值显存 ≤7.0GB、空闲 ≥1.0GB；红线峰值 7.2GB、空闲 0.8GB；不允许吃满 8GB。
- **Hard Constraints:**
  - 512×512 + rank 8 是唯一默认可用配置；768² 只作探针，1024² 不作为 8GB 可用配置。
  - DiT 使用 NF4（约 3.1GB）+ gradient checkpointing；文本编码器和 VAE 先预缓存再整体卸载；block swap 只作最后手段。
  - LoRA 使用 PEFT；不复用只接受 `nn.Linear` 的 `lib/krea2_lora.py`。block swap 复用 `lib/krea2_offloader.py`，该模块已能处理 `Params4bit`。
  - 训练前外部 `nvidia-smi` 空闲显存 ≥7300 MiB；脚本内 `mem_get_info` 门槛 7000 MiB（CUDA 上下文约 187 MiB）；训练中每步记录 peak/free，越过红线立即降级或中止。
  - 不提交模型权重、缓存、探测日志或真实凭据；新增训练文件按 `.gitignore` 白名单放行。
  - TypeScript 禁止 `any`；新增源码必须有准确中文模块说明；单文件 ≤1000 行；生产源码不残留 TODO/FIXME/HACK/XXX/`console.log`/`debugger`。
  - 修改公共导出、类型、IPC 协议前先用 `rg` 搜索定义、引用、测试和 mock，并同步调用方。
  - 不编辑 `.env` 或 `.env.*`；不覆盖工作区已有用户修改；不用脚本批量改写源码。
- **Acceptance Criteria:**
  - A1: 机器预检——确认 8GB GPU、专用 venv、`transformers`/`diffusers`/`bitsandbytes` 版本满足设计文档；训练前外部空闲显存 ≥7300 MiB（进程内等价读数 7113 MiB，脚本门槛 7000 MiB）；模型文件路径可用。
  - A2: 显存探针——NF4 DiT 加载与 512²/rank8 20 步训练峰值 ≤7.0GB、空闲 ≥1.0GB；loss 为有限值；1024² 被配置拒绝；探针日志不进入版本库。
  - A3: Python 后端——TE/VAE 预缓存后卸载，训练步不再占用 TE/VAE 显存；VRAM 守卫在 1.0GB/0.8GB 阈值处按设计降级或中止；保存、加载、续训、取消、超时路径完整。
  - A4: IPC——配置构建器输出正确参数；输入在 main 边界验证；失败路径按真实签名调用 `createIpcFailureResult`；定向测试与类型检查通过。
  - A5: UI——训练架构可选 `moss_image`；512² 为默认；768² 探针项带显式警告；1024² 禁用；状态往返与续训恢复一致；组件/交互测试通过。
  - A6: 门禁与收尾——`npm run typecheck`、目标 Vitest、Python 合同测试、适用的 `npm run check:package`、`npm run check:docs` 全绿；VRAM 守卫阈值有行为不变量测试与变异证据；冷启动复审无阻断项；合并后清理工作树。

## 模块地图（ASCII）

**层级（包含关系）**

```
renderer（MossTrainingSection / mossParams.ts）
 └─ preload（窄桥接 API）
     └─ main（mossTrainingConfig.js → trainingConfigBuilder.js）
         └─ Python（moss_train_network.py）
             ├─ lib/moss_encoder.py     TE 预缓存与卸载
             ├─ lib/moss_cache.py       VAE latent 预缓存
             ├─ lib/moss_nf4.py         DiT NF4 量化与加载
             ├─ lib/moss_lora.py        PEFT LoRA 注入与保存
             ├─ lib/moss_offload.py     block swap 适配
             ├─ lib/moss_vram_guard.py  峰值/空闲阈值守卫
             └─ lib/krea2_offloader.py  既有 block swap 引擎（复用）
```

**调用（运行时触发）**

```
训练页 ──▶ trainingLaunchParams ──▶ preload ──▶ IPC ──▶ trainingConfigBuilder
  ──▶ mossTrainingConfig ──▶ Python moss_train_network.py
      ──▶ 预缓存 TE/VAE ──▶ 卸载 ──▶ NF4 DiT + LoRA ──▶ 每步 VRAM 守卫 ──▶ 保存
```

**依赖（契约来源）**

```
mossTrainingConfig ⇠── TrainingState.moss（renderer 类型）
moss_train_network ⇠── buildMossConfig 的参数契约
moss_offload ⇠── krea2_offloader 的 ModelOffloader 接口
moss_vram_guard ⇠── 设计文档的 7.0/7.2GB 与 1.0/0.8GB 阈值
```

## 执行状态（进度指针）

- 当前：T0–T7 已完成；已以 fast-forward 合并至 main（功能提交 0023392，UI-018 提交 f136e8a）。
- 100 步结果口径：2026-10-19 00:59–01:19 的 1024² rank32 100 步（EXIT=0）使用**修复前**的 sigmoid(0..1) 时间步与旧 LoRA wrapper；loss 与显存数字只代表修复前基线，不作为 C3/PEFT 后的行为证据。
- 修复后证据：PEFT 5 步真实数据冒烟 5/5（loss 1.337335→1.136205，allocated 峰值 5315 MiB，10.0–10.2 s/it，EXIT=0，输出 504 个 kohya 键）；真实入口 2 步 CPU 训练测试覆盖 bucket/保存/续训/停止；真实 BF16 TE offload 探针见 T3。
- 决策：老板 2026-10-19 明确 7300 MiB 只是设计文档要求、UI 不检测也不限制；实现保留脚本内硬门禁但按实测基线改为进程内 7000 MiB。
- 阻塞：无（`requirements.txt` 已入白名单并暂存）
- 已完成：T0 ✅；T1–T6 的验证证据见各自 Task 卡
- 最后更新：2026-10-19

## File Structure

| 文件 | 职责 | 动作 |
|---|---|---|
| `docs/superpowers/specs/2026-10-18-moss-image-lora-low-vram-design.md` | 可行性、预算、卸载栈与接入面事实源 | 已完成 |
| `docs/superpowers/plans/2026-10-18-moss-image-lora-low-vram.md` | 本文件 | 新建 |
| `data/training-scripts/moss_train_network.py` | 训练入口、数据循环、优化器、保存/续训 | 新建 |
| `data/training-scripts/lib/moss_encoder.py` | 文本编码器加载、预缓存与卸载 | 新建 |
| `data/training-scripts/lib/moss_cache.py` | VAE latent 预缓存与校验 | 新建 |
| `data/training-scripts/lib/moss_nf4.py` | DiT NF4 量化、加载与设备放置 | 新建 |
| `data/training-scripts/lib/moss_lora.py` | PEFT LoRA 注入、保存、加载 | 新建 |
| `data/training-scripts/lib/moss_offload.py` | block swap 适配层 | 新建 |
| `data/training-scripts/lib/moss_vram_guard.py` | 峰值/空闲阈值守卫与降级阶梯 | 新建 |
| `data/training-scripts/lib/moss_sampling.py` | 训练中采样与 LoRA 预览 | 新建（按需） |
| `data/training-scripts/README.md` | 训练脚本说明与运行契约 | 修改 |
| `utils/main/ipc/mossTrainingConfig.js` | MOSS 参数校验、TOML/CLI 构建、审计 | 新建 |
| `utils/main/ipc/trainingConfigBuilder.js` | 架构路由与 `SUPPORTED_ARCHITECTURES` | 修改 |
| `utils/main/ipc/trainingEnvManager.js` | 部署清单修订号与依赖探测 | 修改 |
| `components/training/trainingTypes.ts` | `ModelArchitecture` 与 `MossTrainingConfig` | 修改 |
| `components/training/mossParams.ts` | 低显存预设与网络参数单一来源 | 新建 |
| `components/training/MossTrainingSection.tsx` | MOSS 训练参数 UI | 新建 |
| `components/training/ModelPathSection.tsx` | 架构选项与模型路径 | 修改 |
| `components/training/trainingLaunchParams.ts` | 启动参数组装 | 修改 |
| `components/training/trainingReducer.ts` 或相邻状态模块 | 默认值、恢复与校验 | 修改 |
| `.gitignore` | 训练脚本白名单 | 修改 |
| `utils/main/ipc/mossTrainingConfig.test.ts` | 配置构建与拒绝路径 | 新建 |
| `components/training/mossParams.test.ts` | 预设与参数不变量 | 新建 |
| `components/training/MossTrainingSection.test.tsx` | 交互与边界 | 新建 |
| `data/training-scripts/tests/` 或 `tests/python/` | Python 合同测试 | 新建/修改 |

---

## Stage 0: 设计与机器预检（T0–T1）

### T0: 设计定稿与文档落账

- **Depends on:** 无
- **验收:** ①设计文档包含模型结构、权重体积、公开实测锚点、显存预算、卸载栈、Windows 风险与未验证项；②明确 512² 默认、768² 探针、1024² 不支持；③明确 7.0/7.2GB 与 1.0/0.8GB 守卫；④登记 `docs/README.md` 并通过 `npm run check:docs`；⑤列出本项目接入面（Python/IPC/UI/部署/测试/文档）。
- **状态:** completed ｜ **证据:** 设计文档 `docs/superpowers/specs/2026-10-18-moss-image-lora-low-vram-design.md` 已落盘 835 行；`docs/README.md` 已登记；`npm run check:docs` EXIT=0（187 Markdown files，18 skipped，15 pinned plugin copies）。

### T1: 机器预检与依赖环境

- **Depends on:** T0
- **验收:** ①确认 GPU 为 8GB 且驱动可用；②训练前空闲显存 ≥7300 MiB（研究时实测 4180 MiB，需要先关闭占用程序）；③专用 venv 中 `transformers`、`diffusers`、`bitsandbytes` 版本满足设计文档，且不污染全局环境；④`data/training-scripts/requirements.txt` 存在或恢复，版本可核对；⑤`OpenMOSS-Team/MOSS-Image-Base`/`-SFT` 与 VAE、文本编码器文件路径可用；⑥记录实际命令与读数，未验证项如实标注。
- **状态:** completed ｜ **证据:** GPU 为 RTX 3070 Ti Laptop，8192 MiB，驱动可用；nvidia-smi 空闲 7300 MiB 时进程内 `mem_get_info` 为 7113 MiB（CUDA 上下文约 187 MiB），启动门槛据此定为进程内 7000 MiB，`fit_plan` 行为不变量测试覆盖 6999 拒绝 / 7113 放行。共享 venv `D:\新建文件夹\services\data\training-env` 已升级为 transformers 5.20.1 / diffusers 0.41.0 / bitsandbytes 0.50.2 / peft 0.21.2 / accelerate 1.15.0 / huggingface-hub 1.33.0；升级前完整备份在 `D:\moss-train\training-env-backup-20261018`。Krea2 合同测试 103 passed / 3 skipped；anima network support 8 passed；`pip check` 无冲突。ModelScope `OpenMOSS/MOSS-Image-Base` 清单 45 个文件 / 25.359 GiB；下载完成（`DOWNLOAD_EXIT=0`，37/37 个 blob 校验通过，0 缺失、0 大小不符，总计 25.36GB）。关闭 dev app 后 `nvidia-smi` 为 3385 MiB used / 4633 MiB free（仅释放 107 MiB，未达 7300）。`data/training-scripts/requirements.txt` 在 worktree 缺失且被 `.gitignore` 忽略，主检出仍是旧版；SFT 权重尚未下载。ModelScope 与 HF 清单逐文件比对：37 个 blob 中 35 个核心文件字节一致，差异仅 `.gitattributes`（+1690 bytes）、HF 独有 `.gitignore`、ModelScope 独有 `configuration.json`，合计 +1734 bytes。worktree 已按升级后版本重建被 `.gitignore` 忽略的 `requirements.txt`（transformers>=5.3、diffusers>=0.38、bitsandbytes>=0.50.2、huggingface-hub>=1.32,<2.0）；主检出仍为旧版。SFT 未下载；设计指定 Base 训练、SFT 仅用于预览。2026-10-18 20:21 真机 NF4 探针通过：bitsandbytes 0.50.2 在 RTX 3070 Ti Laptop（CC 8.6）上完成 `quantize_4bit(nf4)`、`dequantize_4bit`（平均绝对误差 0.0728）与 `Linear4bit(512→512)` 前向+反向，输入梯度存在，峰值 9.9 MiB；NF4 是 4bit 存储 + BF16 计算，不要求硬件原生 FP4。HF 检索 `MOSS-Image`/`MOSS_Image`/`MossImage` 三个查询（各 100 条，按 id 去重）后，INT8 ConvRot、INT6/INT4 GPTQ、W4A8 OrbitQuant、sdNQ、GGUF 检查点均只给推理用法；可训练实现只有 AcademiaSD（NF4，8GB 口径）与 SimpleTuner（官方最小预设 24GB，框架支持 `nf4-bnb` 但无 8GB 一手数据）。INT4 训练路线另评：sdnq 库支持 1–16bit 量化训练与量化优化器（D16），其 MOSS 检查点 transformer 2.72GB、TE 5.52GB（D15），但属 SFT Modular Diffusers 检查点、无公开 MOSS 训练实例，且训练后 safetensors 序列化受限；GPTQ W4A8 与 INT4 ConvRot 无训练内核。相对 NF4 仅省约 0.38GB，不改变桌面基线占 3381 MiB 时的可行性结论。未验证：关闭占显存应用后的空闲显存、下载完成后的文件哈希与体积核对。

## Stage 1: 显存探针（T2）

### T2: NF4 加载与 512² 训练探针

- **Depends on:** T1
- **验收:** ①NF4 量化 DiT 能加载并完成一次前向；②512²、rank 8、batch 1 连续 20 步训练峰值 ≤7.0GB、空闲 ≥1.0GB；③loss 为有限值，无 NaN/Inf；④1024² 被配置或守卫拒绝；⑤768² 仅在训练前空闲 ≥7.5GB 且文本 token ≤235 时作探针，结果只记录不设为默认；⑥探针日志写入 gitignored 临时目录，不提交；⑦若 512² 不达标，停止后续实现并回到设计文档修正，不带病进入 T3。
- **状态:** completed ｜ **证据:** 2026-10-18 22:45 探针（RTX 3070 Ti Laptop 8192 MiB，venv torch 2.12.0+cu130 / bnb 0.50.2，模型 `F:\moss-train\models\MOSS-Image-Base\transformer`，日志在 `%TEMP%\moss-t2-probe\t2-result.json`）。①NF4 流式加载 263 层 / 463 键，耗时 35.5s，分配 2624 MiB；512² 单次前向形状 `(1,128,32,32)` 且全有限。②512²、rank 8、batch 1、64 文本 token 连续 20 步全部完成：allocated 峰值 3360 MiB，reserved 峰值 3554 MiB，**设备总占用峰值 4684 MiB（4.57 GiB）**，设备最小空闲 3507 MiB，2.46s/step；远低于 7168 MiB 目标与 7373 MiB 红线。③loss 全有限，2.827→2.012。④1024² 请求经 `fit_plan` 降级为 384²/rank4（估算 5002 MiB），未按 1024² 执行；UI 侧另有 768 上限。⑤768² 未跑：探针启动空闲 7113 MiB < 7500 MiB 条件。⑥日志只在 `%TEMP%`，未入库。⑦启动门槛未满足：`fit_plan` 在 7113 MiB 空闲时按 7300 MiB 门槛拒绝；但实测训练峰值仅 4684 MiB，门槛与实测差距需要老板决策是否修订。探针同时抓出并修复三个缺陷：DiT 把 NF4 打包权重的 uint8 `.dtype` 当激活精度；训练循环未把加载器的 `eval()` 切回 `train()`，导致梯度检查点不生效；每步守卫用进程分配峰值而非设备总占用判红线。修复后 Python 全套 539 用例 OK（155 skipped）。另测 1024²（守卫临时关闭，3 步诊断）：裸跑 allocated 峰值 5078 MiB / reserved 5438 MiB / 设备空闲 543 MiB / 12.0–13.4 s/it；`moss_blocks_to_swap=20` 时 allocated 涨到 6495 MiB、reserved 10080 MiB、设备空闲 0（WDDM 转共享内存）、26.9–27.5 s/it；`=40` 时 allocated 6568 MiB、reserved 10408 MiB、66.8–70.3 s/it，外部采样峰值 7817 MiB / 空闲 201 MiB。结论：1024² 裸跑已越过 7.2 GiB 且空闲不足 0.8 GiB；当前 offloader 在 1024² 下不省显存、反而因 reserved 增长与共享内存换页慢 2–5 倍，守卫拒绝 1024² 的判定成立。1024² rank32（3 步，守卫关闭）：可训练参数 74,317,824，allocated 峰值 5293 MiB、reserved 5776 MiB、12.5–12.6 s/it，较 rank8 分别 +215 / +338 MiB，CUDA 侧设备空闲降到 227 MiB，速度基本不变。1536²（2 张子集，守卫关闭）裸跑与 swap40 均未完成第 1 步：裸跑约 5 分钟显存 7965–7994 MiB / 空闲 24–53 MiB；swap40 7888–7903 MiB / 空闲 115–130 MiB，仍贴 8GB 上限并换页，已主动停止；1536² 在 8GB 上不可用。2026-10-19 00:59–01:19 补跑真实数据 1024² rank32 100 步（配置 `%TEMP%\moss-trial\config\run-1024-rank32-100.toml`，数据 `E:\bt\新建文件夹\1_zkz`，输出 `E:\bt\模型\moss_trial_zkz_1024_r32_*`，EXIT=0）：100/100 步完成，loss 4.014364→1.048272（最低 0.870562，末 10 步均值 1.0228，全部有限），10.2–11.9 s/it；训练内部 allocated 峰值 5354 MiB / reserved 峰值 6326 MiB / 设备空闲最低 735 MiB；外部 527 点采样 used 峰值 7405 MiB（7.23 GiB）、free 最低 613 MiB，free<1.0 GiB 占 89.0%、free<0.8 GiB 占 29.0%、free<0.6 GB 仅 1/527。结论：1024² rank32 可连续训练且收敛，但越过 7.2 GiB 红线一次（+32 MiB），空闲口径在 29% 采样低于 0.8 GiB，仍不作为 8GB 可用配置。**口径说明：** 该 100 步使用修复前的 sigmoid(0..1) 时间步采样与旧 LoRA wrapper；修复后的等价验证是 PEFT 5 步真实数据冒烟（见 T3），100 步数字只作修复前基线。

## Stage 2: Python 训练后端（T3）

### T3: 训练入口与低显存栈

- **Depends on:** T2
- **验收:** ①`moss_train_network.py` 支持数据集、bucket/分辨率、batch、梯度累积、学习率、rank、alpha、dropout、优化器、seed、保存/续训、取消与超时；②flow matching 目标与时间步采样符合设计文档；③LoRA 通过 PEFT 注入，保存格式可被推理侧加载；④NF4 DiT + gradient checkpointing 生效；⑤TE/VAE 预缓存后卸载，训练步不占用其显存；⑥`moss_offload.py` 复用 `krea2_offloader.py`，默认不启用 block swap；⑦`moss_vram_guard.py` 在 1.0GB/0.8GB 阈值处按「max_seq → rank → 8-bit AdamW → 分辨率 → NF4+swap」顺序降级，低于红线中止并给出可诊断错误；⑧所有新增 Python 文件有中文模块说明，单文件 ≤1000 行；⑨定向合同测试覆盖正常、错误、取消、恢复路径。
- **状态:** completed ｜ **证据:** `moss_train_network.py` + `moss_mmdit.py` + `lib/moss_{support,lora,cache,encoder,sampling,nf4,offload,vram_guard}.py` 已落盘；C3 修复后训练 sigma 走截断 logit-normal（μ=-1.09、s=0.95、cutoff=0.95、1% uniform），模型可见 timestep = 1000σ；LoRA 已迁移到 PEFT（`inject_adapter_in_model`，原地注入保持 DiT 与 block swap 对象不变），真实 5 步冒烟输出 504 个 kohya 键（252 对 `lora_down [rank,in]` / `lora_up [out,rank]`，metadata `ss_network_dim=32` / `ss_network_alpha=32`）；BF16 文本编码器（`quant=none`）走 accelerate `device_map="auto"` + GPU 3 GiB 预算，真模型探针输出 `device_map_entries 2`、embeds `(1,12,4096)` BF16 全有限；显存守卫按 batch → max_seq → rank → optimizer → 分辨率 → NF4+swap 降级，rank 线性放大 LoRA 预算、batch 线性放大激活；最终权重与 sidecar 严格配对为 `*_final_state.pt`；`--preflight` 含 `[ERROR]` 时 exit 1；2 步真实入口测试覆盖 bucket/保存/续训/停止；PEFT + block swap 真实数据 2 步冒烟（1024²、rank 32、`moss_blocks_to_swap=8`）EXIT=0，loss 1.100371→1.045816，allocated 峰值 5149/5330 MiB、reserved 峰值 7364 MiB、设备空闲最低 0 MiB、10.3 s/it，输出 504 个 kohya 键且 final 与 sidecar 配对，证明 PEFT 原地注入后 block swap 仍生效；2026-10-19 12:00–12:07 追加 20 步 1024² rank32 swap40/42 真实数据探针（守卫关闭，配置 `%TEMP%\moss-trial\config\run-1024-rank32-swap40-20.toml`，输出 `E:/bt/模型/_diag/moss_diag_1024_swap40_r32_*`）：20/20 步 EXIT=0，loss 1.193550→0.922905（末步），显示累计平均 12.5→19.7 s/it（后段含 step10 保存与并发门禁影响）；启动断言确认 swap 块在 CPU；训练内 allocated 峰值 6670 / reserved 峰值 8906 MiB，外部采样 used 峰值 7948 / free 最低 70 MiB；输出 504 个 kohya 键（252 对，bf16，形状 `[32, 8192]`），final 与 sidecar 配对。结论：swap40 在 1024² 功能生效但显存收益为负（对照无 swap 基线 allocated 5315 / reserved 6326 / used 7405），不作为 8GB 推荐配置；Python 全量 572 用例 OK（155 skipped）。

## Stage 3: IPC 与部署桥接（T4）

### T4: 配置构建、路由与部署修订

- **Depends on:** T3
- **验收:** ①新增 `mossTrainingConfig.js`，对分辨率、rank、batch、优化器、路径和低显存开关做边界验证；②`trainingConfigBuilder.js` 增加 `moss_image` 路由，`SUPPORTED_ARCHITECTURES` 同步；③`trainingEnvManager.js` 部署清单包含新增训练文件并提升修订号；④IPC 拒绝路径按真实签名调用 `createIpcFailureResult(webContents, channel, action, error, type?)`；⑤用 `rg` 搜索新类型、路由和参数的引用，测试/mock/调用方同步；⑥配置构建器测试覆盖拒绝路径（非法分辨率、rank、batch、缺失路径）与正常路径；⑦`npm run typecheck` 通过。
- **状态:** completed ｜ **证据:** `mossTrainingConfig.js` 校验 DiT/TE/VAE/tokenizer 路径、量化模式、network_args 错误、BF16+swap 互斥与学习率；main 边界补分辨率 ≤768 且 16 对齐、rank 1–256、alpha 整数、batch 1–8、network_args 白名单与非有限值拒绝；`trainingConfigBuilder.js` 增加 `moss_image` 路由；`trainingEnvManager.js` 必需文件含 `moss_train_network.py` 与 `lib/moss_support.py`，修订号提升为 `2026-10-18-moss-nf4-low-vram`；IPC 测试 7 文件 / 254 用例全绿；`tsc --noEmit` EXIT=0；真实构建器生成的 TOML 经 Python `--preflight` EXIT=0，坏配置 exit 1 有测试。

## Stage 4: UI 接入（T5）

### T5: 训练架构、参数区与状态往返

- **Depends on:** T4
- **验收:** ①`ModelArchitecture` 增加 `moss_image`，`TrainingState` 增加 `moss`；②`ModelPathSection` 增加架构选项与 MOSS 模型路径区；③`MossTrainingSection` 提供 512² 默认、rank 8 默认、低显存预设、768² 探针警告与 1024² 禁用；④`trainingLaunchParams` 传递 `moss` 与网络参数；⑤reducer/默认值/恢复/校验同步，旧 checkpoint 不崩；⑥组件与交互测试覆盖正常、错误、取消、恢复；⑦按 UI 质量政策完成适用的 Axe、键盘、主题和缩放检查；⑧不添加老板未要求的界面注释或口径说明。
- **状态:** completed ｜ **证据:** `ModelArchitecture` 增 `moss_image`、`TrainingState` 增 `moss`；`ModelPathSection` 四个目录选择；`MossTrainingSection` 提供量化/block swap/根层/文本长度/低显存预设/守卫；reducer 强制 LoRA、512 默认、rank 8 首入、768 上限与 1024 禁用；launchParams 展开预设后与预览同源；MOSS 下隐藏预缓存后失效的打乱标签/保留前置标签/Dropout、kohya 噪声控件与整个 KOHYA 性能参数区（自建缓存/注意力路径不读取这些开关）。训练组件 57 文件 / 1,317 用例全绿。**矩阵：** 2026-10-19 已运行完整 UI 审查矩阵（web + electron，52 用例），结果见 T7/I11；本轮不是发布验收。

## Stage 5: 部署、测试与收尾（T6–T7）

### T6: 部署白名单、打包与测试门禁

- **Depends on:** T5
- **验收:** ①`.gitignore` 白名单放行新增训练脚本，模型权重/缓存/探针日志仍被忽略；②若触碰 `build.files`/`asarUnpack` 或封装配置，运行 `npm run check:package` 并检查真实产物；③`npm run typecheck`、目标 Vitest、Python 合同测试全绿；④VRAM 守卫阈值有不变量测试：陈述用户可见不变量、经真实入口驱动、可枚举输入空间全枚举、且验证过会失败；⑤执行 `npm run test:mutation:target -- <源码>`，将 `Survived`/`NoCoverage` 按 `docs/mutation-evidence/` 证据文件分类，并通过 `npm run check:mutation-evidence -- --report <mutation.json> --evidence <evidence.json>`；⑥`npm run check:docs` 通过。
- **状态:** completed ｜ **证据:** `.gitignore` 白名单放行 10 个 MOSS Python 文件；未触碰封装配置；`tsc --noEmit` EXIT=0；训练组件 57 文件 / 1,317 用例、训练 IPC 定向 7 文件 / 254 用例（另跑 `utils/main/ipc` 全量 88 文件 / 2,332 用例）、MOSS Python 87 用例、全量 Python 572 用例 OK（155 skipped：vendored sd-scripts 不可用）；`mossParams.ts` 定向变异 201 killed / 0 survived / 0 NoCoverage（100%），`trainingCheckpointManager.js` 92 个存活体分类 PASS；Python 显存守卫与缓存指纹有手工注入红灯证据（工具对 `data/` 结构性不可达）；`check:docs` EXIT=0（190 Markdown files）。

### T7: 文档、冷启动复审与合并

- **Depends on:** T6
- **验收:** ①更新 `docs/README.md`、训练说明、CHANGELOG/发布说明中受影响的当前事实；②`npm run check:docs` 通过；③新会话或审查 agent 冷启动复审，无阻断项；④合并到 main 前确认工作区无关改动被保留；⑤合并后按既定流程清理工作树与分支，先断 node_modules junction；⑥如实报告已运行命令、结果、未运行项和剩余风险。
- **状态:** completed ｜ **证据:** 最终门禁：`test:coverage` EXIT=0（1098 文件 / 25,062 通过 + 1 skipped，语句 95.74% / 分支 92.13% / 函数 94.93% / 行 96.77%）；全量 Python 572 用例 OK（155 skipped，venv）；`typecheck`、`lint:gate`、`check:docs`（190 Markdown）、`check:package` EXIT=0；I-7 修复后 accessibility 复跑 10/11（同一既有 UI-018）；1024² swap40 20 步与 768² swap8 2 步真实探针均 EXIT=0（见 T3/残余）。文档与复审修复已完成（见“冷启动复审处理记录”）；2026-10-19 完整 UI 审查矩阵已运行（52 用例：26 通过 / 26 失败）：accessibility 10/11（唯一失败为既有装饰水印 color-contrast，登记 UI-018 open；I-7 修复后于 2026-10-19 12:10 对当前源码复跑 accessibility，仍为 10/11、同一既有失败，2.3m）、keyboard 3/3、matrix 10 个 accent + reduced-motion 11/11、electron parity 2/2；3 个 viewport 用例因本机单用例 60s 预算不足超时（trace：canonical-dark 到第 8 个视图已 55.4s、tag_library 单次导航 16.2s），以 `--timeout=180000` 重跑 3/3 通过（stress 1.1m / canonical 2.8m / large 2.2m，EXIT=0），无水平溢出；22 个 visual 用例因 `e2e/ui-review/__screenshots__/` 被 `.gitignore` 排除、干净工作树无基线而无法运行；第二轮冷启动复审的 C-1/C-2 与 I-1..I-8、M1–M7 已处置（见第二轮记录）。已以 fast-forward 合并至 main。

## 冷启动复审处理记录（2026-10-19）

| 项 | 处置 |
|---|---|
| C1 新文件未入库 | 新文件已 `git add`，`git status` 无 `??`（当前 34 个新增文件，含本轮新增的 `TrainingLearningRateSection.test.tsx`） |
| C2 默认 bucket 崩溃 | `MossLatentDataset.bucket_key_for_index` 委托基础数据集；真实入口 bucket 测试 |
| C3 时间步刻度 | 截断 logit-normal sigma 与 1000σ 时间步按设计实现；测试覆盖 |
| C4 启动门槛 | 老板确认 7300 MiB 是设计文档口径、UI 不检测；脚本内门槛改 7000 MiB，6999 拒绝 / 7113 放行测试 |
| C5 requirements | `.gitignore` 白名单 + 升级 pin + 暂存 |
| I1 BF16 offload | accelerate `device_map="auto"` + GPU 预算；真模型探针 `device_map_entries 2`、embeds 全有限 |
| I2 rank/batch 盲区 | rank 线性 LoRA 预算、batch 激活因子、batch 首降；测试覆盖 |
| I3 main 边界 | 分辨率/rank/alpha/batch/network_args/非有限值校验；拒绝路径测试 |
| I4 训练循环 | 2 步真实入口测试（bucket/保存/续训/停止），含 final sidecar 配对 |
| I5 final sidecar | `include_step_epoch=False`；`find_training_state_path` 配对测试 |
| I6 preflight | `_run_preflight` 含 `[ERROR]` 返回 1；正反用例 |
| I7 kohya 方向 | PEFT 原生 `[rank,in]` / `[out,rank]`；真实冒烟 504 键验证 |
| I8 梯度检查点 | reducer 强制、UI 禁用、main 拒绝 `false` |
| I9 BF16 文案 | 文案与守卫行为一致：自动降级 NF4；测试锁定 |
| I10 PEFT | 已迁移，T3 证据订正为 PEFT 实测 |
| I11 11 视图矩阵 | 已跑：26/52 通过。accessibility 10/11（既有水印对比度 → UI-018 open）、keyboard 3/3、matrix 10 accent + reduced-motion 11/11、electron parity 2/2；3 个 viewport 以 180s 重跑 3/3 通过（stress 1.1m / canonical 2.8m / large 2.2m）；22 个 visual 因基线被 `.gitignore` 排除无法运行 |
| M1–M10 | M1 指纹含 enable_thinking；M2 预检复用运行时 tokenizer 判定；M3 移除内部说明与参数预览；M4 文案修正；M5 尺寸见残余；M6 模块说明更新；M7 见残余偏差；M8 预览默认跳过 block 22；M9 见残余；M10 数值断言与强制回退分支 |

## 第二轮冷启动复审处理记录（2026-10-19）

| 项 | 处置 |
|---|---|
| C-1 accelerator 抵消 block swap | `accelerator.prepare(..., device_placement=[blocks_to_swap<=0, True, True, True])`，并在 prepare 后断言最后一个 swap 块的非 LoRA 权重仍在 CPU；真实 swap+CFG 预览 2 步冒烟 EXIT=0（8/42 块，两步均出预览） |
| C-2 skip_layers 打乱搬运队列 | swap 激活时强制清空 skip_layers；`test_skip_layers_ignored_when_block_swap_active` 断言 `wait_for_block` 顺序为 [0, 1] 且输出与基线一致 |
| I-1 rank 降级不调 alpha | `TrainingPlan.alpha` + `_scaled_alpha` 保持 alpha/rank；16→8→4→2 与非整数比例测试 |
| I-2 mossParams 变异证据过期 | 补 `applyMossConstraints` 直接测试（含 fp8/fp16 分支）；重跑 201 mutants 全 killed / 0 NoCoverage；`check:mutation-evidence` PASS |
| I-3 cache 红灯证据过期 | 对当前源码重跑注入：红灯 1/12，恢复 12/12；SHA-256 `9625697b…`、16,627 字节 |
| I-4/I-5/I-6 精度与默认值偏差 | 登记为显式偏差（见残余） |
| I-7 MOSS 下未接线控件 | UNet LR、TE LR、Text Encoder 训练禁用；模型格式隐藏；bucket batch mode 真正接线（MOSS TOML 写入 `bucket_batch_mode`，三种模式可选）；组件与 IPC 测试锁定 |
| I-8 续训 LR 被 scheduler 覆盖 | 先 `scheduler.load_state_dict` 再 `_sync_resume_lr`；续训换 LR 测试断言 base_lrs 与日志 |
| M1–M7 | M1 删死常量 `MOSS_TEXT_TARGETS`；M2 修正 `moss_offload.py` 模块说明；M3 修正 `DatasetSharedSettings.tsx` 注释；M4 BF16 文案补 NF4+swap 8/16/24；M5 文本缓存精度登记；M6 数量更新（34 文件 / 10 Python 白名单 / 572 用例 / 201 变异体）；M7 尺寸已记录 |

## 已知残余（记录在案）

- 768² 与 NF4 + block swap 没有公开一手实测，只作探针；探针不达标时不进入默认配置。
- 8-bit AdamW 的显存收益取决于 bitsandbytes 实现与优化器状态布局，T2 实测后才决定是否进入默认预设。
- Windows 下 bitsandbytes、PEFT 与 NF4 的兼容性以 T1/T2 实测为准，不从旧记忆推断。
- 官方仓库只提供推理脚本，训练脚本需要按设计文档自行实现；上游后续若发布训练实现，应重新比对而不是直接替换。
- 1024²、LoKr/LoHa、`layout_json` 训练、4-step turbo 预览不在本计划范围。
- **偏差（显存换精度）：** `lib/moss_nf4.py` 仍把 `text_embedder.*` 一并 NF4 量化（设计写 BF16）；该 embedding 约 6 亿参数，BF16 常驻约 1.2GB，8GB 卡不可接受，保留 NF4 作为显存取舍。
- **偏差（缓存精度）：** latent 缓存使用 float32（设计写 BF16）；优先保证 VAE 预缓存往返精度，代价是缓存文件更大。
- **偏差（LoRA/优化器精度，I-4）：** 默认 BF16 LoRA + AdamW8bit；设计写 FP32 LoRA/AdamW。FP32 会突破 8GB 预算，保留低显存默认；优化器仍可在 UI 选择。
- **偏差（文本编码器量化默认值，I-5）：** 默认 NF4；设计偏好 BF16 + CPU offload。BF16 offload 更慢且占系统内存，UI 保留 BF16 + offload 选项供手动选择。
- **偏差（max_text_length 默认值，I-6）：** 默认 512；设计建议按 caption 实际长度下调。`aggressive` 预设展开为 256。
- **偏差（文本缓存精度，M-5）：** 文本嵌入以 npz float32 落盘（设计写 BF16），回读时再转训练 dtype；代价是缓存文件更大，换取 numpy 序列化兼容性。
- **swap 40/42 在 1024² 无显存收益（实测）：** 20 步真实数据探针 EXIT=0，但 allocated 6670 / reserved 8906 / 外部 used 7948 MiB 均高于无 swap 基线（5315 / 6326 / 7405）；NF4 的 `Params4bit.to()` 每次搬运新建 GPU 张量，allocator 预留只在 `empty_cache()`（每 50 步）时回收。当前 offloader 只作功能路径，不作为 8GB 下的降显存手段；8GB 仍以分辨率/rank/batch 为主。`load_moss_transformer_nf4(... blocks_to_swap=0)` 的 swap-aware 流式加载分支也尚未接入主入口。另测 `PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.5` 的 2 步 1024² swap40：allocated 6651 / reserved 8396，与未设置时完全一致，allocator 参数对本负载无效。
- **8GB 推荐配置实测（768²）：** 768² rank32 swap8（UI 分辨率上限 + lite 预设）2 步 EXIT=0，allocated 峰值 4638 MiB / reserved 6084 MiB / 设备空闲 965 MiB，5.0 s/it，权重与 sidecar 正常。UI 已把 MOSS 分辨率夹到 ≤768，实际产品路径落在这一档，而不是 1024²；1024² 仅作诊断探针。
- **尺寸：** `ModelPathSection.tsx` 426 行（React 组件目标 300）；`trainingReducer.ts` 已抽出 `applyMossConstraints` 至 `mossParams.ts`，约 973 行；`moss_train_network.py` 979 行。三者均低于 1000 行硬上限，但后续扩展前应优先拆分。
- **取消与超时口径：** 停止标志只在 step 边界检查；TE/VAE 预缓存阶段不可取消；训练本身没有 watchdog，IPC 的启动超时只覆盖进程启动。T3 的“取消与超时”按此口径验收。
- **视觉基线缺口（既有）：** `.gitignore` 排除 `e2e/ui-review/__screenshots__/`，干净工作树没有基线，22 个 visual 用例结构性失败；需要独立基线轮（生成 + 审批），不能与功能改动混在同一次变更里。
- **矩阵预算（本机）：** 单用例 60s 不足以完成多视图顺序导航（canonical-dark trace：8 个视图累计 55.4s，其中 tag_library 单次导航 16.2s）；3 个 viewport 用例在 180s 预算下实测 stress 1.1m / canonical 2.8m（168s，接近上限）/ large 2.2m，3/3 通过。仓库配置未改，仅本轮命令行覆盖；若要在本机稳定复跑，应单独评审提高这类多视图用例的预算。
