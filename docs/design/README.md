# MOSS-Image LoRA Trainer 功能设计文档总索引

本目录描述 `moss-image-lora-trainer` 当前代码的**实际行为**（实现事实源是 `data/training-scripts/` 与 `tests/python/`）。
阅读顺序建议：先看本页的架构与边界，再按需要进入对应功能文档。

> 注意：`docs/specs/` 与 `docs/plans/` 是 2026-10 的历史调研/规格/实施记录，保留当时结论；
> 当它们与当前代码冲突时，以 `data/training-scripts/` 和 `docs/design/` 为准。
> 本文档只覆盖独立训练源码包；Electron UI/IPC 不在本仓库内。

## 1. 一句话定位

面向 8 GiB 显存的 MOSS-Image 5B DiT LoRA 训练器：NF4 流式加载冻结底模，训练前把 Qwen3.5-9B 文本编码与 FLUX.2 VAE latent 预缓存到磁盘并释放编码器/VAE，训练阶段只保留 NF4 DiT + LoRA + 激活；支持 PEFT/LyCORIS、分层锁层、Clean-end 噪声调度、BF16/FP16 残差修复、残差爆层遥测、预览采样与精确续训。

## 2. 目录与职责

```text
data/training-scripts/
├── moss_train_network.py        训练入口：预检 → 显存守卫 → 预缓存 → 加载 → 训练循环 → 保存
├── moss_mmdit.py                MOSS DiT 模型定义 + 训练钩子（检查点/swap/注意力/前向模式）
├── README.md                    配置键速查（当前值的事实源之一）
└── lib/
    ├── moss_support.py          拓扑扫描/预检/flow batch/分层规格/注意力探针/分层解析
    ├── moss_nf4.py              NF4 流式加载器（逐 key 量化，峰值不放大）
    ├── moss_lora.py             PEFT/LyCORIS 注入、分层参数组、导出与续训校验
    ├── moss_peft_dora.py        PEFT DoRA 行范数缓存与 addmm 融合前向
    ├── moss_lycoris_dora.py     LyCORIS NF4 DoRA 旁路与行范数缓存
    ├── moss_lycoris_fast.py     LoCon/LoHa/LoKR/DyLoRA 融合 bypass
    ├── moss_train_helpers.py    保存/元数据/缓存/激活卸载等训练辅助
    ├── moss_train_support.py    CLI、续训恢复、注意力选择与采样回调
    ├── moss_activation_offload.py checkpoint 输入异步 pinned CPU 卸载
    ├── moss_cache.py            文本嵌入缓存与 DiT latent 缓存
    ├── moss_encoder.py          Qwen3.5-9B 加载、chat template、逐条编码
    ├── moss_vram_guard.py       启动预算、降级顺序、每步红线
    ├── moss_offload.py          MOSS 与通用 ModelOffloader 的适配
    ├── krea2_offloader.py       滑动窗口 block swap 引擎（含 Params4bit 槽位复用）
    ├── moss_sigma_schedule.py   sigma 采样、Clean-end 调度、自适应与日志
    ├── moss_residual_telemetry.py 残差 fp32 修复开关解析与 42 层只读遥测
    ├── moss_sampling.py         预览提示词解析、官方 V2 scheduler、Euler+CFG 采样
    └── ...                      复用的共享基础设施（dataset/optimizer/saver/resume/metrics 等）
tests/python/                    MOSS 合同/回归测试
```

## 3. 运行边界与数据流

```text
                 ┌──────────────────────────── 启动阶段（一次性）────────────────────────────┐
TOML config ───► │ preflight 检查路径/枚举/分层/分层优化器兼容性                             │
                 │ 显存守卫：读 free → 估算峰值 → 必要时按固定顺序降级或退出                 │
                 └────────────────────────────┬─────────────────────────────────────────────┘
                                              ▼
                 ┌──────────────── 预缓存阶段（TE 与 VAE 只在此驻留）──────────────────────┐
Qwen3.5-9B ─────►│ 文本缓存：chat template → 逐条前向 → (S,4096)+mask → npz + 指纹        │
FLUX.2 VAE ─────►│ latent 缓存：VAE encode → BN → 2×2 patch → (128,H/16,W/16) npz + 指纹  │
                 │ 释放文本编码器；VAE 预缓存结束后回 CPU                                  │
                 └────────────────────────────┬─────────────────────────────────────────────┘
                                              ▼
                 ┌──────────────── 加载阶段（训练常驻）──────────────────────────────────┐
                 │ NF4 DiT（或 BF16）冻结 → LoRA/LyCORIS 注入（fp32 主权重）              │
                 │ 配置残差修复/前向模式/注意力后端 → 检查点/激活卸载/可选 block swap     │
                 │ optimizer + scheduler + (可选) resume 恢复                             │
                 └────────────────────────────┬─────────────────────────────────────────────┘
                                              ▼
                 ┌──────────────── 训练循环 ─────────────────────────────────────────────┐
                 │ DataLoader(bucket/epoch sampler) → latent + caption 缓存               │
                 │ optional Clean-end 目标 → sigma → noisy/target/1000σ                   │
                 │ optional 残差遥测 → DiT forward → flow-matching loss                   │
                 │ 非有限守卫 → backward（Accelerate 缩放）→ 梯度裁剪 → step + 二阶矩修复  │
                 │ 日志/显存监控/保存/预览采样 → 停止标志检查                             │
                 └────────────────────────────┬─────────────────────────────────────────────┘
                                              ▼
                 LoRA safetensors + 训练状态 sidecar（.pt）
```

关键跨边界契约：

- 训练入口从不加载完整 BF16 5B DiT 到 8 GiB 卡：NF4 在读取每个权重时逐层量化；`text_embedder.*` 也量化。
- 训练阶段不加载文本编码器；采样所需提示词与负向提示词必须提前写入文本缓存。
- LoRA 适配器与优化器主权重保持 fp32（fp32 混合精度除外）；导出时权重按 `save_precision` 转换，`.alpha` 与 `.dora_scale` 始终 fp32。
- 任何静默忽略都尽量变成显式告警或报错：配置越界回退有 `[WARN]`，不安全续训直接 `[ERROR]` 退出。
- 随机流由 `lib/saver.py` 捕获/恢复 Python、NumPy、PyTorch CPU/CUDA RNG，使续训可复现。
- 日志前缀是机器可读契约：`step N/M, epoch ...` 供 Electron 解析；`[MOSS sigma]`、`[MOSS residual]`、`[INFO]`、`[WARN]`、`[ERROR]` 为固定前缀。

## 4. 功能文档清单

| 文档 | 覆盖功能 | 关键代码入口 |
|---|---|---|
| [01 训练入口与主循环](01-training-entry-and-loop.md) | CLI、配置键、预检、启动顺序、训练循环、非有限守卫、停止 | `moss_train_network.py` |
| [02 数据预处理与缓存](02-data-and-cache.md) | 数据集 manifest/分桶、caption、文本编码与缓存、VAE latent 缓存、翻转 | `lib/moss_encoder.py`、`lib/moss_cache.py` |
| [03 显存守卫、NF4 加载与 Block Swap](03-vram-nf4-and-swap.md) | NF4 流式加载、8 GiB 预算、降级、红线、激活卸载、block swap 与槽位复用 | `lib/moss_nf4.py`、`lib/moss_vram_guard.py`、`lib/moss_offload.py`、`lib/krea2_offloader.py` |
| [04 LoRA 算法与分层训练](04-lora-algorithms-and-layered.md) | PEFT/LyCORIS、目标拓扑、DoRA（含 NF4）、融合 bypass、锁层/倍率/rank/alpha、优化器 | `lib/moss_lora.py`、`lib/moss_peft_dora.py`、`lib/moss_lycoris_dora.py`、`lib/moss_lycoris_fast.py`、`lib/moss_support.py`、`lib/optimizer.py` |
| [05 前向模式、注意力与数值精度](05-attention-and-forward-modes.md) | sequential/batched、变长 mask 与 flash varlen、RoPE、sdpa/cudnn/flash/xformers、fp32 残差修复 | `moss_mmdit.py`、`lib/moss_support.py` |
| [06 动态 Clean-end 噪声调度](moss-dynamic-clean-end-design.md) | native/auto_progress/auto_adaptive、按 epoch 循环四阶段曲线（0 回旧单次曲线）、呼吸回拉、v2 固定分桶/置信度门控 PI 偏置、窗口日志 | `lib/moss_sigma_schedule.py` |
| [07 残差稳定性与遥测](moss-residual-stability-design.md) | BF16 fp32_residual、42 层统计、相对中位数热力图、Top-3 日志 | `lib/moss_residual_telemetry.py` |
| [08 预览采样与指标日志](08-preview-sampling-and-metrics.md) | 提示词行内参数、V2 时间表、CFG、实时配置、日志格式、速度口径 | `lib/moss_sampling.py`、`lib/metrics.py` |
| [09 Checkpoint 与精确续训](09-checkpoint-and-resume.md) | 权重/状态命名、schema v2 sidecar、游标/布局/RNG/采样器恢复、安全拒绝 | `lib/saver.py`、`lib/resume.py`、`moss_train_network.py` |

## 5. 测试约定

- 测试位于 `tests/python/test_moss_*.py` 与 `test_krea2_offloader.py`，使用 `unittest` 风格，可由 pytest 或 `python -m unittest discover` 运行。
- 需要 CUDA 的用例会用 `skipUnless` 跳过；真实 bitsandbytes CUDA 用例在 `test_krea2_offloader.py`。
- 假模型/假量化对象放在 `tests/python/moss_fakes.py`、`tests/python/nf4_fakes.py`；测试不依赖下载模型。
- 运行命令（在已安装训练依赖的环境中）：

```bash
python -m unittest discover -s tests/python -p "test_moss_*.py"
python -m unittest discover -s tests/python -p "test_krea2_offloader.py"
```
