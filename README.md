# MOSS-Image LoRA Trainer（独立源码包）

从千绘主仓库单独导出的 MOSS-Image 低显存 LoRA 训练源码、必需的共享 `lib/` 依赖、Python 单元测试及全部设计文档。

## 目录结构

```text
data/training-scripts/
├── moss_train_network.py          # 训练入口（支持 NF4 / bf16 / fp16 fp32_residual / 分层训练 / 续训）
├── moss_mmdit.py                  # MOSS MMDiT 模型定义
├── README.md                      # 训练脚本配置键说明
└── lib/
    ├── moss_cache.py              # 文本与潜变量缓存
    ├── moss_encoder.py            # Qwen3.5 文本编码器加载
    ├── moss_lora.py               # LoRA / LyCORIS 注入与分层参数
    ├── moss_nf4.py                # NF4 量化加载
    ├── moss_offload.py            # 激活/block offload
    ├── moss_residual_telemetry.py # 残差流 Top-3 遥测与 42 层字符热力图
    ├── moss_residual_rotation.py  # 在线 Hadamard 残差正交旋转
    ├── moss_sampling.py           # 预览采样
    ├── moss_sigma_schedule.py     # Clean-end 动态噪声调度（auto_progress / auto_adaptive）
    ├── moss_support.py            # 拓扑扫描、预检与采样工具
    ├── moss_vram_guard.py         # 低显存守卫
    └── ...                        # 必需的共享依赖（config/dataset/optimizer/resume/saver 等）

tests/python/                      # MOSS 相关 Python 单元测试
docs/
├── design/                        # Clean-end 动态调度与残差稳定性设计文档
├── specs/                         # 架构、分层训练与 Hadamard 旋转设计规格
└── plans/                         # 实施计划
experiments/                       # 脱敏训练日志、逐步指标 CSV 与汇总 JSON
```

## 运行测试

在已安装 PyTorch / diffusers / transformers 等训练依赖的 Python 环境中执行：

```bash
python -m unittest discover -s tests/python -p "test_moss_*.py"
```

## 设计文档

当前代码各功能的设计与实现说明见 [docs/design/README.md](docs/design/README.md)，其中包含：

- [训练入口与主循环](docs/design/01-training-entry-and-loop.md)
- [数据预处理与缓存](docs/design/02-data-and-cache.md)
- [显存守卫、NF4 加载与 Block Swap](docs/design/03-vram-nf4-and-swap.md)
- [LoRA 算法与分层训练](docs/design/04-lora-algorithms-and-layered.md)
- [前向模式、注意力与数值精度](docs/design/05-attention-and-forward-modes.md)
- [动态 Clean-end 噪声调度](docs/design/moss-dynamic-clean-end-design.md)
- [残差稳定性与遥测](docs/design/moss-residual-stability-design.md)
- [预览采样与指标日志](docs/design/08-preview-sampling-and-metrics.md)
- [Checkpoint 与精确续训](docs/design/09-checkpoint-and-resume.md)

历史调研与实施记录保留在 `docs/specs/` 与 `docs/plans/`，与当前代码冲突时以 `docs/design/` 和源码为准。

## 训练实验记录

已同步的脱敏训练日志、配置、逐步指标 CSV 与汇总 JSON 见 [experiments/README.md](experiments/README.md)。
