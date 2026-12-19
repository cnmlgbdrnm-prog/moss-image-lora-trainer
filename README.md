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
    ├── moss_sampling.py           # 预览采样
    ├── moss_sigma_schedule.py     # Clean-end 动态噪声调度（auto_progress / auto_adaptive）
    ├── moss_support.py            # 拓扑扫描、预检与采样工具
    ├── moss_vram_guard.py         # 低显存守卫
    └── ...                        # 必需的共享依赖（config/dataset/optimizer/resume/saver 等）

tests/python/                      # MOSS 相关 Python 单元测试
docs/
├── design/                        # Clean-end 动态调度与残差稳定性设计文档
├── specs/                         # 架构与分层训练设计规格
└── plans/                         # 实施计划
```

## 运行测试

在已安装 PyTorch / diffusers / transformers 等训练依赖的 Python 环境中执行：

```bash
python -m unittest discover -s tests/python -p "test_moss_*.py"
```

## 设计文档

- [动态 Clean-end 噪声调度设计](docs/design/moss-dynamic-clean-end-design.md)
- [残差通道稳定性与可观测性设计](docs/design/moss-residual-stability-design.md)
- [低显存 LoRA 训练设计规格](docs/specs/2026-10-18-moss-image-lora-low-vram-design.md)
- [42 层分层训练设计规格](docs/specs/2026-10-28-moss-layered-training-design.md)
