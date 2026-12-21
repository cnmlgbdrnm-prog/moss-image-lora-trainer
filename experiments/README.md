# 训练实验记录

这里保存脱敏的训练配置、stdout 日志、逐步指标 CSV 和汇总 JSON，用于复现和审计遥测与训练曲线。不包含原始训练图片、caption、checkpoint、state.pt 或采样 PNG；这些属于用户数据与模型产物，保留在训练机的 `E:/bt/` 与 `E:/bt/模型`。

| 日期 | 目录 | 配置摘要 | 结果 |
|---|---|---|---|
| 2026-12-21 | [moss-v5-test-v2 256² hadamard](2026-12-21-moss-v5-test-v2-256-hadamard/README.md) | 267 张、256×256、batch 3、grad_accum 2、rank 64、Muon 3e-4、`hadamard` | 4 epoch + 1 步（505 步）；`nonfinite=0`，旋转基 med crest 15.8–19.3×、峰值 4k |
| 2026-12-21 | [NAI5-1date 512² none](2026-12-21-nai5-1date-512-none/README.md) | 36 张、repeats 4、512² 面积桶 384×672、batch 2、grad_accum 1、rank 32、Muon 2e-4、`none` | 18 epoch（1296 步）；`nonfinite=0`，原基 med crest 841.8–875.7×、峰值 60000 |

两次运行不是同配置 A/B，且都开启了 `fp32_residual`；目前没有受控的 `none` vs `hadamard` 质量对比（likeness、细节收敛、最终画质）或纯 fp16 三相对照。日志里的绝对路径是运行当时的机器路径，复现时按本机修改 `train.toml` 和 `dataset-manifest.json`。
