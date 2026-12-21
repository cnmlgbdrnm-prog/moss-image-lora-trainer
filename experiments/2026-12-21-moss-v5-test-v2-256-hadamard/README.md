# 2026-12-21 moss-v5-test-v2 256² hadamard 训练记录

- 数据：`dogma-淫纹 v5测试` 的 3 个数据源（见 `dataset-manifest.json`），共 267 张、751 样本/epoch。
- 配置：原生 `MOSS-Image-Base`、NF4、bf16 + `fp32_residual=True`、`moss_residual_rotation="hadamard"`、256×256 固定方形（`enable_bucket=false`）、batch 3、grad_accum 2、rank 64、alpha 64、dropout 0.05、Muon lr 3e-4、cosine warmup 300、`auto_progress` 0.12–0.38（breathe、cycle_epochs=2）、每步残差遥测、每 epoch 保存与 768×768 采样；计划 20 epoch，实际在 epoch 4 采样完成后写入停止标志，额外执行 1 步后保存 final。
- 训练量：505 个 optimizer step（4 个完整 epoch + step 505）。
- Epoch 平均 loss：`0.867323 → 0.799582 → 0.785364 → 0.776164`；505 步 loss：min `0.566207` / max `1.258425` / mean `0.807058`；grad_norm：min `0.0576` / max `2.2435` / mean `0.15661`；速度中位 `13.9 s/it`（13.3–14.7）。
- 残差遥测（505 次，旋转基坐标）：`nonfinite=0`，`hot=0/42`，med crest `15.8–19.3×`（均值 `17.72×`），top3 最高 crest `53×`，最高峰值 `4k`，top8 最高 `2%`；最热层集中在 L35/L36/L37/L38/L34。
- 文件：`train.toml`（运行配置）、`dataset-manifest.json`（数据源清单）、`train.log`（完整 stdout/stderr）、`training_metrics.csv`（逐步 loss/lr/grad_norm/speed/残差摘要）、`training_summary.json`（汇总）。
- 边界：本轮同时开启 `fp32_residual`，不能把“无溢出”单独归因于旋转；与 NAI5 基线不是同配置 A/B；未计算 likeness、细节收敛速度或最终画质指标，也未做 `fp32_residual=False` 纯 fp16 三相对照。原始采样图与 checkpoint 不在仓库中。
