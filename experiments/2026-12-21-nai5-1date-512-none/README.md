# 2026-12-21 NAI5-1date 512² none 训练记录

- 数据：`E:/bt/新建文件夹/NAI5-1date`，36 张竖图（约 633×1108）、36 个 `.txt` caption；`repeats=4`，144 样本/epoch。注意其中 `13.txt` 与 `16.txt` 是英文拒答句而非正常 caption，本次未修改数据集。
- 配置：原生 `MOSS-Image-Base`、NF4、bf16 + `fp32_residual=True`、`moss_residual_rotation="none"`、512×512 面积桶（实际全部落到 384×672）、bucket min 256 / max 768 / step 16、batch 2、grad_accum 1、rank 32、alpha 32、dropout 0.05、Muon lr 2e-4、cosine warmup 100、max_grad_norm 1.0、`auto_progress` 0.12–0.38（breathe、cycle_epochs=1）、每 10 步残差遥测、每 2 epoch 保存与 512×896 / 50 步 / CFG 4 / seed 42 采样，共 18 epoch。
- 训练量：1296 个 optimizer step，约 2 小时 56 分（14:23–17:19）。
- Epoch 平均 loss：首轮 `0.827333`，最低 `0.716209`，末轮 `0.732040`；1296 步 loss：min `0.537327` / max `1.266501` / mean `0.750147`；grad_norm：min `0.0329` / max `1.9247` / mean `0.1252`；速度中位 `7.2 s/it`（6.4–7.9）。
- 残差遥测（每 10 步共 130 次，原坐标基线）：`nonfinite=0`，med crest `841.8–875.7×`（均值 `862.1×`），top3 最高 crest `1244×`，最高峰值 `60000`，top8 最高 `88%`；最热层 L25/L26/L27。
- 文件：`train.toml`、`dataset-manifest.json`、`train.log`、`training_metrics.csv`、`training_summary.json`。
- 边界：这是无旋转基线，持续显示原生底模的原始坐标尖峰；与 hadamard 256² 运行不是同配置 A/B；未做 likeness、细节收敛或最终画质指标对比。原始采样图、checkpoint 与 `state.pt` 未包含在仓库中。
