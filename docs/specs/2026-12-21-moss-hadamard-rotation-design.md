# MOSS 残差通道爆炸的数学解法调研与正交旋转（Hadamard）设计

> **状态**：在线旋转已实现为可选开关 `moss_residual_rotation=hadamard`；256×256 10 步短探针遥测见 §4.4，两次完整训练观测（非受控 A/B）见 §4.5；likeness/细节收敛/最终质量对照与纯 fp16 三相对照尚未完成
> **目标**：固定使用原生 MOSS-Image-Base 底模，评估在线正交旋转能否在不执行全参重训的前提下降低残差坐标峰值，并在精确算术下保持与原始 LoRA 权重兼容；本文给出成立条件和数值边界，不承诺真实底模上的固定倍数收益。
> **日期**：2026-12-21
> **范围**：`data/training-scripts/moss_mmdit.py`、`data/training-scripts/lib/moss_nf4.py`、`data/training-scripts/moss_train_network.py`、`data/training-scripts/lib/moss_residual_telemetry.py`

## 1. 背景与实测基线

在本项目 `768×768 / NF4 / bf16 / rank=64` 真机训练日志中，原生 MOSS-Image-Base 底模呈现稳定的残差通道指标：

| 指标 | 实测值（`step=1..150`） | 说明 |
|------|-------------------------|------|
| 残差峰值 `abs_max` | `56k ~ 61k` | 与社区（Kohaku）报告的 `58,411` 一致 |
| `crest`（`max / rms`） | 中位数 `~1180x`，峰值 `~1680x` | 贯穿 `L0–L41`，`L25–L27` 略高 |
| `top8_share` | `82% ~ 86%` | 见下方统计口径，不能直接当作逐 token 指标 |
| `nonfinite` | `none` | 开启 `fp32_residual` 后数值稳定、无溢出 |
| `fp32_residual` 成本 | `34.5~37.3` vs `35.8~36.8 s/it` | 速度与显存均与关闭几乎持平 |

### 1.1 遥测指标的实际统计口径（重要）

`lib/moss_residual_telemetry.py` 的 `_sample_residual_stats` 统计的是一个采样前向输出张量的整个 `tokens × channels` 平面，而不是单个 token 的通道：

- `abs_max`：该张量所有 token、所有通道的最大绝对值；
- `rms`：$\sqrt{\frac{1}{NC}\sum_{t=1}^{N}\sum_{i=1}^{C} x_{t,i}^{2}}$，其中 $N$ 是该次采样张量的 token 数（含 batch），$C=3072$；
- `top8_share`：先对每个通道在所有 token 上累计能量 $e_i=\sum_{t=1}^{N}x_{t,i}^{2}$，再取 $e_i$ 最大的 8 个通道之和除以 $\sum_i e_i$；
- 层间汇总取各样本同名指标的最大值，因此日志报告的是“最坏样本 + 全局 token 统计”。

必须区分两个量：

- **逐 token** 的 crest 恒有上限：
  $$\mathrm{crest}_{\text{token}}=\frac{\max_i|x_{t,i}|}{\sqrt{\frac{1}{C}\sum_i x_{t,i}^{2}}}\le\sqrt{C}=\sqrt{3072}\approx55.4$$
- 日志里的 `crest≈1600` 是**全局** `abs_max / global_rms`。它大于单 token 上限，说明 token 之间的范数分布高度重尾：极少数 token 的残余范数远大于全体平均，不能据此断定“每个 token 都有 8 个占 83% 能量的大通道”。

`top8_share=83%` 同样可能是由少数离群 token 驱动，也可能是所有 token 共享同样的 8 个通道；现有全局遥测无法区分这两种情况。Hadamard 旋转对峰值的影响正取决于逐 token 的支撑、幅度和符号结构，因此需要离线采集逐 token 统计后再预测收益（见第 5 节）。

**核心结论**：这批 `~60k` 大通道很可能与底模学出的 per-token 动态增益机制有关，不能当成可直接删除的噪声；但“所有 token 的 8 个通道均匀承担 83% 能量”并不是当前遥测能证明的事实。

---

## 2. 为什么不能“直接乘小数压平”？

每个主 block 的读出公式为 RMSNorm：

$$\text{RMSNorm}(x)_i = w_i \cdot \frac{x_i}{\sqrt{\frac{1}{C}\sum_{j=1}^{C} x_j^2 + \varepsilon}}$$

当极少数大通道 $c \in \mathcal{O}$ 占了能量的很大一部分时，分母 $\text{rms}(x)$ 会显著受到这些通道影响：后续 block 只要调节写入这些通道的幅度，就能整体改变该 token 上其他特征经过归一化后的有效强度。这是“增益旋钮”假设的机制解释，不等同于已被全局 `top8_share` 证明。

如果**不做训练、静态把 $x_c$ 缩小**（如按 `tau` 阈值截断）：

- 不同 token 上“普通通道 vs 大通道”的相对比例被破坏；
- Kohaku 实测不训练直接削减：`tau=16` 时 velocity 误差达 **41%**，`tau=8` 时 **48%**，`tau=4` 时 **57%**。

---

## 3. 数学上真正无损（$f_{\text{new}} \equiv f_{\text{old}}$）的三条路线

### 3.1 路线 A：加权 RMSNorm 等价重参数化（Kohaku `annealed heal` 的起点）

取正通道缩放向量 $D=(D_1,\dots,D_C)$，定义缩放后残差流 $\tilde x_i=x_i/D_i$，即 $x_i=D_i\tilde x_i$。把每个残差读出点的 RMSNorm 改写为：

$$\text{WeightedRMSNorm}(\tilde x)_i = (w_i D_i)\cdot\frac{\tilde x_i}{\sqrt{\frac{1}{C}\sum_{j=1}^{C}(D_j\tilde x_j)^2+\varepsilon}} \equiv \text{RMSNorm}(x)_i$$

- **精确算术下严格零误差**：分子 $w_iD_i\tilde x_i=w_ix_i$，分母的平方和等于 $\sum_j x_j^2$。
- 要让完整网络保持等价，进入残差流的增量也必须写回缩放空间，即 $\tilde x\leftarrow\tilde x+\Delta/D$，并覆盖所有残差读起点（主 block 的 norm1/norm2 与最终 norm）。
- **优点**：变换瞬间严格等价，峰值可压低 10× 以上。
- **代价**：需要改写 RMSNorm 算子并保存 $D$，或像 Kohaku 一样做几千步全参 `annealed heal`（逐步把 $D_j\to1$ 退火，让模型重学替代增益路径）。
- **定位**：需要改写权重并执行全参重训，超出“原生底模 + 冻结底模 LoRA”训练范围；本训练器不采用该路线。

---

### 3.2 路线 B：正交旋转 / Walsh-Hadamard 变换（QuaRot / SpinQuant 思路）

取正交矩阵 $Q$（$Q^\top Q=I$，如随机块正交或规范化 Hadamard 矩阵 $H$），令旋转后的残差流为：

$$\tilde{x}=Qx$$

正交变换保持 L2 范数、内积和 RMS：

$$\|Qx\|_2=\|x\|_2,\qquad \mathrm{rms}(Qx)\equiv\mathrm{rms}(x)$$

所以正交旋转**不会降低总能量、逐 token 的 L2 范数或 token 间范数分布**；它只改变同一向量在各坐标上的分布（坐标基变换）。

#### 3.2.1 峰值下降的严格界（不能写成“必然 60k→3k”）

以下假设 $Q$ 是规范化 Hadamard：$H_{ij}=\pm1/\sqrt{C}$，即所有元素绝对值相等。

- **单尖峰** $x=Ae_j$：每个输出坐标都是 $\pm A/\sqrt{C}$，峰值恰为
  $$\|Hx\|_\infty=\frac{A}{\sqrt{C}}=\frac{60000}{\sqrt{3072}}\approx1082\quad(\text{约 }55.4\times)$$
  这是最理想的情形。
- **$k$ 个等幅尖峰** $x_j=A\ (j\in S,|S|=k)$：每个输出坐标是 $\frac{A}{\sqrt{C}}$ 乘以 $k$ 个 $\pm1$ 的和。由 Parseval 范数守恒与 $\ell_1$ 上界：
  $$\frac{A\sqrt{k}}{\sqrt{C}}\le \|Hx\|_\infty\le\frac{kA}{\sqrt{C}}$$
  即峰值下降倍数只保证在 $[\sqrt{C}/k,\ \sqrt{C/k}]$ 之间。对 $C=3072,k=8,A=60000$：
  $$3064\le\|Hx\|_\infty\le8663,\qquad 6.93\times\le\text{下降倍数}\le19.60\times$$
  文档此前给出的 $\sqrt{C/k}\approx19.6\times$（60k→~3k）只是**最有利情形下的下降上界 / 峰值下界**，不是保证值；8 个尖峰与某个 Hadamard 行符号对齐时只能降约 6.9 倍。
- **一般向量**：任意正交 $Q$ 只保证 $\max_i|(Qx)_i|\ge\|x\|_2/\sqrt{C}$ 和 $\max_i|(Qx)_i|\le\|x\|_2$；如果向量方向恰好接近 $Q$ 的某一行，旋转反而可能把能量集中到少数坐标。Hadamard 对稀疏尖峰更可能摊平，但不存在对任意 $x$ 的“必然降峰”定理。

#### 3.2.2 $C=3072$ 的正交构造（工程细节 1）

$$3072=3\times1024=12\times256$$

- 不能直接对 `3072` 整维套 radix-2 FWHT，但这只是快速算法限制，不限制正交矩阵本身。
- **方案 1：分块 FWHT + 固定随机置换**
  $$Q=H_{1024}^{\oplus3}P$$
  其中 $P$ 是固定随机置换。$Q^\top Q=I$，严格正交；若 8 个尖峰落在同一 1024 组内，只能在组内摊平（单尖峰仍为 $A/\sqrt{1024}$，置换只能降低扎堆概率，不改变最坏情形界）。
- **方案 2：Kronecker 复合正交矩阵**
  $$Q=Q_3\otimes H_{1024}$$
  $Q_3$ 为任意 $3\times3$ 正交矩阵时 $Q$ 严格正交，复杂度 $O(C\log C)$。注意 $Q_3$ 的元素不是全相等的 $1/\sqrt3$（$3\times3$ 实 Hadamard 不存在），单尖峰峰值取决于尖峰所在组对应的 $Q_3$ 列：$A\max_{a}|Q_{3,ag}|/\sqrt{1024}$，不一定等于 $A/\sqrt{3072}$。选 $Q_3$ 时应关注列最大元素和所需变换实现。
- **方案 3：完整平坦 Hadamard**
  因为 $3072=12\times256$ 且 $12\times12$ Hadamard 存在，可用 $H_{12}\otimes H_{256}$ 构造所有元素为 $\pm1/\sqrt{3072}$ 的完整 Hadamard；快速变换可按 12 维块变换加 256 维 FWHT 实现，但常数比纯 radix-2 大。

#### 3.2.3 关键陷阱：MOSS 的 AdaLN 调制与 Gate **不能**静态交换（工程细节 2）

这是将 QuaRot 套用到 DiT（而非纯 LLaMA）时**最容易踩的数学错误**。查看 `moss_mmdit.py` 的 `_Block.forward`：

```python
shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.unbind(1)
y = self.norm1(x) * (1 + scale_a[:, None]) + shift_a[:, None]
...
x = x + self.proj["o"] (_attention(...)) * gate_a[:, None]
y = self.norm2(x) * (1 + scale_f[:, None]) + shift_f[:, None]
...
return x + self.proj["ffn_down"] (_situ(hidden, gate)) * gate_f[:, None]
```

由于 `scale_a`、`shift_a`、`gate_a`、`scale_f`、`shift_f`、`gate_f` 都是**逐通道且依赖 timestep 的动态向量**：

- 对角阵 $\operatorname{diag}(1+s_a)$ 与正交矩阵 $Q$ 一般不交换：
  $$Q\,\operatorname{diag}(1+s_a)\,Q^\top\neq\operatorname{diag}(1+s_a)$$
- 同理，RMSNorm 的可学习逐通道权重 $w_i$ 也与 $Q$ 不交换。

因此，**不能**离线把 `W_in <- W_in Q^T`、`W_out <- Q W_out` 就指望无损等价；那样会破坏 `modulation`、`gate` 和 RMSNorm 逐通道权重的数学语义，除非这些向量退化为标量。

#### 3.2.4 可落地的正交旋转形态：**残差流在线 FWHT**

把残差流 $\tilde x=Qx$ 保持在旋转空间，在每个 block 的逐通道读出/写回处做快速正交变换。精确算术下可严格保持原函数。

一个主 block 实际有两个残差分支，完整流程如下（`r` 使用 RMSNorm 的 $\varepsilon$）：

```text
进入 block：x_tilde = Q x（旋转空间）
  r1 = sqrt(mean(x_tilde^2) + eps)            # 正交不变，等于 sqrt(mean(x^2)+eps)
  x_norm = Q^T (x_tilde / r1)                 # 回到原通道基，等于 x/r1
  y1 = (x_norm * w1) * (1 + scale_a) + shift_a # 原公式完全不变
  delta1 = proj_o(attn(q,k,v)) * gate_a       # 原 Linear 与 LoRA 完全不动
  x_tilde = x_tilde + Q(delta1)               # 转回旋转空间累加
  r2 = sqrt(mean(x_tilde^2) + eps)
  x_norm2 = Q^T (x_tilde / r2)
  y2 = (x_norm2 * w2) * (1 + scale_f) + shift_f
  delta2 = proj_ffn_down(_situ(hidden, gate)) * gate_f
  x_tilde = x_tilde + Q(delta2)               # 转回旋转空间累加
```

- 网络入口：`video_embedder` 与 `text_embedder` 输出后乘以 $Q$（等价于对拼接后的每个 token 施加 $Q$）。
- 网络出口：`final_norm_video` 的输入按归一化后的形式做 $Q^\top$ 变回原基，再做 `head` 调制与 `final_linear_video`；跳过层（`skip_layers`）不改变旋转状态即可。
- 每个 block 共 2 次 $Q^\top$（norm1/norm2 读出）+ 2 次 $Q$（两个 delta 写回）= 4 次变换，42 层共 168 次，另有入口/出口各一次。若使用 gradient checkpointing，反向重算还会再次执行这些变换。

**等价性结论（精确算术）**：

- 对任意固定权重和 LoRA 权重，$f_{\text{new}}\equiv f_{\text{old}}$；因此梯度在精确算术下也完全相同，LoRA 导出后可直接插回官方原版 MOSS 底模推理，无需逆旋转。
- 该方案不改底模权重、不改 LoRA 参数化；它只是数值计算图的基变换。

**浮点边界（必须明确，不能用 `O(1e-6)` 一概而论）**：

- 若 $Q/Q^\top$、归一化和残差累加全在 fp32 下进行，单次变换的相对舍入约 $2^{-24}\approx6\times10^{-8}$，层间误差仍需实测；
- 若在 bf16/fp16 下执行变换，单次相对步长分别约为 $2^{-7}\approx7.8\times10^{-3}$ 和 $2^{-10}\approx9.8\times10^{-4}$，42 层 × 4 次变换的舍入会累积，误差远大于 `1e-6`；
- 若残差本身是 fp16，旋转基下的 `x_tilde` 峰值虽较低，但每次 $Q/Q^\top$ 仍会在低精度中产生舍入，且反向需要保存中间激活或重算。

#### 3.2.5 对“通道爆炸/量化/训练”的真实收益边界

- **fp16 残差溢出**：有实际收益。把残差保持在旋转基、进入 block 前先除以 $r$ 再 $Q^\top$，可以避免未归一化的 `60k` 坐标直接出现在 fp16 中间量中；前提是出口和 Delta 变换的中间量都用安全精度/顺序计算。
- **bf16 残差精度**：没有明确收益。正交变换保持 $\|x\|_2$ 与相对更新比 $\|\Delta\|_2/\|x\|_2$；若 $\|\Delta\|$ 在 bf16 的 ULP 之下，在任意正交基中都无法保留，旋转只是改变舍入发生的位置。bf16 的指数范围很大，`60k` 本身不会溢出，当前 `fp32_residual` 已经把累加精度问题解决。
- **NF4 量化误差**：没有收益。MOSS 训练中的 NF4 量化作用于冻结底模权重；在线旋转在进入 Linear 前已回到原基，权重和输入激活分布不变，因此不改善权重量化误差。QuaRot 式“激活平滑”需要把 $Q$ 吸收进权重或对 Linear 输入做全局旋转，这会与逐通道 AdaLN/gate 和零权重改动目标冲突。
- **训练动力学**：精确算术下与未旋转模型完全等价，不会改变模型学到的通道结构；它只能改变浮点舍入、溢出和中间张量的坐标分布。

---

### 3.3 路线 C：不改算子、不改底模的数值精度方案（当前已落地）

在冻结 `W_base` + 标准 RMSNorm + 8 GiB NF4 约束下，本项目已落地以下数值与训练稳定性手段：

| 手段 | 数学作用 | 本项目状态 |
|------|----------|------------|
| **`fp32_residual`（BF16 可开）** | 在 `60k` 附近，bf16 的坐标间距为 $2^{15-7}=256$，fp32 为 $2^{15-23}=2^{-8}=0.00390625$，间距比约 $2^{16}=65{,}536$（约 6.5 万倍）；避免小残差更新被 bf16 舍入吞掉 | ✅ 已实现，实测零速度/显存代价 |
| **LoRA 主权重/梯度固定 `fp32`** | 防止 `bf16` 权重 ULP 吞掉小学习率更新 | ✅ 已实现 |
| **`Muon` 优化器** | Newton-Schulz 正交化消除低秩梯度更新的病态条件数 | ✅ 已启用 |
| **残差相对热力图遥测** | 监控 `step=1` 基线与后续步数漂移、`nonfinite` 源头层 | ✅ 已实现 |
| **Flow loss 保护** | `huber_schedule` / `huber_c` 修正 + `sigma_sqrt` 上下界 clamp | ✅ 已实现（`40e86db6`） |

注意：`fp32_residual` 保证的是残差累加的数值精度，不是把模型学出的通道集中度变小；`60k` 仍会保留，但在 fp32 下不会溢出或丢失精度。

---

## 4. 推荐正交构造与合成数值验证（非真实底模结论）

### 4.1 数学定义

对于 $C=3072=3\times1024$，采用如下严格正交、$O(C\log C)$ 的复合变换：

$$Q=(Q_3\otimes H_{1024})\,\operatorname{diag}(s)\,P\qquad(Q^\top Q=I_{3072})$$

- **$P$（能量均衡置换）**：将通道按能量降序后轮流分配至 3 个 `1024` 块（`rank % 3`），随机或固定地打散大通道；$P$ 是置换矩阵，故 $P^\top P=I$。
- **$s\in\{-1,+1\}^{3072}$**：固定 Rademacher 符号向量，$\operatorname{diag}(s)$ 正交，用于打散多个大通道的同相叠加。
- **$H_{1024}$**：规范化快速 Walsh-Hadamard 变换（$H_{1024}^\top H_{1024}=I_{1024}$）。
- **$Q_3$**：以下 $3\times3$ 矩阵是正交矩阵（可直接验算 $Q_3^\top Q_3=I_3$，最大元素绝对值为 $\sqrt{2/3}\approx0.8165$）：

$$Q_3=\begin{pmatrix}
1/\sqrt{3} & 1/\sqrt{3} & 1/\sqrt{3}\\
1/\sqrt{2} & -1/\sqrt{2} & 0\\
1/\sqrt{6} & 1/\sqrt{6} & -2/\sqrt{6}
\end{pmatrix}$$

需要明确的两点：

- “闭式”只表示 $Q$ 的元素可显式写出且不必训练，**不表示它对所有输入都最优**；该构造的实际降峰取决于输入支撑、幅度和 $s/P$ 的选择，必须用不等式和实测同时约束。
- 对上述 $Q_3$，单尖峰在组 $g$ 中的峰值为 $A\max_a|Q_{3,ag}|/\sqrt{1024}$。本例三列的最大元素分别为 $1/\sqrt2,1/\sqrt2,\sqrt{2/3}$，对应约 $45.3\times$、$45.3\times$、$39.2\times$ 的单尖峰下降；平坦 Hadamard 的 $55.4\times$ 只适用于所有元素绝对值为 $1/\sqrt{C}$ 的构造。

### 4.2 可复现的合成验证

以下测试张量为单 token 向量 $x\in\mathbb{R}^{3072}$（float64），$P$ 把输入通道 `0..7` 放到位置 $(r\bmod3)\cdot1024+\lfloor r/3\rfloor$，其余通道顺序填充，$s$ 由固定随机种子 `0` 生成；指标为全局 `abs_max`、`rms`、`crest=max/rms` 与 `top8_share`（单 token 时全局指标等于逐 token 指标）。

| 合成输入 | 状态 | `max` | `rms` | `crest` | `top8_share` |
|----------|------|-------|-------|---------|--------------|
| 单尖峰：$x_0=60000$，其余为 0 | 变换前 | `60000.0` | `1082.53` | `55.43×` | `100%` |
| 同上 | 变换后 $Qx$ | `1325.83`（↓`45.3×`） | `1082.53` | `1.2247×` | `0.391%` |
| 8 等幅尖峰：$x_{0..7}=60000$，其余为 0 | 变换前 | `60000.0` | `3061.86` | `19.60×` | `100%` |
| 同上 | 变换后 $Qx$ | `6495.19`（↓`9.24×`） | `3061.86` | `2.1213×` | `1.172%` |

- 变换前后 `rms` 在数值精度内不变（`1082.53`、`3061.86`），符合正交不变性；
- 8 等幅尖峰的 `9.24×` 是该固定 $P/s/Q_3$ 样本的一次结果，不替代 3.2.1 的 $6.93\times\sim19.60\times$ 界，也不能外推到真实 MOSS 残差；
- `top8_share` 从 `100%` 降到 `0.391% / 1.172%` 是坐标基摊平的结果，不代表模型能量或权重分布改变；
- 往返误差（float32，同一 $Q$）：单尖峰最大绝对误差 `0.001953`（相对最大分量 `3.26e-8`，相对 L2 `3.64e-8`），8 等幅尖峰最大绝对误差 `0.005859`（相对最大分量 `9.77e-8`，相对 L2 `3.82e-8`）；float64 往返最大绝对误差约 `2.2e-11`。这些是单精度/双精度下的单次变换误差，不等于 42 层训练后的端到端误差。

### 4.3 核心实现与接入（已完成）

实现位于 `data/training-scripts/lib/moss_residual_rotation.py`，由 `moss_mmdit.py` 的 `configure_residual_rotation("none" | "hadamard")` 与训练配置 `moss_residual_rotation` 启用；支持 `dim=2^k` 与 `dim=3×2^k`（3072 使用 $Q_3\otimes H_{1024}$ 与固定置换/符号），低精度输入在 float32 中执行变换后回到原 dtype。以下为核心参考实现：

```python
def fwht_1024(t: torch.Tensor) -> torch.Tensor:
    h = t
    step = 1
    while step < 1024:
        h = h.view(*t.shape[:-1], -1, 2, step)
        a, b = h[..., 0, :], h[..., 1, :]
        h = torch.cat((a + b, a - b), dim=-1)
        step *= 2
    return h.view_as(t) * (1.0 / math.sqrt(1024))

def apply_q(x: torch.Tensor, perm: torch.Tensor, signs: torch.Tensor, q3: torch.Tensor) -> torch.Tensor:
    z = (x[..., perm] * signs).view(*x.shape[:-1], 3, 1024)
    return torch.einsum("ij,...jk->...ik", q3, fwht_1024(z)).reshape_as(x)

def apply_qt(y: torch.Tensor, inv_perm: torch.Tensor, signs: torch.Tensor, q3: torch.Tensor) -> torch.Tensor:
    z = torch.einsum("ji,...jk->...ik", q3, y.view(*y.shape[:-1], 3, 1024))
    return (fwht_1024(z).reshape_as(y) * signs)[..., inv_perm]
```

### 4.4 256×256 原生底模实测遥测观测（2026-12-21）

测试条件：原生 `MOSS-Image-Base`，`NF4`，`bf16 + fp32_residual`，`256×256`，`batch_size=1`，`gradient_accumulation_steps=1`，`gradient_checkpointing=true`，`moss_attention_backend=sdpa`，`rank=64`，`Muon`，数据集 `dogma_bridge` 30 张，`max_train_steps=10`，`moss_residual_telemetry_interval=1`，分别运行 `moss_residual_rotation=none` 与 `hadamard`；两轮共享文本与 latent 缓存，未固定随机种子，因此 loss 轨迹不可直接对比，以下只比较残差遥测。日志保留在 `test-output/scratch/moss-rot-256/train-none.log` 与 `train-rot.log`。

| step | `none` 中位 crest | `none` top3 最高 crest / 最大峰值 / top8 | `none` hot | `hadamard` 中位 crest | `hadamard` top3 最高 crest / 最大峰值 / top8 | `hadamard` hot |
|---:|---:|---|---:|---:|---|---:|
| 1 | 498.9× | 656× / 58k / 86% | 0/42 | 17.7× | 51× / 4k / 2% | 0/42 |
| 2 | 506.7× | 663× / 59k / 86% | 0/42 | 18.3× | 52× / 4k / 2% | 0/42 |
| 3 | 494.3× | 645× / 57k / 87% | 0/42 | 18.2× | 50× / 4k / 2% | 0/42 |
| 4 | 495.7× | 651× / 55k / 86% | 0/42 | 17.6× | 51× / 4k / 2% | 0/42 |
| 5 | 501.0× | 659× / 59k / 87% | 0/42 | 17.3× | 51× / 4k / 2% | 0/42 |
| 6 | 499.4× | 656× / 59k / 86% | 0/42 | 18.2× | 51× / 3k / 2% | 0/42 |
| 7 | 505.4× | 658× / 59k / 86% | 0/42 | 17.9× | 51× / 4k / 2% | 0/42 |
| 8 | 499.8× | 657× / 56k / 86% | 0/42 | 18.1× | 51× / 3k / 2% | 0/42 |
| 9 | 497.9× | 654× / 58k / 87% | 0/42 | 18.1× | 51× / 3k / 2% | 0/42 |
| 10 | 503.5× | 658× / 59k / 86% | 0/42 | 19.2× | 52× / 3k / 2% | 0/42 |

- **爆炸层数量观测**：当前遥测的 `hot` 判据是 `crest ≥ max(100, 1.5×本步有限层中位 crest)`。两轮 10 步均为 `0/42`，但这不能读成“没有大通道”：基线 `hot=0` 是因为各层 crest 整体都在 `~495–663×`，本步 1.5×中位阈值约 `741–760×`，没有离群层；基线热力图每步约 `6/42` 层处于 `≥1.25×中位` 档（约 `≥620×`）、`30/42` 层处于 `0.8–1.25×中位` 档、`5/42` 层处于 `0.5–0.8×中位` 档、`1/42` 层 `<0.5×中位`（第 3、9 步无 `<0.5` 层，`▄` 档为 `31/42`），即 `≥0.8×中位` 共 `36/42` 层，`3` 与 `9` 步 42/42 层均 `≥0.5×中位`（约 `≥247×`）。若以绝对 `crest≥100×` 作为爆炸层判据，基线至少有 41/42 层在 `~247×` 以上（剩余 1 层落在 `<0.5×中位` 档，日志未记录精确值）；旋转后 top3 最高 crest 仅 `52×`，42/42 层均低于 `100×`，同时地图显示 `16–17/42` 层处于 `≥1.5×旋转后中位` 档（约 `≥27×`），即相对分布仍有层次差异。
- **峰值观测**：基线 top3 峰值 `54k–59k`、中位 crest `494.3–506.7×`、top8 占比 `83%–87%`；旋转后 top3 峰值 `3k–4k`、中位 crest `17.3–19.2×`、top8 占比 `2%`；中位 crest 降约 `27×`，top3 峰值降约 `15–19×`，最热层由 L25–L27 变为 L34–L38（坐标基不同导致层间相对 crest 重排）。两轮 `nonfinite` 均为 `none`。
- **遥测口径**：`hadamard` 时 block forward hook 直接观测旋转基输出，因此 `abs_max`、`crest`、`top8_share` 是旋转坐标下的值；基线为原基坐标值。该对比说明坐标峰值与通道集中度被摊平，不改变模型函数（等价性由单测覆盖）。
- **耗时/显存**：256² 下第 2–10 步平均训练速度 `none` 约 `1.6 s/it`，`hadamard` 约 `2.7–2.8 s/it`（约 +1.1–1.2 s/it，256² 小分辨率下相对开销明显；512/768 需另测）；峰值 allocated 均为 `4508–4511 MiB`（第 1 步 `4348 MiB`），未见显存上升。

### 4.5 后续完整训练观测（2026-12-21，非受控 A/B）

两次实际训练都开启了 `fp32_residual`，因此只能观察训练稳定性、残差分布和采样是否正常：既不能把“没有溢出”归因于旋转，也不足以回答 likeness、细节收敛速度或最终画质是否提升。

| 运行 | 数据与配置 | 步数/epoch | 残差遥测 | loss/稳定性 | 采样 |
|---|---|---|---|---|---|
| `dogma-淫纹 v5测试-v2`（旋转） | 267 张、3 个数据源，256×256，batch 3，grad_accum 2，rank 64，Muon 3e-4，`hadamard`，每步遥测 | 4 epoch + 停止时 1 步，共 505 步 | 505 次：`nonfinite=0`，`hot=0/42`，med crest 15.8–19.3×（均值 17.72×），top3 最高 crest 53×，最高峰值 4k，top8 最高 2% | epoch 平均 loss 0.8673→0.7996→0.7854→0.7762；grad_norm 均值 0.157 | 4 张 768×768 采样正常（ep1–ep4） |
| `NAI5-1date_512`（无旋转基线） | 36 张，512² 面积桶 384×672，repeats 4，batch 2，grad_accum 1，rank 32，Muon 2e-4，`none`，每 10 步遥测 | 18 epoch，1296 步 | 130 次：`nonfinite=0`，med crest 841.8–875.7×（均值 862.1×），top3 最高 crest 1244×，最高峰值 60000，top8 最高 88%，最热层 L25/L26/L27 | epoch 平均 loss 0.716–0.827；grad_norm 均值 0.125；速度中位 7.2 s/it | 9 张 512×896 采样正常（ep2–ep18） |

- 512² 无旋转基线在完整训练中持续出现原生底模的原始坐标尖峰（峰值 60000、top8 最高 88%），与 §4.4 及社区报告一致；旋转轮在 256² 505 步中，旋转基观测的坐标峰值保持被摊平（med crest 均值 17.72×、峰值 4k）。
- 两次运行的数据集、分辨率、batch、rank、lr 和是否旋转均不同，**不是同配置 A/B**；尚未做 `none` vs `hadamard` 的 likeness、细节收敛或最终画质对比，也未做 `fp32_residual=False` 纯 fp16 下的 `无保护 / FP16_FIX 1/16 / Hadamard` 对照。
- 原始训练图片、caption、checkpoint、日志/CSV/汇总 JSON 未同步到 git 仓库：它们属于用户数据与模型产物；独立仓库只同步源码、测试、配置说明与设计文档。实验配置与遥测口径以上表为准，原始记录保留在运行输出的本地目录。

---

## 5. 三条路线总对比与工程建议

| 路线 | 是否数学无损 | 坐标峰值变化 | 改善 NF4 量化？ | 兼容原版 LoRA 导出？ | 对本项目建议 |
|------|--------------|--------------|-----------------|----------------------|--------------|
| **直接削减大通道** | ❌（41–57% 误差） | 降了但模型函数被改 | — | — | **禁止** |
| **加权 RMSNorm + Annealed Heal** | 起点精确等价，需全参重训 | 可控压低 | ✅（改变实际权重） | 视权重而定 | 不在原生底模 LoRA 训练器内实现 |
| **离线全静态 Hadamard 吸收** | ❌（被 AdaLN/gate/RMSNorm 权重破坏） | — | — | — | **不可行** |
| **在线 FWHT（残差流旋转）** | ✅ 精确算术；低精度有舍入 | 逐 token 依赖支撑；平坦 Hadamard 单尖峰约 55×，8 等幅尖峰 6.9–19.6×；不保证 3k；256² 10 步探针 top3 峰值 54–59k→3–4k，505 步旋转训练峰值维持 ≤4k | ❌（回到原基后 Linear 输入不变） | ✅ | 原生底模上唯一零权重改动的降峰候选，已以 `moss_residual_rotation=hadamard` 接入；bf16+fp32_residual 下不改善数值精度，逐 token 分布、纯 fp16 三相对照与受控质量 A/B 仍待补测 |
| **`fp32_residual` + `fp32` LoRA + `Muon`** | ✅ 数值精度方案（不改模型函数） | 保持 `~60k` 但 fp32 安全 | — | ✅ | **当前已落地的数值精度方案** |

---

## 6. 结论与后续可选实验

1. 讨论和验收固定使用**原生 MOSS-Image-Base 底模**，不以其他底模替代；在 `bf16 + fp32_residual + fp32 LoRA + Muon` 下，`60k` 通道在 fp32 残差流中不会造成精度吞噬或溢出，`step=1..150` 日志稳定在 `~56k–61k`、`nonfinite=none`。
2. 在线 FWHT 已接入为可选配置 `moss_residual_rotation=hadamard`，是当前唯一保持原生底模权重不变、在精确算术下与原生函数完全等价、同时降低残差坐标峰值的路线；它不改变 NF4 权重量化误差，也不能替代 `fp32_residual` 的累加精度保护。256² 10 步实测（§4.4）已记录逐 step 的爆炸层分布与峰值；若目标是 `fp16` 且关闭 `fp32_residual` 时的坐标溢出控制，或需要确认原生底模的逐 token 峰值分布，仍需补做以下测量：
3. 后续深化验证需补做以下测量：
   - 同数据、同配置、同种子的 `none` vs `hadamard` 受控 A/B（likeness、细节收敛速度、最终质量），而不是跨数据集/分辨率比较；
   - `fp32_residual=False` 纯 fp16 下的 `无保护 / FP16_FIX 1/16 / Hadamard` 三相对照（`nonfinite`、峰值、`s/it`、显存）；
   - 按 token 统计 `max`、`L2`、`RMS`、`crest`、`top-k` 能量占比、尖峰支撑与符号分布，以及旋转后的逐 token/全局峰值分布；
   - 512/768 等大分辨率下旋转的 `s/it`、显存与导出 LoRA 在外部推理器中的低精度行为。
4. 当前验收状态：`moss_mmdit.py` 已提供 `configure_residual_rotation("none" | "hadamard")` 与 `moss_residual_rotation` 配置开关，开启时按 §3.2.4 维持旋转空间残差流；单测覆盖 transform 往返/范数、dim=64 与 192 的前向与梯度等价、fp32_residual、梯度检查点、skip_layers；256² 原生底模 10 步探针见 §4.4，两次完整训练观测见 §4.5。受控的 likeness/细节/最终质量 A/B 与纯 fp16 三相对照仍待完成；合成样例的 `9.24×` 等结果不得写成真实底模保证值。
