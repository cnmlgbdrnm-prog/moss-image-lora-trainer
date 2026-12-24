# 05 前向模式、注意力后端与数值精度

相关文件：`data/training-scripts/moss_mmdit.py`、`lib/moss_support.py`（注意力探针与配置预检）、`moss_train_network.py`（选择与回退编排）。

## 1. 模型概要（`moss_mmdit.py`）

`MOSSImageTransformer` 来自官方 `pipeline_moss_image.py`，权重键名与数值路径保持兼容：

- 单流 DiT：42 个 `_Block`，`dim=3072`，`ffn_dim=8192`，`num_heads=24`，`head_dim=128`，`text_dim=4096`，`latent_channels=128`，`freq_dim=256`，`rope_base=10000`。
- 关键组件：
  - `video_embedder`：128 → 3072。
  - `text_embedder`（`_TextProjection`）：4096 → 3072，再 2 个 `_TextBlock` 精炼。
  - `time_embedding`：256 → 3072（MLP + SiLU）；训练端正弦频率在 float64 计算、输出 float32。
  - `shared_block_modulation`：3072 → 6×3072（shift/scale/gate × attn/ffn）。
  - `video_head_modulation`：3072 → 2×3072（shift/scale 用于输出头）。
  - `final_norm_video`（`_RMSNorm`）与 `final_linear_video`：3072 → 128。
- 输入：`hidden_states [B,128,h,w]`、`timestep [0,1000]`（训练为 `1000σ`）、`encoder_hidden_states [B,S,4096]`、`encoder_attention_mask [B,S]`（必须为 0/1 或 bool）。
- 输出：与 latent 同形的速度场（预测 `noise - data`）。
- `_RoPE`：四维 `(r, f, h, w)`；频率常量始终在 CPU fp32 重建（避免 bf16 舍入/设备迁移后失真）；图像 token 的 `f` 坐标等于文本长度，文本坐标 `(0, index, 0, 0)`。
- `_weight_dtype(module)`：NF4 `Params4bit` 的 `.dtype` 是 uint8，优先取 `weight.quant_state.dtype` 作为计算精度；普通权重取 `.dtype`。

## 2. 数值精度与残差修复

### 混合精度

入口 `_normalize_mixed_precision`：

| 配置 | 生效 | 说明 |
|---|---|---|
| `bf16`（默认/未知值） | `bf16` | 未知值静默归 bf16 |
| `fp16` | `fp16` | 强制启用 `fp32_residual` |
| `fp32` / `no` | `no` | 保持 fp32 |
| `fp8` | `bf16` | 打印告警，无对应修复路径 |

- LoRA 主权重：`_lora_dtype` 在 fp16/bf16 下固定 fp32（bf16 权重 ULP 与学习率同阶会丢更新；fp16 主权重需要 GradScaler）；fp32 训练保持 fp32。
- 文本编码器精度独立（bf16 优先，否则 fp16，见 02）。
- `configure_fp16_fix("none" | "fp32_residual")`：`fp32_residual` 时：
  - 主 block 入口把残差流 `x` 转 fp32，norm/调制后再转回计算 dtype 交给 Linear/attention；
  - `_TextBlock` 入口同样把文本残差流保持 fp32；
  - 文本侧 norm 输出在交给 QKV/FFN 前转计算 dtype，防止 fp16 激活 × BF16 权重提升为 fp32 后交给不支持 fp32 的 flash-attn。
  - 不缩放权重/激活，不改变 LoRA 参数化；残差输出 dtype 为 fp32（见 07）。

## 3. 前向模式：sequential vs batched

入口 `_resolve_moss_forward_mode` 读取 `[training] moss_forward_mode`（默认 `sequential`）：

- 非法值打印 `[WARN]` 回退 `sequential`。
- 若最终模式为 `sequential` 且 `blocks_to_swap > 0` 且 `batch_size > 1`：自动升级为 `batched` 并打印 `[WARN]`（模型层的 guard 仍会对直接调用抛 `ValueError`）。
- 调用 `configure_forward_mode(mode)` 设置模块级 `_FORWARD_MODE`。

### sequential（默认，省显存）

```text
for index in range(batch):
    context = encoder_hidden_states[index:index+1, mask[index]]
    video   = video_embedder(hidden_states[index:index+1].flatten(2).transpose(1,2))
    rope    = self.rope(height, width, context_len, device)
    text    = text_embedder(context, rope[:, video_len:])
    x       = cat(video, text)
    for layer in layers: x = layer(x, rope, mod[index:index+1])   # 可选 checkpoint/swap
    output  = final_norm/final_linear(head[index]) ...
```

- 每条样本单独走完整 42 层，mask 通过直接剔除无效文本 token 实现，不需要 attention mask。
- 与官方推理逐样本路径一致；显存占用约为单样本。
- 代价是 batch 内没有并行，且每个样本都重新跑 42 层权重读取/反量化。

### batched（真 batch 并行，变长文本）

```text
valid_parts[i] = encoder_hidden_states[i, mask[i]]
max_n = max(valid_lengths)
context = zero_pad_right(valid_parts, max_n)        # [B, max_n, 4096]
若存在 padding（长度不一致）:
    text_mask = bool[B,1,1,max_n]     # True=有效
    full_mask = bool[B,1,1,video_len+max_n]  # 图像全 True，文本按长度
video = video_embedder(...)                          # [B, video_len, 3072]
rope  = self.rope.forward_batch(height, width, valid_lengths, max_n, device)
text  = text_embedder(context, rope[:, video_len:], attn_mask=text_mask)
x = cat(video, text)
for layer in layers:
    x = layer(x, rope, mod, attn_mask=full_mask)
```

- `_RoPE.forward_batch` 为每条样本保留其**原始有效文本长度**作为图像 `f` 坐标，padding 位置由 mask 屏蔽，因此与 sequential 数学等价（测试覆盖变长文本、梯度检查点与 `fp32_residual` 下的等价性，CPU fp32 夹具 max diff 约 `2.4e-7`）。
- 所有样本长度相同时 `has_padding=False`，传入 `attn_mask=None`，直接走无 mask 快路径。
- `full_mask` 形状 `[B,1,1,L]`；`_Block`/`_TextBlock` 的 QK^T 前向在 SDPA 中接收该 bool mask（True 表示允许注意力）。
- `batched` + 变长 + `flash`（CUDA fp16/bf16 且 `_FLASH_ATTN_VARLEN_FUNC` 可用）时不构造 4D mask：text/full 分别构造 `cu_seqlens`（int32）、`max_seqlen` 与 `valid_indices`，注意力内部 `index_select` unpad 后调用 `flash_attn_varlen_func`，输出用非原地 `index_copy` 填回全序列画布，padding 位置梯度为 0；`_TextBlock`/`_TextProjection`/`_Block`/`_forward_block` 透传三个 varlen 参数，checkpoint 与激活卸载保持兼容。
- 约束：
  - `block swap + sequential + batch>1` 在模型 forward 开头抛 `ValueError`。
  - `block swap` 激活时 `skip_layers` 被强制清空（队列一致性）。
  - `xformers` 不支持任意 padding mask，见下节；`flash` 通过 varlen 支持变长样本。

## 4. 注意力后端

`configure_attention_backend(name)` 支持 `sdpa`、`cudnn`、`flash`、`xformers`；未知值抛 `ValueError`。未显式配置时训练入口默认请求 `cudnn`。

| 后端 | 实现 | 可用条件 | 无 mask 路径 | 有 padding mask 路径 |
|---|---|---|---|---|
| `sdpa` | `F.scaled_dot_product_attention` | 全平台 | SDPA | SDPA（传 `attn_mask`） |
| `cudnn` | `sdpa_kernel(SDPBackend.CUDNN_ATTENTION)` 内调用 SDPA | PyTorch 含 `CUDNN_ATTENTION`，仅 CUDA | cuDNN SDPA | cuDNN SDPA（支持 mask；L=2600 探测有限，初次调用有约 0.6s 预处理） |
| `flash` | 无 mask：`flash_attn_func`；变长：`flash_attn_varlen_func` | CUDA + 已安装 flash-attn（含 varlen）+ fp16/bf16 | flash-attn 快路径 | unpad 有效 token 走 varlen 再非原地填回，不回退 SDPA |
| `xformers` | `xformers.ops.memory_efficient_attention` | CUDA + 已安装 xformers | xformers 快路径 | 回退 SDPA，首次告警一次 |

实现细节：

- `_attention` 在无 mask 且提供 varlen 三元组时走 `_flash_varlen_attention`；无 mask 且无 varlen 时优先调用已加载的 xformers / flash 函数；否则进入 `_sdpa_attention`。未提供 varlen 时仍保持 5 参数 `_attention` 调用以兼容测试替身。
- `_sdpa_attention` 根据模块级 `_ATTENTION_BACKEND`：
  - `cudnn` 时包在 `sdpa_kernel(SDPBackend.CUDNN_ATTENTION)` 中，**包括带 mask 的路径**（修复了早先 masked 分支直接走裸 SDPA、绕过所选内核的问题）；
  - 当前为 `flash`/`xformers` 且传入了 mask 时，调用 `_warn_masked_backend_fallback(backend)` 后走 SDPA；告警集合 `_MASK_FALLBACK_WARNED` 按后端只警告一次。
- QKV 在送入注意力前统一 `.to(v.dtype)`（fp16/bf16/量化计算 dtype），返回值转回 `[B,L,dim]`。

### 启动期探测与回退（`moss_train_network.py`）

`lib/moss_support.py` 以真实头数/head_dim/训练 token 长度（`max_text_length` 与 `(resolution//16)^2 + max_text_length`）构造随机 QKV 探测并检查有限性：

- `verify_moss_sdpa` → `SDPBackend.EFFICIENT_ATTENTION`（mem-efficient）；CPU 直接返回 "cpu"（无 CUDA 内核探测）。
- `verify_moss_cudnn` → `SDPBackend.CUDNN_ATTENTION`；缺该枚举或探测失败抛 `RuntimeError`。
- `verify_moss_flash` → 惰性导入 `flash_attn_func` 与 `flash_attn_varlen_func`，仅 fp16/bf16 CUDA；逐长度探测普通前向，并用两条不等长样本（`[max(1, length//2), length]`）探测 varlen。缺失 varlen 或探测失败抛 `RuntimeError`，由入口走 `flash → cudnn → sdpa` 降级链。

入口选择逻辑：

```text
请求 cudnn:
  CPU → 改选 sdpa
  CUDA → 探测 cudnn；失败告警并回退 sdpa（打印实际 mem-efficient 后端）
请求 flash:
  非 CUDA → 改选 sdpa
  CUDA → 探测 flash；失败告警并尝试 cudnn；cudnn 再失败回退 sdpa
请求 sdpa:
  探测 mem-efficient 后端；失败由 verify 抛 RuntimeError（启动失败）
请求 xformers:
  仅配置，不额外探测（导入失败在 configure 阶段已抛 RuntimeError → 入口 catch 后回退 cudnn/sdpa）
```

- `configure_attention_backend` 显式请求不可用后端时抛 `RuntimeError`，不静默回退；回退由训练入口捕获并记录 `[WARN]` / `[INFO] 注意力后端: ...`。
- 历史性能口径（1024² 25 步端到端）：cudnn 8.1 vs mem-efficient SDPA 11.1 s/it；flash 稳态约 8.0→7.8 s/it 但 reserved 多约 180 MiB，故默认仍为 cudnn。
- varlen 实测（1024²/768² 跳过前 20 层普通 LoRA，flash，bs2×accum2，3 步冒烟）：1024² batched+flash varlen 13.1–13.2 s/it（旧 SDPA 回退 22.1–25.2），sequential+flash 11.3–11.4 s/it；768² batched+flash varlen 5.7–5.8 s/it，同批 sequential+flash 5.9 s/it。varlen 每层有 `index_select`/`index_copy` 拷贝开销，1024² batched 显存略增，仍略慢于 sequential。
- 探测本身会短暂分配约 50–110 MiB 显存后释放；显存守卫在探测前已按模型预算评估（探测不改变估算）。

## 5. 检查点、激活卸载与 swap 的交互

- `enable_gradient_checkpointing()` 仅设标志；forward 在 `self.training and self.gradient_checkpointing` 时对每个 block 使用 `checkpoint(layer, x, rope, modulation [, full_mask], use_reentrant=False)`，skip_layers 分支不包。
- `enable_activation_offload(enabled, pin_memory=True)` 时 checkpoint 外层使用 `activation_offload_context` 异步 pinned CPU 往返（大张量单槽 lookahead 预取，小张量留 GPU）；未开 checkpoint 时不生效（入口会告警）。
- 冻结且输入不要求梯度的 block 跳过 checkpoint 直接 no_grad 前向；冻结判定识别 LyCORIS 包装器内的可训练适配器。
- CUDA bf16/fp16 下 `configure_compiled_ops` 用 `torch.compile(dynamic=True)` 融合 `_situ`、RoPE `_rotate`、RMSNorm、AdaLN 调制与 gated residual add；gated add 保持 bf16 中间舍入，逐项失败回退 eager。
- block swap 的 `wait_for_block`/`submit_move_blocks` 在每层 forward 前后执行；swap 激活时 `skip_layers` 被清空；详见 03。
- `load_training_state_dict(state_dict, prefix="")` 严格 `strict=True` 加载整模权重（带可选前缀），不做静默丢键。

## 6. 测试覆盖（`tests/python/test_moss_mmdit.py`）

- 基础：输出形状/有限性、padding 文本等价、checkpoint 等价、weight dtype 识别、skip_layers 生效、swap 时忽略 skip_layers、非法输入/mask 报错、前缀加载校验。
- 检查点/卸载：激活卸载默认关、save_on_cpu 等价与前向/梯度比对。
- fp32_residual：主 block 与 text block 保持 fp32 残差、fp16 下文字注意力保持 fp16、反向有限。
- 前向模式：合法/非法模式、变长文本 batched vs sequential 等价、checkpoint + fp32_residual 等价、sequential + swap + batch>1 拒绝。
- flash varlen：索引布局（text/full stride 与 cu_seqlens）、padding 输出为 0 与 padding 梯度为 0、CUDA 下 batched varlen 与 sequential 数值等价且无回退告警、gradient checkpointing + fp32_residual 梯度等价。
- 注意力：cuDNN mask 路径使用 cuDNN 内核且数值接近 SDPA、flash/xformers masked 回退并告警一次、未知后端拒绝、xformers/cudnn/flash 与 SDPA 数值对照、flash 缺失后端报错。

另：`tests/python/test_moss_support.py` 覆盖 `verify_mem_efficient_sdpa` / `verify_cudnn_attention` / `verify_flash_attention` 的 CPU no-op、非法形状、CUDA 成功、varlen 缺失/失败报错与后端缺失失败路径；`test_moss_train_network.py` 覆盖前向模式自动升级。
