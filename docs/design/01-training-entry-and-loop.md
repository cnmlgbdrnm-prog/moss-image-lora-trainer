# 01 训练入口与主循环

实现入口：`data/training-scripts/moss_train_network.py`（`main` / `train`），配置解析在 `lib/config.py`，预检与 flow batch 在 `lib/moss_support.py`。

## 1. CLI 与生命周期

```text
main()
  ├─ 注册 SIGINT/SIGTERM：第一次请求置 _interrupted，第二次强制退出
  ├─ 清理配置目录下的 .stop_training 残留文件
  ├─ load_config(--config)
  ├─ --preflight   → 打印 moss_preflight_diagnostics，返回 0/1
  └─ train(config, --resume, cache_only=--cache-only, cache_target=--cache-target)
        ├─ 预检失败直接 sys.exit(1)
        ├─ 显存守卫（加载权重前）
        ├─ Accelerator / VAE / 数据集 / 缓存目录
        ├─ 文本预缓存（需要时）→ 释放文本编码器
        ├─ latent 预缓存（需要时）→ VAE 回 CPU
        ├─ --cache-only 到此返回
        ├─ 分层规格解析（在模型加载前）
        ├─ 加载 DiT → 注入 LoRA → 配置残差/前向/注意力/swap/检查点/激活卸载
        ├─ 优化器/调度器/DataLoader/训练布局
        ├─ 可选 resume
        └─ 训练循环 → 最终保存
```

`--resume PATH` 支持 `PATH:weights` 后缀表示仅加载权重（跳过优化器/调度器/游标恢复）。`--cache-only` 不能与 `--resume` 同时使用。

## 2. 配置段与关键键

TOML 顶层按段读取：`[model]`、`[dataset]`、`[training]`、`[network]`、`[optimizer]`、`[lr_scheduler]`。未知键不报错，缺失键走默认值。

### `[model]`

| 键 | 默认 | 说明 |
|---|---|---|
| `moss_dit_path` | 必填 | MOSS DiT 目录（含 `config.json` 与 safetensors） |
| `moss_text_encoder` | 必填 | Qwen3.5-9B 目录 |
| `moss_tokenizer` | 空 | 为空时在 TE 目录及其 `tokenizer/` 子目录寻找 |
| `moss_vae` | 必填 | `AutoencoderKLFlux2` 目录 |
| `moss_quant` | `nf4` | `nf4` 或 `bf16`；其余预检报错 |
| `moss_text_encoder_quant` | `nf4` | `nf4` 或 `none` |
| `moss_text_cache_dir` | `<output_dir>/moss_text_cache` | 文本缓存目录 |
| `moss_latent_cache_dir` | `<output_dir>/moss_latent_cache` | latent 缓存目录 |

### `[dataset]`

| 键 | 默认 | 说明 |
|---|---|---|
| `train_data_dir` | 空 | 单目录模式；或使用 `dataset_manifest` 多源 |
| `dataset_manifest` | 空 | 多源 manifest 路径（也可写在 `[training]`） |
| `resolution` | `[512, 512]` | `[w,h]` 或单值；必须为 16 的倍数 |
| `batch_size` | `1` | 可被显存守卫降到 1 |
| `gradient_accumulation_steps` | `1` | 实际从 `[training]` 读取 |
| `enable_bucket` | `true` | 开启后使用 `BucketBatchSampler` |
| `min_bucket_reso` / `max_bucket_reso` | `256` / `768` | 分桶范围 |
| `bucket_reso_steps` | `16` | 分桶步长 |
| `bucket_batch_mode` | `fixed` | `fixed`/`rollover`/`discard`；非法且启用桶时回退 `discard` |
| `flip_aug` | `false` | 训练期对缓存 latent 做真实 2×2 patch 镜像 |
| `random_crop` | `false` | MOSS 必须关闭，否则入口报错（缓存只保存一次裁剪） |
| `shuffle_caption` | `false` | MOSS 必须关闭，否则入口报错（否则每个排列都要重新编码） |
| `caption_extension` | `.txt` | sidecar caption 扩展名 |
| `keep_tokens`、`caption_dropout_rate`、`trigger_word` | `0`、`0`、空 | 与数据集共享语义 |
| `repeats` | `1` | 样本重复次数 |
| `sampler_seed` | `42` | 采样顺序种子 |

### `[training]`

| 键 | 默认 | 说明 |
|---|---|---|
| `output_dir` / `output_name` | `output` / `moss_lora` | 输出目录与文件名前缀 |
| `max_train_steps` / `max_train_epochs` | `0` / `0` | 两者都非正时 `resolve_max_epochs` 给默认 10 epoch；只给 steps 时按批数展开 |
| `mixed_precision` | `bf16` | `bf16`/`fp16`/`fp32`/`no`；`fp8` 打印告警后归一为 `bf16` |
| `gradient_checkpointing` | `true` | 主 block checkpoint |
| `moss_activation_offload` | 随 checkpoint 开启 | 激活卸载管理器异步 pinned CPU 往返，大张量单槽 lookahead 预取、小张量留 GPU；未开 checkpoint 时告警并忽略 |
| `moss_attention_backend` | `cudnn` | `sdpa`/`cudnn`/`flash`/`xformers`，见 05 |
| `moss_forward_mode` | `sequential` | `sequential`/`batched`；swap+batch>1 自动升级 batched，见 05 |
| `loss_type` / `huber_*` | `l2` | 与共享 `conditional_loss` 语义一致 |
| `weighting_scheme` | `uniform` | 传入 `compute_loss_weighting`（sigma 为 `[0,1]` 尺度） |
| `max_grad_norm` | `1.0` | `>0` 时每次同步更新裁剪 |
| `moss_empty_cache_interval` | `50` | 每 N 个优化步 `torch.cuda.empty_cache()`（非法值回退 50，下限 1）；`gc.collect()` 固定每 50 步 |
| `save_every_n_steps` / `save_every_n_epochs` | `0` / `0` | 触发权重 + 状态 sidecar 保存 |
| `save_last_n_steps` / `save_last_n_epochs` | `0` / `0` | 按名称前缀清理旧 checkpoint |
| `save_precision` | `bf16` | 导出权重精度；`.alpha` 恒为 fp32 |
| `moss_sigma_schedule` 等 5 键 | `native` 等 | 见 06（`moss_clean_end_cycle_epochs` 默认 2，0 回旧单次曲线） |
| `moss_fp32_residual_in_bf16`、`moss_residual_telemetry_interval` | `false`、`50` | 见 07 |
| `max_text_length` | `512` | 文本截断与缓存指纹输入；必须为正 |
| `moss_enable_thinking` | `true` | 写入 Qwen chat template 与文本缓存指纹 |
| `sample_*` | 见 08 | 预览提示词、频率、步数、CFG、种子等 |
| `vram_guard_enabled` / `vram_target_mib` / `vram_redline_mib` / `vram_start_free_mib` | `true` / 自动 / 自动 / 自动 | 显存守卫覆盖项，见 03 |

### `[network]`

| 键 | 默认 | 说明 |
|---|---|---|
| `rank`（或 `network_dim`） | `8` | LoRA rank；守卫可降级 |
| `alpha`（或 `network_alpha`） | 等于 rank | LoRA alpha；降 rank 时按同比例缩放 |
| `dropout` | `0.0` | 适配器 dropout |
| `multiplier` | `1.0` | 全局倍率，导出元数据不记录它（写入权重缩放） |
| `network_args` | 空 | 列表或可解析结构，见 04 |

### `[optimizer]` / `[lr_scheduler]`

`create_optimizer` 支持 `adamw`、`adamw8bit`、`pagedadamw8bit`、`lion`、`lion8bit`、`pagedlion8bit`、`adafactor`、`adamw4bit`、`muon`（CUDA 上优先 `BatchedMuon`）、`came`、`prodigy`、`dadapt*` 等，失败时有回退或直接报错策略（见 04）。`create_scheduler` 支持 constant/linear/polynomial/cosine 系列/one_cycle/inverse_sqrt/WSD/piecewise_constant/plateau。

## 3. 预检（`moss_preflight_diagnostics`）

不加载任何权重，检查：

- `prodigy` / `dadapt*` 不允许不同分层学习率（含根组倍率 1 参与比较）。
- `moss_dit_path`、`moss_text_encoder`、`moss_vae` 目录存在且含 `config.json`（TE/VAE 也要求 `config.json`）；tokenizer 可解析。
- `moss_quant ∈ {nf4, bf16}`、`moss_text_encoder_quant ∈ {nf4, none}`；BF16 给 8 GiB 不可用告警。
- `moss_blocks_to_swap` 合法整数且 `0..40`；`>0` 只允许 NF4。
- 分辨率每维为 16 的倍数；长边 >768 给告警（历史 8 GiB 建议）。
- rank 为正整数。
- 分层规格解析错误直接列为 `[ERROR]`。

`--preflight` 或 `train()` 开头有 `[ERROR]` 即退出码 1。

## 4. 训练前顺序（重要）

除预检外，顺序本身有语义：

1. **显存守卫在加载任何权重之前**执行（03）。
2. **文本编码器只在文本预缓存阶段驻留**，结束后 `release_text_encoder` 释放；训练/采样只读缓存。
3. **VAE 预缓存后回 CPU**；采样时临时上卡，结束回 CPU。
4. **分层规格（包括 LyCORIS + rank/alpha 覆盖的拒绝）在加载 DiT 之前解析**，避免配置错误时先付出 5B 模型加载代价。
5. **DiT 加载后立即冻结**（`requires_grad_(False)`），再扫描目标并注入网络；LoRA 主权重随后转为 fp32（混合精度下）。
6. `configure_fp16_fix`、`configure_forward_mode`、`configure_attention_backend`、`configure_compiled_ops` 在模型加载与 LoRA 注入之后、优化器之前设置全局数值路径；CUDA bf16/fp16 下 LoRA 分支默认启用 autocast + 关闭 PEFT 冗余输入 dtype cast，局部算子融合失败时逐项回退 eager。
7. 注意力后端启动期用真实训练形状探测；flash 不可用回退 cudnn，再不可用回退 sdpa；cudnn 不可用回退 sdpa（05）。
8. block swap 开启时：先 `enable_block_swap` → `move_to_device_except_swap_blocks` → `prepare_block_swap_before_forward`；`accelerator.prepare(dit, device_placement=[False])` 与 `accelerator.prepare(network, ..., device_placement=_network_device_placement(blocks_to_swap))` 防止把 swap 权重搬回 GPU；最后 `_assert_swap_blocks_on_cpu` 断言最后一个 block 的非 LoRA 权重仍在 CPU。
9. `activate_training_mode(network)` 把网络设为 train（加载器默认 eval，而梯度检查点只在 `self.training` 生效）。

## 5. Flow-matching 批构造与 Loss

`sample_moss_sigmas(bsz, device, clean_end_share=target)` 得到 `σ`；`build_moss_flow_batch` 返回：

```text
noisy     = (1 - σ) * latents + σ * noise       # [B,128,h,w]
target    = noise - latents
timesteps = 1000 * σ                            # float32，[B]
```

模型输出 `pred` 后：

```python
loss = conditional_loss(pred.float(), target.float(), loss_type, "none", huber_c_t)
loss = loss.mean(dim=range(1, ndim))   # 逐样本标量
unweighted_loss = loss                 # 供 Clean-end 分桶与遥测统计
weighting = compute_loss_weighting(weighting_scheme, sigmas)
loss = (loss * weighting).mean()
sigma_tracker.record(sigmas, unweighted_loss)
```

注意：传给 `Accelerate.backward` 的 loss 未乘梯度累积步数，缩放由 Accelerate 负责一次；同一梯度累积组的所有 micro-batch 使用同一个 Clean-end 目标（`last_schedule_step` 缓存）。

## 6. 非有限与梯度守卫

状态变量：`non_finite_streak`（连续非有限更新次数）、`non_finite_group`（当前累积组任一样本非有限）。

- **loss 非有限**：不调用 `backward`（避免把 NaN 写进 `.grad`；fp16 下也避免 GradScaler 无意义降 scale），置 `non_finite_group=True`，打印 `[WARN] loss 非有限...样本: 文件名列表`。同组只计一次连续次数。
- **同步步（`accelerator.sync_gradients`）**：
  - 若组内有非有限 loss，跳过整组更新，梯度范数按 0 记录。
  - 否则若有 GradScaler，先 `unscale_gradients()` 再统计可训练参数 L2 范数（日志口径与 bf16 一致）。
  - `grad_norm` 非有限：跳过更新，计入连续次数；有 GradScaler 时仍调用 `optimizer.step()` 让其识别 inf/nan 并降低 scale。
  - 有限且组内干净：清零连续计数，`max_grad_norm > 0` 时裁剪，随后 `optimizer.step()`、`repair_bnb_second_moment(optimizer)`、`step_scheduler(scheduler, loss)`。
  - fp16 下非有限 loss 不 backward，因此前向 NaN 不能靠 GradScaler 恢复；只能计数到上限退出。
- 连续 `NON_FINITE_UPDATE_LIMIT = 10` 次非有限更新抛 `FloatingPointError` 终止。成功更新清零计数。
- 跳过的步不进入 epoch 平均 loss。

## 7. 停止、信号与日志节奏

- 信号：第一次 SIGINT/SIGTERM 只置 `_interrupted`，当前步结束后保存；第二次直接退出。
- 停止文件：配置文件同目录的 `.stop_training`；每个同步步末尾 `_check_stop_file()`，采样每个去噪步 `_stop_requested()` 也会检查。停止后仍执行最终保存并清理停止文件。
- 每步输出一次 `lib.metrics.log_metrics`（见 08）；每 `max(50, total_steps // 10)` 步及每个 epoch 结束输出 `[MOSS sigma]`；前 3 步及每 10 步输出显存摘要；每 50 步 `gc.collect()`，每 `moss_empty_cache_interval` 步清 allocator 缓存。
- 保存、采样、旧 checkpoint 清理被 `SpeedTracker.exclude_time()` 包裹，不计入速度，但总耗时仍包含。

## 8. 保存与最终输出

- 步数/轮次频率保存：先 `_save_lora` 写 `{name}_step{step}_epoch{epoch}.safetensors`，再 `_save_checkpoint_state` 写同名 `_state.pt`。
- 训练结束/中断后：无论是否耗尽 steps/epochs，均写 `{name}_final.safetensors` + `{name}_final_state.pt`（`final_epoch = 最后进入的 epoch + 1`）。
- 保存权重时关闭 optimizer eval 之外的梯度图影响（`_optimizer_eval_mode`）；safetensors 元数据见 04；精确续训细节见 09。
