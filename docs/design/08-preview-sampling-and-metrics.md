# 08 预览采样与指标日志

相关文件：`data/training-scripts/lib/moss_sampling.py`、`lib/metrics.py`、`lib/config.py`、`moss_train_network.py`（`_sample_now`、训练循环日志）。

## 1. 预览采样

### 1.1 何时采样

训练入口读取 `[training]`：

| 键 | 默认 | 说明 |
|---|---|---|
| `sample_prompts` | 空列表 | 每行一个提示词，启动时解析并入文本缓存 |
| `sample_width` / `sample_height` | `max(训练分辨率)` 对齐 16 | 行内 `--w/--h` 可覆盖 |
| `sample_steps` | `20` | 行内 `--s` 或运行时覆盖 |
| `sample_cfg`（或 `sample_cfg_scale`） | `3.0` | CFG 强度；行内 `--g/--l` 或运行时覆盖 |
| `sample_seed` | `42` | 行内 `--d` 或运行时覆盖；`-1` 表示每次采样随机 |
| `sample_every_n_steps` | `0` | 优化步频率，0 关闭 |
| `sample_every_n_epochs` | `0` | epoch 频率，0 关闭 |
| `sample_negative_prompt` | 空字符串 | 默认负向提示词（也会缓存） |
| `sample_uncond_skip_layers` | `(22,)` | 负分支跳过的 block 索引；显式配置可覆盖 |

触发时序：

- 每步同步更新后：若 `step_sample_frequency > 0 and global_step % step_sample_frequency == 0` 调用 `_sample_now(global_step, epoch+1)`。
- 每个 epoch 结束：若 `(epoch+1) % epoch_sample_frequency == 0` 调用。
- 两者都在 `speed_tracker.exclude_time()` 中，不计入训练速度。

### 1.2 训练中实时配置（`sample_runtime.json`）

`load_sample_runtime_config(output_dir)` 读取 `<output_dir>/sample_runtime.json`，按 mtime 缓存，每步只做一次 stat；缺失或损坏返回 `None`。MOSS 支持的生效范围：

- 每 batch 读取：`sample_every_n_steps`、`sample_every_n_epochs`（`_runtime_int`，非法/负数回退启动值）。
- 采样前读取：`sample_steps`（>=1）、`seed`（>=-1）、`sample_guidance_scale`（有限且 >=0）；非法回退启动值。
- 行内 `--w/--h/--s/--d/--g/--n` 优先级高于运行时/启动默认值。
- 不实时生效的字段（`_warn_runtime_unsupported` 只告警一次）：
  - `sample_prompts` 与启动时不同 → 提示词需要文本编码器重新编码，需下次训练前修改；
  - `sample_sampler` 存在 → MOSS 固定 Euler 时间表，忽略；
  - `sample_lora_strength` 存在 → MOSS 始终使用当前训练中的 LoRA（强度 1.0），忽略。

### 1.3 提示词解析（`parse_moss_sample_prompt(s)`）

kohya 风格逐行解析：

- 去除首尾空白；空行与 `#` 开头跳过。
- 选项通过 `" --"` 分割；支持：
  - `--w` / `--h`：必须为 16 的正倍数，否则告警并忽略该项。
  - `--s`：正整数步数。
  - `--d`：整数种子。
  - `--g` / `--l`：非负有限浮点 CFG。
  - `--n`：负向提示词（取该选项后剩余文本）。
- 非法值只打印 `[WARN] 采样提示词第 N 行 ... 已忽略`，不影响其他选项或训练启动。
- 以选项开头但无提示词文本的行告警并跳过。
- 其他选项名（如 `--ss`、`--fs`）由 `parse_moss_sample_prompts` 汇总打印一次“不支持，已忽略”。
- 返回 `MossSamplePrompt(prompt, width, height, steps, seed, guidance_scale, negative_prompt)`，None 表示沿用默认。

训练入口在预缓存文本时会把所有 `sample_prompts` 的文本、行内 `--n` 负向文本、全局 `sample_negative_prompt` 与 `""` 一起编码，因此采样阶段不再需要文本编码器。

### 1.4 时间表（`MOSSImageScheduler`）

继承 `FlowMatchEulerDiscreteScheduler`，实现官方 V2“最近训练网格吸附”：

```text
grid(count, shift): values = linspace(1, shift/(1000+shift-1), count)
                    sigma = shift * values / (1 + (shift-1)*values)
inference grid = grid(num_inference_steps, shift=5.0)
training grid  = grid(num_train_timesteps=1000, training_shift=1.0).flip(0)
每个推理 sigma 在 training grid 中找最近点（等距取 lower），吸附后 unique_consecutive
super().set_timesteps(sigmas=...) 且 self._shift = 1.0（避免二次 shift）
```

- 默认 `num_train_timesteps=1000, shift=5.0, training_shift=1.0`。
- 吸附后步数可能少于请求步数（连续采样点落到同一训练网格点会被去重），这是官方语义。

### 1.5 采样算法（`sample_moss`）

```text
输入：model, vae, positive_embeds/mask, [negative_embeds/mask],
      width, height, steps, guidance_scale, seed, device, dtype,
      uncond_skip_layers, should_stop
校验：分辨率正且为 16 倍数；steps>=1；guidance 有限且>=0；
      positive_mask 形状 [B,S]；启用 CFG 时 negative_mask 必填；
      skip_layers 均为 [0, depth) 整数
latents = randn([B,128,H/16,W/16], generator seeded(seed), dtype=float32)
模型进入 eval，torch.no_grad()：
  for timestep in scheduler.timesteps:
      if should_stop(): raise SamplingInterrupted
      pred = model(latents, timestep, positive, positive_mask).sample.float()
      if do_cfg (guidance_scale != 1.0 且提供 negative):
          uncond = model(latents, timestep, negative, negative_mask,
                         skip_layers=uncond_skip_layers).sample.float()
          pred = uncond + guidance_scale * (pred - uncond)
      latents = scheduler.step(pred, timestep, latents)[0]   # Euler
  vae.to(device)
  pixels = decode_dit_latents_to_pixels(vae, latents)        # 反 BN + unpatch + VAE decode
  clamp(-1,1) → uint8 0..255 → PIL Images
finally:
  vae.to("cpu")；若模型原为 training 则恢复 train()；gc.collect()；CUDA 可用时 empty_cache()
```

- 去噪期间 latent 保持 fp32；模型输出转 float 后做 CFG 合成，避免低精度 CFG 误差。
- `uncond_skip_layers` 只作用于负分支；正分支永远跑满 42 层。若模型开启 block swap，`MOSSImageTransformer.forward` 会强制清空 `skip_layers`（队列一致性，见 03）。
- `should_stop` 在采样开始前与每个去噪步检查；返回 True 抛 `SamplingInterrupted`，不解码、不保存半成品。训练入口捕获后打印 `[INFO] 采样已按停止请求中断，未保存本次预览`，并在 finally 中切回 block swap 训练模式、恢复模型原始 train/eval 状态、VAE 回 CPU。
- 训练入口在采样前把 DiT 设为 eval；若 `block_swap_active` 则 `switch_block_swap_for_inference`，结束后 `switch_block_swap_for_training`。
- 种子：若启动/运行时 `seed < 0`，每个提示词用 `random.randint(0, 2**32-1)`；否则 `seed + prompt_index`。

输出文件：

```text
<output_dir>/samples/{output_name}_step{step:06d}_epoch{epoch:03d}_{prompt_index:02d}_{image_index}.png
```

### 1.6 边界与注意

- 采样提示词文本无法在训练中修改（文本编码器已释放并写缓存）。
- 采样会短暂占用 VAE 显存；训练入口在 finally 中把 VAE 放回 CPU 并清缓存，但采样期间的峰值显存仍会叠加到当前步（每步显存监控在 micro-batch 前 reset、更新后读取，采样发生在监控读取之后）。
- 不要同时让桌面应用占用大量显存；采样期间 OOM 会传播到训练入口的异常处理。

## 2. 日志与指标

### 2.1 训练指标行（`lib/metrics.log_metrics`）

每个同步优化步输出一行，必须匹配 Electron 解析正则：

```text
step {step}/{total_steps}, epoch {epoch}/{total_epochs}, loss: {loss:.6f}, lr: {lr:.2e}, grad_norm: {grad_norm:.4f}, speed: {speed}, dit_loss: {loss:.6f}
```

- 有分层参数组时 `lr` 位置输出 `lr[blocks=1.00e-04, blk_3=5.00e-05, ...]`（`collect_optimizer_lr_groups` 按 `param_groups` 顺序，优先 `group_name`，否则 `group_N`；支持 `get_learning_rates()` 的特殊优化器）。
- `speed` 格式：`0 < speed < 1` 输出 `{1/speed:.1f}s/it`，否则 `{speed:.2f}it/s`。
- Muon 优化器额外输出 `eff_lr`、`eff_lr_min`、`eff_lr_max`：按参数量加权平均的 Muon 实际逐步 LR（公式与 pytorch_optimizer 的 `get_adjusted_lr` 一致：默认为 `0.2 * sqrt(max(out,in))` 倍；`use_adjusted_lr=True` 时为 `sqrt(max(1,out/in))` 倍；只统计 `use_muon=True` 的 2D+ 参数）。
- `MetricsLogHandler` 是给 kohya 适配脚本用的日志劫持器，把上游日志转成同格式写 stdout、原文写 stderr。

### 2.2 速度口径（`SpeedTracker`）

- 窗口 `window=20`，记录每个优化步的 `time.monotonic()`；`tick()` 返回 `(N-1)/(last-first)`。
- `exclude_time()` 上下文把区间耗时从历史时间戳中整体扣除（等价于历史时刻顺延），且保留历史窗口与恢复后的真实训练耗时，避免一次长采样导致后续 20 步虚报变慢；嵌套时只计一次。
- 训练循环包裹了 checkpoint 保存、旧 checkpoint 清理、预览采样。任务总耗时（外部计时）仍包含这些操作。

### 2.3 其他固定日志

| 前缀/格式 | 位置 | 含义 |
|---|---|---|
| `[INFO] MOSS DiT 已加载: NF4 N 层, 共 K 键, ...` | `moss_nf4.py` | NF4 加载摘要 |
| `[INFO] MOSS {backend} {algo}: M 个模块, rank=..., alpha=..., 可训练参数=...` | `moss_lora.py` | LoRA 注入摘要 |
| `[INFO] 显存预算: 总量 ..., 空闲 ...；resolution=...` | 入口 | 守卫选定配置与估算峰值 |
| `[WARN] 已按显存预算降级训练配置` | 入口 | 守卫发生降级 |
| `[INFO] MOSS 前向模式: sequential|batched` | 入口 | 前向模式 |
| `[INFO] MOSS 残差精度 ({mixed_precision}): fp32_residual...` | 入口 | 残差修复开启 |
| `[INFO] 注意力后端: ...` | 入口 | 实际生效后端 |
| `[INFO] step N/M, epoch ...` | `metrics.py` | 指标行 |
| `[INFO] step {n} 显存: allocated 峰值..., reserved 峰值..., 设备空闲...` | 入口 | 前 3 步及每 10 步 |
| `[INFO] Epoch E/T 完成, 平均 loss: ...` | 入口 | epoch 结束（不把跳过步计入平均） |
| `[WARN] loss 非有限...` / `[WARN] 梯度非有限...` | 入口 | 非有限守卫，含样本文件名（最多 4 个，其余 `...(+N)`） |
| `[MOSS sigma] ...` | `moss_sigma_schedule.py` | 每 `max(50,total_steps//10)` 步与 epoch 结束 |
| `[MOSS residual] ...`（3 行） | `moss_residual_telemetry.py` | 采样间隔步 |
| `[WARN] 注意力后端 ... 不支持变长 padding mask...` | `moss_mmdit.py` | flash/xformers masked 回退，每后端一次 |

- 日志行含 `step` 数字的告警可能被 Electron 进度解析器误识别为训练进度，因此非有限告警特意写成“全局第 N 次更新”而不写 `step N`（实现注释中的约定）。
- `log_metrics` 的 `loss` 是加权后的当前 micro-batch loss 标量；`dit_loss` 同步输出同值（与 Electron 解析字段兼容）。`grad_norm` 在跳过更新时按 0 记录。

## 3. 测试覆盖

- `tests/python/test_moss_sampling.py`：scheduler 单调/吸附、零速度模型保持噪声并出图、CFG 缺负向 mask 报错、非法分辨率/跳层报错、`should_stop` 开始时/中途/未触发三路径（不 decode 半成品）、提示词解析注释/覆盖/别名/非法忽略/空提示词/不支持选项汇总告警。
- `tests/python/test_moss_train_network.py`：采样行内覆盖传到 sampler、运行时 `sample_runtime.json` 更新频率与参数、不支持字段单次告警、`resolve_sample_seed`、速度排除与日志相关 helper。
