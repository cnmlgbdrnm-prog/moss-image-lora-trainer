# 09 Checkpoint、状态保存与精确续训

相关文件：`moss_train_network.py`（保存/恢复编排）、`lib/saver.py`（原子写入/随机状态/安全加载）、`lib/resume.py`（游标与布局契约）、`lib/moss_lora.py`（权重键/alpha/参数组校验）。

## 1. 产物与命名

保存在 `[training] output_dir`：

| 产物 | 命名 | 内容 |
|---|---|---|
| LoRA 权重 | `{output_name}_step{step}_epoch{epoch}.safetensors` | kohya 兼容 LoRA/LyCORIS 状态字典 + metadata（见 04） |
| 训练状态 sidecar | `{output_name}_step{step}_epoch{epoch}_state.pt` | 优化器/调度器/游标/布局/采样器/RNG |
| 最终权重 | `{output_name}_final.safetensors` | 训练结束、停止文件或信号中断后都会写 |
| 最终状态 | `{output_name}_final_state.pt` | 与 final 权重严格配对 |

- `_save_lora` 先写 `.tmp` 再 `os.replace`；失败清理临时文件。`.alpha` 强制 fp32，其余按 `save_precision` 转 bf16/fp16/fp32；metadata 值统一转字符串。
- `save_training_state` 用 `tempfile.mkstemp` 在目标目录写临时文件后 `os.replace`。
- `find_training_state_path(weights.safetensors)` 规则：去掉扩展名后加 `_state.pt`。因此 `_save_checkpoint_state` 的 `base_name` 必须不带 step/epoch 后缀（最终保存传 `include_step_epoch=False` 得到 `{base_name}_state.pt`，步数/轮次保存由 `include_step_epoch=True` 追加 `_stepN_epochM_state.pt`）。
- `_cleanup_old_checkpoints` 按 `save_last_n_steps` / `save_last_n_epochs` 清理同类旧 prefix 文件（见 `lib/anima_network_support.py`）。

## 2. 运行中保存点

- 步数频率：在一次同步优化更新之后，`_optimizer_eval_mode(optimizer)` 下保存权重，再保存状态；`resume_cursor = normalize_resume_cursor(ResumeCursor(epoch, batch_idx + 1), epoch_batch_count)`。
- epoch 频率：epoch 循环结束后保存，`resume_cursor = normalize_resume_cursor(ResumeCursor(epoch + 1, 0), epoch_batch_count)`。
- 状态保存包含 `sampler_state = active_sampler.state_dict()` 和 `epoch_batch_count = len(dataloader)`。
- 最终保存：`resume_cursor = normalize_resume_cursor(ResumeCursor(final_epoch, 0), epoch_batch_count)`，`include_step_epoch=False`。

## 3. sidecar schema v2

`save_training_state` 写入：

```python
{
  "schema_version": 2,
  "optimizer": optimizer.state_dict(),
  "scheduler": scheduler.state_dict(),
  "step": global_step,
  "epoch": display_epoch,
  "resume_cursor": {
      "next_epoch_index": ..., "next_batch_index": ...,
      "checkpoint_boundary": "optimizer",
  },
  "training_layout": {
      "batches_per_epoch": ..., "batch_size": ...,
      "gradient_accumulation_steps": ..., "num_processes": ...,
      "bucket_config": {"enabled": bool, "mode": str},
      "dataset_fingerprint": ..., "sampler_seed": ...,
  },
  "sampler_state": {...},
  "random_state": {
      "python": random.getstate(),
      "numpy": np.random.get_state() 或 None,
      "torch": torch.get_rng_state(),
      "cuda": torch.cuda.get_rng_state_all() 或 [],
  },
}
```

- `TrainingLayout` 字段在 `lib/resume.py` 中强类型校验（整数非 bool 且 >=1、非空字符串、dict 深拷贝等）；`dataset_fingerprint` 来自 `ImageCaptionDataset.resume_fingerprint`（来源 id + 相对路径 + 分桶尺寸的哈希），数据集内容/顺序/分桶变化会被检测出来。
- `ResumeCursor.checkpoint_boundary` 必须是 `"optimizer"`；只允许从优化器步边界恢复完整优化器状态，不允许恢复半截累积梯度。
- `load_training_state` 使用 `torch.load(..., map_location="cpu", weights_only=True)`；`allow_numpy_globals()` 只为 `random_state.numpy` 放行 numpy ndarray/dtype/`_reconstruct` 的安全全局，拒绝任意 pickle 对象。
- 旧格式（无 `schema_version`）走 `_resolve_legacy_cursor`：由 `step`、`epoch`、`batches_per_epoch`、`grad_accum` 推导位置，但要求每轮批数固定（bucket rollover 不允许）、final checkpoint 且 grad_accum>1 拒绝；并打印 `LEGACY_RESUME_WARNING`（采样顺序可能与中断前不同）。`random_state` 旧格式只要求 python/torch。

## 4. 恢复流程（`train()` 中 `resume_path` 分支）

### 4.1 两种模式

| 命令行 | 行为 |
|---|---|
| `--resume path/to/weights.safetensors` | **完整续训**：加载 LoRA 权重 + 校验键/alpha/形状 + 加载 sidecar（优化器、调度器、游标、采样器、RNG） |
| `--resume path/to/weights.safetensors:weights` | **仅加载权重**：只加载 LoRA 权重，跳过 optimizer/scheduler/游标/RNG；之后从 step 0 重新开始（脚本打印 `[INFO] 仅加载权重模式...`） |

- 不支持在一条命令里既改权重形状又完整续训；任何不安全状态通过 `_fail_unsafe_resume` 打印 `[ERROR] Unsafe resume blocked: ...` 并 `sys.exit(1)`，不静默继续。

### 4.2 权重恢复

1. 文件不存在 → 拒绝；`_load_checkpoint_weights` 返回 None → 拒绝。
2. 完整续训且后端为 PEFT 时先调用 `network.validate_full_resume(checkpoint)`：
   - 按当前模块集合计算期望键（新格式 `lora_down.weight/lora_up.weight`；若某模块标准键完全缺失才接受历史 `_lora_down.weight/_lora_up.weight` 旧格式，避免半新半旧混用）；
   - 每个模块必须带有效单元素 `.alpha` tensor，且数值与当前层配置的 alpha（经 fp32 转换后的精确值）一致；
   - state_dict 中所有 `lora_unet_` 前缀键集合必须与期望集合完全相等（缺少=解锁了锁层/改变 rank；多余=锁定层在检查点中存在）；
   - 全部校验通过后才复制权重。
3. `network.load_lora_weights(checkpoint)`：
   - 先检查所有目标张量形状，全部通过后再复制；`lora_up` 除以 `multiplier`（默认调用处为 1.0）。
   - 仅加载权重模式同样先做形状检查；因此改变逐层 rank/全局 rank 时两种模式都会明确报错（包括 rank=1 的广播情形）。
   - LyCORIS 后端不支持 `multiplier != 1.0`，DyLoRA 走专用拆分加载。

### 4.3 状态恢复顺序

完整续训在权重加载后：

1. `find_training_state_path` 找不到 → 拒绝；`load_training_state` 失败 → 拒绝。
2. **PagedAdamW8bit 旧量化状态**：`paged_optimizer_state_requires_reset(saved_optimizer_state)` 为真时打印 `[WARN]`，只保留 LoRA/step/epoch，跳过 `optimizer.load_state_dict`（优化器动量重置）。
3. 否则：
   - `assert_resume_group_names(optimizer, saved_optimizer_state)` 比对 `param_groups[].group_name` 序列（分层倍率组语义）；不一致拒绝。
   - `optimizer.load_state_dict(...)`；`ValueError/RuntimeError/KeyError` → 拒绝。
   - `repair_bnb_second_moment(optimizer)` 修复二阶矩零码，打印数量。
4. `global_step = train_state["step"]`。
5. `resolve_resume_cursor(...)`：
   - schema v2：校验游标结构、`training_layout` 逐字段与当前布局一致、`sampler_state` 非空；返回 `legacy=False`。
   - 旧格式：受限推导 + 警告。
6. 非 legacy 时：`active_sampler.load_state_dict(train_state["sampler_state"])`；若 `cursor.next_batch_index > len(dataloader)` 拒绝。
7. `scheduler.load_state_dict(train_state["scheduler"])`（失败拒绝）。
8. `sync_resume_lr(optimizer, scheduler, default_lr, network.lr_ratios(), saved_optimizer_state)`：
   - 验证当前 optimizer 组名与 `lr_ratios` 键集合完全一致（缺失/未知都拒绝）。
   - 对 `LambdaLR` 族：`target_lrs = default_lr * ratio`，用已恢复的 `last_epoch` 计算当前 lr（不推进调度），更新 `base_lrs`、组 `initial_lr/lr`，保留预热/余弦等进度；修改基准学习率后仍按当前步倍率。
   - 对 `ReduceLROnPlateau`：读取检查点各组的 `initial_lr` 作为旧基准，`factor = target / initial_lr`，同比例缩放当前 lr 与 `min_lrs` 并更新 `initial_lr`；旧 Plateau 检查点缺 `initial_lr` 时保留已恢复的 lr/下限并告警（需仅加载权重模式才能变更基准）。
   - 其他 scheduler 类型拒绝恢复。
9. `restore_training_random_state(train_state)`：恢复 Python/NumPy/Torch/CUDA RNG（schema v2 要求全部字段存在且类型正确；CUDA 可用时设备状态数量必须匹配）。
10. 打印 `[INFO] Resume: epoch=..., batch_offset=..., step=...`。

### 4.4 训练循环如何跳过已完成位置

```text
start_epoch = decision.cursor.next_epoch_index
resume_batch_offset = decision.cursor.next_batch_index
for epoch in range(start_epoch, max_epochs):
    dataloader.set_epoch(epoch)
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx < resume_batch_offset: continue
        if global_step >= total_steps: stop_requested = True; break
        ...
```

- `batches_per_epoch`、`batch_size`、`grad_accum`、`num_processes`、`bucket_config`、`dataset_fingerprint`、`sampler_seed` 任一变化在 schema v2 下被 `validate_training_layout` 拒绝（字段名一次全部报告）。
- `bucket rollover` 模式每轮批数可不同，所以 sidecar 还带 `epoch_batch_count` 用于保存侧校验，恢复侧用 `len(dataloader)` 校验 `next_batch_index` 上界。
- 同梯度累积组内任一 micro-batch 非有限的整组丢弃逻辑依赖 resume 在优化器步边界保存（见 01）。

## 5. 需要安全拒绝的典型场景

| 场景 | 结果 |
|---|---|
| checkpoint 缺少对应 `_state.pt` 且不是 `:weights` 模式 | 拒绝（`missing sidecar training state`） |
| 检查点 LoRA 键与当前锁定/解锁层不匹配 | 拒绝（`checkpoint LoRA 键与当前分层配置不匹配`） |
| 完整续训修改了逐层 alpha（或缺少 alpha） | 拒绝（`validate_full_resume`） |
| 修改了逐层 rank 或全局 rank 导致形状不同 | 两种模式都拒绝（形状校验） |
| 修改了分层倍率导致 `param_groups.group_name` 序列不同 | 拒绝（`assert_resume_group_names` / `sync_resume_lr`） |
| 改变 `batch_size`/`grad_accum`/分桶配置/数据集/seed 后完整续训 | 拒绝（layout mismatch） |
| 旧 PagedAdamW8bit 量化动量状态 | 警告并重置优化器动量，保留权重/步数/轮次 |
| 旧版 Plateau 检查点无 `initial_lr` | 保留恢复 lr/下限并警告 |
| `--cache-only` 同时带 `--resume` | `ValueError` |
| state sidecar 是恶意 pickle | `weights_only=True` 拒绝（除 numpy 安全全局） |

## 6. 测试覆盖

- `tests/python/test_moss_lora.py`：完整续训键集合/alpha 校验、标准与历史键等价、不完整标准键不混用旧键、形状不匹配（含 rank=1 广播）在复制前拒绝、参数组名不匹配、`sync_resume_lr` 调度进度与基准 lr 变化、Plateau 旧基准、训练入口恢复后首步与不中断一致、Prodigy 预检与 rank 变更拒绝。
- `tests/python/test_moss_train_network.py`：保存 LoRA 成功/失败无残留、metadata、state 命名与 final 配对、端到端两步训练写出 checkpoint 与 final sidecar、resume 不重放 step 1、resume 后应用新 lr、拒绝改变分层组名/解锁层、每次更新及 resume 后二阶矩修复、非有限守卫、停止文件在步边界停止仍保存 final。
- `lib/resume.py` 的行为通过训练入口与 `lib/saver.py` 测试间接覆盖；旧 schema/游标校验在训练入口恢复路径被拒绝。
