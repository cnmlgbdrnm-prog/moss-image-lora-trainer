# 03 显存守卫、NF4 加载与 Block Swap

相关文件：`lib/moss_nf4.py`、`lib/moss_vram_guard.py`、`lib/moss_offload.py`、`lib/krea2_offloader.py`、`moss_mmdit.py`、`moss_train_network.py`。

## 1. NF4 流式加载（`lib/moss_nf4.py`）

### 目标

MOSS DiT 的 BF16 权重约 9.5 GiB，无法在 8 GiB 卡上整体加载，也不应在内存中先反序列化完整模型再量化。加载器逐个 key 读 safetensors，读到 Linear 权重时立刻在目标设备量化，原 BF16 张量随即释放。

```text
read_transformer_config() → build_moss_transformer()  # with torch.device("meta") 空壳
for shard in _shard_files():
    for key in safe_open(shard, device="cpu"):
        tensor = get_tensor(key)
        若 key 以 .weight 结尾且父模块是 nn.Linear 且 should_quantize_path(path, module):
            _replace_linear_with_nf4(...)   # 用 Linear4bit 替换，Params4bit.to(device) 触发量化
        else:
            _assign_tensor(parent, leaf, tensor)  # 写进已注册 parameter/buffer
校验：至少量化一层；不得残留 meta 参数
冻结：eval() + requires_grad_(False)
```

- 量化路径规则 `should_quantize_path`：路径以 `layers.` 或 `text_embedder.` 开头，参数数 `>= 1_000_000`。`text_embedder.*` 一并量化（社区常保留 BF16，但 8 GiB 预算下必须量化）。
- 量化配置：`bnb.nn.Linear4bit(..., compute_dtype=dtype, compress_statistics=True, quant_type="nf4", quant_storage=torch.uint8)`；`Params4bit` 同样 `compress_statistics=True`。
- 其余参数（embedder、时间嵌入、调制、RMSNorm、final linear）保持 BF16。
- `_shard_files` 优先读 `diffusion_pytorch_model.safetensors.index.json`，其次单文件，最后 `*.safetensors`。
- `load_moss_transformer_nf4(..., blocks_to_swap)`：`blocks_to_swap > 0` 时量化后的参数先落 CPU，再启用 offloader 并把非窗口块搬到设备；`=0` 时全部加载到目标 device。
- `load_moss_transformer_bf16` 仅用于显存足够的对照/开发场景（`from_pretrained`）。
- 加载后扫描模型是强约束：`scan_moss_modules` 会把任何未归类的 Linear 直接抛 `MossSupportError`，不允许静默跳过（见 04）。

## 2. 启动显存守卫（`lib/moss_vram_guard.py`）

### 2.1 阈值

默认面向 8 GiB：

| 概念 | 常量/默认 | 含义 |
|---|---|---|
| 启动空闲门槛 | `DEFAULT_START_FREE_MIB = 7000` | 进程内 `torch.cuda.mem_get_info()` 的空闲；外部 `nvidia-smi` 约 7300（差 CUDA 上下文 ~187 MiB） |
| 目标峰值 | `DEFAULT_TARGET_MIB = 7168` | 估算峰值上限（7.0 GiB，留 1 GiB） |
| 红线 | `DEFAULT_REDLINE_MIB = 7373` | 实际设备总占用上限（7.2 GiB，留 0.8 GiB） |

设备总量 `<= 8192 MiB` 时保持原值；更大显存由 `resolve_guard_thresholds(total_mib)` 改为 `total - 1024`（目标）、`total - 819`（红线）、`total - 1192`（启动门槛）。可用 `[training] vram_guard_enabled`、`vram_target_mib`、`vram_redline_mib`、`vram_start_free_mib` 覆盖；显式覆盖优先于自动缩放。

### 2.2 估算公式

`estimate_peak_mib(TrainingPlan)`：

```text
weights     = 2624 MiB (NF4) 或 9697 MiB (BF16)
res_scale   = (width/512) * (height/512)
text_scale  = 0.85 + 0.15 * (max_text_length/512)
activations = 320 * res_scale * text_scale * batch_size
              若 max(width,height) > 1024: × 1.55
lora        = 9 MiB/rank * rank（rank 8 起步 72 MiB；include_root 时 ×1.1）
peak        = weights + activations + lora + 512 (CUDA overhead)
```

这些系数是 2026-10 在本机实测反推的规划值，用来做事前决策，不等于运行时真实峰值；真实读数每步从 CUDA API 获取。

### 2.3 降级顺序（`fit_plan` / `_degrade_steps`）

若 `free_mib < start_free_mib`，直接 `VramGuardError`，不尝试降级。否则从当前 plan 出发，估算峰值 `> target` 时按固定顺序生成下一档并重新评估，直到达标或 exhaust：

```text
batch→1
→ max_seq→256（仅当 >256）
→ rank→8（仅当 >8，alpha 同比例 round）
→ rank→4（仅当 >4）
→ optimizer→AdamW8bit（若不在 8bit 集合）
→ resolution→1280（>1280，强制方形）
→ resolution→1024（>1024）
→ resolution→768（>768）
→ resolution→512（>512）
→ resolution→384（>384）
→ 启用 NF4（若原为 BF16）
→ resolution→256（>256）
→ rank→2（>2）
```

注意：

- 一旦降分辨率，画布改为方形（`resolution_h = None` 在 `_plan_size` 中等同方形）；只有 `fitted != requested` 时训练入口才采用新值。仅降 batch/rank 时保留原宽高比。
- `_scaled_alpha(alpha, old_rank, new_rank) = max(1, round(alpha * new_rank / old_rank))`。
- 全部降级后仍超过目标 → `VramGuardError`，打印请求值、最后估算和已尝试项。
- 实际降到训练配置时：`quant`（仅 NF4 打开）、`blocks_to_swap`（守卫自身不会自动开启 swap；该步不在降级链中，只用于估算）、`rank/alpha/max_text_length/batch_size/optimizer/resolution` 都会写回，并打印 `[WARN] 已按显存预算降级训练配置`。
- `block swap` 需要由配置显式选择；守卫的 plan 保留该字段用于估算（当前公式未把 swap 单独计入权重项）。

### 2.4 每步监控

- `StepVramMonitor`：`start_step()` 清空 CUDA 峰值统计；`end_step(step)` 读取 `max_memory_allocated`（仅诊断）、`mem_get_info()`，计算 `device_used = total - free`。
- `evaluate_step_reading`：**红线按设备总占用判断**（包含桌面/其他进程占用），`device_used > redline_mib` 直接抛 `VramGuardError`；`> target_mib` 只打印 `[WARN]`。进程分配峰值不用于对比 7.0/7.2 GiB，避免其他进程占用越高越漏报。
- CUDA 不可用时守卫跳过启动预算检查并打印告警；监控对象 `enabled=False`。

## 3. 显存管理开关

- `gradient_checkpointing`（默认 `true`）：`moss_mmdit.MOSSImageTransformer.enable_gradient_checkpointing()` 设置标志；forward 中每个主 block 用 `torch.utils.checkpoint.checkpoint(layer, ..., use_reentrant=False)`，仅 `self.training` 时生效。
- `moss_activation_offload`：默认随 checkpoint 开启；启用后 `enable_activation_offload(pin_memory=True)`，由 `lib/moss_activation_offload.py` 在 pinned CPU 与 GPU 之间异步搬运 checkpoint 输入，大张量按单槽 lookahead 预取，小张量留在 GPU。没有 checkpoint 时入口打印告警并忽略。
- `moss_empty_cache_interval`：`resolve_empty_cache_interval` 默认 `50`（NF4/BF16 均如此），非法值回退 50，下限 1；默认不再每步清 allocator 缓存。
- 每 50 步固定 `gc.collect()`，与 empty_cache 解耦，避免每步全堆扫描。

## 4. Block Swap 引擎

### 4.1 适配层（`lib/moss_offload.py`）

MOSS 只支持 NF4 路径（预检强制）。`moss_blocks_to_swap` 合法范围 `0..40`（42 层至少保留 2 层）。入口调用：

```python
model.enable_block_swap(blocks_to_swap, device)
  → ModelOffloader(self.layers, blocks_to_swap, device, supports_backward=True)
model.move_to_device_except_swap_blocks(device)
model.prepare_block_swap_before_forward()
```

`prepare_block_swap_before_forward` 把前 `42 - swap` 个 block 权重放到 GPU、尾部 `swap` 个 block 权重放到 CPU（buffer 都在 GPU）。`switch_block_swap_for_inference/training` 在预览采样前后切换 `forward_only` 并等待所有在途搬运。

### 4.2 搬运语义（`lib/krea2_offloader.py`）

- 滑动窗口：前向每层前 `wait_for_block(layer_idx)`，层后 `submit_move_blocks(layers, layer_idx)` 把刚用完的前部块换出、把后续窗口块换入；反向由注册在 block 的 `full_backward_hook` 按 `num_blocks_propagated` 对称推进。
- 使用单 worker 线程池异步搬运；**所有搬运复用同一条 CUDA stream**（`_get_swap_stream`），避免 caching allocator 按流分池导致 reserved 只涨不落。
- LoRA 模块被跳过，始终留在 GPU（optimizer 需要直接访问）。
- 普通 BF16/int8 权重走原有 `copy_` / `.to()` 路径；`Params4bit` 必须整体搬运（码 + `quant_state`），不能只搬 `weight.data`。

### 4.3 Params4bit 槽位复用（CUDA 配对路径）

满足 `_can_reuse_nf4_slot`（两侧都是带 `quant_state` 的 `bnb_quantized` Params4bit，形状/dtype 一致，且一侧在 device、一侧在 CPU）时：

```text
GPU → CPU:
  cpu_buf = module_to_cpu._nf4_pinned_cpu_buf（首次分配 pinned CPU）
  cpu_buf.copy_(cuda_weight.data, non_blocking=True)
  cpu_weight.quant_state.to("cpu")
  cpu_weight.data = cpu_buf
CPU → GPU:
  cuda_weight.data.copy_(cpu_buf, non_blocking=True)
  cuda_weight.quant_state.to(device)
  cuda_weight.data = cuda_weight.data   # 保留原 GPU 槽位
```

要点与限制：

- 只复用 `weight.data`（打包 4-bit 码）；`quant_state` 仍每轮 `.to()` 搬运。
- 每个模块的 `_nf4_pinned_cpu_buf` 留在 CPU 上；模块驻留 GPU 时该 pinned 槽位里是**旧副本**，只作为下次换出时的目标缓冲。
- 非配对/形状不匹配或任一缺 `quant_state` 时回退到 `Params4bit.to()` 整体搬运。
- 早期（槽位复用前）实测 1024² 20 步中 swap8 比 swap0 reserved 多约 1.0 GiB、慢约 0.4 s/it，768² reserved 多约 0.9 GiB；复用后尚无全模型显存/速度基准（测试只验证真实 bitsandbytes 0.50.2 小模型下指针稳定与 `quant_state` 设备跟随）。因此当前仍建议默认 `moss_blocks_to_swap = 0`。

### 4.4 与 forward 的强约束

- `skip_layers` 与 `blocks_to_swap` 不能同时使用：forward 检测到 `self.blocks_to_swap` 会强制清空 `skip_layers`（跳层会让 offloader 队列错位）。训练路径本就不传 skip_layers；预览采样遇到 swap 时也会忽略负分支跳层。
- sequential 前向下，batch 内每张图都会完整跑一遍 42 层；swap 窗口假设一次前向只按顺序流过一次，因此 `batch > 1 and blocks_to_swap and sequential` 在模型层直接抛 `ValueError`。训练入口 `_resolve_moss_forward_mode` 会把该组合自动升级为 `batched` 并打印 `[WARN]`（见 05）。
- 设备放置：swap 开启时 `accelerator.prepare(dit, device_placement=[False])` 与 network 的 device placement 关闭，最后断言最后一个 block 的非 LoRA 权重仍在 CPU；防止 Accelerate 把整网搬回 GPU 导致 swap 静默失效。
- 注意力后端探测/模型冻结等步骤发生在 `enable_block_swap` 之前；swap 开启时加载器可先以 `loading_device=cpu` 量化。

## 5. 测试覆盖

- `test_moss_nf4.py`：量化路径选择、最小参数量阈值、加载器替换/冻结/报错路径。
- `test_moss_vram_guard.py`：估算公式、阈值缩放、降级顺序与 alpha 缩放、启动门槛、红线与目标告警、监控读数。
- `test_moss_support.py`：`moss_blocks_to_swap` 范围、预检错误与警告。
- `test_moss_mmdit.py`：检查点、激活卸载、swap 与 skip_layers 交互。
- `test_krea2_offloader.py`：Params4bit 识别、多轮 swap、权重代理模块、swap stream 复用、真实 bnb 槽位复用（指针稳定、pinned 缓冲对象复用、`quant_state` 设备跟随、CPU/GPU 块权重指针断言）。
- `test_moss_train_network.py`：`resolve_moss_forward_mode` 自动升级、device placement 与 swap CPU 断言。
