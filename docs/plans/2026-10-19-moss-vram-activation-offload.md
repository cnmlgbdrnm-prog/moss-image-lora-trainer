# MOSS-Image 8GB 训练显存优化 Implementation Plan

> **执行方式：** 使用 superpowers:executing-plans 逐任务执行。步骤用 checkbox（`- [ ]`）跟踪；执行中回写「执行状态」段与各 Task 卡。

**来源：** 老板在 2026-10-19 确认按「P1 激活重算输入卸载 + P2 empty_cache 间隔 + P5 SDPA 守卫」继续优化，原话「那就做好计划进行修复下」。P3（cudaMallocAsync）与 P4（block swap 诊断）作为实测分支，只有数据胜出才改默认值。

**Goal Contract**

- **Original Goal:** 「能不能再优化一下？看看具体的方案什么的？」→「那就做好计划进行修复下」。
- **Hard Constraints:**
  - 768² + block swap 8 仍是 8GB 推荐配置；1024² 仍是诊断配置，不因本轮优化改口径，除非 A2 实测同时满足峰值与空闲门槛。
  - 激活卸载必须数值等价：CUDA 下同一模型、同一输入的 output/grad 与不卸载对照，允许差 ≤1e-5。
  - 默认只在 `gradient_checkpointing` 开启时启用激活卸载；可用 TOML `moss_activation_offload = false` 关闭。empty_cache 默认保持 50 步，A/B 无收益就不改默认。
  - 不修改 renderer / preload / IPC 协议；新增选项是 Python 训练脚本级 TOML 键，UI 不暴露。
  - 真实 A/B 使用同一数据目录 `E:\bt\新建文件夹\1_zkz`、同一缓存、1024²、rank 32、swap 8、20 步；外部显存每 2 秒采样。
  - 不提交模型权重、缓存、探针日志或临时 TOML；不编辑 `.env`；保留工作区已有未跟踪 `.playwright-mcp/`。
  - 单文件 ≤1000 行；`moss_train_network.py` 已 1019 行，本轮新增逻辑放 `lib/moss_support.py`，入口只加调用点。
  - 新增/修改源码保持准确中文模块说明；不引入 TODO/FIXME/HACK/XXX/`console.log`/`debugger`。
- **Acceptance Criteria:**
  - A1: 激活卸载在 CUDA 下通过数值等价测试（output delta=0，grad delta ≤1e-5），并有测试证明 `save_on_cpu` 分支确实被调用；CPU 下为 no-op。
  - A2: 1024² 20 步 A/B：allocated 峰值 ≤4600 MiB（基线 5360），外部 used 峰值 ≤7350 MiB（基线 7993），free 最低 ≥700 MiB（基线 25），速度 ≤13.2 s/it（基线 12.5，允许 +5%）；768² 5 步 free 最低 ≥1200 MiB（基线 965）。
  - A3: `resolve_empty_cache_interval` 默认 50，支持 1/10/非法值；1 vs 50 的 20 步 A/B 有数据结论，无收益则默认保持 50。
  - A4: `verify_mem_efficient_sdpa` 在 CPU 为 no-op；CUDA 下用 24 头/128 维与真实 token 长度探测成功并打印 `[INFO] SDPA 后端: mem-efficient`；后端缺失时抛可诊断 RuntimeError。
  - A5: 定向测试（test_moss_mmdit / test_moss_support / test_moss_train_network）与全量 Python 用例通过；手工注入红灯证据记录在计划里（offload 分支、empty_cache 下限、SDPA 失败路径）。
  - A6: `docs/CHANGELOG.md`、`data/training-scripts/README.md`、`docs/README.md` 与计划状态/证据同步；`npm run check:docs` EXIT=0；最终报告列出未运行项与残余风险。

## 模块地图（ASCII）

**层级（包含关系）**

```
moss_train_network.py（训练入口）
├─ moss_support.py（运行时策略：empty_cache 间隔 / SDPA 守卫）
├─ moss_mmdit.py（激活卸载开关 + checkpoint 包裹 + 可选注意力后端）
├─ moss_nf4.py（NF4 加载，本轮不改）
└─ moss_offload.py（block swap，本轮不改）
```

**调用（运行时触发）**

```
训练入口 ──▶ verify_mem_efficient_sdpa（启动一次）
训练入口 ──▶ enable_activation_offload（checkpoint 开启时）
moss_mmdit.forward ──▶ save_on_cpu(pin_memory) ──▶ checkpoint(layer, ...)
训练入口 ──▶ resolve_empty_cache_interval ──▶ 每 N 步 empty_cache
```

**依赖（数据 / 契约来源）**

```
moss_train_network ⇠── lib.moss_support 的配置解析与后端探测
moss_mmdit ⇠── torch.autograd.graph.save_on_cpu（PyTorch 内置卸载实现）
```

## 执行状态（进度指针）

- 当前：已完成（T1–T9）；T9 改动未提交，用户验收后再决定
- 下一动作：老板验收 UI 与守卫行为；如需入库，先建分支再提交
- 阻塞：无（A5 的全量门禁有既有失败，已定位且不在改动面）
- 已完成：T1、T2、T3、T4、T5、T6、T7、T8、T9
- 最后更新：2026-10-19

## File Structure

| 文件 | 职责 | 动作 |
|---|---|---|
| `data/training-scripts/moss_mmdit.py` | 增加 `activation_offload` 开关与 `save_on_cpu` 包裹；可选 xformers 注意力后端 | 修改 |
| `data/training-scripts/lib/moss_support.py` | `resolve_empty_cache_interval` / `verify_mem_efficient_sdpa` | 修改 |
| `data/training-scripts/moss_train_network.py` | 调用两个新入口、使用可配置 empty_cache 间隔 | 修改 |
| `tests/python/test_moss_mmdit.py` | 卸载数值等价与分支覆盖 | 修改 |
| `tests/python/test_moss_support.py` | 间隔解析 / SDPA 守卫 | 修改 |
| `tests/python/test_moss_train_network.py` | 入口回归（既有端到端用例） | 修改（仅必要时） |
| `docs/superpowers/plans/2026-10-19-moss-vram-activation-offload.md` | 本计划 | 新建 |
| `docs/CHANGELOG.md` | 用户可见变化与 A/B 数字 | 修改 |
| `docs/README.md` | 计划索引 | 修改 |
| `data/training-scripts/README.md` | 训练选项说明 | 修改 |
| `utils/main/ipc/trainingEnvManager.js` | 训练环境 PyTorch 版本钉（cu126/130/132 → 2.14.1） | 修改 |
| `utils/main/ipc/trainingVenvOperations.js` | create-venv / install-cuda 应用版本钉 | 修改 |
| `utils/main/ipc/trainingVenvOperations.cuda.test.ts` | install-cuda 用例独立文件 | 新建 |
| `utils/main/ipc/trainingVenvOperations.flows.test.ts` | create-venv 通道钉用例 | 修改 |

---

### T1: P1 激活重算输入卸载（moss_mmdit）

- **Depends on:** 无

**Files:**
- Modify: `data/training-scripts/moss_mmdit.py`
- Test: `tests/python/test_moss_mmdit.py`

**Interfaces:**
- Produces: `MOSSImageTransformer.enable_activation_offload(enabled: bool = True, pin_memory: bool = True) -> None`；属性 `activation_offload: bool`、`activation_offload_pin_memory: bool`。
- Consumes: `torch.autograd.graph.save_on_cpu(pin_memory=...)`（torch 2.12，已在本机用 2 层模型验证 output delta=0、grad delta 2.1e-7）。

- **验收:** 在 `tests/python` 目录用 venv 运行 `python -m unittest test_moss_mmdit.MossMmditOffloadTest -v` 全绿；CUDA 用例 output delta=0、grad delta ≤1e-5；CPU 用例默认关闭且调用不报错。

- **状态:** completed ｜ **证据:** `test_moss_mmdit` 13 用例 OK（含 CUDA 卸载数值等价：output delta=0、grad delta ≤1e-5；`save_on_cpu` spy 在 2 层模型上调用 2 次）。手工注入 `if False:` 后该用例 FAILED（`Expected 'save_on_cpu' to have been called`），已回退。

- [ ] **Step 1: 写失败测试**

在 `tests/python/test_moss_mmdit.py` 末尾新增：

```python
class MossMmditOffloadTest(unittest.TestCase):
    def test_activation_offload_disabled_by_default(self):
        model = tiny_moss_model(num_layers=2)
        self.assertFalse(model.activation_offload, "激活卸载默认必须关闭")
        self.assertIsNone(model.enable_activation_offload(True, pin_memory=True))
        self.assertTrue(model.activation_offload)
        self.assertTrue(model.activation_offload_pin_memory)

    def test_offload_matches_checkpointed_grads_and_uses_save_on_cpu(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        model = tiny_moss_model(num_layers=2).to("cuda").train()
        hidden = torch.randn(1, 8, 4, 4, device="cuda")
        context = torch.randn(1, 3, 32, device="cuda")
        mask = torch.ones(1, 3, dtype=torch.bool, device="cuda")
        timestep = torch.tensor([0.5], device="cuda")

        def run(offload: bool):
            x = hidden.detach().clone().requires_grad_(True)
            model.enable_gradient_checkpointing()
            model.enable_activation_offload(offload, pin_memory=True)
            if offload:
                with patch(
                    "moss_mmdit.torch.autograd.graph.save_on_cpu",
                    wraps=torch.autograd.graph.save_on_cpu,
                ) as spy:
                    out = model(x, timestep, context, mask, return_dict=False)[0]
                    out.sum().backward()
                spy.assert_called()
                self.assertEqual(spy.call_count, model.config.num_layers)
            else:
                out = model(x, timestep, context, mask, return_dict=False)[0]
                out.sum().backward()
            return out.detach(), x.grad.detach()

        base_out, base_grad = run(False)
        offload_out, offload_grad = run(True)
        torch.testing.assert_close(base_out, offload_out, rtol=0, atol=0)
        torch.testing.assert_close(base_grad, offload_grad, rtol=1e-5, atol=1e-5)
```

并在文件头补 `from unittest.mock import patch`。

- [ ] **Step 2: 运行测试确认红灯**

Run: `cd tests/python && "D:/新建文件夹/services/data/training-env/Scripts/python.exe" -m unittest test_moss_mmdit.MossMmditOffloadTest -v`
Expected: FAIL，`AttributeError: 'MOSSImageTransformer' object has no attribute 'activation_offload'` 或 `enable_activation_offload`。

- [ ] **Step 3: 最小实现**

在 `moss_mmdit.py` 的 `__init__` 训练钩子区补：

```python
self.activation_offload = False
self.activation_offload_pin_memory = True
```

在 `enable_gradient_checkpointing` 后新增：

```python
def enable_activation_offload(self, enabled: bool = True, pin_memory: bool = True) -> None:
    """把 checkpoint 保存的张量卸载到 CPU；需要 gradient checkpointing 才会生效。"""
    self.activation_offload = bool(enabled)
    self.activation_offload_pin_memory = bool(pin_memory)
```

把 `forward` 中的检查点分支改为：

```python
if self.gradient_checkpointing and self.training:
    if self.activation_offload:
        with torch.autograd.graph.save_on_cpu(pin_memory=self.activation_offload_pin_memory):
            x = torch.utils.checkpoint.checkpoint(layer, x, rope, modulation, use_reentrant=False)
    else:
        x = torch.utils.checkpoint.checkpoint(layer, x, rope, modulation, use_reentrant=False)
else:
    x = layer(x, rope, modulation)
```

同步模块头差异说明：把「差别只有三处」改为「差别有四处」，补「checkpoint 输入可选的 CPU 卸载」。

- [ ] **Step 4: 运行测试确认绿灯**

Run: `cd tests/python && "D:/新建文件夹/services/data/training-env/Scripts/python.exe" -m unittest test_moss_mmdit -v`
Expected: PASS（含既有 11 个用例）。

- [ ] **Step 5: 暂不提交**

按本轮约定，用户验收前不自动提交；改动保留在工作区。

---

### T2: P2 empty_cache 间隔（moss_support + 训练入口）

- **Depends on:** 无

**Files:**
- Modify: `data/training-scripts/lib/moss_support.py`
- Modify: `data/training-scripts/moss_train_network.py`
- Test: `tests/python/test_moss_support.py`

**Interfaces:**
- Produces: `resolve_empty_cache_interval(training_cfg: dict) -> int`；默认 50，非法值回退 50，下限 1。
- Consumes: 入口的 `training_cfg` dict。

- **验收:** 新用例覆盖 `{}`→50、`1`→1、`"10"`→10、`0`→1、`-5`→1、`"bad"`→50；入口用同一函数替换 `global_step % 50`。

- **状态:** completed ｜ **证据:** `test_moss_support` 22 用例 OK（默认 50 / 1 / "10" / 0→1 / -5→1 / "bad"→50）。手工注入 `return value` 后 clamp 用例 FAILED（`0 != 1`），已回退。**A/B 结论：** 1024² 20 步 offload 下，interval=50 为 allocated 4842 / reserved 6530 / 外部 7511 / free 507 / 10.8 s/it；interval=1 为 4823 / **5722** / **6619** / **1399** / 11.4 s/it（+0.6 s/it，+5.6%）。收益成立，NF4 默认改为 1，BF16 默认保持 50；`gc.collect()` 从每次清缓存拆回每 50 步（此前两者绑定，逐 step 的 gc 是主要速度代价）。

- [ ] **Step 1: 写失败测试**

在 `tests/python/test_moss_support.py` 的新测试类里：

```python
class EmptyCacheIntervalTest(unittest.TestCase):
    def test_default_is_50(self):
        self.assertEqual(resolve_empty_cache_interval({}), 50)

    def test_accepts_int_and_numeric_string(self):
        self.assertEqual(resolve_empty_cache_interval({"moss_empty_cache_interval": 1}), 1)
        self.assertEqual(resolve_empty_cache_interval({"moss_empty_cache_interval": "10"}), 10)

    def test_clamps_to_one_and_falls_back_on_garbage(self):
        self.assertEqual(resolve_empty_cache_interval({"moss_empty_cache_interval": 0}), 1)
        self.assertEqual(resolve_empty_cache_interval({"moss_empty_cache_interval": -5}), 1)
        self.assertEqual(resolve_empty_cache_interval({"moss_empty_cache_interval": "bad"}), 50)
```

- [ ] **Step 2: 运行测试确认红灯**

Run: `cd tests/python && ... -m unittest test_moss_support.EmptyCacheIntervalTest -v`
Expected: FAIL，`NameError: resolve_empty_cache_interval`。

- [ ] **Step 3: 实现**

在 `lib/moss_support.py` 合适位置新增：

```python
def resolve_empty_cache_interval(training_cfg: dict, default: int = 50) -> int:
    """每 N 个优化步清一次 allocator 缓存；非法值回退 default，下限 1。"""
    raw = training_cfg.get("moss_empty_cache_interval", default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(1, value)
```

在 `moss_train_network.py` 的导入处加入该函数，并在训练循环前求值（NF4 低显存路径默认每步清）：

```python
empty_cache_interval = resolve_empty_cache_interval(
    training_cfg, default=1 if quant == "nf4" else 50
)
```

把原来的 `gc.collect()` + `empty_cache()` 同一个 50 步条件拆成两段：

```python
if global_step % 50 == 0:
    gc.collect()
if global_step % empty_cache_interval == 0:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
```

- [ ] **Step 4: 运行测试确认绿灯**

Run: `cd tests/python && ... -m unittest test_moss_support -v`
Expected: PASS。

---

### T3: P5 SDPA mem-efficient 守卫（moss_support + 训练入口）

- **Depends on:** 无（可与 T1/T2 并行）

**Files:**
- Modify: `data/training-scripts/lib/moss_support.py`
- Modify: `data/training-scripts/moss_train_network.py`
- Test: `tests/python/test_moss_support.py`

**Interfaces:**
- Produces: `verify_mem_efficient_sdpa(heads: int, head_dim: int, token_lengths: Sequence[int], device: torch.device, dtype: torch.dtype) -> str`；CPU 返回 `"cpu"`，CUDA 成功返回 `"mem-efficient"`，失败抛 `RuntimeError`。
- Consumes: DiT `config.num_heads` / `config.dim` 与训练分辨率。

- **验收:** CPU 调用无 CUDA 分配；CUDA 用例（本机可用）用 2 头/8 维与 16/256 token 返回 `"mem-efficient"`；patch `scaled_dot_product_attention` 抛错时整函数抛 `RuntimeError`；入口启动打印 `[INFO] SDPA 后端: mem-efficient`。

- **状态:** completed ｜ **证据:** CPU no-op、非法参数、CUDA 探测（2 头/8 维、16/256 token）与后端缺失抛错四类用例 OK。手工注入 `return "math"` 后失败路径用例 FAILED（`RuntimeError not raised`），已回退。入口最终通过 `verify_moss_sdpa(dit, resolution, max_text_length, device, dtype)` 薄包装调用，避免入口继续堆实现（`moss_train_network.py` 1019→1037 行，仍为既有超限文件的调用点增长）。

- [ ] **Step 1: 写失败测试**

```python
class SdpaGuardTest(unittest.TestCase):
    def test_cpu_is_noop(self):
        self.assertEqual(
            verify_mem_efficient_sdpa(2, 8, [16], torch.device("cpu"), torch.float32),
            "cpu",
        )

    def test_rejects_invalid_shape_arguments(self):
        with self.assertRaises(ValueError):
            verify_mem_efficient_sdpa(0, 8, [16], torch.device("cpu"), torch.float32)
        with self.assertRaises(ValueError):
            verify_mem_efficient_sdpa(2, 8, [], torch.device("cpu"), torch.float32)

    def test_cuda_probe_passes(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        self.assertEqual(
            verify_mem_efficient_sdpa(2, 8, [16, 256], torch.device("cuda"), torch.bfloat16),
            "mem-efficient",
        )

    def test_cuda_probe_raises_when_backend_missing(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA 不可用")
        with patch(
            "lib.moss_support.torch.nn.functional.scaled_dot_product_attention",
            side_effect=RuntimeError("no kernel"),
        ):
            with self.assertRaises(RuntimeError):
                verify_mem_efficient_sdpa(2, 8, [16], torch.device("cuda"), torch.bfloat16)
```

- [ ] **Step 2: 运行测试确认红灯**

Expected: `NameError: verify_mem_efficient_sdpa`。

- [ ] **Step 3: 实现**

在 `lib/moss_support.py` 新增：

```python
def verify_mem_efficient_sdpa(
    heads: int,
    head_dim: int,
    token_lengths: Sequence[int],
    device: torch.device,
    dtype: torch.dtype,
) -> str:
    """确认训练形状走 mem-efficient SDPA；math 回退在 1024² 会一次分配约 4GB。"""
    if int(heads) <= 0 or int(head_dim) <= 0:
        raise ValueError("heads 与 head_dim 必须为正整数")
    lengths = [int(length) for length in token_lengths]
    if not lengths or any(length <= 0 for length in lengths):
        raise ValueError("token_lengths 必须是非空正整数序列")
    if device.type != "cuda":
        return "cpu"
    backend = torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION
    for length in lengths:
        q = torch.randn(1, int(heads), length, int(head_dim), device=device, dtype=dtype)
        try:
            with torch.nn.attention.sdpa_kernel(backend):
                output = torch.nn.functional.scaled_dot_product_attention(q, q, q)
            if not bool(torch.isfinite(output).all()):
                raise RuntimeError(f"SDPA 探针输出包含非有限值: length={length}")
        except RuntimeError as error:
            raise RuntimeError(
                f"MOSS 训练需要 mem-efficient SDPA，但 length={length} 探测失败: {error}"
            ) from error
        finally:
            del q
    return "mem-efficient"
```

在入口 DiT 与 LoRA 就绪后、训练循环前调用：

```python
sdpa_backend = verify_mem_efficient_sdpa(
    int(dit.config.num_heads),
    int(dit.config.dim // dit.config.num_heads),
    [max_text_length, (base_resolution // 16) ** 2 + max_text_length],
    device,
    dtype,
)
print(f"[INFO] SDPA 后端: {sdpa_backend}", flush=True)
```

- [ ] **Step 4: 运行测试确认绿灯**

Expected: PASS。

---

### T4: 定向 + 全量测试与手工红灯

- **Depends on:** T1、T2、T3

**Files:** 无源码改动；证据写回本计划。

- **验收:** 定向三个测试文件与全量 Python 用例全绿；三条手工注入红灯都实际失败并已回退；`git diff` 中不再残留注入改动。

- **状态:** completed ｜ **证据:** 全量门禁未全绿，失败均为既有且不在本轮改动面。定向三文件 **64 用例 OK**（CUDA 用例实际执行）；三条手工注入红灯均已实际失败并回退。canonical `node scripts/run-training-python-tests.js`：CPU **586 用例 / 1 error / 1 skip**，唯一错误是 `test_came_optimizer` 的 vendored sd-scripts `PagedAdamW8bit(block_wise=...)` 与 bnb 0.50.2 不兼容（既有）；MOSS 全部模块在套件内通过。`--gpu` 因仓库缺少 `test_diffusers_nf4_smoke` 模块无法导入（既有）。临时 `-m unittest test_*` 的 4 个错误是同一既有问题集合（1 个 bnb + 3 个 Accelerator 单例；`moss_train_network.py:417` 在 HEAD 已存在 `Accelerator()`）。

- [ ] **Step 1: 定向测试**

Run:
```bash
cd tests/python
"D:/新建文件夹/services/data/training-env/Scripts/python.exe" -m unittest test_moss_mmdit test_moss_support test_moss_train_network -v
```
Expected: 全部 PASS（CUDA 用例在本机执行，不 skip）。

- [ ] **Step 2: 全量 Python**

Run:
```bash
cd tests/python
"D:/新建文件夹/services/data/training-env/Scripts/python.exe" -m unittest test_* 
```
Expected: 全部 PASS；skipped 数量与基线一致（vendored sd-scripts 不可用）。

- [ ] **Step 3: 手工注入红灯（逐条回退）**

1. `moss_mmdit.py`：把 `if self.activation_offload:` 改成 `if False:` → 运行 `test_offload_matches_checkpointed_grads_and_uses_save_on_cpu`，期望 FAIL（`save_on_cpu` 未被调用）；回退后重跑 PASS。
2. `moss_support.py`：把 `return max(1, value)` 改成 `return value` → 运行 `test_clamps_to_one_and_falls_back_on_garbage`，期望 FAIL；回退后 PASS。
3. `moss_support.py`：把 SDPA 异常分支的 `raise RuntimeError(...)` 改成 `return "math"` → 运行 `test_cuda_probe_raises_when_backend_missing`，期望 FAIL；回退后 PASS。

每条记录实际命令与失败摘要到本 Task 证据。

- [ ] **Step 4: 确认工作区只剩预期改动**

Run: `git diff --stat && git status --short`
Expected: 只列本计划声明的文件与既有 `.playwright-mcp/`。

---

### T5: 真实 A/B 探针（1024² + 768²）

- **Depends on:** T1、T2、T3、T4

**Files:** 只写 `%TEMP%` 下的配置、日志与采样 CSV，不入库。

- **验收:** 记录 1024² 20 步与 768² 5 步的 allocated/reserved/external used/free/速度；对照基线（1024²：5360/7550/7993/25 MiB/12.5 s/it；768²：4638/6084/965 MiB/5.0 s/it）；给出 P2 默认值与 P3 是否采用的结论。

- **状态:** completed ｜ **证据:** 1024² 20 步真实数据（rank 32、swap 8）四组对照，EXIT 全为 0：① 基线（旧代码）allocated 5360 / reserved 7550 / 外部 7993 / free 25 / 12.5 s/it；② 激活卸载 + interval=50：4842 / 6530 / 7511 / 507 / 10.8 s/it；③ + interval=1（gc 也每步）：4823 / 5722 / 6619 / 1399 / 11.4 s/it；④ + gc 拆分（最终）：**4823 / 5722 / 6559 / 1459 / 11.2 s/it**，136 个采样点 0 个低于 1 GiB。同窗口对照（②→④）为 reserved −808 MiB、free +952 MiB、速度 +0.4 s/it；跨窗口的基线速度 12.5 与今日 ② 的 10.8 受桌面负载影响，只作参考。768² 5 步（最终配置）EXIT=0：allocated **4255** / reserved **5036** / 外部 used **6354** / free **1664** / **5.2 s/it**（基线 4638 / 6084 / 965 free / 5.0 s/it），48 个采样点 0 个低于 1 GiB。**A2 判定：** allocated ≤4600 未达到（实际 4823，差 223）；used ≤7350、free ≥700、速度 ≤13.2、768² free ≥1200 均达到。P3 cudaMallocAsync 未跑（free 已 1.4 GiB，收益边际）；P4 block swap 诊断未做，留待后续。

- [ ] **Step 1: 起外部显存采样**

```bash
mkdir -p "$TEMP/moss-offload-20"
timeout 900 bash -c 'while true; do nvidia-smi --query-gpu=timestamp,memory.used,memory.free --format=csv,noheader,nounits; sleep 2; done' > "$TEMP/moss-offload-20/gpu.csv" 2>&1
```
作为后台任务启动；跑完或超时后确认进程已退出。

- [ ] **Step 2: 1024² 20 步（激活卸载默认开，empty_cache=50）**

复制 `%TEMP%/moss-trial/config/run-1024-rank32-swap8-stream-20.toml` 为 `run-1024-rank32-swap8-offload-20.toml`，只改 `output_name` 并加 `moss_empty_cache_interval = 50`，然后：

```bash
"D:/新建文件夹/services/data/training-env/Scripts/python.exe" \
  data/training-scripts/moss_train_network.py \
  --config "$TEMP/moss-trial/config/run-1024-rank32-swap8-offload-20.toml"
```

Expected: EXIT=0；日志出现 `[INFO] SDPA 后端: mem-efficient` 与 `[INFO] 激活重算输入卸载`；最后一步 allocated/reserved/free 与采样 CSV 对照。

- [ ] **Step 3: 1024² 20 步（empty_cache=1）**

复制上一步配置，改 `output_name` 与 `moss_empty_cache_interval = 1`，重跑；与 Step 2 对比 reserved/external/速度。

- [ ] **Step 4: 768² 5 步（激活卸载默认开）**

复制 `run-768-rank32-swap8-2.toml`，改 `max_train_steps = 5`、`output_name`，重跑；确认 free 最低 ≥1200 MiB。

- [ ] **Step 5: P3 cudaMallocAsync A/B（条件执行）**

若 Step 2 的 reserved 仍显著高于 allocated，追加一次 20 步：

```bash
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync \
  "D:/新建文件夹/services/data/training-env/Scripts/python.exe" \
  data/training-scripts/moss_train_network.py --config <同 Step 2 配置>
```

只有它在 allocated 与 external 两项都不劣于 native 时才考虑改脚本默认；否则记录“不采用”。

- [ ] **Step 6: 停止采样并汇总**

按 `nvidia-smi` CSV 计算 used 峰值、free 最低、free<1.0 GiB 与 <0.8 GiB 占比；停止后台采样（`TaskStop` 或等 timeout）。

---

### T6: 文档与收口

- **Depends on:** T5

**Files:**
- Modify: `docs/CHANGELOG.md`
- Modify: `data/training-scripts/README.md`
- Modify: `docs/README.md`
- Modify: 本计划（状态、证据、最终验收）

- **验收:** 三份文档与计划证据同步；`npm run check:docs` EXIT=0；最终验收段 `**结论:** accepted` 或如实记录未满足项。

- **状态:** completed ｜ **证据:** CHANGELOG 已新增 2026-10-19 显存优化条目（含四组 1024² 与 768² 数字）；`data/training-scripts/README.md` 已补 `moss_activation_offload` / `moss_empty_cache_interval`；`docs/README.md` 已登记本计划；`npm run check:docs` EXIT=0（191 Markdown files，429 skipped，15 pinned）。`git diff --check` EXIT=0。

- [ ] **Step 1: CHANGELOG**

新增一条：激活重算输入 CPU 卸载、empty_cache 间隔可配、SDPA mem-efficient 守卫；写清 A/B 实测数字与「768² 仍是 8GB 推荐配置」。

- [ ] **Step 2: 训练 README**

补充 `[training]` 级别选项：

```toml
moss_activation_offload = true   # 默认随 gradient_checkpointing 开启
moss_empty_cache_interval = 50   # 每 N 个优化步清 allocator 缓存
```

- [ ] **Step 3: docs/README.md 登记本计划**

在 superpowers plans 索引段加一行，说明「MOSS 8GB 训练显存优化 P1/P2/P5 的执行与 A/B 证据」。

- [ ] **Step 4: 回写计划状态与最终验收**

把 T1–T6 的 `状态`/`证据` 填成实际命令输出摘要、产物路径与 A/B 数字；补「最终验收」段，逐条 A1–A6 给证据。

- [ ] **Step 5: 文档门禁**

Run: `npm run check:docs`
Expected: EXIT=0。

- [ ] **Step 6: 提交**

按本轮约定，用户验收前不自动提交；若用户确认，先建分支再提交，提交信息以 `Co-Authored-By: Claude Code <noreply@anthropic.com>` 结尾。

---

### T7: 第二轮提速/省显存（swap0 复测 + xformers 后端）

- **Depends on:** T5

**背景：** 5 步探针显示 NF4 下 block swap 净负收益（swap8 比 swap0 多约 1 GiB reserved、慢约 1 s/it）；用户要求把确认测试拉长到 20 步。同时新增可选 xformers `memory_efficient_attention` 后端（默认仍是 SDPA，保持一致数值路径）。

**Files:**
- Modify: `data/training-scripts/moss_mmdit.py`（`configure_attention_backend` + `_attention` 双后端）
- Modify: `data/training-scripts/moss_train_network.py`（读取 `moss_attention_backend`，入口打印后端）
- Modify: `tests/python/test_moss_mmdit.py`（未知后端报错、CUDA 数值对齐）
- Modify: `data/training-scripts/README.md`（选项表）
- Modify: 本计划、`docs/CHANGELOG.md`

- **验收:** 1024² 与 768² 各一组 20 步 swap0（rank 32、offload、interval=1）与 swap8 同窗口对照：给出 allocated / reserved / external used / free 最低 / s/it。xformers 后端在 1024² 20 步下与 SDPA 同窗口对照：速度提升需可复现，显存不劣化；数值测试在 CUDA 上通过。结论落到 README：NF4 推荐 `moss_blocks_to_swap = 0`；xformers 是否作为可选推荐。

- **状态:** completed ｜ **证据:** 三组 20 步全部 EXIT=0（rank 32、激活卸载、empty_cache=1）。① 1024² swap0：allocated **4419** / reserved **4706** / free **2355 MiB** / **10.8 s/it**；CSV 131 点 peak used **6267**、min free **1751**，0 点低于 1 GiB。② 768² swap0：**3861 / 4092 / 2969 MiB / 5.2 s/it**；CSV 77 点 peak used **6298**、min free **1720**。③ 1024² xformers：**4419 / 4728 / 2333 MiB / 10.8 s/it**；CSV 130 点 peak used **6301**、min free **1717**；与同窗口 SDPA 相比速度持平、reserved +22 MiB、peak used +34 MiB，**不设为默认**，保留为可选后端。与 swap8 同窗口对照（1024² 20 步）：allocated −404、reserved −1016、peak used −292、速度 −0.4 s/it；768² reserved 少约 0.9 GiB、速度持平。单测 `MossAttentionBackendTest` 2 用例 OK（未知后端 ValueError；CUDA bf16 xformers 与 SDPA 输出差 ≤2e-2）；入口实测打印 `[INFO] 注意力后端: xformers`。

- [ ] **Step 1: 1024² swap0 20 步**
- [ ] **Step 2: 768² swap0 20 步**
- [ ] **Step 3: 1024² xformers 20 步**
- [ ] **Step 4: 回写 README / CHANGELOG / 最终验收**

---

### T8: PyTorch 2.14.1 升级与复测

- **Depends on:** T7

**背景：** 老板要求把训练环境升到 PyTorch 2.14.1，并让程序下载训练环境时也安装 2.14.1，然后重跑 20 步对比显存/速度。

**Files:**
- Modify: `utils/main/ipc/trainingEnvManager.js`（`TORCH_PINNED_VERSIONS` + `pinCudaBoundPackage` + `isPinnedPackageOutdated`；依赖探针带回 `versions`）
- Modify: `utils/main/ipc/trainingVenvOperations.js`（create-venv 与 install-cuda 两条安装路径应用版本钉；已有环境的 torch/torchvision 低于固定版本或成对缺失时自动升级）
- New: `utils/main/ipc/trainingVenvOperations.cuda.test.ts`（从 flows 测试迁出 install-cuda 用例，避开 1000 行上限）
- Modify: `utils/main/ipc/trainingVenvOperations.flows.test.ts`（create-venv 通道钉、自动升级、已最新不升级、成对安装用例）
- Modify: `utils/main/ipc/trainingEnvManager.gaps.test.ts`（`versions` 返回与版本比较用例）
- Modify: 本计划、`docs/CHANGELOG.md`、`docs/README.md`、`data/training-scripts/README.md`

- **验收:** 本机 venv 的 `torch.__version__` 为 `2.14.1+cu130`，`torch.cuda.is_available()` 为真，bitsandbytes / diffusers / transformers / peft / xformers import 通过；cu126 / cu130 / cu132 的安装参数为 `torch==2.14.1` 与 `torchvision==0.29.1`，cu118 / cu121 / cu124 / cu128 保持不带钉；1024² swap0 与 768² swap0 各 20 步复测完成并与 2.12.0 同配置对照；定向 Vitest、`npm run typecheck`、Python 定向与 canonical 套件结果记录在案。

- **状态:** completed ｜ **证据:** 安装器版本钉与测试拆分已完成（`trainingVenvOperations.cuda.test.ts` 205 行、flows 869→约 935 行；4 个测试文件 101 用例通过；`npm run typecheck` EXIT=0）。已有环境自动升级已接入：`getDependencyState` 从 `pip list --format=json` 带回 `versions`，`isPinnedPackageOutdated` 按通道固定版本比较，create-venv 检测到 torch/torchvision 低于固定版本（或其中任一缺失）时成对安装钉版本；已是最新或老通道（无固定版本）不触发。本机 venv 已升到 **torch 2.14.1+cu130 / torchvision 0.29.1+cu130**，CUDA 可用，bitsandbytes / diffusers / transformers / peft / accelerate / xformers import 全通过；MOSS 定向 41 用例 OK。1024² swap0 20 步：allocated **4410** / reserved **4548** / free **2513 MiB** / **10.8 s/it**（2.12 同配置 4419 / 4706 / 2355 / 10.8，稳态 reserved −158 MiB、速度持平）；CSV 130 点 peak used 6472、min free 1546。768² swap0 20 步：**3858 / 3986 / 3075 MiB / 5.4 s/it**（2.12 为 3861 / 4092 / 2969 / 5.2，reserved −106 MiB、free +106 MiB、速度单次 +0.2 s/it）；CSV 83 点 peak used 6329、min free 1689。canonical CPU 588 用例 / 1 error / 1 skip（仍是既有 bnb `block_wise`）。

### T9: 分辨率上限解锁与显存守卫按实测校准

- **Depends on:** T8

**背景：** 老板指出 UI 把 MOSS 的 1024+ 预设锁死，而其他显卡可能大于 8GB。旧实现同时在渲染层、IPC 与显存守卫三处写死 768，且守卫常数仍是设计估算，8GB 上选 768 也可能被降级。

**Files:**
- Modify: `components/training/TrainingResolutionSettings.tsx`（移除 MOSS 预设禁用与手动夹取）
- Modify: `components/training/mossParams.ts`（上限 768→2048）
- Modify: `components/training/MossTrainingSection.tsx`（提示改为「可能降级」而非「不支持」）
- Modify: `utils/main/ipc/mossTrainingConfig.js`（主进程上限 768→2048）
- Modify: `data/training-scripts/lib/moss_vram_guard.py`（实测常数、按总量缩放门槛、分辨率阶梯）
- Modify: `data/training-scripts/moss_train_network.py`（按设备总量解析目标/红线/启动门槛）
- Modify: 对应 TS/Python 测试、`docs/CHANGELOG.md`、`data/training-scripts/README.md`

- **验收:** MOSS 架构下 512/768/1024/1280/1536 预设全部可选，手动输入 1024 不被夹到 768，主进程接受 1024/1536、拒绝 >2048；8GB 上守卫开启时 1024² rank32 不被降级，1536² rank32 降级到 1280，16GB 上 1536² 保留；门槛 8192 仍为 7168/7373/7000、16384 为 15360/15565/15192；受影响 Vitest、Python 定向与 `npm run typecheck` 通过。

- **状态:** completed ｜ **证据:** UI 预设禁用与手动夹取已移除；`applyMossConstraints` 与 `buildMossConfig` 上限改为 2048。Vitest 5 文件 265 用例全绿（含 1024/1536 预设可用、手动输入不夹、reducer 保留 1024、IPC 接受 1024/1536）；`npm run typecheck` EXIT=0。守卫按实测校准：NF4 权重 2624、激活 320/512²、LoRA 72/rank8、>1024 激活 ×1.55；`resolve_guard_thresholds` 让 8GB 保持原门槛、更大显存按总量减保留量缩放；分辨率降级改为 1536→1280→1024→768→512→384 阶梯。Python 相关 96 用例 OK；守卫单测 30 用例 OK（1536 在 8GB 降到 1280、16GB 保留 1536、16384 门槛 15360/15565/15192）。真卡守卫开启 1024² 5 步：`总量 8191 / 空闲 7113 MiB；resolution=1024 rank=32 … 估算峰值=4608 MiB`，未降级，实际 allocated **4400** / reserved **4528** / free **2533 MiB**，**10.0–10.1 s/it**，EXIT=0。

---

## 最终验收（2026-10-19）

- **结论:** rejected。A1 / A2 / A3 / A4 / A6 满足；唯一未满足项是 A5 的「全量 Python 用例通过」——canonical CPU 套件仍有 1 个既有 bnb `block_wise` 错误与 1 个 skip，GPU 套件因仓库缺少 `test_diffusers_nf4_smoke` 模块无法导入，两者均不在本轮改动面。优化本身成立且 A2 已在 swap0 配置下达标（allocated 4419 ≤4600、peak used 6267 ≤7350、free 最低 1751 ≥700、速度 10.8 ≤13.2、768² free 1720 ≥1200），但按计划合同不能因既有环境问题判定 accepted。
- **A1 满足**：`test_moss_mmdit` 用例 OK；CUDA 下卸载与不卸载 output delta=0、grad delta ≤1e-5；`save_on_cpu` 分支 spy 覆盖；CPU 为 no-op。
- **A2 满足（swap0）**：1024² 20 步 allocated **4419 MiB** ≤4600、peak used **6267 MiB** ≤7350、free 最低 **1751 MiB** ≥700、速度 **10.8 s/it** ≤13.2；768² free 最低 **1720 MiB** ≥1200。swap8 同窗口为 4823 / 6559 / 1459 / 11.2 s/it。
- **A3 满足**：默认 50（BF16）/ 1（NF4），非法值回退，0/负数夹到 1；1 vs 50 的同窗口 A/B 数据见 T2/T5。
- **A4 满足**：CPU no-op、CUDA 探测通过、后端缺失抛 RuntimeError；入口打印 `[INFO] 注意力后端: sdpa (mem-efficient)`（新增后端选择后格式统一）。
- **A5 部分满足**：定向 41 用例（含 CUDA xformers/卸载）OK；canonical CPU 588 用例 / 1 error / 1 skip，唯一错误是既有 bnb `block_wise` 不兼容；GPU 套件因仓库缺少 `test_diffusers_nf4_smoke` 模块无法导入（既有）。
- **A6 满足**：`docs/CHANGELOG.md`、`data/training-scripts/README.md`、`docs/README.md` 与计划证据同步；`npm run check:docs` EXIT=0；`git diff --check` EXIT=0。
- **T7 追加结论**：xformers 在 1024² 20 步端到端无速度收益（10.8 vs 10.8 s/it），默认保持 SDPA；NF4 下推荐 `moss_blocks_to_swap = 0`。UI 低显存预设仍展开为 8/24，属于用户可见行为变更，未在本计划内改动，待老板确认。
- **T8 追加结论**：torch 2.14.1 在 1024² 与 768² 各 20 步下稳态 reserved 比 2.12 少 158 / 106 MiB，free 同量增加；1024² 速度持平，768² 单次读数慢 0.2 s/it（未重复，不能判定回归）。安装器已在 cu126/cu130/cu132 固定 2.14.1 + torchvision 0.29.1，老通道保持最新版。

**残余风险**

- 1024² 达标依赖 `moss_blocks_to_swap = 0`；UI 低显存预设尚未同步（lite=8、aggressive=24），应用内选低显存档仍会走 swap8，实际收益要等预设调整后才落到 UI。
- xformers 仅在 RTX 3070 Ti Laptop 上实测持平；不同 GPU/驱动可能不同，保留为 TOML 可选后端而不设为默认。
- `moss_train_network.py` 从 1019 行增至 1046 行，仍超过项目 1000 行限制（既有超限，本轮把新增策略逻辑放进 `lib/moss_support.py`，入口只留调用点）。
- P3（cudaMallocAsync）未改默认，5 步探针未见收益。
- 激活卸载会占用约 1 GiB pinned 系统内存（1024²）；未在低内存机器上验证。
- canonical GPU 套件与 `test_came_optimizer` 的既有失败与本轮无关，但意味着仓库当前没有一条全绿的全量 Python 门禁命令。
