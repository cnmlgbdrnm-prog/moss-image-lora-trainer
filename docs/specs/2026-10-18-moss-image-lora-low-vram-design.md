# MOSS-Image 8GB 显存 LoRA 训练调研

> 调研日期：2026-10-18。所有来源的访问日期均为 2026-10-18。
> 计量口径：模型文件大小按十进制 GB（10^9 字节）；显存数字按来源原文（GB/GiB 不统一），只用于量级判断，不作为精确门限。
> 引用编号：O=官方，C=社区实现，D=依赖/发行包，L=本机实测，R=本仓训练脚本；完整 URL/路径见文末「参考来源」。正文每个数字后的编号就是该数字的出处；标「推断」的内容没有一手实测支撑。

## 结论摘要

**一句话结论：在本轮检索范围内，8GB 显存训练 MOSS-Image LoRA 只有一条可推导路线——“NF4 量化 DiT + 预缓存文本/潜变量 + 512² 分辨率 + rank 8 + gradient checkpointing”。最接近的一手实测是 AcademiaSD 在 RTX 5080 16GB 上 512²/rank 8 低于 6GB；8GB 卡上的 6.13-6.26GB 是推导，不是已实测。这不是官方支持路径。按本项目 2026-10-18 的硬约束（peak ≤7.0GB、free ≥1.0GB；红线 peak 7.2GB、free 0.8GB），推导上只有 512² + rank 8 有预算空间；是否在 8GB 实机成立必须由 P4/P6 探针放行。768² 仅作实验探针，1024² 不作为 8GB 可用配置。**

关键事实：

- 官方只发布推理代码和模型权重，没有训练脚本；官方用户指南只给出一条训练建议：冻结文本编码器，不要微调它（来源：https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md ）。官方仓库 167 个路径中检索不到 train/lora/finetune 脚本（来源：O1 仓库树，访问 2026-10-18）。
- 本轮检索范围内，唯一明确面向 8GB 用户给出 512² 训练配置的是 AcademiaSD LoRAlab Trainer Studio：NF4 transformer 3.1GB，512²、rank 8，在 RTX 5080 16GB 上实测低于 6GB 显存（来源：https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio ）。它的整体最低要求是 8GB VRAM、16GB RAM（32GB 推荐）、Windows 10/11、驱动 580+（来源：C2）。
- Fizgig v8.5.0 的“8GB 可用”只指文本编码器按层流式加载后可以在 8GB 卡上缓存 caption，不是训练容量；Fizgig 的 MOSS-Image 训练最低要求是 12GB（来源：https://github.com/shootthesound/Fizgig/blob/master/docs/MOSS_IMAGE.md 与 https://github.com/shootthesound/Fizgig/releases/tag/v8.5.0 ）。
- anima_lora 的 MOSS 线是 16GB 卡路线：1024²、rank 32、12 个 block swap、无 checkpointing 时峰值约 13.1GB；更早的 rank 16 + checkpointing + 不 swap 方案峰值 11.8GiB（来源：C12）。
- 8GB 的瓶颈不是单个权重大小，而是“NF4 DiT 3.1GB + LoRA/优化器约 0.30GB + 激活/反向约 2.2-2.4GB + CUDA/驱动开销约 0.5GB”叠加后已经接近 6.1-6.3GB；再叠加 Windows 桌面/Electron 的显存占用，512² 才勉强可行（推断，计算见「8GB 显存预算与配置建议」）。

**先把口径说清：AcademiaSD 的“<6GB”是在 RTX 5080 16GB 上实测的；本项目 8GB 卡上的 6.13-6.26GB 是推导。两者不能混成“8GB 已实测”。**

### 8GB 结论的证据分级

**已实测（一手读数）**

| 事实 | 数字 | 来源 |
|---|---|---|
| AcademiaSD 512²、rank 8、NF4 | 显存 <6GB，约 1.0 s/step，RTX 5080 16GB | C2 |
| Fizgig NF4、1MP 纯训练 / 带 1024² 预览 | 7.3GB / 8.5GB，RTX 5090 | C8 |
| Fizgig INT8、1MP 纯训练 / 带 1024² 预览 | 8.8GB / 10.5GB，RTX 5090 | C8 |
| anima rank 16 + checkpointing + 不 swap | 11.8GiB 峰值，1024² | C12 |
| anima rank 32 + 12 blocks swap + activation budget 0.1 | 约 13.1GB 峰值，约 4.5k joint tokens | C12 |
| 本机 GPU / RAM | 8192 MiB，free 4180 MiB；33.6GB，free 8.2GB | L1 |

Fizgig 的“8GB 卡缓存 caption”是发布说明里的声明，不是本项目实测；本文把它当社区声明，不当成 8GB 训练已实测（来源：C11）。

**推导（不是 8GB 实机读数）**

| 结论 | 依据 | 不确定性 |
|---|---|---|
| 512² 进程预算 6.13-6.26GB | NF4 3.1 + LoRA 0.297 + anima reserve 公式 + 0.5 CUDA/驱动 | 公式在 4.4k joint 上拟合，外推到 1.2-1.5k；AcademiaSD 实测反而 <6GB |
| 768² 进程预算 6.88-7.01GB | 同上，joint 2539-2759 | 无 8GB 实机；只作探针 |
| 1024² 进程预算 7.93-8.06GB | 同上，joint 4331-4551 | 叠加 Windows 桌面必超；不作可用配置 |
| NF4 + block swap 可组合 | 本仓 `krea2_offloader` 已支持 `Params4bit` | 未在 MOSS 上验证；Fizgig 的 NF4 路径不做 swap |
| rank 16/32 的显存增量 | LoRA 参数量算术 | PEFT 额外 buffer 未计 |
| RTX 3070 Ti Laptop 的训练速度 | 只有 5080/5090/5070 Ti 读数 | 不能线性外推 |

### 最关键的 3 个卸载手段

1. **预缓存文本嵌入和 VAE latent，然后在训练前彻底卸载 Qwen3.5-9B 文本编码器和 VAE。** 文本编码器 BF16 权重 16.79GB，VAE 0.25GB；两家社区训练器都在预处理阶段编码完就 `del` 掉，训练阶段完全不加载（来源：C4、C13）。这是单项收益最大的手段：训练时直接少了约 17GB 模型。
2. **把 5B DiT 量化为 NF4（10.16GB → 3.1GB），只训练 LoRA，不训练基座。** AcademiaSD 使用 bitsandbytes `Linear4bit`/`Params4bit`，计算精度 BF16，LoRA 和优化器状态保持 FP32（来源：C3、C5）。
3. **训练时开启 gradient checkpointing；只有升到 768² 以上才考虑 block swap。** 8GB 在 512² 下 checkpointing 足够；block swap 在 Fizgig/anima_lora 中已支持反向传播，但目前没有“NF4 + block swap”的组合被公开验证（来源：C8、C9、C14、C15）。

### 8GB 卸载栈（按启用顺序）

| 顺序 | 手段 | 8GB 是否启用 | 作用 | 代价 / 风险 | 来源 |
|---:|---|---|---|---|---|
| 1 | TE pre-cache 后卸载 | 必须 | 训练阶段移除 16.79GB 的 Qwen3.5-9B 权重 | 预处理需要 RAM/时间；模板必须与推理一致 | C4、C13、O7 |
| 2 | VAE pre-cache 后卸载 | 必须 | 训练阶段移除 0.25GB VAE | latent 必须做 patchify + BN，不能直接存 raw VAE 输出 | C4、C13 |
| 3 | NF4 DiT | 必须 | 10.16GB → 3.1GB | NF4 对 LoRA 质量的影响未做 A/B；依赖 bitsandbytes | C2、C3、C5 |
| 4 | gradient checkpointing | 必须 | 激活/反向从数 GB 降到约 2.2-2.4GB @512² | step 变慢；需要每个 block 可重入 | C3、C14 |
| 5 | block swap | 768²+ 才考虑 | 每个 BF16 block 0.211GB、INT8 0.105GB；NF4 在 Fizgig 中为 0（不做 swap） | NF4+swap 无公开验证；PCIe 往返增加 step 时间 | C8、C9、C15 |
| 6 | 8-bit optimizer（AdamW8bit） | 可选 | rank 8 只省约 0.11GB | 收益小；优化器状态精度/恢复需验证 | C8、R9 |
| 7 | 关闭 preview / compile | 必须 | 避免 8.5GB 预览峰值和 triton 依赖 | 训练中看不到预览；速度略低 | C8、C7、D5 |

顺序不是绝对：1-2 是预处理，3-4 是训练起步，5-6 是升级项，7 是禁项。**512² 默认只启用 1-4 + 7**。

### 推荐起步配置（8GB，512²）

| 项 | 值 | 依据 |
|---|---|---|
| 显存硬上限 | peak ≤7.0GB、free ≥1.0GB；红线 peak 7.2GB、free 0.8GB | 本项目约束（2026-10-18） |
| 训练基座 | MOSS-Image-Base（SFT 只做预览/采样） | C2、C7 |
| DiT 精度 | NF4，BF16 计算，基座冻结 | C2、C3 |
| LoRA | rank 8 / alpha 8，scale 1；6 个线性层 × 42 block | C2、C3 |
| 分辨率 | 512×512（0.25MP），训练缓存 target_area 设为 512²；768² 只作探针，1024² 不支持 | C2 实测口径；C4 默认 768²，必须显式下调 |
| batch / 累积 | batch 1，gradient accumulation 4 | C3 |
| 步数 / LR | 500 steps，LR 4e-4，cosine，warmup 100 | C3 |
| 显存优化 | gradient checkpointing 开；不启用 preview；不编译 | C3、C7、C8 |
| 文本编码器预处理 | BF16 CPU offload（精确）；RAM 不足时 NF4 | C2、C4 |
| 采样 | 训练进程退出后单独采样；8GB 用 sequential offload 或 ComfyUI | O2、C2 |

### 本机前置条件（RTX 3070 Ti Laptop 8GB）

- GPU 8192 MiB，调研时已用 3838 MiB，仅剩 4180 MiB；驱动 610.88，compute capability 8.6（来源：L1）。
- 物理内存 33.6GB，调研时空闲 8.2GB（来源：L1）。
- 全局 Python 3.14.2、torch 2.9.1+cu126、transformers 4.57.3、accelerate 1.12.0、peft 0.18.0、safetensors 0.7.0；diffusers 与 bitsandbytes 未安装（来源：L2）。transformers 4.57.3 低于 MOSS 要求的 5.3，不能直接用全局环境训练。
- 结论：训练前必须把桌面/浏览器/Electron 的显存占用压下去，保证 `nvidia-smi` 显示的空闲显存至少 7.3GB（6.13-6.26GB 进程预算 + 1.0GB 目标余量）；当前只有 4.18GB，不关应用不可能达标（推断，见 8GB 总预算表）。

## 模型与架构事实

### 发布、仓库与许可

| 项 | 事实 | 来源 |
|---|---|---|
| 发布方 | OpenMOSS | O2 |
| 发布日 | 2026-10-16，Base 与 SFT 同日公开 | O2 |
| 代码仓库 | https://github.com/OpenMOSS/MOSS-Image | O1 |
| Base 权重 | https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base | O4 |
| SFT 权重 | https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT | O5 |
| 技术报告 | https://github.com/OpenMOSS/MOSS-Image/blob/main/paper/MOSS_Image_Technical_Report.pdf | O6 |
| 用户指南 | https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md | O3 |
| 许可 | Apache-2.0（代码与权重） | O2、O4 |
| 任务 | 文生图，支持自然语言、tag 序列、JSON layout；不支持参考图条件/图像编辑 | O3、C7 |

### 架构

MOSS-Image 是**单流 DiT**：文本 token 和图像 latent token 拼成一个序列，42 个 block 做联合自注意力。5B 指的是扩散生成器本身，不含冻结的文本编码器和 VAE（来源：O6 Table 5）。

```
文本 prompt ──► Qwen3.5-9B（32 层，冻结）──► 最后一层 token hidden (S, 4096)
                                              │
                                  文本适配器：Linear 4096→3072
                                  + 2 个纯文本 Transformer block
                                              │
图像 ──► FLUX.2 VAE（冻结）──► latent (32, H/8, W/8)
                                   │  2×2 patchify
                                   ▼
                         图像 token (128, H/16, W/16)
                                   │
                     ┌─────────────┴─────────────┐
                     │  42 × DiT block 联合自注意力 │
                     │  hidden 3072, 24 heads×128  │
                     │  FFN 8192, 4D RoPE          │
                     └─────────────┬─────────────┘
                                   ▼
                     final norm + Linear → velocity
```

| 组件 | 配置 | 来源 |
|---|---|---|
| 扩散生成器 | 5B 单流 Transformer，42 blocks | O6 Table 5 |
| hidden size | 3072 | O8 |
| freq_dim / rope_base | 256 / 10000.0 | O8 |
| attention | 24 heads × 128 dim | O6、O8 |
| FFN hidden | 8192 | O6、O8 |
| 文本编码器 | Qwen3.5-9B，冻结；`AutoModel.from_pretrained("Qwen/Qwen3.5-9B")`，`Qwen3_5Model`，32 层，hidden 4096，intermediate 12288，16 heads / 4 KV heads，head_dim 256，vocab 248320 | O7、O9 |
| 文本特征 | 最后一层 token hidden states，维度 4096；不 padding，按真实长度 | O6、O7 |
| 文本适配器 | Linear 4096→3072 + 2 个文本 Transformer block | O6、O7 |
| VAE | `AutoencoderKLFlux2`，FLUX.2 small decoder；32 latent channels，8× 下采样，2×2 patchify，128 值/token，有效 stride 16；pipeline 默认 fp32 | O6、O10、O7 |
| 位置编码 | 4D RoPE：(reference, temporal, width, height)；每个 head 前 32/128 维不旋转 | O6 |
| 分辨率 | 0.25M–4M 像素；官方推荐 1M、1.5M、2M；边长必须是 16 的倍数 | O3 |
| 文本长度 | 最多 4096 token；官方训练数据 mean 21/77/235（short/medium/long） | O3、O6 |
| 采样默认 | Euler，50 steps，CFG 3，shift 5，负分支跳过 block 22 | O2、O7 |

官方 `pipeline_moss_image.py` 的 `MOSSImageTransformer.forward` 按样本循环：`for layer_index, layer in enumerate(self.layers): if layer_index not in skip_layers: x = layer(x, rope, mod[index:index+1])`。`_Block.proj` 是 `nn.ModuleDict`，键为 `q`、`k`、`v`、`o`、`ffn_up_gate`、`ffn_down`，全部 `bias=False`。这个 pipeline 没有内置 gradient checkpointing，也没有 block swap；两者都需要在接入层自己加（来源：O7）。

### 权重尺寸（官方 HF 文件，十进制 GB）

| 组件 | 字节数 | GB | 说明 |
|---|---:|---:|---|
| transformer（Base） | 10,164,664,216 | 10.16 | 3 个 shard，BF16；约 5.08B 参数 |
| text_encoder（Qwen3.5-9B） | 16,785,478,992 | 16.79 | 4 个 shard，BF16；约 8.39B 参数（按 BF16 反推，未核对官方参数量） |
| vae | 249,521,372 | 0.25 | FLUX.2 small decoder |
| 合计 | 27,199,664,580 | 27.20 | 官方 Base 全套 |

来源：O14（HF API `?blobs=true`，访问 2026-10-18）。SFT 的 transformer 同为 10.16GB；SFT 与 Base 共用 text encoder 和 VAE（来源：O5、C2）。

补充：Comfy-Org 的量化文件大小为 DiT BF16 10.16GB、INT8 ConvRot 5.41GB；文本编码器 INT8 ConvRot 9.75GB、W4A8 GPTQ 7.34GB；VAE 0.25GB（来源：D10、D11）。这些是推理/ComfyUI 分发格式，不是官方训练格式。

### 官方训练立场

- 官方仓库**没有训练脚本**；167 个路径中没有 train/lora/finetune 相关文件（来源：O1 仓库树；访问 2026-10-18）。
- 官方用户指南只建议：如果自己 post-train Base，**保持文本编码器冻结，不要微调它**（来源：O3）。
- 官方 Gradio/推理运行时提供三种显存模式：GPU resident、Component（`enable_model_cpu_offload`）、Sequential（`enable_sequential_cpu_offload`）；Sequential 下禁用编译（来源：O2、O12）。`inference_runtime.py` 以 40GiB 为界：CUDA budget <40GiB 自动选择 `enable_model_cpu_offload`，≥40GiB 才 `pipe.to(device)`；这些是推理卸载，不是训练卸载（来源：O12）。
- 官方也没有给出任何训练显存数字或 8GB 训练声明（来源：O2、O3）。

因此，**本轮检索范围内所有 MOSS-Image LoRA 训练实现都是社区实现**；下文的“官方支持”仅指官方推理/模型事实，“社区验证”指第三方代码或实测。

## 现有 LoRA 训练实现对照表

| 实现 | 训练对象 | DiT 精度 | 文本编码器 / VAE 处理 | 一手显存口径 | 8GB 结论 | 来源 |
|---|---|---|---|---|---|---|
| OpenMOSS 官方 | 无训练器；仅推理 | BF16 / FP32 VAE | 推理时可按组件或 sequential offload | 无训练数字 | 无官方 8GB 训练支持 | O1、O2、O3 |
| AcademiaSD LoRAlab Trainer Studio | Base 或 SFT | NF4 3.1GB | 预缓存 BF16/INT8/NF4；训练前卸载 | 512²、rank 8，RTX 5080 16GB，**低于 6GB**，约 1.0 s/step；整体最低 8GB（面向 8GB 用户的配置口径） | **本轮检索范围内唯一明确面向 8GB 用户的路线**（512²；实测在 16GB 卡上） | C1、C2、C3、C4 |
| Fizgig v8.5.0 | Base 训练；SFT 预览 | NF4 / INT8 / BF16 | 文本编码器按层流式，BF16 精确；训练前缓存 | NF4 1MP 纯训练 7.3GB；带 1024² 预览峰值 8.5GB；INT8 8.8GB；产品最低 12GB | 8GB 只够缓存 caption，不够训练 | C6、C7、C8、C11 |
| sorryhyun/anima_lora（alpha） | Base；SFT 可选 | BF16 | 预缓存；训练不加载 TE/VAE | 1024²、rank 32、12 blocks swap、无 checkpointing：约 13.1GB；rank 16 + checkpointing + 不 swap：11.8GiB | 16GB 级，不支持 8GB | C12、C13、C14 |
| ostris/ai-toolkit | Base / SFT 配置 | INT8 ConvRot8（`qtype=convrot8`） | TE 也 INT8 ConvRot8 | 未找到公开 MOSS 显存数字 | 未验证 | C17、C18、C19 |
| SimpleTuner | Base 或 SFT | 官方预设 BF16（`no_change`）；框架支持 `nf4-bnb`、`int8-quanto`、`int4-quanto` 等 | 预缓存 text/latent；`musubi_blocks_to_swap`、`ramtorch` 可卸载 | 官方最小预设 24GB（512²、rank 32、batch 1、gradient checkpointing）；8GB 未测试 | 有 8GB 潜力但无一手证据；可作参考实现 | C21、C22 |
| HuggingFace diffusers | 无 MOSS 示例 | — | — | — | 无官方 diffusers 训练路径 | C20 |

### AcademiaSD LoRAlab Trainer Studio

- 5B transformer 以 NF4 加载：**3.1GB，而不是 10.2GB**；LoRA 训练 42 个 block 的 attention（q/k/v/o）和 MLP；导出键名 `diffusion_model.layers.N.proj.*`，ComfyUI 标准 LoRA loader 可加载（来源：C2）。
- 训练目标就是 6 个线性层：`proj.q`、`proj.k`、`proj.v`、`proj.o`、`proj.ffn_up_gate`、`proj.ffn_down`；选择条件是 `name.startswith("layers.")` 且类型为 `torch.nn.Linear` 或 `Linear4bit`（来源：C3）。
- `transformer.enable_gradient_checkpointing()` 在训练前调用；LoRA 与 AdamW 状态强制 FP32（来源：C3）。
- 文本编码器只在预缓存阶段加载：默认 `BF16_offload`，用 accelerate `device_map="auto"` 和 `max_memory={0: gpu_budget, "cpu": "512GiB"}` 把放不下的层放 RAM；INT8 相对 BF16 误差约 7–14%，NF4 约 20–30%（来源：C4）。
- 预缓存脚本默认 `target_area = 768×768`，但 8GB 实测口径是 512²；**8GB 用户必须把 target_area 显式改成 512²（262144）**，否则缓存出来的 latent 是 768² 级别（来源：C4、C2）。这是本调研发现的一个容易踩的默认值差异。
- 默认训练参数：500 steps、batch 1、grad accum 4、LR 4e-4、cosine、warmup 100、rank 8/alpha 8、weight decay 0（来源：C3）。
- 安装器使用 Python 3.13.1 + PyTorch 2.14.1 cu130；要求 Windows 10/11、RTX 20xx/GTX 16xx 或更新、驱动 580+、8GB VRAM、16GB RAM（32GB 推荐）（来源：C2）。

### Fizgig v8.5.0

- 发布日 2026-10-18；训练 Base，预览用 SFT；支持 LoRA、LoKR、slider、full fine-tune 等（来源：C11）。
- 精度：Auto 在较大卡上用 INT8，较小卡用 NF4；BF16 是手动选项；支持 `adamw8bit`；编译 42 个 block（来源：C7、C8）。
- 显存实测（2026-10-17，RTX 5090）：NF4 在 1MP 纯训练 7.3GB，带 1024²、50 steps、CFG 3 预览峰值 8.5GB；INT8 分别为 8.8GB 和 10.5GB；BF16 在 0.25MP + 10 blocks swap 时纯训练 9.2GB，不 swap 约 11.3GB，1MP 为 13.4GB（来源：C8）。
- 产品最低 12GB；12GB 卡带 SFT 预览约 10.5GB（来源：C6、C7）。发布说明里的“8GB 卡也能缓存 caption”指的是文本编码器按层流式加载，不是训练（来源：C11）。
- 文本编码器始终 BF16 全精度；放不下时从系统内存逐层搬运，输出与常驻编码器逐 bit 相同（来源：C7、C10）。
- block swap 由 `ModelOffloader` 实现，支持反向传播，可 swap 1..n-2 个 block；每个 BF16 block 约 0.211GB，INT8 约 0.105GB，NF4 为 0（NF4 路径不做 swap）（来源：C8、C9）。
- Fizgig 和 AI Toolkit 都把 block 22 排除在 LoRA 之外，理由是负分支会跳过该 block，LoRA 不应改变 CFG 的对比；这不是官方规定（来源：C9、C18）。

### sorryhyun/anima_lora（alpha）

- 独立 `library/moss/` 线，5B DiT + 冻结 Qwen3.5-9B + FLUX.2 VAE；文档明确写的是 16GB 卡，且**没有任何 8GB 指引**（来源：C12）。
- 默认：rank 32、alpha 128（scale 4）、LR 5e-5、`channel_scaling_alpha 0.5`、`dc_isolate`；1024²、12 blocks swap、无 checkpointing、activation budget 0.1，约 1.85 s/step，峰值约 13.1GB（来源：C12）。
- 更早的 rank 16 + `--grad_checkpointing` + 不 swap 方案：30 图 × 20 epochs，约 2.1 s/step，峰值 11.8GiB（来源：C12）。
- 训练目标：`target = noise - latent`，`timestep = 1000 * sigma`，MSE；`checkpoint_blocks` 对每个 block 的 forward 做 checkpoint；block swap 由 `library.runtime.blockswap` 驱动（来源：C14、C15）。
- 缓存：每条样本 `embeds (S, 4096) bf16`（真实长度、不 padding）和 `latent (128, H/16, W/16) fp32`；TE 只在 cache pass 加载，之后释放（来源：C13）。

### ostris/ai-toolkit

- registry 中 `moss_image` 默认 `OpenMOSS-Team/MOSS-Image-SFT`，`quantize=True`、`qtype="convrot8"`、`quantize_te=True`、`qtype_te="convrot8"`；`moss_image:base` 用 Base 并设 `uncond_skip_layers=[22]`（来源：C18）。
- 扩展声明 `is_flow_matching=True`，`get_loss_target` 返回 `noise - latents`，`target_lora_modules=["MossImageTransformer"]`（来源：C19）。
- 未找到 MOSS-Image 的显存/8GB 一手数字；其 INT8 ConvRot8 路线与 AcademiaSD 的 NF4 不是同一种量化，不能把 AcademiaSD 的 3.1GB/6GB 数字套到它身上（推断）。
- registry 里还有 `moss_image:edit` / `moss_image:base_edit` 配置，但官方技术报告和 pipeline 明确当前模型不支持参考图条件/图像编辑；这些配置未经验证，不能当作可用的 edit LoRA 路径（来源：C18、O3、C7）。

### diffusers

- 对 `huggingface/diffusers` main 树检索 3399 个路径，没有任何 `moss` 路径；没有官方 MOSS-Image 训练示例（来源：C20，访问 2026-10-18）。
- MOSS-Image 以模型仓库内的 `pipeline_moss_image.py` 自定义 pipeline 形式提供，`MOSSImageTransformer`、`MOSSImageScheduler` 都在这个文件里；diffusers 只提供 `AutoencoderKLFlux2`、`FlowMatchEulerDiscreteScheduler` 等基础类（来源：O7、O11）。

## 8GB 显存预算与配置建议

### 权重与固定开销

| 组件 | 精度 | 大小 | 来源/算法 |
|---|---|---:|---|
| DiT | BF16 | 10.16GB | O14 |
| DiT | NF4 | 3.1GB | C2 |
| DiT | INT4 sdNQ（动态 4bit，OzzyGT） | 2.72GB | D15 |
| DiT | INT6 W6A8（GPTQ/RTN） | 4.37GB | D12 |
| DiT | INT4 W4A8 混合（GPTQ；0–23 层 W4，24–41 层 W6） | 3.84GB | D12 |
| DiT | INT8 ConvRot | 5.41GB | D10、D13 |
| 文本编码器 | BF16 | 权重 16.79GB；全驻留需求 24+GB | O14、C2、C4 |
| 文本编码器 | INT8 | 权重/缓存约 10GB；全驻留需求 14+GB | C2、C4 |
| 文本编码器 | INT8 ConvRot（Abiray，SFT） | 8.45GB | D13 |
| 文本编码器 | NF4 | 权重/缓存约 6.5GB；全驻留需求 8+GB | C2、C4 |
| VAE | BF16/FP32 | 0.25GB | O14 |
| LoRA r8 + AdamW | FP32 | 约 0.297GB | 下面公式 |
| CUDA context / 驱动 / 碎片 | — | 约 0.5GB（推断） | 未在本机测量 |

“全驻留”是 AcademiaSD `TEXT_ENCODER_MODES` 的口径，包含模型与运行时开销；和 HF 文件字节数不是同一个口径。**不要把 BF16 权重 16.79GB 当成“能放进 8GB”的证据，也不要拿 NF4 的 6.5GB 权重去推算全驻留。**

INT6/INT4 GPTQ 与 INT8 ConvRot 的单文件都是 ComfyUI 推理格式（来源：D12、D13），不能直接作为 diffusers + PEFT 的 LoRA 训练基座；它们比 NF4 3.1GB 大。INT4 不是一律更大：sdNQ 动态 INT4 的 transformer 文件 2.72GB，比 NF4 小 0.38GB（来源：D15）；sdNQ 声明支持 1-16bit 量化训练与量化优化器（来源：D16），但 MOSS 上没有公开的 INT4 LoRA 训练实例，该仓库只给推理用法，训练前还要做 `convert_sdnq_model_to_training`。所以 NF4 仍是唯一有 8GB 口径公开实现的基线；INT4-sdNQ 只作对比探针。官方仓库只有 BF16 的 Base 与 SFT，没有官方 INT8/INT6/INT4。SimpleTuner 的 `nf4-bnb` 是训练框架内置的 diffusers BnB 配置（来源：C21、C22），和本仓现场量化同一条路线；它官方最小的 MOSS 预设是 24GB，没有 8GB 一手数据。AcademiaSD 的 NF4 仓库是预量化缓存（每层一个 safetensors + `QuantState`），不是标准 diffusers 检查点，只供它自己的训练器使用（来源：D14）；本仓按 `lib/krea2_nf4.py` 的既有路径从 BF16 现场量化，不依赖该缓存。

### LoRA 参数量与优化器状态

每个 block 的 6 个线性层，LoRA 参数量为 `r × Σ(in+out)`：

- q/k/v/o：4 × (3072+3072) = 24,576
- ffn_up_gate：3072 + 16384 = 19,456
- ffn_down：8192 + 3072 = 11,264
- 每 block 合计：55,296 / rank
- 42 blocks：2,322,432 / rank

| rank | LoRA 参数 | FP32 权重+梯度+AdamW m/v（4 份） | 导出 BF16 文件 |
|---:|---:|---:|---:|
| 8 | 18.58M | 0.297GB | 37.2MB |
| 16 | 37.16M | 0.595GB | 74.3MB |
| 32 | 74.32M | 1.189GB | 148.6MB |

计算依据：O7 的 `_Block` 维度；AcademiaSD 将 LoRA 和 AdamW 状态强制 FP32（来源：C3）。这是算术推算，不是实测；PEFT 可能还有少量额外 buffer，量级可忽略。

Fizgig 和 AI Toolkit 排除 block 22，实际是 41×6=246 个模块，LoRA 参数量约为上表的 41/42（rank 8 约 18.14M），差异可忽略（来源：C8、C9）。

### 激活与反向传播预留

anima_lora 的实测拟合公式（带 gradient checkpointing）给出每步在权重之外需要的显存：

```
reserve_GB = 1.5 + 0.6 × joint_tokens / 1024
joint_tokens = image_tokens + text_tokens
```

来源：C14。该公式是在约 4.4k joint tokens 上拟合的，外推到 1.2k/8k 有误差；它把“一个重算 block + 优化器/分配器增长”打包成 1.5GB 常数，适合做量级判断，不是硬门限。

图像 token 数 = (H/16) × (W/16)：512²=1024，768²=2304，1024²=4096（来源：O6）。文本 token 取官方长 caption 均值 235，以及 anima 实测的 455 作为社区长 caption 参考（来源：O6 Figure 3、C12）。

### 8GB 总预算表

计算式：`NF4 DiT 3.1 + LoRA r8 0.297 + reserve + CUDA/驱动 0.5`。表中的“8GB 余量”是相对总显存，不含 Windows 桌面/Electron 的占用；实际可用空闲显存还要减去桌面占用。每一项的来源：NF4 3.1GB=C2；LoRA 0.297GB=按 O7 尺寸的算术（FP32 口径见 C3）；reserve=C14 的公式；0.5GB=推断（未测量）；图像 token=O6。

| 分辨率 | 图像 token | 文本 token | joint | reserve | 进程预算 | 8GB 余量 | 判断 |
|---|---:|---:|---:|---:|---:|---:|---|
| 512² | 1024 | 235 | 1259 | 2.24GB | 6.13GB | 1.87GB | 可行 |
| 512² | 1024 | 455 | 1479 | 2.37GB | 6.26GB | 1.74GB | 可行 |
| 512² | 1024 | 4096 | 5120 | 4.50GB | 8.40GB | -0.40GB | 不可行（长 caption） |
| 768² | 2304 | 235 | 2539 | 2.99GB | 6.88GB | 1.12GB | 仅探针 |
| 768² | 2304 | 455 | 2759 | 3.12GB | 7.01GB | 0.99GB | 仅探针（压线） |
| 768² | 2304 | 4096 | 6400 | 5.25GB | 9.15GB | -1.15GB | 不可行 |
| 1024² | 4096 | 235 | 4331 | 4.04GB | 7.93GB | 0.07GB | 临界，不建议 |
| 1024² | 4096 | 455 | 4551 | 4.17GB | 8.06GB | -0.06GB | 不可行 |
| 1024² | 4096 | 4096 | 8192 | 6.30GB | 10.20GB | -2.20GB | 不可行 |

按本项目 2026-10-18 的硬约束（peak ≤7.0GB、free ≥1.0GB；红线 7.2GB / 0.8GB），按推导只有前两行（512²，文本 235/455 token）有预算空间：6.13-6.26GB 的进程预算叠加 Windows 桌面占用后，free 约 1.0-1.7GB；是否在 8GB 实机成立由 P4/P6 探针放行。768² 的 6.88-7.01GB 已压到 7.0GB 目标线，桌面一占就跌破 0.8GB 红线，因此只作实验探针；1024² 的 7.93GB+ 直接不成立。

这些数字是「推断」：用 anima_lora 的实测公式叠加 AcademiaSD 的 NF4 权重口径，不是 8GB 实机读数。它们与两家的实测方向一致：

- AcademiaSD 在 512²、rank 8 实测**低于 6GB**，比表中 6.13-6.26GB 还低，说明表中的 0.5GB CUDA/驱动预留偏保守（来源：C2）。
- Fizgig 在 1MP、NF4 纯训练实测 7.3GB，带预览 8.5GB；表中 1024² 的 7.93-8.06GB 与 7.3GB 同量级，但加上 Windows 桌面占用后就超过 8GB（来源：C8）。
- 1024² 的“临界”意味着：即使进程本身勉强 7.3-8.0GB，Windows WDDM + Electron 仍会把它推过 8GB；因此 8GB 不把 1024² 作为可用配置。

### 关键结论：哪些组件必须卸载

| 阶段 | 必须留在 GPU | 必须卸载/不加载 | 原因 |
|---|---|---|---|
| 预处理 | TE 的当前层、VAE、当前样本激活 | TE 的其余层可放 RAM；VAE 编码完即释放 | TE 权重 16.79GB、全驻留 24+GB，8GB 放不下整模型 |
| 训练 | NF4 DiT、LoRA、当前 block 激活 | **TE、VAE 完全不加载**；768²+ 可 swap 部分 DiT block | 训练只需缓存好的 embeds/latents |
| 采样 | 当前去噪的组件 | 按 sequential/component offload 在 CPU/GPU 间搬 | 采样需要 TE+VAE+DiT，8GB 必须 offload |

### 推荐配置与升级路径

**512²（8GB 默认）**

- NF4 DiT，rank 8/alpha 8，batch 1，grad accum 4，500 steps，LR 4e-4，cosine，warmup 100，gradient checkpointing 开（来源：C2、C3）。
- 预缓存 target_area 设为 512²，max_side 1536（AcademiaSD 默认），multiple 16；文本编码器用 `BF16_offload`（RAM 足够）或 NF4（RAM 紧张）（来源：C4）。
- 关闭训练内 preview；如果必须看效果，用 4-step turbo adapter，或者训练完单独采样（来源：C2、C7）。
- 关闭浏览器、视频、WebGL、Electron 重动画；训练前用 `nvidia-smi` 确认空闲显存 ≥7.3GB（推断/工程建议）。
- 实现口径（2026-10-19）：外部 `nvidia-smi` 7300 MiB 对应进程内 `mem_get_info` 7113 MiB（CUDA 上下文约 187 MiB），脚本内启动门槛取 7000 MiB；该门槛是训练脚本的预算检查，不是 UI 限制（老板已确认）。

**768²（仅探针，不进默认）**

- 进程预算 6.88-7.01GB（文本 235/455 token），已经压到 7.0GB 目标线；要同时保留 1.0GB 目标余量，训练前空闲需 7.88-8.01GB，8GB 卡在 Windows 桌面下无法满足。只有把 free 目标显式放宽到 0.5GB、文本 ≤235 token、关闭 preview 时才允许做实验探针；这不是可用配置。
- AcademiaSD 没有 768² 的 8GB 实测；Fizgig 的 NF4 1MP 纯训练 7.3GB 不能直接外推到 768² + Windows 桌面（推断）。
- 探针不达标就锁 512²，不靠 block swap 硬撑；NF4+swap 没有公开验证（见“未证实项”第 2 条）。

**1024²（8GB 不支持）**

- 进程预算 7.93-8.06GB，已经超过 8GB 总显存；即使纯训练勉强 7.3GB，叠加 Windows 桌面就过红线，加预览 8.5GB 更不可能（来源：C8；推断）。
- 使用 12GB+ 卡，或云 GPU；Fizgig 的产品最低 12GB 就是按 1024² 预览口径设的（来源：C6、C7）。
- 本项目 8GB 预设不开放 1024²；UI 只在检测到 ≥12GB 显存时允许选择，或作为显式实验项并强制先跑探针。

### VRAM 守卫（项目硬约束）

- 目标线：peak ≤7.0GB、free ≥1.0GB；红线：peak ≤7.2GB、free ≥0.8GB。
- 检查点：模型加载后、第 1 步后、之后每 50 步，读 `torch.cuda.mem_get_info()` 的 free 与 `torch.cuda.max_memory_reserved()`；`nvidia-smi` 用于系统级交叉核对。
- 超目标线：先 `empty_cache()` 复查；仍 <1.0GB 时按顺序降级——max_seq 降到 256/128 → rank 16 降 8 → 开 8-bit AdamW → 分辨率降一档 → 最后才评估 NF4+block swap（未验证）。
- 超红线：立即终止训练，报当前 free/peak 与已尝试的降级项；不静默继续。
- 512² + rank 8 + max_seq 256 是唯一默认组合；rank 16 必须由探针读数放行。

**质量升级**

- rank 16 在 512² 仍可能放得下：LoRA/优化器从 0.297GB 增到 0.595GB，进程预算约 6.4-6.6GB；但 8GB 余量降到 1.4-1.6GB，需要更干净的空闲显存（推断）。
- rank 32 在 512² 增加约 0.89GB，进程预算约 7.0-7.2GB，8GB 上风险明显，不建议作为 8GB 默认（推断）。

### 本机预检清单

1. `nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv`：按 512²/rank 8 的 6.13GB 进程预算 + 1.0GB 目标余量，训练前空闲必须 ≥7300 MiB；当前只有 4180 MiB，不关应用必然不达标（来源：L1；推论见 8GB 总预算表与 VRAM 守卫）。
2. 关闭浏览器、视频播放器、其他 Electron/游戏/WebGL 页面；按 7.3GB 空闲目标，桌面占用必须降到 0.7GB 以下。做不到就接受更低的 free 余量或改用云 GPU，不要把“能放下”当成“达标”。
3. 当前 RAM 空闲仅 8.2GB，低于 BF16 TE offload 约 17GB 权重（全驻留 24+GB）的驻留需求；不先释放内存就只能改用 NF4 TE 缓存（来源：L1；推断）。
4. 关闭主应用的重动画/预览渲染；KeepAlive 隐藏视图必须暂停 rAF、动画、轮询和 WebGL（项目规则；推断其对本场景的必要性）。
5. 用独立 venv，不污染全局 Python；建议 Python 3.13 + torch cu130（来源：C2；本机全局版本见 L2）。
6. 记录 `torch.cuda.max_memory_allocated()` 与 `nvidia-smi` 两条曲线；前者只反映 PyTorch 分配，后者才是系统级可用显存（推断/测量建议）。

## 卸载策略分阶段说明

### 总览

```
[预处理]
  Qwen3.5-9B BF16（GPU 放不下的层在 RAM）
        │  逐层/逐组编码
        ▼
  embeds (S,4096) bf16  ──► 磁盘/内存缓存
  FLUX.2 VAE（0.25GB，GPU）
        │  逐图编码
        ▼
  latent (128,H/16,W/16) ──► 磁盘/内存缓存
        │
        │  卸载 TE + VAE，empty_cache
        ▼
[训练]
  缓存 embeds + latent ──► NF4 DiT 3.1GB + LoRA 0.30GB
                          + gradient checkpointing
                          +（可选）block swap
        │
        ▼
  LoRA safetensors（约 37MB @ rank 8）
        │
        │  训练进程退出，释放优化器/激活
        ▼
[采样]
  重新加载 Base/SFT + TE + VAE
  8GB：sequential offload / ComfyUI / 另进程
```

### 预处理阶段

**目标**：把 16.79GB 权重的文本编码器和 0.25GB 的 VAE 用一次，然后把它们从 GPU 上彻底移除。

- 文本编码方式必须复刻官方 `encode_prompt`：Qwen chat template、`add_generation_prompt=True`、`enable_thinking=True`、`max_sequence_length=4096`、取 `last_hidden_state[0]`、不 padding（来源：O7）。缓存时如果用了不同的模板/是否开启 thinking/是否 padding，训练输入就会和推理分布不一致。
- AcademiaSD 的 `BF16_offload` 用 accelerate `device_map="auto"`，把 GPU 放不下的层放 CPU，剩余层在 GPU；这是精确 BF16，误差为 0（来源：C4）。
- Fizgig 的 stream 模式把 32 层逐层搬到 GPU，跑完一组 caption 再搬下一层；输出与常驻编码器逐 bit 相同，Fizgig 口径下约 15GB 的编码器可以在 8GB 卡上完成缓存（来源：C10）。
- TE 量化选项：BF16 精确；INT8 相对误差约 7-14%；NF4 约 20-30%（来源：C4）。**8GB 训练阶段不需要 TE 常驻，所以不要为了训练显存牺牲 TE 精度**：RAM ≥24GB 空闲时优先 BF16_offload；只有 RAM 紧张时才用 NF4。
- VAE 用 BF16 或 FP32 逐图编码；latent 做 2×2 patchify 和 BN 归一化，得到 DiT 直接消费的 128 通道表示（来源：C4、C13）。
- 编码完执行 `del te, tokenizer, vae`、`gc.collect()`、`torch.cuda.empty_cache()`；AcademiaSD 的代码就是这样做的（来源：C4）。anima_lora 的缓存模块头注释也明确写“训练永远不加载 TE（16.8GB）或 VAE”（来源：C13）。
- 缓存失效：TE 缓存绑定 caption 哈希/截断长度；latent 绑定源图 mtime 和分辨率 bucket；改 caption 只重编码该条，改分辨率会重编码 latent（来源：C4、C13）。

**缓存大小推算**（非实测；输入形状来自 O6 与 C13，计算按 `token × 4096 × 2 bytes` 的 BF16 embeds 和 `128 × H/16 × W/16 × 2/4 bytes` 的 latent）：

| 项 | 每条大小 | 1000 条 |
|---|---:|---:|
| embeds，235 token | 1.93MB | 1.93GB |
| embeds，455 token | 3.73MB | 3.73GB |
| embeds，4096 token | 33.55MB | 33.55GB |
| latent，512² bf16 | 0.26MB | 0.26GB |
| latent，512² fp32 | 0.52MB | 0.52GB |
| latent，1024² bf16 | 1.05MB | 1.05GB |
| latent，1024² fp32 | 2.10MB | 2.10GB |

文本缓存是磁盘/内存的主要项（推断）；4096 token 的长 caption 会把缓存放大一个数量级。8GB 场景建议把 caption 控制在几百 token，既省缓存也省训练激活。

### 训练阶段

- **DiT**：NF4 常驻 GPU，3.1GB；仅 LoRA 可训练，基座冻结（来源：C2、C3）。
- **LoRA + 优化器**：FP32，rank 8 约 0.30GB；这是 8GB 预算里第二大的固定项（来源：C3；算术推算）。
- **TE/VAE**：不加载；训练只读缓存（来源：C4、C13）。
- **Gradient checkpointing**：AcademiaSD 无条件开启；anima_lora 可选。8GB 512² 必须开；它用重算换激活，代价是 step 变慢（来源：C3、C14）。
- **Block swap**：Fizgig/anima_lora 支持；每个 BF16 block 约 0.211GB，INT8 约 0.105GB；NF4 在 Fizgig 中为 0（不做 swap）（来源：C8、C9）。8GB 512² 不需要；768² 以上才考虑。
- **Activation memory budget**：anima_lora 的 `--activation_memory_budget` 与 `--grad_checkpointing` 二选一；8GB 建议 checkpointing，而不是仅靠 budget，因为 budget 模式在 1024² 的实测仍到 13.1GB（来源：C12、C14）。
- **8-bit AdamW**：Fizgig 提供；rank 8 时只比 FP32 AdamW 省约 0.11GB，不是关键手段；Adafactor 在 MOSS 训练器中没有找到一手实现，不建议作为已验证选项（来源：C8）。
- **编译**：Fizgig 编译 42 个 block 可提速约 25%，但增加显存和 triton-windows 依赖；8GB 建议关闭（来源：C8、O12；工程建议）。
- **batch**：所有社区实现实际都是 batch 1；用 gradient accumulation 提高有效 batch（来源：C3、C14）。
- **preview**：训练内 preview 会额外加载 SFT/TE/VAE 并跑采样；Fizgig 的 NF4 1MP 预览峰值 8.5GB，按该口径会超过 8GB（推断）；8GB 关闭 preview（来源：C8）。

### 采样阶段

- 训练进程退出后，优化器状态、激活、checkpoint 中间量都会释放；采样需要重新加载 DiT + TE + VAE，三者的总权重在 BF16 下约 27.2GB，8GB 必须 offload（来源：O14）。
- 官方推理提供 `enable_model_cpu_offload`（组件级）和 `enable_sequential_cpu_offload`（顺序级）；后者更省显存、更慢，且禁用编译（来源：O2、O12）。
- 8GB 采样建议：
  - 用 ComfyUI/独立进程，避免和训练进程同时驻留；Comfy-Org 有 INT8 DiT 5.41GB、INT8 TE 9.75GB、W4A8 TE 7.34GB、VAE 0.25GB 的量化文件（来源：D10、D11）。
  - 或者用 sequential offload 跑 1024²；官方默认 CFG 3 需要两次 DiT forward/step，50 steps 在 8GB 上会很慢（来源：O2；未在本机实测）。
  - 预览优先用 4-step turbo adapter（AcademiaSD 口径），AcademiaSD 在 RTX 5080 上 1024²、4 steps 约 4 秒，28 steps CFG 约 43 秒；3070 Ti Laptop 会明显更慢（来源：C2；推断）。
- 采样阶段的显存峰值主要来自 1024² latent/attention 和 CFG 的两次 forward，不是权重本身；8GB 不要同时开 preview 和训练（推断）。

### 手段对照：官方支持 / 社区验证 / 仅推理 / 未发现

| 手段 | 官方支持 | 社区实现 | 对 8GB 的作用 | 证据 |
|---|---|---|---|---|
| NF4 量化 DiT | 否 | AcademiaSD、Fizgig | 10.16GB→3.1GB，第一关键 | C2、C3、C7 |
| INT8 ConvRot DiT | 否 | Fizgig、AI Toolkit、ComfyUI | 10.16GB→5.41GB，替代方案 | C8、C18、D10 |
| 文本编码器 CPU offload/逐层流式 | 推理有 offload；训练无 | AcademiaSD、Fizgig | 预处理阶段把 16.79GB 权重拆开 | C4、C10 |
| 预计算 embeds/latents 后卸载 TE/VAE | 否（无训练器） | 全部社区实现 | 训练阶段少 17GB，第一关键 | C4、C13 |
| Gradient checkpointing | 否 | AcademiaSD、anima_lora、Fizgig | 激活/反向从数 GB 降到约 2.2GB@512² | C3、C14 |
| Block swap | 否 | Fizgig、anima_lora | 768²+ 才需要；NF4+swap 未验证 | C8、C9、C15 |
| Activation memory budget | 否 | anima_lora | 可替代 checkpointing，但 8GB 不如 checkpointing | C12、C14 |
| 8-bit AdamW | 否 | Fizgig | rank 8 只省约 0.11GB，非关键 | C8 |
| torch.compile | 推理可选 | Fizgig、anima_lora | 提速但增显存/依赖；8GB 建议关 | C8、C12、O12 |
| Adafactor | 否 | 未发现 MOSS 实现 | 未验证，不推荐 | — |

## 训练目标模块与算法

### LoRA 挂载位置

| 模块 | 形状 | 是否训练 | 说明 |
|---|---|---|---|
| `layers.N.proj.q` | 3072×3072，无 bias | 是 | 注意力 Q |
| `layers.N.proj.k` | 3072×3072，无 bias | 是 | 注意力 K |
| `layers.N.proj.v` | 3072×3072，无 bias | 是 | 注意力 V |
| `layers.N.proj.o` | 3072×3072，无 bias | 是 | 注意力输出 |
| `layers.N.proj.ffn_up_gate` | 3072→16384，无 bias | 是 | 融合 up+gate，输出后 chunk 成两半 |
| `layers.N.proj.ffn_down` | 8192→3072，无 bias | 是 | FFN 输出 |
| `shared_block_modulation` | 3072→6×3072 | 否 | 所有 block 共享的六路调制 |
| `video_head_modulation` | 3072→2×3072 | 否 | 输出头调制 |
| `text_embedder` / `_TextProjection` | 4096→3072 + 2 blocks | 否 | 官方建议冻结文本侧；社区实现也不训练 |

来源：O7 的 `_Block` 与 `MOSSImageTransformer`；C3 的目标模块筛选；C8 的 `_MODULES`；C16 的 `TARGETS` 正则。42×6=252 个模块是 AcademiaSD/anima_lora 的口径；Fizgig/AI Toolkit 排除 block 22，为 41×6=246 个（来源：C9、C18）。AcademiaSD 的 NF4 转换只量化 `layers.` 下的线性层；`text_embedder`、`embedders`、`shared_block_modulation`、`video_head_modulation` 和 norm 保持 BF16（来源：C5），这与 Fizgig 的 `block_modules` 口径一致（来源：C8）。

**实现偏差（2026-10-19）：** `lib/moss_nf4.py` 将 `text_embedder.*` 一并 NF4 量化。该投影约 6 亿参数，BF16 常驻约 1.2GB；8GB 预算下保留 BF16 会直接越过目标，因此接受此偏差。

### Flow matching 目标

官方技术报告 Eq. 3（第 15 页）：

```
L_FM = E[ (1/Σ_i N_i) Σ_i Σ_{p=1..N_i} (1/C)
        || v_θ(z_{σ_i}, 1000σ_i, c_i)_p − (ε_i − z_{0,i})_p ||²_2 ]
```

即：模型预测速度，目标为 `noise − data`；timestep 使用 `1000σ`；损失只在图像 token 上算，文本 token 作为条件（来源：O6 Eq. 3；C3、C14 的实现一致）。

噪声采样（最终阶段）：截断 logit-normal，`μ=-1.09`、`s=0.95`、`cutoff=0.95`，并混入 1% 均匀采样；前两个阶段使用 shift 3/1、不同的 μ/s；推理 scheduler 默认 shift 5，训练 shift 1（来源：O6 Table 6、O7）。AcademiaSD 直接把这组常数写死为 `SIGMA_MU, SIGMA_S, SIGMA_CUTOFF, SIGMA_UNIFORM = -1.09, 0.95, 0.95, 0.01`（来源：C3）。

训练步骤（AcademiaSD/anima_lora）：

```python
sigma = sample_sigma(...)                 # 上述分布
noise = torch.randn_like(latents)
noisy = (1 - sigma) * latents + sigma * noise
target = noise - latents
pred = transformer(noisy, sigma * 1000, text_embeds, text_mask)
loss = mse_loss(pred.float(), target)
```

来源：C3、C14。

### Rank、alpha、LR 的社区取值

| 实现 | rank | alpha | scale | LR | 备注 |
|---|---:|---:|---:|---:|---|
| AcademiaSD | 8 | 8 | 1 | 4e-4 | 500 steps，cosine，warmup 100；8GB 实测口径 |
| Fizgig Fast | 16 | 16 | 1 | 1e-4 | 0.25MP，50 epochs |
| Fizgig Standard | 32 | 32 | 1 | 1e-4 | 0.5MP |
| Fizgig Style | 16 | 16 | 1 | 5e-5 | 0.5MP |
| anima_lora | 32 | 128 | 4 | 5e-5 | 1024²，16GB 卡 |
| 官方预训练 | — | — | — | 5e-5 | Muon+AdamW，非 LoRA，不可直接照搬 |

来源：C2、C8、C12、O6 Table 7。官方预训练是 hybrid Muon–AdamW，LR 5e-5、weight decay 0.01、grad clip 1.0、EMA 0.9999、warmup 2000；这是全参数预训练的超参，不是 LoRA 推荐值（来源：O6 Table 7）。8GB 默认建议 rank 8/alpha 8；rank 16 可以作为质量升级，但 8GB 余量会明显变小（推断）。

### 训练精度

- DiT 权重：NF4 存储；`Linear4bit(..., quant_type="nf4", compute_dtype=torch.bfloat16)`；`Params4bit` 带 `quant_state`，基座 `requires_grad=False`（来源：C3、C5）。
- LoRA 与 AdamW 状态：FP32；AcademiaSD 明确注释“8/16 位会丢失面部细节”（来源：C3）。
- 文本编码器：训练阶段不加载；预处理阶段 BF16 精确或量化缓存（来源：C4、C13）。
- VAE：训练阶段不加载；预处理用 BF16/FP32（来源：C4）。

### block 22 的差异

- 官方推理在负分支跳过 block 22，用于 CFG/SLG（来源：O2、O3）。
- Fizgig 和 AI Toolkit 因此把 block 22 排除在 LoRA 之外，避免 LoRA 改变 CFG 的对比；AcademiaSD 和 anima_lora 则训练全部 42 个 block（来源：C8、C9、C18、C3、C16）。
- 这不是官方训练规定；两种都可行，8GB 场景下 block 22 的参数量差异可忽略（推断）。

## 训练数据与文本编码器缓存

### Caption 形式

- 官方支持自然语言、tag 序列、JSON layout；官方 recaptioning prompt 要求输出 `caption.long`、`caption.medium`、`caption.short` 和 watermark boxes，并用 Gemma 4 / Qwen3.5 27B / Qwen3.5 35B-A3B 生成（来源：O3）。
- 官方预训练 caption 的 mean 长度：short 21、medium 77、long 235 token（来源：O6 Figure 3）。
- 社区训练器多用 `.txt`；anima_lora 可把 Anima caption 映射成 MOSS layout JSON，并保留 plain caption 以一定概率替换（来源：C12、C13）。
- 文本编码使用 Qwen chat template + `enable_thinking=True`，最大 4096 token；缓存必须与推理时的模板一致（来源：O7、C9）。

### 分辨率 bucket

- 官方：任意长宽比，边长 16 的倍数，0.25M–4M 像素；推荐 1M/1.5M/2M（来源：O3）。
- AcademiaSD：`bucket_size` 按 target_area、multiple=16、max_side=1536 计算；默认 target_area=768²，8GB 要改成 512²（262144）（来源：C4）。
- anima_lora：native aspect，边长 16 的倍数，面积不超过 `resolution²`（默认 1024²），从不放大；用 LANCZOS 覆盖+中心裁切（来源：C13、C16）。
- 8GB 建议 512²；训练分辨率低于官方推荐的 1M+，属于显存取舍，LoRA 在 1MP 采样时可能有分辨率偏移（推断/风险，未实测）。

### 缓存格式

| 实现 | embeds | latent | 失效条件 |
|---|---|---|---|
| AcademiaSD | `(S,4096)` bf16，`last_hidden_state`，不 padding | `(128,H/16,W/16)` bf16，patchify+BN 归一化 | caption 哈希/长度、源图 mtime、bucket |
| anima_lora | `(S,4096)` bf16，真实长度 | `(128,H/16,W/16)` fp32，patchify+BN 归一化 | caption_sha256、max_text_tokens、plain caption 哈希；latent 新于源图 |
| Fizgig | 训练时用缓存 caption/TE 输出 | 对应 latent | 由其缓存层管理 |

来源：C4、C13、C7。缓存里存的是 TE 输出和 VAE latent，不是 TE/VAE 权重；训练阶段不需要重新加载这两个模型。

### 9B 文本编码器能否缓存后完全释放？

**能。** AcademiaSD 在预缓存结束时 `del te, tokenizer`，并清空 CUDA cache；anima_lora 的缓存模块明确写“Training never loads the TE (16.8 GB) or the VAE”；训练循环只读 embeds/latents（来源：C4、C13、C14）。释放后 GPU 只保留 NF4 DiT + LoRA + 激活，这就是 8GB 能成立的前提。

注意：采样阶段仍需要 TE；8GB 上用 sequential offload 或 ComfyUI，不要把 TE 和训练进程同时常驻（来源：O2、C2；推断）。

## 与本仓 data/training-scripts 的复用映射

**先校正一个前提**：本工作树对 `mmcache|mm_cache|MMCache|multi_modal_cache` 检索没有字面命中，`git log --all -S'krea2_mmcache'` 也没有结果。你提到的 `krea2_mmcache` 如果指“文本 + latent 的多模态缓存”，本仓现有等价物是 `lib/krea2_cache.py` 的 `Krea2TextCache` 和 `ImageCaptionDataset(cache_latents=True)`；如果指另一个分支/工作树里的新模式，请给出路径。本文不虚构这个文件，也不建议为了对齐名字新建空壳模块。

### 复用总览

```
本仓 Krea2 现有件                          MOSS 需要的替换
─────────────────────────────────────────────────────────────
lib/krea2_cache.py                         lib/moss_cache.py
  Krea2TextCache（逐 caption npz + 指纹）    输出 (S,4096) BF16，Qwen3.5-9B
  ImageCaptionDataset(cache_latents=True)   FLUX.2 VAE + 2×2 patchify + BN
        │                                        │
        ▼                                        ▼
lib/krea2_nf4.py / convert_krea2_to_nf4.py  lib/moss_nf4.py
  bnb_api / Params4bit / Linear4bit          42×6 个 layers.N.proj.*
  v2 自包含文件 + 原子写                     非目标模块保持 BF16
        │                                        │
        ▼                                        ▼
lib/krea2_lora.py                           lib/moss_lora.py
  Krea2LoraLinear / Krea2LoraNetwork         目标扫描 252（或排除 block 22 的 246）
  NF4-safe apply_lora_dtype                  q/k/v/o/ffn_up_gate/ffn_down
        │                                        │
        ▼                                        ▼
lib/krea2_offloader.py                      lib/moss_offload.py
  ModelOffloader（已支持 Params4bit）         挂到 MOSSImageTransformer.layers
  krea2_mmdit.py 的 swap/checkpoint 调度      batch 1；skip_layers 需专门处理
        │                                        │
        ▼                                        ▼
lib/optimizer.py                            lib/optimizer.py（原样复用）
  AdamW / AdamW8bit / Adafactor               rank 8 时 8bit 只省约 0.11GB
```

### 逐项映射

| MOSS 需求 | 本仓现有件 | 可直接复用 | 必须改/验证 | 来源 |
|---|---|---|---|---|
| NF4 量化/加载 DiT | `lib/krea2_nf4.py`：`bnb_api()` 探测 `Linear4bit`/`Params4bit`/`QuantState`/`quantize_4bit`；手工构造 `Params4bit` + `Linear4bit`；`load_nf4_dit_into` 支持 v2 自包含和 v1 overlay，`strict=False, assign=True` | API 探测、`Params4bit` 构造、quant_state 处理、v2 格式、原子写 | 把 K2 的 264 个目标键换成 MOSS 的 42×6=252 个 `layers.N.proj.*`；非目标模块保持 BF16；不要改 K2 脚本，新增 MOSS sibling | R2、R3 |
| DiT NF4 文件格式 | `convert_krea2_to_nf4.py`：`QUANT_BLOCKSIZE=64`、`QUANT_TYPE="nf4"`、`quant_storage=torch.uint8`、metadata `krea2_nf4_version=v2` | 量化参数、目标键枚举、v2 metadata、临时文件 + `os.replace` | 替换键表；metadata 改成 MOSS 版本；校验 252 个目标都被替换，meta 参数清零 | R3 |
| block swap | `lib/krea2_offloader.py`：`is_params4bit_weight()` 识别 `bnb_quantized`，`Params4bit` 整体 `.to("cpu")`/`.to(device)`，非 4bit 走 `record_stream` + `copy_`；`ModelOffloader` 有 forward/backward hook | 整个 `ModelOffloader` 的调度、Params4bit 分支、backward hook | 挂到 `MOSSImageTransformer.layers`；42 层，合法 swap 1..40；MOSS forward 是按样本循环 + `skip_layers`，`ModelOffloader` 按 K2 的 forward 调度推断为“每个 block 每次 forward 只调用一次”，必须先用 batch 1 验证；K2 的 `enable_block_swap`/`prepare_block_swap_before_forward`/`switch_block_swap_*` 可照搬 API 形状 | R1、R7 |
| gradient checkpointing | `krea2_mmdit.py`：`torch.utils.checkpoint.checkpoint(block, ..., use_reentrant=False)` | `use_reentrant=False` 的写法、每 block 包装 | MOSS 官方 pipeline 没有内置 checkpointing；要在 per-sample 循环里包 `_Block`，并确认 `skip_layers` 分支不包；NF4 `Params4bit` 作为闭包输入是否可重入需实测 | R7、O7 |
| 文本缓存 | `lib/krea2_cache.py`：`Krea2TextCache`，逐 caption SHA256、npz、`fingerprint.json`、`is_valid`、`precache`、`preload_into_memory`、原子写 | 缓存目录结构、指纹/失效、原子写、懒加载、去重 | 编码器换成 Qwen3.5-9B；输出 `(S,4096)` BF16；指纹要含 tokenizer/chat template/`enable_thinking`/max 4096；取 `last_hidden_state[0]`、不 padding；K2 的 `select_layers` 不适用 | R4、O7 |
| latent 缓存 | `ImageCaptionDataset(cache_latents=True)` + `krea2_train_network.py` 的预缓存/读盘流程 | 数据集接口、cache_latents 开关、磁盘缓存 plumbing | VAE 换成 `AutoencoderKLFlux2`；latent 要 2×2 patchify + BN，得到 `(128,H/16,W/16)`；官方 VAE 默认 fp32，缓存可存 BF16/FP32；不能直接复用 K2 的 latent 形状 | R8、O7、O10 |
| LoRA 注入 | `lib/krea2_lora.py`：`Krea2LoraLinear` 包装 base（`nn.Linear`/`Linear4bit`），`Krea2LoraNetwork` 扫描/锁定/参数组，`apply_lora_dtype` | wrapper、multiplier/alpha 计算、参数组、NF4-safe dtype | 目标扫描改成 `layers.N.proj.{q,k,v,o,ffn_up_gate,ffn_down}`；252 或 246（是否排除 block 22）；`_Block.proj` 是 ModuleDict，路径遍历要处理 | R5、O7 |
| 优化器 | `lib/optimizer.py`：`create_optimizer` 支持 `adamw`、`adamw8bit`、`pagedadamw8bit`、`adafactor` 等 | 原样复用；8bit 需要 bnb | rank 8 时只省约 0.11GB，不作为 8GB 主要手段；Adafactor 未在 MOSS 训练器中验证 | R9、C8 |
| 训练编排 | `krea2_train_network.py`：pre-cache → `del encoder` → VAE CPU → `loading_device = "cpu" if blocks_to_swap` → NF4 load → LoRA 注入 → `enable_block_swap`/`move_to_device_except_swap_blocks`/`prepare_block_swap_before_forward` → checkpointing → optimizer → train | 整个顺序和 CLI/日志/错误路径 | 替换模型、编码器、VAE、目标模块；MOSS 没有 K2 的 `SingleStreamDiT`；训练循环的 batch 1 假设要保留 | R8 |

### 不能直接复用的部分

- `lib/krea2_encoder.py` 是 Qwen3-VL-4B 的 12 层 select-layers 条件编码器，输出 `(B, seq, 12, dim)`；MOSS 要 Qwen3.5-9B 的 `last_hidden_state` `(S,4096)`，语义和形状都不同，只能参考“加载-编码-释放”的流程。
- `data/training-scripts` 下没有可直接复用的 MOSS 采样器；K2 的采样/预览逻辑是 K2 专用。MOSS 要用官方 `MOSSImagePipeline`/`MOSSImageScheduler`，不能从 K2 复用。
- `krea2_support.py` 的 `scan_krea2_modules` 期望 264 个目标（40 + 28×8），与 MOSS 的 252 不同；新增 MOSS scanner，不要改 K2 的判据。
- `lib/krea2_offloader.py` 的 `ModelOffloader` 是 K2 上验证的；MOSS 的 per-sample 循环和 `skip_layers` 是新增风险，先做 P5 号探针。
- `krea2_mmcache` 没有字面命中；不要为了对齐名字新建一个空壳模块，先把 `Krea2TextCache` + latent cache 的语义映射跑通。

**接入顺序建议**：先在独立 Python 进程里复用 `krea2_nf4` + `Krea2TextCache` + `Krea2LoraNetwork` 跑通 512² 的 1 step，再把 `krea2_offloader` 的 Params4bit 分支接到 MOSS；不要一上来就同时改 NF4、swap、checkpoint、缓存四层。

## Windows 依赖与风险

### 依赖矩阵

| 依赖 | 要求 | 一手证据 | 8GB/Windows 风险 |
|---|---|---|---|
| Python | ≥3.10；AcademiaSD 安装 3.13.1 | O4、C2 | 本机全局 3.14.2；建议独立 venv，3.13 更接近已验证组合 |
| PyTorch | ≥2.9；cu130 Windows 轮子有 cp310–cp315 | O4、D4 | PyPI 的 win_amd64 torch 2.14.1 仅 124MB，Linux 同版本 555MB，推断 PyPI Windows 轮子不含 CUDA 运行时；CUDA 版必须用 download.pytorch.org/whl/cu130 |
| diffusers | ≥0.38；PyPI 最新 0.41.0（2026-10-06） | O4、D6 | 0.41.0 早于 MOSS 发布 10 天；若 `AutoencoderKLFlux2`/自定义 pipeline 导入失败，按 AcademiaSD 做法用 GitHub HEAD（推断/工程建议） |
| transformers | ≥5.3；PyPI 最新 5.20.1（2026-10-16） | O4、D7 | 本机全局 4.57.3 太旧，必须升级/独立环境 |
| accelerate | ≥1.10；最新 1.15.0 | O4、D8 | `device_map="auto"` + CPU offload 在 Windows 可用（C4 实测路径） |
| peft | AcademiaSD 使用；最新 0.21.2 | C3、D9 | LoRA/AdamW 走 PEFT；无官方最低版本 |
| safetensors | ≥0.6；本机 0.7.0 | O4、L2 | 低风险 |
| Pillow | ≥10 | O4 | 低风险 |
| bitsandbytes | 0.50.2，Windows x86-64 轮子，Python ≥3.10，PyTorch ≥2.4；CUDA 13.0–13.2 支持 sm86 | D1、D2 | RTX 3070 Ti Laptop 是 sm86，正好在支持列表；NF4 依赖 bnb，不能用纯 PyTorch 替代 |
| triton-windows | 3.8.0.post29，cp310–cp314 | D5 | 只有 torch.compile/inductor 需要；8GB 建议关闭 compile，可不装 |
| xformers / FlashAttention | 非必需 | O7 | pipeline 用 `F.scaled_dot_product_attention`，没有 xformers 依赖 |
| flash-linear-attention / causal-conv1d | 非必需 | C4 | Windows 没有现成包时，Qwen3.5 线性注意力回退到 PyTorch 参考实现，结果相同、更慢；预缓存可接受 |
| 驱动 | AcademiaSD 要求 580+ | C2 | 本机 610.88，满足 |
| 系统 RAM | 16GB 最低，32GB 推荐 | C2 | BF16 TE offload 需要约 17GB 权重驻留 RAM，全驻留口径 24+GB；本机 33.6GB，但当前空闲仅 8.2GB，需关闭应用 |
| 磁盘 | 官方全套 27.2GB；AcademiaSD 下载 20.2/13.2/9.9GB；Fizgig 文档文件求和约 35GB | O14、C2、C7 | 建议预留 ≥40GB，含缓存 |

### Windows 特有风险

1. **WDDM 共享显存**：`nvidia-smi` 的 used 包含桌面/浏览器/Electron；当前 8GB 卡已用 3.8GB，只剩 4.2GB（来源：L1）。训练进程预算 6.1-6.3GB，**不关闭桌面应用就一定 OOM**。
2. **Electron 自身占卡**：Chromium 合成、动画、WebGL、视频预览都会占显存。训练期间必须暂停 KeepAlive 隐藏视图的 rAF/动画/轮询/WebGL；不要在应用内同时跑 preview（项目规则；推断其对本场景的必要性）。
3. **CUDA context 开销**：每个 Python 进程首次 CUDA 初始化会占几百 MB；表中的 0.5GB 是推断值，未在本机测量。用 `nvidia-smi` 看系统级空闲，不要只看 `torch.cuda.max_memory_allocated()`。
4. **非 ASCII 路径**：本机仓库路径含中文（`D:\新建文件夹\...`）。Python/torch 通常能处理，但 Ninja/Triton/MSVC 等原生工具链对非 ASCII 路径更敏感；建议把 venv、`HF_HOME`、`TORCH_HOME`、缓存放在纯 ASCII 路径（如 `C:\moss-train`）。这是工程建议，未实测失败案例（推断）。
5. **bitsandbytes 与 CUDA 版本匹配**：bnb 0.50.2 支持 CUDA 11.8–12.6、12.8、13.0–13.2；本机现有 torch 2.9.1+cu126 在支持范围内，但 MOSS 还要求 transformers ≥5.3，且 diffusers/bnb 缺失，建议独立 venv 用 cu130 全家桶（来源：D2、L2）。
6. **PyPI torch 的 CUDA 陷阱**：Windows 上 `pip install torch` 默认拿到的 124MB 轮子很可能没有 CUDA；必须从 `https://download.pytorch.org/whl/cu130` 安装带 `+cu130` 的轮子（推断，基于轮子体积；官方索引见 D4）。
7. **编译依赖**：torch.compile 在 Windows 需要 triton-windows；8GB 建议 `--no-compile`/关闭 compile，既省显存也少一个依赖（来源：D5、C8；工程建议）。
8. **长 caption 的激活峰值**：4096 token 会把 512² 的 joint 推到 5120，进程预算 8.4GB，8GB 直接不可行；8GB 必须限制 caption 长度（推断，见预算表）。
9. **训练进程隔离**：训练应作为独立 Python 子进程运行，主进程只负责启动、取消、超时和日志；不要把 torch/训练循环加载进 Electron main 或 renderer。子进程 OOM/崩溃不能拖垮主应用（工程建议；项目边界）。
10. **`trust_remote_code` 供应链风险**：如果通过 HF 自定义 pipeline 加载模型并使用 `trust_remote_code=True`，等于执行模型仓库里的代码；Electron 应用应固定 commit/本地 vendor 并审计，或在隔离环境中运行，不能把远端代码当数据（工程/安全建议，推断）。

### 参考安装与配置（未执行）

以下仅是可复现的来源组合，本次调研没有执行安装或训练：

**路线 A：直接用 AcademiaSD（最接近已验证的 8GB 路径）**

- 按其 Windows 安装器安装 Python 3.13.1 + PyTorch 2.14 cu130（来源：C2）。
- MOSS-Image 预缓存设置：`target_area=262144`（512²）、`max_side=1536`、`multiple=16`、`text_encoder=BF16_offload`（RAM 足够时）。
- 训练设置：Base、500 steps、batch 1、grad accum 4、LR 4e-4、cosine、warmup 100、rank 8/alpha 8、preview_every 0。
- 参考源码：`scripts/1_pre_cache_mossimage.py`、`scripts/2_train_lora_mossimage.py`（来源：C3、C4）。

**路线 B：自建 venv（用于接入 Electron/Python 子进程）**

```bat
py -3.13 -m venv C:\moss-train\venv
C:\moss-train\venv\Scripts\python -m pip install --upgrade pip
C:\moss-train\venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1 torchvision==0.29.1
C:\moss-train\venv\Scripts\pip install "diffusers>=0.38" "transformers>=5.3" "accelerate>=1.10" "safetensors>=0.6" "Pillow>=10" "peft>=0.18" "bitsandbytes>=0.50"
```

最低版本来自官方模型卡（来源：O4）；具体版本会随 PyPI 漂移，安装后必须记录 `pip freeze`。`bitsandbytes>=0.50` 在 Windows 上会拿到 0.50.2 的 `py3-none-win_amd64` 轮子（来源：D1）。

## 风险与必须先跑的探针

本次调研**没有执行安装、转换、训练或任何 CUDA 分配**；以下探针是接入前的顺序门禁，前一个失败不要进下一个。探针先把“结构正确”与“数值正确”分开，再谈 8GB。

### 风险清单

| 风险 | 影响 | 现有证据 | 缓解 |
|---|---|---|---|
| NF4 + block swap 组合未验证 | 可能出现权重损坏、梯度错位或峰值反而升高 | Fizgig NF4 路径不做 swap；AcademiaSD 无 swap；anima 是 BF16+swap（C8、C9、C12） | 把 swap 设为可选升级项；先跑 P5；512² 默认不开 |
| MOSS forward 是 per-sample 循环 + `skip_layers` | `ModelOffloader` 的“每 block 一次”假设可能失效；skip 层可能让 swap 队列错位 | 官方 `pipeline_moss_image.py`（O7）；本仓 `ModelOffloader`（R1） | batch 1；skip_layers 只用于推理/负分支；训练路径先禁用 skip；P5 用 1 block 对照 |
| TE 缓存模板不一致 | 训练输入与推理分布不一致，LoRA 效果下降且难定位 | 官方 `encode_prompt` 模板（O7）；社区缓存实现（C4、C13） | P2 用固定 caption 对比官方 `encode_prompt` 与缓存输出 |
| latent 预处理不一致 | 形状对但数值错，loss 异常 | 官方 VAE + patchify + BN（O7、C4、C13） | P3 用固定图对比官方预处理与缓存 |
| NF4 对 LoRA 质量的影响 | 可能损失细节，尤其面部 | AcademiaSD 没有 NF4 vs BF16 的 A/B（C2、C3） | 先跑 512² 短训练，固定 prompt 对比；不把 NF4 当成“无损” |
| Windows WDDM + Electron 占卡 | 训练 OOM 或系统级抖动 | 本机 free 4180 MiB（L1） | 训练前关闭 GPU 应用；P6 记录系统级峰值；VRAM 守卫 |
| `trust_remote_code` | 执行模型仓库代码，供应链风险 | 官方自定义 pipeline（O7） | 固定 commit/本地 vendor；隔离子进程；不要在主进程 import |
| 长 caption 激活 | 512² 也可能到 8.4GB | 预算表（O6、C14） | 8GB 限制 caption 长度/截断；先用 235 token 级 |
| 非 ASCII 路径 | 原生工具链可能失败 | 本机路径（L1） | venv/HF_HOME/TORCH_HOME 放 ASCII 路径；P0 验证 |

### 探针顺序（全部未执行）

| 顺序 | 探针 | 目的 / 命令要点 | 通过标准 | 依据 |
|---:|---|---|---|---|
| P0 | 环境与空闲显存 | 独立 venv；`python -c "import torch, transformers, diffusers, bitsandbytes, peft"`；`nvidia-smi`；`pip freeze` | 版本满足 O4；`Linear4bit`/`Params4bit`/`quantize_4bit`/`AdamW8bit` 可导入；空闲显存 ≥7.3GB（512² 目标） | O4、D1、D2、L1 |
| P1 | NF4 转换/加载 round-trip | 用 R2/R3 的 MOSS 版把 transformer 量化并重载；遍历 `named_modules()` 断言 252 个 `Linear4bit`、非目标 BF16、无 meta 参数；用固定 dummy 输入跑一次 forward | 全部目标命中、无 meta、输出 finite；记录与 BF16 的 max abs diff（先记录，不设质量门限） | R2、R3、C5 |
| P2 | TE 缓存一致性 | 固定 3 条 caption，分别走官方 `encode_prompt`（chat template、thinking、无 padding、`last_hidden_state[0]`）和缓存路径；比较 shape/dtype/max abs diff | 同权重同模板时误差为 0；换 NF4 TE 时记录误差 | O7、C4 |
| P3 | latent 一致性 | 固定 1 张图，官方 VAE encode → 2×2 patchify → BN，与缓存路径对比 | shape `(128,H/16,W/16)`、dtype 一致；同权重 max abs diff 记录 | O7、C4、C13 |
| P4 | 512² 单步显存 | NF4 + LoRA rank 8 + checkpointing，batch 1，1 step；记录 `torch.cuda.max_memory_allocated()` 与 `nvidia-smi` 峰值 | 进程峰值 <6.3GB 且系统 free ≥1.0GB 才进入 100-step；0.8-1.0GB 只允许短探针；低于 0.8GB 立即停止 | C2、C3、C14 |
| P5 | block swap 正确性 | 同一输入/同一权重，swap 0 vs swap 1 vs swap 12，batch 1；比较 forward 输出与 LoRA 梯度；再测 `skip_layers` 场景 | forward 数值一致（记录 max abs diff）、梯度非零且无 NaN；若 skip 层导致队列错位，记录并禁用该组合 | R1、R7、C9、C15 |
| P6 | 100-300 step 过拟合 | 5-10 张固定图，512²，rank 8；每 50 step 记录 free/peak/step 时间/loss | loss 明显下降；LoRA 能被 ComfyUI/官方 pipeline 加载；无 OOM | C2、C3 |
| P7 | 768² 探针（可选） | 只有 P4/P6 通过且空闲 ≥7.5GB 才跑；不先跑 1024² | 记录峰值/step 时间；不达标就锁 512² | C8、C2 |
| P8 | Electron 子进程集成 | 主进程启动/取消/超时 Python 子进程；训练中打开/关闭 Electron 页面；记录系统级 free | 子进程崩溃不拖垮主应用；无孤儿进程；日志脱敏；free 不低于目标线 | 项目边界、L1 |

P4 的 6.3GB 是推导目标，不是实测门限；如果实测略高但系统 free ≥0.8GB（红线），先记录再决定，低于 0.8GB 不继续。P5 的容差也不要预先编一个数：先看同权重同输入下的 max abs diff，再按 dtype 和实际分布确定。

## 本项目接入面（实现清单）

以下是建议落点，本次调研**没有创建或修改任何代码文件**；复用细节和“不能直接复用”的边界见上一节。`krea2_mmcache` 在本工作树和历史中均无字面命中，对应语义由 `Krea2TextCache` + latent cache 承担，不新建空壳模块。

- Python 后端：`data/training-scripts/moss_train_network.py` + `lib/moss_encoder.py`、`moss_cache.py`、`moss_nf4.py`、`moss_lora.py`、`moss_offload.py`、`moss_vram_guard.py`、`moss_sampling.py`；block swap 复用 `lib/krea2_offloader.py`（已支持 `Params4bit`），但必须先过 P5 探针。
- IPC/主进程：`utils/main/ipc/mossTrainingConfig.js`，在 `trainingConfigBuilder.js` 注册 `moss_image` 路由，`trainingEnvManager.js` 提升 `TRAINING_SCRIPTS_REVISION`。
- UI：`trainingTypes.ts` 增 `'moss_image'` 与 `MossTrainingConfig`，新增 `mossParams.ts`、`MossTrainingSection.tsx`，同步 `ModelPathSection.tsx`、`trainingLaunchParams.ts`、`trainingReducer.ts`。
- 部署：`.gitignore` 为新脚本/lib 加 allow 规则；`data/training-scripts/README.md` 更新模块清单。
- 测试：TS 配置/参数/组件测试，Python 合同测试，VRAM 守卫行为不变量；变异证据按项目规范落盘。
- 文档：本文件 + `docs/README.md` 登记。

## 未证实项与待实测项

以下内容**没有一手实测**，不能写成既定事实：

1. **8GB 在 768²/1024² 的真实可行性**：只有 512²（AcademiaSD <6GB）和 1MP 纯训练 7.3GB（Fizgig，12GB 产品）两个锚点；768²/1024² 在 8GB + Windows 桌面下的峰值未测。
2. **NF4 + block swap 组合**：Fizgig 的 NF4 路径不做 swap（每 block 0.0GB），AcademiaSD 没有 swap，anima_lora 是 BF16+swap；没有“NF4+swap”的公开实现或实测。
3. **RTX 3070 Ti Laptop 的实际 step 时间**：AcademiaSD 的 1.0 s/step 是 RTX 5080；Fizgig 是 5090；anima_lora 是 5070 Ti 16GB。3070 Ti Laptop 8GB 的吞吐未测，不能线性外推。
4. **Windows 桌面/Electron 同时运行时的可用显存**：本机当前只剩 4.18GB，但训练时应用会做什么（动画、预览、WebGL）未测量；需要实机跑 512² 并记录 `nvidia-smi` 峰值。
5. **NF4 DiT 对 LoRA 质量的影响**：AcademiaSD 用 NF4 训练，但没有公开 NF4 vs BF16 的 LoRA 质量对比；NF4 权重误差对梯度的长期影响未量化。
6. **文本编码器量化的质量代价**：INT8 7-14%、NF4 20-30% 的嵌入相对误差是 AcademiaSD 的测量；这些误差对最终 LoRA 的影响未做 A/B。8GB 训练不需要 TE 常驻，建议优先 BF16_offload，而不是量化 TE。
7. **AI Toolkit 的 MOSS 显存**：没有找到公开的 8GB/12GB 数字；它的 INT8 ConvRot8 不能套用 AcademiaSD 的 NF4 3.1GB/6GB 数据。
8. **`moss_image:edit`**：AI Toolkit registry 有配置，但官方明确当前模型不支持参考图条件/图像编辑；该配置的能力和显存均未验证。
9. **diffusers 0.41.0 与 MOSS 自定义 pipeline 的兼容性**：本次没有安装运行；官方模型卡只给 `diffusers>=0.38`，AcademiaSD 用 GitHub HEAD。若导入失败，应回退到 HEAD。
10. **8-bit AdamW / Adafactor 的实际收益**：8-bit AdamW 在 rank 8 只省约 0.11GB（算术推算）；Adafactor 未找到 MOSS 实现。两者都不应作为 8GB 的主要手段。
11. **block 22 是否应该排除**：Fizgig/AI Toolkit 排除，AcademiaSD/anima_lora 不排除；没有公开的 A/B 质量对比。
12. **训练分辨率 512² 对 1MP 采样的影响**：Fizgig Fast 预设用 0.25MP，但 LoRA 在 1MP 推理时是否细节不足未测；这是 8GB 取舍的已知风险。
13. **文本缓存大小**：表中的缓存大小是按 tensor 形状推算，未计 safetensors 头、metadata、文件系统块；实际磁盘占用会略高。
14. **“9B”文本编码器的精确参数量**：官方命名 Qwen3.5-9B；HF `text_encoder` BF16 文件 16.79GB，按 BF16 反推约 8.39B 参数，可能是因为不含 lm head/部分模块，未核对官方参数表。

建议的实测顺序（按风险/收益）：

1. 在 3070 Ti Laptop 上跑 AcademiaSD 512²、rank 8、NF4，记录 `nvidia-smi` 峰值、`torch.cuda.max_memory_allocated()`、step 时间、是否 OOM。
2. 同一数据集跑 BF16_offload 与 NF4 TE 缓存，比较嵌入误差和最终 LoRA 的 3-5 个固定 prompt 出图。
3. 512² 训练、1024² 采样，检查分辨率偏移；再决定是否需要 768² 或云 GPU。
4. 如果必须 768²，先试 rank 8 + checkpointing + 关闭 preview；仍 OOM 再评估给 NF4 模型加 block swap（需要改代码，未验证）。

## 参考来源

> 以下所有 URL 的访问日期均为 2026-10-18。

### 官方

| ID | URL |
|---|---|
| O1 | https://github.com/OpenMOSS/MOSS-Image |
| O2 | https://github.com/OpenMOSS/MOSS-Image/blob/main/README.md |
| O3 | https://github.com/OpenMOSS/MOSS-Image/blob/main/USERGUIDE.md |
| O4 | https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base |
| O5 | https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT |
| O6 | https://github.com/OpenMOSS/MOSS-Image/blob/main/paper/MOSS_Image_Technical_Report.pdf |
| O7 | https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/pipeline_moss_image.py |
| O8 | https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/transformer/config.json |
| O9 | https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/text_encoder/config.json |
| O10 | https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/vae/config.json |
| O11 | https://huggingface.co/OpenMOSS-Team/MOSS-Image-Base/blob/main/model_index.json |
| O12 | https://github.com/OpenMOSS/MOSS-Image/blob/main/inference_runtime.py |
| O13 | https://github.com/OpenMOSS/MOSS-Image/blob/main/comfyui/README.md |
| O14 | https://huggingface.co/api/models/OpenMOSS-Team/MOSS-Image-Base?blobs=true （文件大小；SFT 同构，https://huggingface.co/api/models/OpenMOSS-Team/MOSS-Image-SFT?blobs=true） |

### 社区实现

| ID | URL |
|---|---|
| C1 | https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio |
| C2 | https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/blob/main/README.md |
| C3 | https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/blob/main/scripts/2_train_lora_mossimage.py |
| C4 | https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/blob/main/scripts/1_pre_cache_mossimage.py |
| C5 | https://github.com/AcademiaSD/AcademiaSD_LoRAlab-TrainerStudio/blob/main/tools/mossimage/5_conversor_MossImage_NF4.py |
| C6 | https://github.com/shootthesound/Fizgig |
| C7 | https://github.com/shootthesound/Fizgig/blob/master/docs/MOSS_IMAGE.md |
| C8 | https://github.com/shootthesound/Fizgig/blob/master/src/fizgig/families/moss_image.py |
| C9 | https://github.com/shootthesound/Fizgig/blob/master/src/fizgig/moss_image/driver.py |
| C10 | https://github.com/shootthesound/Fizgig/blob/master/src/fizgig/moss_image/embedder.py |
| C11 | https://github.com/shootthesound/Fizgig/releases/tag/v8.5.0 |
| C12 | https://github.com/sorryhyun/anima_lora/blob/main/docs/experimental/moss_lora.md |
| C13 | https://github.com/sorryhyun/anima_lora/blob/main/library/moss/cache.py |
| C14 | https://github.com/sorryhyun/anima_lora/blob/main/library/moss/train.py |
| C15 | https://github.com/sorryhyun/anima_lora/blob/main/library/runtime/blockswap.py |
| C16 | https://github.com/sorryhyun/anima_lora/blob/main/library/moss/requests.py |
| C17 | https://github.com/ostris/ai-toolkit |
| C18 | https://github.com/ostris/ai-toolkit/blob/main/toolkit/models/registry.py |
| C19 | https://github.com/ostris/ai-toolkit/blob/main/extensions_built_in/diffusion_models/moss_image/moss_image.py |
| C20 | https://github.com/huggingface/diffusers/tree/main （main 树检索 3399 个路径，无 `moss` 路径） |
| C21 | https://github.com/bghira/SimpleTuner （`simpletuner/examples/moss_image-*.peft-lora`，最小 24GB 预设） |
| C22 | https://github.com/bghira/SimpleTuner/blob/main/documentation/quickstart/MOSS_IMAGE.md |

### 依赖与发行包

| ID | URL |
|---|---|
| D1 | https://pypi.org/project/bitsandbytes/ |
| D2 | https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/docs/source/installation.mdx |
| D3 | https://pypi.org/project/torch/ |
| D4 | https://download.pytorch.org/whl/cu130/torch/ |
| D5 | https://pypi.org/project/triton-windows/ |
| D6 | https://pypi.org/project/diffusers/ |
| D7 | https://pypi.org/project/transformers/ |
| D8 | https://pypi.org/project/accelerate/ |
| D9 | https://pypi.org/project/peft/ |
| D10 | https://huggingface.co/Comfy-Org/MOSS-Image |
| D11 | https://huggingface.co/Comfy-Org/Qwen3.5 |
| D12 | https://huggingface.co/tsolful/MOSS_Image_INT6_INT4GPTQ |
| D13 | https://huggingface.co/Abiray/MOSS-Image-SFT-INT8-convrot |
| D14 | https://huggingface.co/AcademiaSD/MOSS-Image-NF4-for-LoRA-Training |
| D15 | https://huggingface.co/OzzyGT/MOSS_Image_SFT_sdnq_dynamic_4bit （transformer 2.72GB、TE 5.52GB、VAE 0.23GB） |
| D16 | https://github.com/Disty0/sdnq （量化训练与量化优化器支持） |

### 本机实测

| ID | 命令/来源 | 结果 |
|---|---|---|
| L1 | `nvidia-smi`；`node -e` 读 `os.totalmem/freemem` | RTX 3070 Ti Laptop，8192 MiB，驱动 610.88，compute 8.6；研究时 used 3838 / free 4180；2026-10-18 19:40 关闭 dev app 后复测 used 3381 / free 4637；RAM 33.6GB（31.26GiB），free 8.2GB（19:40 复测 7.93GiB） |
| L3 | 2026-10-18 20:21，`D:\新建文件夹\services\data\training-env\Scripts\python.exe -I D:\moss-train\nf4_probe.py` | bitsandbytes 0.50.2 在 RTX 3070 Ti Laptop（CC 8.6）上 `quantize_4bit(nf4)` / `dequantize_4bit` 成功，反量化平均绝对误差 0.0728；`Linear4bit(512→512)` 前向+反向成功，输入梯度存在，峰值 9.9 MiB。NF4 是 4bit 存储 + BF16 计算，不要求硬件原生 FP4。 |
| L2 | `python -c "import torch, transformers, accelerate, peft, safetensors"` | Python 3.14.2；torch 2.9.1+cu126（CUDA available）；transformers 4.57.3；accelerate 1.12.0；peft 0.18.0；safetensors 0.7.0；diffusers/bitsandbytes 未安装 |

### 本仓训练脚本（只读核对，未修改）

以下路径相对本 worktree 根 `data/training-scripts/`；本次调研只读查看，没有改动这些文件。

| ID | 路径 | 复用点 |
|---|---|---|
| R1 | `lib/krea2_offloader.py` | `ModelOffloader`、`Params4bit` 整体搬运、backward hook |
| R2 | `lib/krea2_nf4.py` | `bnb_api`、`Params4bit`/`Linear4bit` 构造、v2 加载 |
| R3 | `convert_krea2_to_nf4.py` | NF4 转换、目标键枚举、原子写、v2 metadata |
| R4 | `lib/krea2_cache.py` | `Krea2TextCache` 的指纹/原子 npz/懒加载 |
| R5 | `lib/krea2_lora.py` | `Krea2LoraLinear`/`Krea2LoraNetwork`/`apply_lora_dtype` |
| R6 | `lib/krea2_support.py` | 目标扫描/`is_krea2_target_linear` 的写法参考 |
| R7 | `krea2_mmdit.py` | `enable_block_swap`/`move_to_device_except_swap_blocks`/checkpoint 调度 |
| R8 | `krea2_train_network.py` | 预缓存→卸载→NF4 加载→LoRA→swap→optimizer 的顺序 |
| R9 | `lib/optimizer.py` | `create_optimizer` 的 AdamW8bit/Adafactor 支持 |
| R10 | `README.md` | 训练脚本部署事实源与上游目录边界 |

`krea2_mmcache` 在上述文件和 `git log --all -S'krea2_mmcache'` 中都没有字面命中；本文按 `Krea2TextCache` + `ImageCaptionDataset(cache_latents=True)` 的语义映射，不把它当作已存在的模块。
