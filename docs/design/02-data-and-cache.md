# 02 数据预处理、文本编码与缓存

相关文件：`moss_train_network.py`（预缓存编排）、`lib/dataset_manifest.py`、`lib/dataset.py`、`lib/moss_encoder.py`、`lib/moss_cache.py`。

## 1. 为什么必须预缓存

训练阶段不能同时驻留 Qwen3.5-9B（BF16 约 16.8 GB / NF4 约 6 GB 显存）和 FLUX.2 VAE。设计前提是：

1. 启动时扫描数据集（加上 `sample_prompts`、负向提示词、空 caption），用文本编码器编码并落盘。
2. VAE 逐图编码成 DiT latent 并落盘。
3. 释放文本编码器、VAE 回 CPU；训练循环只读磁盘缓存。

因此 `shuffle_caption` 与 `random_crop` 被入口直接拒绝：前者会让每个排列都需要单独编码，后者会让缓存只保存一次裁剪结果。

## 2. 数据集与 caption 语义

### 单目录 / 多源 manifest

- 单目录：`[dataset] train_data_dir` + `caption_extension` + `repeats` 等，由 `load_dataset_sources` 包装成一个 `DatasetSource`。
- 多源：`dataset_manifest` 指向 JSON，严格 schema：
  - 顶层只允许 `schemaVersion`、`datasets`。
  - 每个 source 只允许 `id`、`imageDir`、`conditioningDataDir`、`repeats`、`classTokens`、`captionExtension`、`captionPrefix`。
  - 目录路径相对 manifest 所在目录解析；`id` 唯一；`repeats` 为正整数；caption 扩展名以 `.` 开头。
- 样本按来源与路径排序扫描，按 `repeats` 展开；每个样本保留 `source_id`、像素/定位信息与 `sample_index`。
- 分桶：`ImageCaptionDataset` 按 `enable_bucket`、`min/max_bucket_reso`、`bucket_reso_steps` 计算目标分辨率；`MossLatentDataset` 把 `bucket_key_for_index` 委托给基础数据集，因此 `BucketBatchSampler` 直接在 latent 缓存上按桶组批。

### Caption 解析（`lib/dataset.py:_find_caption`）

- 优先读取图片同名的 `caption_extension`（默认 `.txt`）。
- `.json` 或内容以 `{`/`[` 开头的 `.txt` 会尝试 JSON 解析：
  - 支持 `{"text": ...}`、`{"caption": "..."}`、`{"caption": {"long": ..., "medium": ..., "short": ...}}`。
  - 嵌套结构按 `long → medium → short` 取第一个非空字符串。
  - 解析失败或无可识别字段时回退原始文本。
- 缺失 caption 文件时回退 source 的 `classTokens`；`captionPrefix` 自动补一个空格后拼在 caption 前。
- `trigger_word` 只在基础数据集 `legacy_mode` 下把触发词移动到 tag 列表首位（MOSS 预缓存路径使用相同拼接规则，见 `_dataset_captions` 与 `MossLatentDataset._caption_for`）。
- `caption_dropout_rate > 0` 时训练取样本阶段有概率把 caption 替换为 `""`；空 caption 在文本编码阶段也有对应缓存条目（必须提前 precache `""`）。

## 3. 文本编码器（`lib/moss_encoder.py`）

### 加载

- `load_moss_text_encoder(path, tokenizer_path, dtype, device, quant, config)`：
  - `quant="nf4"`：用 `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)`，`device_map={"": device}` 整机放在目标 device。
  - `quant="none"`：BF16 权重约 18 GiB，CUDA 上使用 `device_map="auto"` + `max_memory={GPU: 3072MiB, cpu: 24576MiB}`，大部分层在 CPU，编码明显变慢；CPU device 则直接 `.to(device)`。
  - `local_files_only=True`，不访问网络（`build_text_encoder_load_kwargs` 是纯函数，便于测试）。
- 文本编码器精度 `_text_encoder_dtype()` 与训练混合精度解耦：机器支持 BF16 用 `bf16`，否则 `fp16`；不会使用 fp32（否则 9B 权重/激活会卡在预缓存）。
- `resolve_tokenizer_path(model_dir, text_encoder_path)` 依次检查：`moss_tokenizer` 自身、其 `tokenizer/`、TE 目录、TE 的 `tokenizer/`，必须存在 `tokenizer.json` / `tokenizer_config.json` / `vocab.json` 之一。

### 编码约定（与官方 pipeline 对齐）

```python
messages = [{"role": "user", "content": prompt}]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=config.enable_thinking,   # tokenizer TypeError 时降级并告警一次
)
inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=config.max_length)
hidden = model(**inputs, use_cache=False, return_dict=True).last_hidden_state[0]  # [S, 4096]
```

- **逐条前向、不 padding 单条输入**：避免 Qwen GDN 的 padding 影响；`MossTextConditioner.forward(list[str])` 再把多条右填充成一个 batch 并返回 bool mask。
- 每条样本 mask 全 True（长度等于实际 token 数）；训练时用 mask 取有效嵌入，再按 batch 内最长长度 padding 成 `[B,max_n,4096]`。空字符串仍然产生模板 token，不是 0 token。
- `release_text_encoder`：把模型移回 CPU（忽略不支持 `.to` 的异常）、删除引用、`gc.collect()`、清 CUDA cache。

## 4. 文本缓存（`MossTextCache`）

- 文件：`<cache_dir>/text_<sha16(caption)>.npz`，内容 `embeds: float32 [S,4096]` + `mask: bool [S]`。
- 原子写：先写 `.tmp` 再 `os.replace`。
- 指纹 `fingerprint.json` 绑定：
  - 编码器绝对路径、tokenizer 绝对路径
  - `max_text_length`
  - 编码 dtype
  - `moss_text_encoder_quant`（`nf4`/`none`）
  - `enable_thinking` 开关
  - `MOSS_TEXT_CACHE_TEMPLATE_VERSION = "moss-v1"`
- 指纹或模板版本不匹配时，构造缓存对象即清空旧 `.npz` 并重写指纹。
- `get(caption, device, dtype)` 返回 `([1,S,4096], [1,S] bool)`；npz 损坏或缺失时删除坏文件并抛 `KeyError`（调用方提示先预缓存）。
- `precache(captions, encoder)` 去重（空字符串排最后）并跳过已存在条目；每 `progress_every=20` 条打印进度与命中统计，返回 `{encoded, cached, total}`。
- 训练入口收集的 captions 集合包含：数据集全部 caption + 所有采样提示词 + 所有行内负向提示词 + 全局 `sample_negative_prompt` + `""`。

## 5. DiT latent 转换与缓存（`MossLatentCache`）

### 2×2 patchify、BN 与反变换

FLUX.2 VAE 输出 32 通道、1/8 下采样的 latent；MOSS DiT 需要 128 通道、1/16 下采样：

```text
encode_pixels_to_dit_latents(vae, pixels, sample=True):
  z = vae.encode(pixels).latent_dist.sample()      # [B,32,H/8,W/8]
  patchify: reshape(B, C, h/2, 2, w/2, 2).permute(0,1,3,5,2,4).reshape(B, C*4, h/2, w/2)
  BN normalize: (patched - mean) / sqrt(running_var + eps)   # vae.bn 的 128 通道统计
```

通道顺序是 `(c, patch_y, patch_x)`；`decode_dit_latents_to_pixels` 先反 BN，再 `reshape(B, C/4, 2, 2, h, w).permute(...).reshape(B, C/4, 2h, 2w)` 后 `vae.decode`。`vae.bn` 缺失会直接 `RuntimeError`。

### 缓存键与指纹

- 样本键：`latent_<sha1(abs_path|mtime_ns|size|WxH|source_id)>.npz`，内容单个 `latent`（保存为 fp32）。
- 缓存目录指纹 `MossLatentCache.build_fingerprint(vae_path, dtype)`：VAE 路径 + dtype + `MOSS_LATENT_CACHE_TEMPLATE_VERSION = "moss-v2"`；不匹配时清空旧 `.npz`。
- v2 语义：**只缓存规范朝向 + 中心裁剪**（预缓存调用 `base._load_and_process_image(..., _flip=False, _random_crop=False)`）。`flip_aug` 由 `MossLatentDataset` 在读取后随机调用 `flip_dit_latents`。
- `precache_latents(base, cache, vae, device)` 遍历 `base.samples`，按分桶解析目标尺寸，跳过已有条目；编码在 `torch.no_grad()` 下；结束后 `vae.to("cpu")`。返回 `{encoded, cached, total}`。
- 损坏 npz 会删除并返回 `None`；`MossLatentDataset.__getitem__` 缺失时报 `KeyError` 并提示先预缓存。

### 镜像必须 patch-aware

`flip_dit_latents` 对 `[C,H,W]` 或 `[B,C,H,W]` 正确做水平镜像：把通道拆成 `C/4 × 2 × 2`（patch 内 `(py, px)`），同时翻转 `px` 通道组（`.flip(3)` 对应 reshape 后第 4 维）与空间宽轴（`.flip(-1)`）。只翻空间轴会得到“块镜像”错误 latent。测试 `test_flip_dit_latents_matches_image_mirror` 用等价像素翻转验证。

## 6. 训练视图（`MossLatentDataset`）

`__getitem__` 返回：

```text
{
  "path": 图片绝对路径,
  "caption": 按 source 规则拼好的字符串（含 prefix/trigger/dropout），
  "resolution": (target_w, target_h),
  "source_id": ...,
  "sample_index": idx,
  "latents": Tensor[128, H/16, W/16]（若 flip_aug 命中则已镜像）,
}
```

- `len` 与基础数据集一致；`bucket_key_for_index` 委托给基础数据集。
- 训练入口用 `_identity_collate` 保留逐样本 dict，再按样本 stack latents、逐条查文本缓存并自行 padding。

## 7. 缓存模式与边界

- `--cache-only --cache-target text|latent|both`：只构建指定缓存后退出，不加载 DiT/不训练；不接受 `--resume`。
- 普通训练固定同时需要文本与 latent 缓存（缺失则预缓存补齐）。
- 缓存目录默认在 `output_dir` 下；也可通过 `[model] moss_text_cache_dir` / `moss_latent_cache_dir` 指定。
- 修改 tokenizer、TE 路径、最大长度、量化、thinking 开关会触发文本缓存整体失效；修改 VAE 路径或模板版本会触发 latent 缓存整体失效；修改图片文件 mtime/size/目标分辨率/来源 id 只失效对应 latent 条目。

## 8. 测试覆盖

`tests/python/test_moss_encoder.py`：NF4/BF16 加载参数、tokenizer 解析、padding/mask、空 caption、thinking 缺省回退、截断、释放安全。

`tests/python/test_moss_cache.py`：文本指纹绑定全部语义输入、缓存保存/读取/指纹失效、损坏自愈、precache 计数；patchify 通道顺序与 decode 逆变换、镜像等价；latent 键绑定分辨率与 mtime、损坏自愈、模板版本升级清空；MOSS latent 数据集取样本、规范朝向、patch-aware 翻转、样本缺失报错、分桶键委托。
