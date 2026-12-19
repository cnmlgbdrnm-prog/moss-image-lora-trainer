"""扩散模型图片字幕数据集与确定性采样器。

职责：扫描并展开单目录或多源图片数据，解析 sidecar caption，执行分桶、图像/遮罩增强与可选 latent 缓存，并为普通训练和按桶组批提供可恢复的 epoch 采样顺序。
数据链路：DatasetSource/旧版目录参数 → 排序扫描与 repeats 展开 → bucket/caption/像素或 latent 处理 → DataLoader 样本；seed 与 epoch → 局部随机数生成器 → 确定性索引或 batch。
依赖：Pillow 负责图片尺寸和像素处理，torch/torchvision 负责张量、采样与变换，DatasetSource 提供多源目录和 caption 契约。
副作用：初始化时递归读取目录并可预计算、写入或清理 latent 缓存；取样时读取图片、caption 和遮罩并由既有增强逻辑消耗全局随机状态；采样器仅使用局部 RNG，不推进全局 Python 或 Torch RNG。
"""

import json
import hashlib
import math
import os
import random
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Mapping, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision import transforms

from .dataset_manifest import DatasetSource


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}

# Anima 模型约束：Qwen VAE 8 倍空间下采样 × DiT spatial_patch_size 2 →
# latent 尺寸必须被 2 整除 → 像素尺寸必须被 16 整除。resolution、bucket 网格的
# 起点/终点/步进全部对齐到 16，否则任意非 16 倍数输入会使整个 bucket 网格偏移，
# 产出奇数 latent，DiT x_embedder 断言崩溃（2026-08-07 线上事故：min=1000 网格
# 生成 1336×1000 像素 → latent 167×125）。
PIXEL_ALIGNMENT = 16


def _align_up(value: int, alignment: int) -> int:
    """向上取整到 alignment 的倍数。"""
    return int(math.ceil(int(value) / alignment) * alignment)


def _caption_text_from_json(data) -> str | None:
    """从 JSON caption 结构提取训练文本。

    兼容 `{"text": ...}` / `{"caption": "..."}`，以及导出工具常见的
    `{"caption": {"long": ..., "medium": ..., "short": ...}}`（优先 long）。
    返回 None 表示不是可识别的 caption 结构。
    """

    def pick(mapping) -> str | None:
        if not isinstance(mapping, dict):
            return None
        for key in ("text", "caption"):
            value = mapping.get(key)
            if isinstance(value, str) and value.strip():
                return value
        nested = mapping.get("caption")
        if isinstance(nested, dict):
            for key in ("long", "medium", "short"):
                value = nested.get(key)
                if isinstance(value, str) and value.strip():
                    return value
        return None

    if isinstance(data, list):
        for item in data:
            picked = pick(item)
            if picked:
                return picked
        return None
    return pick(data)


def _find_caption(image_path: str, caption_ext: str) -> str:
    """查找图片对应的 caption 文件。

    `.json` 扩展名按结构解析；其它扩展名在内容以 `{`/`[` 开头时也尝试解析
    （导出工具常把 JSON caption 写成 `.txt`），解析失败或没有 caption 字段时
    回退原文，保证普通文本 caption 行为不变。
    """
    base = os.path.splitext(image_path)[0]
    caption_path = base + caption_ext
    if not os.path.exists(caption_path):
        return ""
    with open(caption_path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    if caption_ext.lower() == ".json" or raw.startswith(("{", "[")):
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            data = None
        if data is not None:
            picked = _caption_text_from_json(data)
            if picked:
                return picked
    return raw


def _scan_images(data_dir: str) -> list[str]:
    """递归扫描目录中的图片文件。"""
    images = []
    for root, _, files in os.walk(data_dir):
        for fname in files:
            if Path(fname).suffix.lower() in IMAGE_EXTS and not Path(fname).stem.endswith("_mask"):
                images.append(os.path.join(root, fname))
    images.sort()
    return images


@dataclass(frozen=True)
class DatasetSample:
    """One repeated sample with its source-level caption and cache contract."""

    image_path: str
    source: DatasetSource


class ImageCaptionDataset(Dataset):
    """图片 + caption 数据集。

    Args:
        data_dir: 数据集目录
        caption_ext: caption 文件扩展名 ('.txt' 或 '.json')
        resolution: 目标分辨率 [W, H]
        enable_bucket: 是否启用 aspect ratio bucket
        min_bucket_reso: 最小 bucket 分辨率
        max_bucket_reso: 最大 bucket 分辨率
        bucket_reso_steps: bucket 分辨率步长
        flip_aug: 水平翻转增强
        random_crop: 随机裁剪 (否则 center crop)
        caption_dropout_rate: caption 丢弃概率 (训练时用空字符串替代)
        max_token_length: caption token 最大长度，避免 Qwen3 等长上下文 tokenizer 造成超大 padding
        tokenizer: 文本编码器的 tokenizer (可选，返回 input_ids)
        cache_latents: 是否预计算 latents (需传入 vae)
        cache_latents_to_disk: 是否将 latents 写入磁盘缓存，避免大量占用 CPU RAM
        latent_cache_batch_size: Latent 缓存批次，"auto" 会实测 1/2/4 后选择吞吐最高值
        vae: VAE 模型 (cache_latents=True 时必填)
        t5_tokenizer: T5 tokenizer (Anima LLM Adapter 需要，与 Qwen3 tokenizer 双重分词)
    """

    def __init__(
        self,
        data_dir: str,
        caption_ext: str = ".txt",
        resolution=1024,
        enable_bucket: bool = True,
        min_bucket_reso: int = 512,
        max_bucket_reso: int = 1536,
        bucket_reso_steps: int = 64,
        flip_aug: bool = False,
        random_crop: bool = False,
        shuffle_caption: bool = False,
        keep_tokens: int = 0,
        caption_dropout_rate: float = 0.0,
        max_token_length: int = 512,
        repeats: int = 1,
        tokenizer=None,
        t5_tokenizer=None,
        cache_latents: bool = False,
        cache_latents_to_disk: bool = False,
        latent_cache_batch_size="auto",
        vae=None,
        trigger_word: str = "",
        masked_loss: bool = False,
        sources: Optional[Sequence[DatasetSource]] = None,
    ):
        super().__init__()
        self.legacy_mode = sources is None
        if self.legacy_mode:
            legacy_dir = Path(data_dir).expanduser().resolve()
            source_list = [
                DatasetSource(
                    id="legacy",
                    image_dir=legacy_dir,
                    conditioning_data_dir=None,
                    repeats=max(1, int(repeats or 1)),
                    class_tokens=trigger_word.strip(),
                    caption_extension=caption_ext,
                    caption_prefix="",
                )
            ]
        else:
            assert sources is not None
            source_list = list(sources)
            if not source_list:
                raise ValueError("sources must contain at least one dataset source")

        samples: list[DatasetSample] = []
        for source in source_list:
            images = _scan_images(str(source.image_dir))
            if not images:
                parent_dir = source.image_dir.parent
                parent_images = _scan_images(str(parent_dir)) if parent_dir.is_dir() else []
                if parent_images:
                    raise ValueError(f"数据集目录为空: {source.image_dir}；父目录包含 {len(parent_images)} 张图片，请选择父目录: {parent_dir}")
                raise ValueError(f"数据集目录为空: {source.image_dir}")
            samples.extend(DatasetSample(image_path=image_path, source=source) for _ in range(source.repeats) for image_path in images)

        self.sources = source_list
        self.samples = samples
        self.images = [sample.image_path for sample in samples]
        self.caption_ext = caption_ext
        if isinstance(resolution, (list, tuple)):
            raw_reso = (int(resolution[0]), int(resolution[1]) if len(resolution) > 1 else int(resolution[0]))
        else:
            raw_reso = (int(resolution), int(resolution))
        aligned_reso = tuple(_align_up(v, PIXEL_ALIGNMENT) for v in raw_reso)
        if aligned_reso != raw_reso:
            print(
                f"[WARN] resolution {raw_reso[0]}x{raw_reso[1]} 非 {PIXEL_ALIGNMENT} 的倍数"
                f"（Anima VAE 8x × patch 2 约束），已对齐到 {aligned_reso[0]}x{aligned_reso[1]}",
                flush=True,
            )
        self.resolution, self.resolution_h = aligned_reso
        self.enable_bucket = enable_bucket
        self.flip_aug = flip_aug
        self.random_crop = random_crop
        self.shuffle_caption = shuffle_caption
        self.keep_tokens = max(0, int(keep_tokens or 0))
        self.trigger_word = trigger_word.strip()
        self.caption_dropout_rate = caption_dropout_rate
        tokenizer_limit = getattr(tokenizer, "model_max_length", max_token_length) if tokenizer is not None else max_token_length
        self.max_token_length = max(1, min(int(max_token_length or 512), int(tokenizer_limit or 512), 1024))
        self.tokenizer = tokenizer
        self.t5_tokenizer = t5_tokenizer
        self.cache_latents = cache_latents
        self.cache_latents_to_disk = cache_latents_to_disk
        self.latent_cache_batch_size = self._normalize_latent_cache_batch_size(latent_cache_batch_size)
        self.masked_loss = masked_loss
        cache_run_id = uuid.uuid4().hex
        self.latent_cache_dirs = [source.latent_cache_dir.resolve() / cache_run_id for source in source_list]
        self.latent_cache_dir = str(self.latent_cache_dirs[0])
        self._source_cache_dirs = {source.id: str(source.latent_cache_dir.resolve() / cache_run_id) for source in source_list}
        self.vae = vae

        # 构建 bucket 配置
        if enable_bucket:
            self.buckets = self._build_buckets(min_bucket_reso, max_bucket_reso, bucket_reso_steps)
        else:
            self.buckets = None

        # 预处理 transforms
        self._build_transforms()

        # Latent 缓存
        self._latent_cache = {}
        self._bucket_cache = {}
        if cache_latents and cache_latents_to_disk:
            for cache_dir in self.latent_cache_dirs:
                cache_dir.mkdir(parents=True, exist_ok=True)
        if cache_latents and vae is not None:
            try:
                self._precache_latents()
            except Exception:
                self.cleanup_latent_cache_dirs()
                raise
            finally:
                self.vae = None

    def _build_buckets(self, min_reso, max_reso, steps):
        """构建 aspect ratio bucket 列表（kohya 语义：以训练分辨率面积为上限）。

        与 kohya make_bucket_resolutions 对齐：max_area = resolution 宽×高，
        所有 bucket 面积 ≤ max_area——用户设的「训练分辨率」真实约束分桶面积，
        而不是只做 fallback。网格围绕 sqrt(max_area) 展开，单边在
        [min_bucket_reso, max_bucket_reso] 内，宽高比不超过 2:1。
        起点/终点/步进强制对齐 PIXEL_ALIGNMENT（16）——非 16 倍数输入会让
        网格偏移产生奇数 latent，Anima DiT 前向断言崩溃（2026-08-07 事故）。
        """
        align = PIXEL_ALIGNMENT
        min_reso = _align_up(min_reso, align)
        max_reso = int(math.floor(int(max_reso) / align) * align)
        steps = max(align, _align_up(steps, align))
        if min_reso > max_reso:
            return []  # 无合法 bucket；调用方回退固定 resolution（已对齐）
        max_area = self.resolution * self.resolution_h
        buckets = set()
        # 基准桶：sqrt(max_area) 对齐到 16（kohya 的首项 width×width）
        base = min(max_reso, max(min_reso, int(math.sqrt(max_area) // align) * align))
        buckets.add((base, base))
        w = min_reso
        while w <= max_reso:
            h = min(max_reso, int((max_area // w) // align) * align)
            if h >= min_reso and abs(w / h - 1.0) <= 1.0:  # 宽高比不超过 2:1
                buckets.add((w, h))
                buckets.add((h, w))
            w += steps
        return sorted(buckets)

    def _find_best_bucket(self, w, h):
        """找到最匹配的 bucket。"""
        if not self.buckets:
            return (self.resolution, self.resolution_h)
        aspect = w / h
        best = min(self.buckets, key=lambda b: abs(b[0] / b[1] - aspect))
        return best

    def bucket_key_for_index(self, idx):
        """返回样本所属 bucket，用于按分辨率安全组 batch。"""
        img_path = self.samples[idx].image_path
        if img_path in self._bucket_cache:
            return self._bucket_cache[img_path]
        if self.buckets:
            with Image.open(img_path) as img:
                w, h = img.size
            bucket = self._find_best_bucket(w, h)
        else:
            bucket = (self.resolution, self.resolution_h)
        self._bucket_cache[img_path] = bucket
        return bucket

    @property
    def resume_fingerprint(self) -> str:
        """返回不含绝对根目录、但能识别展开顺序和 bucket 布局的稳定摘要。"""
        digest = hashlib.sha256()
        for index, sample in enumerate(self.samples):
            relative_path = Path(sample.image_path).resolve().relative_to(sample.source.image_dir.resolve()).as_posix()
            bucket_width, bucket_height = self.bucket_key_for_index(index)
            fingerprint_entry = json.dumps([sample.source.id, relative_path, bucket_width, bucket_height], ensure_ascii=False, separators=(",", ":"))
            digest.update(fingerprint_entry.encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()

    def _build_transforms(self):
        """构建图像预处理 pipeline。"""
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize([0.5], [0.5])  # [-1, 1]

    def _load_and_process_image(self, path, target_w, target_h, _opened_img=None, _flip=None, _random_crop=None):
        """加载并预处理图片。返回 (tensor, did_flip, crop_left, crop_top)。

        `_flip` / `_random_crop` 为 None 时按数据集配置随机；显式传值用于预缓存：
        latent 缓存必须存原图中心裁剪，增强只在训练侧生效，避免把一次随机结果
        永久烘进缓存。
        """
        with _opened_img or Image.open(path) as img:
            img = img.convert("RGB")
            w, h = img.size

            # Resize to cover target, then center/random crop
            scale = max(target_w / w, target_h / h)
            new_w, new_h = int(w * scale + 0.5), int(h * scale + 0.5)
            img = img.resize((new_w, new_h), Image.LANCZOS)

            # Crop
            use_random_crop = self.random_crop if _random_crop is None else bool(_random_crop)
            if use_random_crop:
                left = random.randint(0, max(0, new_w - target_w))
                top = random.randint(0, max(0, new_h - target_h))
            else:
                left = (new_w - target_w) // 2
                top = (new_h - target_h) // 2
            img = img.crop((left, top, left + target_w, top + target_h))

            # Flip augmentation
            did_flip = False
            if _flip is None:
                did_flip = self.flip_aug and random.random() < 0.5
            else:
                did_flip = _flip
            if did_flip:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)

            return self.normalize(self.to_tensor(img)), did_flip, left, top

    def _process_mask(self, mask_img, target_w, target_h, crop_left, crop_top, did_flip):
        """处理遮罩图片，复用 image 的裁剪和翻转参数。"""
        w, h = mask_img.size
        scale = max(target_w / w, target_h / h)
        new_w, new_h = int(w * scale + 0.5), int(h * scale + 0.5)
        mask_img = mask_img.resize((new_w, new_h), Image.LANCZOS)
        # crop_left/crop_top 可能超出 mask 尺寸（cache 路径默认 0,0）
        safe_left = min(crop_left, max(0, new_w - target_w))
        safe_top = min(crop_top, max(0, new_h - target_h))
        mask_img = mask_img.crop((safe_left, safe_top, safe_left + target_w, safe_top + target_h))
        if did_flip:
            mask_img = mask_img.transpose(Image.FLIP_LEFT_RIGHT)
        return torch.from_numpy(np.array(mask_img)).float() / 255.0

    def _latent_cache_path(self, img_path, target_w, target_h, source_id=None):
        stat = os.stat(img_path)
        key = f"{os.path.abspath(img_path)}|{stat.st_mtime_ns}|{stat.st_size}|{target_w}x{target_h}"
        digest = hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()
        resolved_source_id = source_id if source_id is not None else self.sources[0].id
        return os.path.join(self._source_cache_dirs[resolved_source_id], f"{digest}.npz")

    def _load_cached_latent(self, cache_value):
        if isinstance(cache_value, str):
            with np.load(cache_value) as data:
                return torch.tensor(data["latent"].copy())
        return cache_value

    @staticmethod
    def _normalize_latent_cache_batch_size(value):
        if isinstance(value, str) and value.strip().lower() == "auto":
            return "auto"
        try:
            return max(1, min(16, int(value)))
        except (TypeError, ValueError):
            return "auto"

    @staticmethod
    def _is_cuda_oom(error):
        return "out of memory" in str(error).lower() or error.__class__.__name__ == "OutOfMemoryError"

    @staticmethod
    def _sync_device(device):
        if torch.cuda.is_available() and torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)

    def _encode_pixel_batch(self, pixels, device, dtype):
        pixel_batch = pixels.to(device=device, dtype=dtype)
        latents = None
        try:
            if hasattr(self.vae, "encode_pixels_to_latents"):
                latents = self.vae.encode_pixels_to_latents(pixel_batch)
            else:
                vae_input = pixel_batch.unsqueeze(2) if pixel_batch.dim() == 4 else pixel_batch
                latents = self.vae.encode(vae_input).latent_dist.sample() * self.vae.config.scaling_factor
                if pixel_batch.dim() == 4 and latents.dim() == 5 and latents.shape[2] == 1:
                    latents = latents.squeeze(2)
            return latents.detach().cpu()
        finally:
            del pixel_batch
            if latents is not None:
                del latents

    def _encode_latent_samples(self, batch_samples, target_w, target_h, device, dtype):
        # 缓存只存规范朝向（不翻转、中心裁剪）；随机翻转由 __getitem__ 在读取缓存后做。
        pixels = [self._load_and_process_image(sample.image_path, target_w, target_h, _flip=False, _random_crop=False)[0] for sample in batch_samples]
        pixel_batch = torch.stack(pixels, dim=0)
        try:
            return self._encode_pixel_batch(pixel_batch, device, dtype)
        finally:
            del pixel_batch, pixels

    def _store_latent_batch(self, batch_samples, latents, target_w, target_h):
        if len(latents) != len(batch_samples):
            raise RuntimeError(f"VAE 返回 {len(latents)} 个 latents，但输入为 {len(batch_samples)} 张图片")
        for index, sample in enumerate(batch_samples):
            latent = latents[index]
            cache_key = (sample.source.id, sample.image_path)
            cache_path = self._latent_cache_path(sample.image_path, target_w, target_h, sample.source.id) if self.cache_latents_to_disk else None
            if cache_path:
                # 原子写：截断的 npz 会被 os.path.exists 命中判定当作有效缓存，
                # 训练期 np.load 抛 BadZipFile 且无自愈路径；tmp+replace 保证
                # 落盘文件要么完整要么不存在（多 worker 并发写同一样本缓存时
                # 最后赢者完整，不会比直接写更差）
                tmp_path = cache_path + ".tmp"
                with open(tmp_path, "wb") as f:
                    np.savez(f, latent=latent.float().numpy())
                os.replace(tmp_path, cache_path)
                self._latent_cache[cache_key] = cache_path
            else:
                self._latent_cache[cache_key] = latent

    def _auto_select_latent_cache_batch_size(self, bucket_groups, device, dtype):
        """用同一组预处理图片比较 1/2/4 的 VAE 吞吐，并返回可复用的最快结果。"""
        benchmark_bucket, benchmark_group = max(bucket_groups.items(), key=lambda item: len(item[1]))
        candidates = [size for size in (1, 2, 4) if size <= len(benchmark_group)]
        sample_count = max(candidates)
        sample_items = benchmark_group[:sample_count]
        target_w, target_h = benchmark_bucket
        try:
            sample_pixels = torch.stack(
                [self._load_and_process_image(sample.image_path, target_w, target_h, _flip=False, _random_crop=False)[0] for sample in sample_items], dim=0
            )
        except Exception as error:
            print(f"[WARN] Latent 缓存测速样本加载失败: {error}，回退 BS=1", flush=True)
            return 1, None

        print(f"[INFO] Latent 缓存 Batch Size 自动测速: 候选 {candidates}, bucket {target_w}x{target_h}, 样本 {sample_count} 张", flush=True)

        try:
            warmup_latents = self._encode_pixel_batch(sample_pixels[:1], device, dtype)
            self._sync_device(device)
            del warmup_latents
        except Exception as error:
            print(f"[WARN] Latent 缓存自动测速预热失败: {error}，回退 BS=1", flush=True)
            if self._is_cuda_oom(error) and torch.cuda.is_available():
                torch.cuda.empty_cache()
            del sample_pixels
            return 1, None

        speeds = {}
        outputs = {}
        for candidate in candidates:
            print(f"[INFO] Latent 缓存测速: BS={candidate}...", flush=True)
            chunks = []
            try:
                self._sync_device(device)
                started_at = time.perf_counter()
                for offset in range(0, sample_count, candidate):
                    chunk = sample_pixels[offset : offset + candidate]
                    chunks.append(self._encode_pixel_batch(chunk, device, dtype))
                self._sync_device(device)
                elapsed = max(time.perf_counter() - started_at, 1e-6)
                outputs[candidate] = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
                speeds[candidate] = sample_count / elapsed
                print(f"[INFO] Latent 缓存测速结果: BS={candidate}, {elapsed:.2f}s, {speeds[candidate]:.3f} img/s", flush=True)
            except Exception as error:
                print(f"[WARN] Latent 缓存测速失败: BS={candidate}: {error}", flush=True)
                if self._is_cuda_oom(error) and torch.cuda.is_available():
                    torch.cuda.empty_cache()
            finally:
                chunks.clear()

        del sample_pixels
        if not speeds:
            print("[WARN] Latent 缓存自动测速全部失败，回退 BS=1", flush=True)
            return 1, None

        selected = max(speeds, key=lambda size: (speeds[size], -size))
        selected_latents = outputs.pop(selected)
        outputs.clear()
        # 自动探测可能测试过更大的 batch；只在探测阶段结束时释放其未使用的大块缓存。
        if selected < max(speeds) and torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[INFO] Latent 缓存 Batch Size: 自动选择 {selected} ({speeds[selected]:.3f} img/s)", flush=True)
        return selected, (benchmark_bucket, sample_items, selected_latents)

    def _precache_latents(self):
        """预计算所有图片的 VAE latents（批量编码，按 bucket 分组）。"""
        unique_samples = list({(sample.source.id, sample.image_path): sample for sample in self.samples}.values())
        target = "磁盘" if self.cache_latents_to_disk else "内存"
        device = next(self.vae.parameters()).device
        dtype = next(self.vae.parameters()).dtype

        # ── 第 1 步：分桶 + 跳过已缓存 ──
        bucket_groups: dict[tuple[int, int], list[DatasetSample]] = {}
        skipped = 0
        for sample in unique_samples:
            img_path = sample.image_path
            img = Image.open(img_path)
            w, h = img.size
            if self.buckets:
                bw, bh = self._find_best_bucket(w, h)
            else:
                bw, bh = self.resolution, self.resolution_h
            img.close()
            self._bucket_cache[img_path] = (bw, bh)

            cache_key = (sample.source.id, img_path)
            cache_path = self._latent_cache_path(img_path, bw, bh, sample.source.id) if self.cache_latents_to_disk else None
            if cache_path and os.path.exists(cache_path):
                self._latent_cache[cache_key] = cache_path
                skipped += 1
                continue

            bucket_groups.setdefault((bw, bh), []).append(sample)

        need_encode = sum(len(v) for v in bucket_groups.values())
        if skipped:
            print(f"[INFO] Latent 缓存: 跳过已缓存 {skipped} 张，需编码 {need_encode} 张（{len(bucket_groups)} 种分辨率）", flush=True)
        if need_encode == 0:
            print("[INFO] Latent 缓存完成: 全部命中缓存", flush=True)
            return

        print(f"[INFO] 正在批量缓存 {need_encode} 张图片的 latents 到{target}...", flush=True)

        # ── 第 2 步：按 bucket 分组批量编码 ──
        total_done = 0
        with torch.no_grad():
            benchmark_result = None
            if self.latent_cache_batch_size == "auto":
                batch_size, benchmark_result = self._auto_select_latent_cache_batch_size(bucket_groups, device, dtype)
            else:
                batch_size = self.latent_cache_batch_size
                print(f"[INFO] Latent 缓存 Batch Size: 手动设置 {batch_size}", flush=True)

            if benchmark_result is not None:
                benchmark_bucket, benchmark_samples, benchmark_latents = benchmark_result
                self._store_latent_batch(benchmark_samples, benchmark_latents, benchmark_bucket[0], benchmark_bucket[1])
                del bucket_groups[benchmark_bucket][: len(benchmark_samples)]
                total_done += len(benchmark_samples)
                print(f"  缓存进度: {total_done}/{need_encode} (bucket {benchmark_bucket[0]}x{benchmark_bucket[1]})", flush=True)
                del benchmark_latents

            for (bw, bh), group in bucket_groups.items():
                for batch_start in range(0, len(group), batch_size):
                    batch_samples = group[batch_start : batch_start + batch_size]

                    try:
                        latents = self._encode_latent_samples(batch_samples, bw, bh, device, dtype)
                        self._store_latent_batch(batch_samples, latents, bw, bh)
                        del latents
                    except Exception as e:
                        print(f"[WARN] 批量缓存失败 ({len(batch_samples)} 张): {e}，回退逐张编码", flush=True)
                        if self._is_cuda_oom(e) and torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        for sample in batch_samples:
                            try:
                                latent = self._encode_latent_samples([sample], bw, bh, device, dtype)
                                self._store_latent_batch([sample], latent, bw, bh)
                                del latent
                            except Exception as e2:
                                print(f"[WARN] 跳过损坏图片: {os.path.basename(sample.image_path)}: {e2}", flush=True)
                                if self._is_cuda_oom(e2) and torch.cuda.is_available():
                                    torch.cuda.empty_cache()

                    total_done += len(batch_samples)
                    print(f"  缓存进度: {total_done}/{need_encode} (bucket {bw}x{bh})", flush=True)

        print(f"[INFO] Latent 缓存完成: {target}", flush=True)

    def cleanup_latent_cache_dirs(self) -> list[str]:
        """Remove only this dataset instance's run-owned disk cache directories."""
        errors: list[str] = []
        for cache_dir in self.latent_cache_dirs:
            try:
                shutil.rmtree(cache_dir)
            except FileNotFoundError:
                continue
            except OSError as error:
                errors.append(f"{cache_dir}: {error}")
        return errors

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = sample.image_path
        cache_key = (sample.source.id, img_path)

        # 加载 latent 或 pixel
        did_flip = False
        crop_left = crop_top = 0
        if self.cache_latents and cache_key in self._latent_cache:
            # 缓存命中：从 bucket 缓存读取，无需重新打开图片
            if img_path in self._bucket_cache:
                target_w, target_h = self._bucket_cache[img_path]
            elif self.buckets:
                with Image.open(img_path) as img:
                    w, h = img.size
                target_w, target_h = self._find_best_bucket(w, h)
            else:
                target_w, target_h = self.resolution, self.resolution_h
            latent = self._load_cached_latent(self._latent_cache[cache_key])
            did_flip = self.flip_aug and random.random() < 0.5
            if did_flip:
                latent = torch.flip(latent, dims=(-1,))
            pixel = None
        else:
            if self.buckets:
                with Image.open(img_path) as img:
                    w, h = img.size
                target_w, target_h = self._find_best_bucket(w, h)
            else:
                target_w, target_h = self.resolution, self.resolution_h
            pixel, did_flip, crop_left, crop_top = self._load_and_process_image(img_path, target_w, target_h)
            latent = None

        # 加载 caption；source 级 class tokens 仅在 sidecar 缺失时回退。
        caption = _find_caption(img_path, sample.source.caption_extension)
        if not caption:
            caption = sample.source.class_tokens
        if sample.source.caption_prefix:
            separator = "" if sample.source.caption_prefix[-1].isspace() else " "
            caption = f"{sample.source.caption_prefix}{separator}{caption}" if caption else sample.source.caption_prefix
        # 旧 API 的触发词继续保持去重后强制前置语义。
        if self.trigger_word and self.legacy_mode and caption:
            tags = [t.strip() for t in caption.split(",") if t.strip()]
            tags = [t for t in tags if t != self.trigger_word]
            tags.insert(0, self.trigger_word)
            caption = ", ".join(tags)
        if self.shuffle_caption and caption:
            tags = [tag.strip() for tag in caption.split(",") if tag.strip()]
            if len(tags) > self.keep_tokens + 1:
                prefix = tags[: self.keep_tokens]
                rest = tags[self.keep_tokens :]
                random.shuffle(rest)
                caption = ", ".join(prefix + rest)
        if self.caption_dropout_rate > 0 and random.random() < self.caption_dropout_rate:
            caption = ""

        result = {"path": img_path, "caption": caption, "resolution": (target_w, target_h), "source_id": sample.source.id, "sample_index": idx}

        if pixel is not None:
            result["pixel_values"] = pixel
        if latent is not None:
            result["latents"] = latent

        # masked_loss: 加载 <stem>_mask.png 作为空间遮罩
        if self.masked_loss:
            mask_path = os.path.splitext(img_path)[0] + "_mask.png"
            if os.path.exists(mask_path):
                with Image.open(mask_path) as mask_img:
                    mask_img = mask_img.convert("L")
                    mask = self._process_mask(mask_img, target_w, target_h, crop_left, crop_top, did_flip)
            else:
                mask = torch.ones(target_h, target_w)
            result["alpha_masks"] = mask

        # Tokenize caption (Qwen3 for text encoder). Empty captions must still
        # produce token tensors, otherwise mixed caption-dropout batches have
        # inconsistent keys and default_collate raises KeyError.
        if self.tokenizer is not None:
            tokens = self.tokenizer(caption or "", padding="max_length", truncation=True, max_length=self.max_token_length, return_tensors="pt")
            result["input_ids"] = tokens.input_ids.squeeze(0)
            result["attention_mask"] = tokens.attention_mask.squeeze(0)

        # Tokenize caption (T5 for LLM Adapter — Anima only)
        if self.t5_tokenizer is not None:
            t5_tokens = self.t5_tokenizer(caption or "", padding="max_length", truncation=True, max_length=self.max_token_length, return_tensors="pt")
            result["t5_input_ids"] = t5_tokens.input_ids.squeeze(0)
            result["t5_attn_mask"] = t5_tokens.attention_mask.squeeze(0)

        return result


class EpochShuffleSampler(Sampler[int]):
    """按 seed 与 epoch 生成可恢复索引顺序，且不消费全局 Torch RNG。"""

    STATE_KIND = "EpochShuffleSampler"

    def __init__(self, dataset: Dataset, seed: int, shuffle: bool = True) -> None:
        self.dataset = dataset
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.epoch = 0
        self._length = len(dataset)

    def set_epoch(self, epoch: int) -> None:
        """选择目标 epoch；同一 seed/epoch 始终产生同一顺序。"""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        self.epoch = epoch

    def state_dict(self) -> dict[str, object]:
        """序列化下一次迭代所使用的 epoch 起点状态。"""
        return {"kind": self.STATE_KIND, "seed": self.seed, "shuffle": self.shuffle, "length": self._length, "epoch": self.epoch}

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """校验数据长度和采样配置后恢复目标 epoch。"""
        expected = {"kind": self.STATE_KIND, "seed": self.seed, "shuffle": self.shuffle, "length": self._length}
        for field, expected_value in expected.items():
            actual_value = state.get(field)
            if type(actual_value) is not type(expected_value) or actual_value != expected_value:
                raise ValueError(f"incompatible sampler state field: {field}")
        epoch = state.get("epoch")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("invalid sampler state field: epoch")
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        if not self.shuffle:
            return iter(range(self._length))
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)
        indices: list[int] = torch.randperm(self._length, generator=generator).tolist()
        return iter(indices)

    def __len__(self) -> int:
        return self._length


class BucketBatchSampler(Sampler[list[int]]):
    """按 bucket 组 batch，并提供确定性 epoch 与 rollover 状态恢复。

    mode:
        discard: 丢弃尾巴，保持旧行为。
        keep: 尾巴作为小 batch 单独训练。
        rollover: 尾巴存到下一轮，同 bucket 优先凑满 batch。
    """

    VALID_MODES = {"discard", "keep", "rollover"}
    STATE_KIND = "BucketBatchSampler"

    def __init__(self, dataset: ImageCaptionDataset, batch_size: int, mode: str = "discard", shuffle: bool = True, seed: int = 0) -> None:
        self.dataset = dataset
        self.batch_size = max(1, int(batch_size or 1))
        self.mode = mode if mode in self.VALID_MODES else "discard"
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.groups = self._build_groups()
        self._groups_signature = self._build_groups_signature()
        self.epoch = 0
        self._rollover = self._empty_rollover()

    def _build_groups(self) -> dict[tuple[int, int], list[int]]:
        groups: dict[tuple[int, int], list[int]] = {}
        for idx in range(len(self.dataset)):
            bucket = self.dataset.bucket_key_for_index(idx)
            groups.setdefault(bucket, []).append(idx)
        return groups

    def _build_groups_signature(self) -> str:
        layout = [[bucket[0], bucket[1], indices] for bucket, indices in self.groups.items()]
        encoded = json.dumps(layout, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _empty_rollover(self) -> dict[tuple[int, int], list[int]]:
        return {bucket: [] for bucket in self.groups}

    def _epoch_batches(self, epoch: int, rollover: Mapping[tuple[int, int], Sequence[int]]) -> tuple[list[list[int]], dict[tuple[int, int], list[int]]]:
        next_rollover = self._empty_rollover()
        batches: list[list[int]] = []
        buckets = list(self.groups)
        epoch_random = random.Random(self.seed + epoch)
        if self.shuffle:
            epoch_random.shuffle(buckets)

        for bucket in buckets:
            indices = list(self.groups[bucket])
            if self.shuffle:
                epoch_random.shuffle(indices)
            if self.mode == "rollover":
                indices = list(rollover.get(bucket, ())) + indices

            full_count = len(indices) // self.batch_size
            for batch_index in range(full_count):
                start = batch_index * self.batch_size
                batches.append(indices[start : start + self.batch_size])

            tail = indices[full_count * self.batch_size :]
            if tail:
                if self.mode == "keep":
                    batches.append(tail)
                elif self.mode == "rollover":
                    next_rollover[bucket] = tail

        if self.shuffle:
            epoch_random.shuffle(batches)
        return batches, next_rollover

    def _rollover_for_epoch(self, epoch: int) -> dict[tuple[int, int], list[int]]:
        rollover = self._empty_rollover()
        if self.mode != "rollover":
            return rollover
        for previous_epoch in range(epoch):
            _, rollover = self._epoch_batches(previous_epoch, rollover)
        return rollover

    def set_epoch(self, epoch: int) -> None:
        """推进到相邻 epoch，或从 epoch 0 确定性重建任意目标起点。"""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a non-negative integer")
        if epoch == self.epoch:
            return
        if epoch == self.epoch + 1:
            _, self._rollover = self._epoch_batches(self.epoch, self._rollover)
        else:
            self._rollover = self._rollover_for_epoch(epoch)
        self.epoch = epoch

    def _serialized_rollover(self) -> list[list[object]]:
        return [[bucket[0], bucket[1], list(self._rollover[bucket])] for bucket in self.groups]

    def state_dict(self) -> dict[str, object]:
        """保存目标 epoch 开始时的 rollover 和兼容性字段。"""
        return {
            "kind": self.STATE_KIND,
            "batch_size": self.batch_size,
            "mode": self.mode,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "groups_signature": self._groups_signature,
            "epoch": self.epoch,
            "rollover": self._serialized_rollover(),
        }

    def _deserialize_rollover(self, value: object) -> dict[tuple[int, int], list[int]]:
        if not isinstance(value, list) or len(value) != len(self.groups):
            raise ValueError("invalid sampler state field: rollover")
        rollover = self._empty_rollover()
        expected_buckets = list(self.groups)
        for position, entry in enumerate(value):
            if not isinstance(entry, list) or len(entry) != 3:
                raise ValueError("invalid sampler state field: rollover")
            width, height, raw_indices = entry
            if type(width) is not int or type(height) is not int or not isinstance(raw_indices, list):
                raise ValueError("invalid sampler state field: rollover")
            bucket = (width, height)
            if bucket != expected_buckets[position]:
                raise ValueError("invalid sampler state field: rollover")
            if any(type(index) is not int or index not in self.groups[bucket] for index in raw_indices):
                raise ValueError("invalid sampler state field: rollover")
            rollover[bucket] = [index for index in raw_indices if type(index) is int]
        return rollover

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """拒绝采样配置或 bucket 布局不兼容的恢复状态。"""
        expected = {
            "kind": self.STATE_KIND,
            "batch_size": self.batch_size,
            "mode": self.mode,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "groups_signature": self._groups_signature,
        }
        for field, expected_value in expected.items():
            actual_value = state.get(field)
            if type(actual_value) is not type(expected_value) or actual_value != expected_value:
                raise ValueError(f"incompatible sampler state field: {field}")
        epoch = state.get("epoch")
        if type(epoch) is not int or epoch < 0:
            raise ValueError("invalid sampler state field: epoch")
        rollover = self._deserialize_rollover(state.get("rollover"))
        if rollover != self._rollover_for_epoch(epoch):
            raise ValueError("sampler state rollover does not match its epoch")
        self.epoch = epoch
        self._rollover = rollover

    def __iter__(self) -> Iterator[list[int]]:
        batches, _ = self._epoch_batches(self.epoch, self._rollover)
        return iter(batches)

    def __len__(self) -> int:
        batches, _ = self._epoch_batches(self.epoch, self._rollover)
        return len(batches)

    def num_batches_for_epochs(self, epochs: int) -> int:
        """从 epoch 0 预测批次数，不读取或修改实例的当前游标。"""
        epoch_count = max(1, int(epochs or 1))
        total = 0
        rollover = self._empty_rollover()
        for epoch in range(epoch_count):
            batches, rollover = self._epoch_batches(epoch, rollover)
            total += len(batches)
        return total
