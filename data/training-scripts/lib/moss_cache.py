"""MOSS-Image 预缓存 — 文本嵌入与 DiT 空间 latent 的磁盘缓存。

职责：
  1) `MossTextCache`：按 caption 的 SHA-256 缓存 Qwen3.5 输出（S×4096 嵌入 +
     bool mask），指纹绑定编码器/tokenizer 路径、最大长度、dtype、量化模式与
     `enable_thinking`；换语义自动失效，原子写避免半截 npz。
  2) `MossLatentCache`：按图片路径/时间戳/尺寸缓存 FLUX.2 VAE latent，并完成
     VAE latent（32 通道，/8）与 DiT latent（128 通道，/16）之间的 BN 归一化
     与 2×2 patch 往返。
  3) `MossLatentDataset`：复用 `ImageCaptionDataset` 的样本、分桶与 caption
     语义，只从缓存读 latent，训练期不再解码图片，并把分桶键委托给基础数据集。
输入输出：caption / 图片路径 → torch 张量；缓存目录 + 指纹 → 可复用的 npz 集合。
      文本缓存与 latent 数据集带字节上限的 LRU 内存缓存，并缓存图片分辨率/原始
      caption 文本（按文件 mtime/size 失效），避免每步重复读 npz 与文件头。
依赖：numpy、torch、Pillow（仅读图片尺寸）、`lib.dataset` 的既有数据集语义。
副作用：写磁盘缓存（`.tmp` + `os.replace`）；损坏缓存会先删除再重算；不修改
源图片或模型权重。
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import zipfile
from collections import OrderedDict

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from lib.dataset import ImageCaptionDataset, _find_caption

MOSS_TEXT_CACHE_TEMPLATE_VERSION = "moss-v1"
# v2：缓存改为规范朝向 + 中心裁剪（v1 把 flip/random_crop 的随机结果烘进了 latent）。
MOSS_LATENT_CACHE_TEMPLATE_VERSION = "moss-v2"
TEXT_CACHE_MEMORY_BYTES = 64 * 1024 * 1024
LATENT_DATASET_MEMORY_BYTES = 128 * 1024 * 1024
_CORRUPT_ERRORS = (OSError, ValueError, EOFError, KeyError, zipfile.BadZipFile)


def _tensor_bytes(tensor: torch.Tensor) -> int:
    return int(tensor.numel() * tensor.element_size())


def _sha16(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


class MossTextCache:
    """caption → Qwen3.5 文本嵌入的 npz 缓存。"""

    def __init__(self, cache_dir: str, fingerprint: str):
        self.cache_dir = os.path.abspath(cache_dir)
        self.fingerprint = str(fingerprint)
        self._memory: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._memory_bytes = 0
        self._memory_limit_bytes = TEXT_CACHE_MEMORY_BYTES
        os.makedirs(self.cache_dir, exist_ok=True)
        self._fingerprint_path = os.path.join(self.cache_dir, "fingerprint.json")
        if not self.is_valid():
            self._clear_npz()
            self.write_fingerprint()

    def _clear_npz(self) -> None:
        self._memory.clear()
        self._memory_bytes = 0
        for name in os.listdir(self.cache_dir):
            if name.endswith(".npz"):
                try:
                    os.remove(os.path.join(self.cache_dir, name))
                except OSError:
                    pass

    def is_valid(self) -> bool:
        try:
            with open(self._fingerprint_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            return False
        return payload.get("fingerprint") == self.fingerprint and payload.get("template_version") == MOSS_TEXT_CACHE_TEMPLATE_VERSION

    def write_fingerprint(self) -> None:
        payload = {"fingerprint": self.fingerprint, "template_version": MOSS_TEXT_CACHE_TEMPLATE_VERSION}
        tmp_path = self._fingerprint_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(tmp_path, self._fingerprint_path)

    def _path_for(self, caption: str) -> str:
        return os.path.join(self.cache_dir, f"text_{_sha16(caption)}.npz")

    def has(self, caption: str) -> bool:
        return os.path.isfile(self._path_for(caption))

    def _remember(self, caption: str, embeds: torch.Tensor, mask: torch.Tensor) -> None:
        entry_bytes = _tensor_bytes(embeds) + _tensor_bytes(mask)
        if entry_bytes > self._memory_limit_bytes:
            return
        previous = self._memory.pop(caption, None)
        if previous is not None:
            self._memory_bytes -= _tensor_bytes(previous[0]) + _tensor_bytes(previous[1])
        self._memory[caption] = (embeds, mask)
        self._memory_bytes += entry_bytes
        while self._memory_bytes > self._memory_limit_bytes and self._memory:
            _, evicted = self._memory.popitem(last=False)
            self._memory_bytes -= _tensor_bytes(evicted[0]) + _tensor_bytes(evicted[1])

    def _load_cpu(self, caption: str) -> tuple[torch.Tensor, torch.Tensor]:
        cached = self._memory.get(caption)
        if cached is not None:
            self._memory.move_to_end(caption)
            return cached
        path = self._path_for(caption)
        try:
            with np.load(path) as data:
                embeds = torch.from_numpy(np.array(data["embeds"], copy=True))
                mask = torch.from_numpy(np.array(data["mask"], copy=True))
        except _CORRUPT_ERRORS as error:
            if os.path.isfile(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
            raise KeyError(f"文本缓存缺失或损坏: {caption!r}") from error
        embeds = embeds.to(dtype=torch.float32)
        mask = mask.to(dtype=torch.bool)
        self._remember(caption, embeds, mask)
        return embeds, mask

    def get(self, caption: str, device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        embeds, mask = self._load_cpu(caption)
        return (embeds.unsqueeze(0).to(device=device, dtype=dtype, copy=True), mask.unsqueeze(0).to(device=device, dtype=torch.bool, copy=True))

    def get_valid(self, caption: str, device, dtype: torch.dtype) -> tuple[torch.Tensor, int]:
        """返回去掉 padding 的有效 token 嵌入与长度；mask 索引在 CPU 侧完成，避免 GPU 同步。"""
        embeds, mask = self._load_cpu(caption)
        if int(mask.shape[0]) != int(embeds.shape[0]):
            raise KeyError(f"文本缓存 mask 与 embeds 长度不一致: {caption!r}")
        valid = embeds[mask]
        return valid.to(device=device, dtype=dtype), int(valid.shape[0])

    def save(self, caption: str, embeds: torch.Tensor, mask: torch.Tensor) -> None:
        path = self._path_for(caption)
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as handle:
            np.savez(handle, embeds=embeds.detach().float().cpu().numpy(), mask=mask.detach().to(torch.bool).cpu().numpy())
        os.replace(tmp_path, path)
        previous = self._memory.pop(caption, None)
        if previous is not None:
            self._memory_bytes -= _tensor_bytes(previous[0]) + _tensor_bytes(previous[1])

    def precache(self, captions: list[str], encoder, progress_label: str = "text cache", progress_every: int = 20) -> dict[str, int]:
        """编码缺失 caption；encoder(prompts) -> (embeds, mask)。"""
        unique = sorted(set(captions), key=lambda value: (value != "", value))
        cached = 0
        encoded = 0
        for index, caption in enumerate(unique, start=1):
            if self.has(caption):
                cached += 1
                continue
            try:
                embeds, mask = encoder([caption])
            except _CORRUPT_ERRORS:
                path = self._path_for(caption)
                if os.path.isfile(path):
                    os.remove(path)
                raise
            self.save(caption, embeds[0], mask[0])
            encoded += 1
            if progress_every and index % progress_every == 0:
                print(f"[INFO] {progress_label}: {index}/{len(unique)}（新编码 {encoded}, 命中 {cached}）", flush=True)
        print(f"[INFO] {progress_label} 完成: 新编码 {encoded}, 命中 {cached}, 共 {len(unique)}", flush=True)
        return {"encoded": encoded, "cached": cached, "total": len(unique)}

    @staticmethod
    def build_fingerprint(encoder_path: str, tokenizer_path: str, max_length: int, dtype: torch.dtype, quant: str, enable_thinking: bool = True) -> str:
        """编码器语义指纹；tokenizer/路径/长度/dtype/量化/思考模式变化都必须让旧缓存失效。"""
        payload = "|".join(
            [
                os.path.abspath(encoder_path),
                os.path.abspath(tokenizer_path),
                str(int(max_length)),
                str(dtype),
                str(quant).lower(),
                "thinking" if enable_thinking else "no-thinking",
                MOSS_TEXT_CACHE_TEMPLATE_VERSION,
            ]
        )
        return _sha16(payload)


class MossLatentCache:
    """图片 → DiT latent（128 通道，/16）的 npz 缓存。"""

    def __init__(self, cache_dir: str, fingerprint: str):
        self.cache_dir = os.path.abspath(cache_dir)
        self.fingerprint = str(fingerprint)
        os.makedirs(self.cache_dir, exist_ok=True)
        self._fingerprint_path = os.path.join(self.cache_dir, "fingerprint.json")
        if not self.is_valid():
            self._clear_npz()
            self.write_fingerprint()

    def _clear_npz(self) -> None:
        for name in os.listdir(self.cache_dir):
            if name.endswith(".npz"):
                try:
                    os.remove(os.path.join(self.cache_dir, name))
                except OSError:
                    pass

    def is_valid(self) -> bool:
        try:
            with open(self._fingerprint_path, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            return False
        return payload.get("fingerprint") == self.fingerprint and payload.get("template_version") == MOSS_LATENT_CACHE_TEMPLATE_VERSION

    def write_fingerprint(self) -> None:
        payload = {"fingerprint": self.fingerprint, "template_version": MOSS_LATENT_CACHE_TEMPLATE_VERSION}
        tmp_path = self._fingerprint_path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        os.replace(tmp_path, self._fingerprint_path)

    def _digest(self, image_path: str, width: int, height: int, source_id: str) -> str:
        stat = os.stat(image_path)
        key = f"{os.path.abspath(image_path)}|{stat.st_mtime_ns}|{stat.st_size}|{int(width)}x{int(height)}|{source_id}"
        return hashlib.sha1(key.encode("utf-8"), usedforsecurity=False).hexdigest()

    def path_for(self, image_path: str, width: int, height: int, source_id: str = "legacy") -> str:
        return os.path.join(self.cache_dir, f"latent_{self._digest(image_path, width, height, source_id)}.npz")

    def has(self, image_path: str, width: int, height: int, source_id: str = "legacy") -> bool:
        return os.path.isfile(self.path_for(image_path, width, height, source_id))

    def get(self, image_path: str, width: int, height: int, source_id: str = "legacy"):
        path = self.path_for(image_path, width, height, source_id)
        if not os.path.isfile(path):
            return None
        try:
            with np.load(path) as data:
                return torch.from_numpy(np.array(data["latent"], copy=True))
        except _CORRUPT_ERRORS:
            try:
                os.remove(path)
            except OSError:
                pass
            return None

    def save(self, image_path: str, width: int, height: int, latent: torch.Tensor, source_id: str = "legacy") -> None:
        path = self.path_for(image_path, width, height, source_id)
        tmp_path = path + ".tmp"
        with open(tmp_path, "wb") as handle:
            np.savez(handle, latent=latent.detach().float().cpu().numpy())
        os.replace(tmp_path, path)

    @staticmethod
    def build_fingerprint(vae_path: str, dtype: torch.dtype) -> str:
        payload = "|".join([os.path.abspath(vae_path), str(dtype), MOSS_LATENT_CACHE_TEMPLATE_VERSION])
        return _sha16(payload)


def _bn_stats(vae):
    """返回 128 通道 BN 的 (mean, std, eps)，用于 DiT latent 归一化。"""
    bn = getattr(vae, "bn", None)
    if bn is None:
        raise RuntimeError("FLUX.2 VAE 缺少 bn 统计量，无法构造 DiT latent")
    eps = float(getattr(bn, "eps", 1e-4))
    mean = bn.running_mean
    std = (bn.running_var + eps).sqrt()
    return mean, std, eps


def encode_pixels_to_dit_latents(vae, pixels: torch.Tensor, sample: bool = True) -> torch.Tensor:
    """像素 [B,3,H,W]（[-1,1]）→ DiT latent [B,128,H/16,W/16]。"""
    posterior = vae.encode(pixels).latent_dist
    z = posterior.sample() if sample else posterior.mode()
    mean, std, _ = _bn_stats(vae)
    mean = mean.to(device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
    std = std.to(device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
    b, c, h, w = z.shape
    if h % 2 or w % 2:
        raise ValueError(f"VAE latent 尺寸 {h}x{w} 不是偶数，无法做 2×2 patch")
    patched = z.reshape(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h // 2, w // 2)
    return (patched - mean) / std


def decode_dit_latents_to_pixels(vae, latents: torch.Tensor) -> torch.Tensor:
    """DiT latent [B,128,h,w] → 像素 [B,3,16h,16w]（[-1,1]）。"""
    mean, std, _ = _bn_stats(vae)
    vae_dtype = next(vae.parameters()).dtype
    z = latents.to(dtype=vae_dtype, device=next(vae.parameters()).device)
    z = z * std.to(device=z.device, dtype=z.dtype).view(1, -1, 1, 1) + mean.to(device=z.device, dtype=z.dtype).view(1, -1, 1, 1)
    b, c, h, w = z.shape
    if c % 4:
        raise ValueError(f"DiT latent 通道 {c} 不是 4 的倍数")
    z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
    return vae.decode(z, return_dict=False)[0]


def _target_resolution(base: ImageCaptionDataset, image_path: str) -> tuple[int, int]:
    """按数据集分桶规则解析目标分辨率；只读图片头，不解码像素。"""
    if base.buckets:
        with Image.open(image_path) as image:
            width, height = image.size
        return base._find_best_bucket(width, height)
    return base.resolution, base.resolution_h


def precache_latents(
    base: ImageCaptionDataset, cache: MossLatentCache, vae, device, progress_label: str = "latent cache", progress_every: int = 20
) -> dict[str, int]:
    """遍历数据集样本，把缺失的 DiT latent 编码进缓存。"""
    vae.eval()
    vae.to(device)
    cached = 0
    encoded = 0
    total = len(base.samples)
    try:
        for index, sample in enumerate(base.samples, start=1):
            target_w, target_h = _target_resolution(base, sample.image_path)
            if cache.has(sample.image_path, target_w, target_h, sample.source.id):
                cached += 1
                continue
            # 只缓存规范朝向与中心裁剪；翻转/裁剪增强由训练侧在读取缓存后做。
            pixel, _, _, _ = base._load_and_process_image(sample.image_path, target_w, target_h, _flip=False, _random_crop=False)
            with torch.no_grad():
                latent = encode_pixels_to_dit_latents(vae, pixel.unsqueeze(0).to(device))
            cache.save(sample.image_path, target_w, target_h, latent[0], sample.source.id)
            encoded += 1
            if progress_every and index % progress_every == 0:
                print(f"[INFO] {progress_label}: {index}/{total}（新编码 {encoded}, 命中 {cached}）", flush=True)
    finally:
        vae.to("cpu")
    print(f"[INFO] {progress_label} 完成: 新编码 {encoded}, 命中 {cached}, 样本 {total}", flush=True)
    return {"encoded": encoded, "cached": cached, "total": total}


def flip_dit_latents(latents: torch.Tensor) -> torch.Tensor:
    """水平镜像 DiT latent，接受 [C, H, W] 或 [B, C, H, W]（2×2 patch，通道序 c,py,px）。

    只翻转 patch 列而不交换 patch 内左右列，会得到「块镜像」的无效 latent；
    正确镜像是同时翻转 px 通道组与 patch 列空间轴。
    """
    if latents.dim() == 3:
        return flip_dit_latents(latents.unsqueeze(0)).squeeze(0)
    if latents.dim() != 4:
        raise ValueError(f"DiT latent 必须是 3 维或 4 维，收到 {latents.dim()} 维")
    channels = latents.shape[1]
    if channels % 4:
        raise ValueError(f"DiT latent 通道 {channels} 不是 4 的倍数")
    batch, _, height, width = latents.shape
    return latents.reshape(batch, channels // 4, 2, 2, height, width).flip(3).flip(-1).reshape(batch, channels, height, width)


class MossLatentDataset(Dataset):
    """只读 latent 的训练视图；caption 语义与 `ImageCaptionDataset` 一致。"""

    def __init__(self, base: ImageCaptionDataset, cache: MossLatentCache):
        self.base = base
        self.cache = cache
        self._latent_memory: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._latent_memory_bytes = 0
        self._latent_memory_limit_bytes = LATENT_DATASET_MEMORY_BYTES
        self._resolution_cache: dict[tuple[str, int, int], tuple[int, int]] = {}
        self._caption_cache: dict[tuple[str, str, int, int], str] = {}

    def __len__(self) -> int:
        return len(self.base)

    def bucket_key_for_index(self, idx: int) -> tuple[int, int]:
        """把 bucket 查询委托给基础数据集，供 BucketBatchSampler 分组。"""
        return self.base.bucket_key_for_index(idx)

    def _resolution_for(self, sample) -> tuple[int, int]:
        if not self.base.buckets:
            return self.base.resolution, self.base.resolution_h
        try:
            stat = os.stat(sample.image_path)
        except OSError:
            return _target_resolution(self.base, sample.image_path)
        key = (sample.image_path, stat.st_mtime_ns, stat.st_size)
        cached = self._resolution_cache.get(key)
        if cached is None:
            cached = _target_resolution(self.base, sample.image_path)
            self._resolution_cache[key] = cached
        return cached

    def _raw_caption_for(self, sample) -> str:
        caption_path = os.path.splitext(sample.image_path)[0] + sample.source.caption_extension
        try:
            stat = os.stat(caption_path)
            key = (sample.image_path, sample.source.caption_extension, stat.st_mtime_ns, stat.st_size)
        except OSError:
            key = (sample.image_path, sample.source.caption_extension, -1, -1)
        cached = self._caption_cache.get(key)
        if cached is None:
            cached = _find_caption(sample.image_path, sample.source.caption_extension)
            self._caption_cache[key] = cached
        return cached

    def _remember_latent(self, path: str, latent: torch.Tensor) -> None:
        entry_bytes = _tensor_bytes(latent)
        if entry_bytes > self._latent_memory_limit_bytes:
            return
        previous = self._latent_memory.pop(path, None)
        if previous is not None:
            self._latent_memory_bytes -= _tensor_bytes(previous)
        self._latent_memory[path] = latent
        self._latent_memory_bytes += entry_bytes
        while self._latent_memory_bytes > self._latent_memory_limit_bytes and self._latent_memory:
            _, evicted = self._latent_memory.popitem(last=False)
            self._latent_memory_bytes -= _tensor_bytes(evicted)

    def _latent_for(self, sample, target_w: int, target_h: int):
        path = self.cache.path_for(sample.image_path, target_w, target_h, sample.source.id)
        cached = self._latent_memory.get(path)
        if cached is not None:
            self._latent_memory.move_to_end(path)
            return cached
        latent = self.cache.get(sample.image_path, target_w, target_h, sample.source.id)
        if latent is None:
            return None
        self._remember_latent(path, latent)
        return latent

    def _caption_for(self, sample) -> str:
        caption = self._raw_caption_for(sample)
        if not caption:
            caption = sample.source.class_tokens
        if sample.source.caption_prefix:
            separator = "" if sample.source.caption_prefix[-1].isspace() else " "
            caption = f"{sample.source.caption_prefix}{separator}{caption}" if caption else sample.source.caption_prefix
        if self.base.trigger_word and self.base.legacy_mode and caption:
            tags = [tag.strip() for tag in caption.split(",") if tag.strip()]
            tags = [tag for tag in tags if tag != self.base.trigger_word]
            tags.insert(0, self.base.trigger_word)
            caption = ", ".join(tags)
        if self.base.shuffle_caption and caption:
            tags = [tag.strip() for tag in caption.split(",") if tag.strip()]
            if len(tags) > self.base.keep_tokens + 1:
                prefix = tags[: self.base.keep_tokens]
                rest = tags[self.base.keep_tokens :]
                random.shuffle(rest)
                caption = ", ".join(prefix + rest)
        if self.base.caption_dropout_rate > 0 and random.random() < self.base.caption_dropout_rate:
            return ""
        return caption

    def __getitem__(self, idx: int) -> dict:
        sample = self.base.samples[idx]
        target_w, target_h = self._resolution_for(sample)
        latent = self._latent_for(sample, target_w, target_h)
        if latent is None:
            raise KeyError(f"latent 缓存缺失: {sample.image_path} @ {target_w}x{target_h}；请先运行预缓存")
        if self.base.flip_aug and random.random() < 0.5:
            latent = flip_dit_latents(latent)
        return {
            "path": sample.image_path,
            "caption": self._caption_for(sample),
            "resolution": (target_w, target_h),
            "source_id": sample.source.id,
            "sample_index": idx,
            "latents": latent,
        }
