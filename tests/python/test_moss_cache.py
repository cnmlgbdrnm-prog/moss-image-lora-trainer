"""MOSS 缓存契约测试 — 文本缓存、latent 归一化往返与数据集视图。

被测对象：lib.moss_cache
覆盖边界：caption 指纹失效与损坏自愈（含 enable_thinking 变化）；FLUX.2 latent
的 2×2 patch 与 BN 归一化必须可逆；磁盘缓存键绑定文件时间戳与分辨率；
预缓存必须只存规范朝向（不翻转、中心裁剪），模板版本升级必须清空旧缓存；
MossLatentDataset 的 caption 语义与 ImageCaptionDataset 一致，缺缓存时显式
报错；bucket 键必须委托给基础数据集，默认 enable_bucket 路径可构造
BucketBatchSampler。
测试约束：CPU、临时目录、假 VAE；不加载真实模型。
"""

import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

from lib import moss_cache as moss_cache_module
from lib.dataset import BucketBatchSampler, ImageCaptionDataset
from lib.moss_cache import (
    MossLatentCache,
    MossLatentDataset,
    MossTextCache,
    decode_dit_latents_to_pixels,
    encode_pixels_to_dit_latents,
    flip_dit_latents,
    precache_latents,
)
from moss_fakes import FakeFlux2Vae


class MossTextCacheTest(unittest.TestCase):
    def test_text_fingerprint_binds_every_semantic_input(self):
        base = MossTextCache.build_fingerprint("/m/te", "/m/tok", 512, torch.bfloat16, "nf4")
        self.assertNotEqual(base, MossTextCache.build_fingerprint("/m/other", "/m/tok", 512, torch.bfloat16, "nf4"))
        self.assertNotEqual(base, MossTextCache.build_fingerprint("/m/te", "/m/other-tok", 512, torch.bfloat16, "nf4"))
        self.assertNotEqual(base, MossTextCache.build_fingerprint("/m/te", "/m/tok", 256, torch.bfloat16, "nf4"))
        self.assertNotEqual(base, MossTextCache.build_fingerprint("/m/te", "/m/tok", 512, torch.float16, "nf4"))
        self.assertNotEqual(base, MossTextCache.build_fingerprint("/m/te", "/m/tok", 512, torch.bfloat16, "none"))
        self.assertNotEqual(base, MossTextCache.build_fingerprint("/m/te", "/m/tok", 512, torch.bfloat16, "nf4", False))
        self.assertEqual(base, MossTextCache.build_fingerprint("/m/te", "/m/tok", 512, torch.bfloat16, "NF4"))

    def test_latent_fingerprint_binds_vae_path_and_dtype(self):
        base = MossLatentCache.build_fingerprint("/m/vae", torch.float32)
        self.assertNotEqual(base, MossLatentCache.build_fingerprint("/m/vae2", torch.float32))
        self.assertNotEqual(base, MossLatentCache.build_fingerprint("/m/vae", torch.bfloat16))

    def test_save_get_and_fingerprint_invalidation(self):
        with tempfile.TemporaryDirectory() as root:
            cache = MossTextCache(root, "fp-a")
            embeds = torch.randn(5, 16)
            mask = torch.tensor([True, True, True, False, False])
            cache.save("a cat", embeds, mask)
            got_embeds, got_mask = cache.get("a cat", "cpu", torch.float32)
            self.assertEqual(tuple(got_embeds.shape), (1, 5, 16))
            self.assertEqual(got_mask.dtype, torch.bool)
            torch.testing.assert_close(got_embeds[0], embeds)
            self.assertTrue(cache.has("a cat"))

            invalidated = MossTextCache(root, "fp-b")
            self.assertFalse(invalidated.has("a cat"))
            self.assertTrue(invalidated.is_valid())

    def test_corrupt_cache_self_heals(self):
        with tempfile.TemporaryDirectory() as root:
            cache = MossTextCache(root, "fp")
            cache.save("x", torch.zeros(2, 4), torch.ones(2, dtype=torch.bool))
            path = cache._path_for("x")
            with open(path, "wb") as handle:
                handle.write(b"not a zip")
            with self.assertRaises(KeyError):
                cache.get("x", "cpu", torch.float32)
            self.assertFalse(os.path.exists(path))

    def test_precache_counts(self):
        with tempfile.TemporaryDirectory() as root:
            cache = MossTextCache(root, "fp")

            def encoder(prompts):
                batch = len(prompts)
                return torch.zeros(batch, 3, 8), torch.ones(batch, 3, dtype=torch.bool)

            first = cache.precache(["a", "b", ""], encoder)
            self.assertEqual(first, {"encoded": 3, "cached": 0, "total": 3})
            second = cache.precache(["a", "b", ""], encoder)
            self.assertEqual(second, {"encoded": 0, "cached": 3, "total": 3})

    def test_text_cache_get_valid_slices_and_reuses_memory(self):
        with tempfile.TemporaryDirectory() as root:
            cache = MossTextCache(root, "fp")
            embeds = torch.arange(5 * 4, dtype=torch.float32).reshape(5, 4)
            mask = torch.tensor([True, False, True, True, False])
            cache.save("prompt", embeds, mask)
            first_embeds, first_mask = cache.get("prompt", "cpu", torch.float32)
            self.assertEqual(tuple(first_embeds.shape), (1, 5, 4))
            self.assertEqual(tuple(first_mask.shape), (1, 5))
            first_embeds[0, 0, 0] = -999.0
            fresh_embeds, _ = cache.get("prompt", "cpu", torch.float32)
            self.assertEqual(float(fresh_embeds[0, 0, 0]), 0.0)
            os.remove(cache._path_for("prompt"))
            valid, length = cache.get_valid("prompt", "cpu", torch.float32)
            self.assertEqual(length, 3)
            self.assertEqual(tuple(valid.shape), (3, 4))
            torch.testing.assert_close(valid, embeds[mask])

    def test_text_cache_lru_is_bounded(self):
        with tempfile.TemporaryDirectory() as root:
            cache = MossTextCache(root, "fp")
            cache.save("a", torch.zeros(4, 4), torch.ones(4, dtype=torch.bool))
            cache.save("b", torch.ones(4, 4), torch.ones(4, dtype=torch.bool))
            entry_bytes = 4 * 4 * 4 + 4
            cache._memory_limit_bytes = entry_bytes
            cache.get("a", "cpu", torch.float32)
            cache.get("b", "cpu", torch.float32)
            self.assertEqual(list(cache._memory), ["b"])
            os.remove(cache._path_for("a"))
            with self.assertRaises(KeyError):
                cache.get("a", "cpu", torch.float32)
            self.assertTrue(cache.has("b"))


class MossLatentConversionTest(unittest.TestCase):
    def test_patchify_matches_expected_channel_order(self):
        vae = FakeFlux2Vae()
        vae.forced_latent = torch.arange(128, dtype=torch.float32).reshape(1, 32, 2, 2)
        pixels = torch.zeros(1, 3, 16, 16)
        latent = encode_pixels_to_dit_latents(vae, pixels)
        self.assertEqual(tuple(latent.shape), (1, 128, 1, 1))
        expected = torch.arange(128, dtype=torch.float32).reshape(1, 128, 1, 1)
        torch.testing.assert_close(latent, expected)

    def test_flip_dit_latents_matches_image_mirror(self):
        """翻转增强必须等价于镜像原图后再编码，而不是只翻转 patch 列。"""
        vae = FakeFlux2Vae()
        latent = torch.arange(32 * 2 * 4, dtype=torch.float32).reshape(1, 32, 2, 4)
        vae.forced_latent = latent
        patched = encode_pixels_to_dit_latents(vae, torch.zeros(1, 3, 16, 32), sample=False)
        vae.forced_latent = latent.flip(-1)
        mirrored = encode_pixels_to_dit_latents(vae, torch.zeros(1, 3, 16, 32), sample=False)
        self.assertTrue(torch.equal(flip_dit_latents(patched), mirrored))
        # 反例对照：旧实现只翻转 patch 列，与真实镜像不等价。
        self.assertFalse(torch.equal(torch.flip(patched, dims=(-1,)), mirrored))

    def test_decode_inverts_patchify(self):
        vae = FakeFlux2Vae()
        latent = torch.arange(128, dtype=torch.float32).reshape(1, 128, 1, 1)
        decoded = decode_dit_latents_to_pixels(vae, latent)
        self.assertEqual(tuple(decoded.shape), (1, 32, 2, 2))
        expected = torch.arange(128, dtype=torch.float32).reshape(1, 32, 2, 2)
        torch.testing.assert_close(decoded, expected)


class MossLatentCacheTest(unittest.TestCase):
    def test_key_binds_resolution_and_mtime(self):
        with tempfile.TemporaryDirectory() as root:
            image_path = os.path.join(root, "a.png")
            with open(image_path, "wb") as handle:
                handle.write(b"x")
            cache = MossLatentCache(os.path.join(root, "cache"), "fp")
            path_512 = cache.path_for(image_path, 512, 512)
            path_768 = cache.path_for(image_path, 768, 768)
            self.assertNotEqual(path_512, path_768)
            cache.save(image_path, 512, 512, torch.zeros(4, 4, 4))
            self.assertTrue(cache.has(image_path, 512, 512))
            self.assertFalse(cache.has(image_path, 768, 768))
            loaded = cache.get(image_path, 512, 512)
            self.assertEqual(tuple(loaded.shape), (4, 4, 4))

    def test_corrupt_latent_returns_none_and_removes(self):
        with tempfile.TemporaryDirectory() as root:
            image_path = os.path.join(root, "a.png")
            with open(image_path, "wb") as handle:
                handle.write(b"x")
            cache = MossLatentCache(os.path.join(root, "cache"), "fp")
            cache.save(image_path, 512, 512, torch.zeros(2, 2))
            path = cache.path_for(image_path, 512, 512)
            with open(path, "wb") as handle:
                handle.write(b"broken")
            self.assertIsNone(cache.get(image_path, 512, 512))
            self.assertFalse(os.path.exists(path))

    def test_template_version_bump_clears_stale_cache(self):
        """v1 缓存（随机翻转被烘进 latent）必须在 v2 初始化时清空。"""
        with tempfile.TemporaryDirectory() as root:
            cache_dir = os.path.join(root, "cache")
            os.makedirs(cache_dir)
            stale = os.path.join(cache_dir, "latent_stale.npz")
            with open(stale, "wb") as handle:
                handle.write(b"v1")
            with open(os.path.join(cache_dir, "fingerprint.json"), "w", encoding="utf-8") as handle:
                handle.write('{"fingerprint": "old", "template_version": "moss-v1"}')
            MossLatentCache(cache_dir, "fp")
            self.assertFalse(os.path.exists(stale))


class MossLatentDatasetTest(unittest.TestCase):
    def _make_dataset(self, root: str) -> ImageCaptionDataset:
        for index in range(2):
            Image.new("RGB", (64, 64), color=(index * 30, 0, 0)).save(os.path.join(root, f"img{index}.png"))
            with open(os.path.join(root, f"img{index}.txt"), "w", encoding="utf-8") as handle:
                handle.write(f"caption {index}")
        return ImageCaptionDataset(data_dir=root, resolution=64, enable_bucket=False, cache_latents=False)

    def test_precache_and_getitem(self):
        with tempfile.TemporaryDirectory() as root:
            base = self._make_dataset(root)
            vae = FakeFlux2Vae()
            cache = MossLatentCache(os.path.join(root, "cache"), "fp")
            result = precache_latents(base, cache, vae, "cpu", progress_every=0)
            self.assertEqual(result["encoded"], 2)
            dataset = MossLatentDataset(base, cache)
            item = dataset[0]
            self.assertEqual(tuple(item["latents"].shape), (128, 4, 4))
            base_item = base[0]
            self.assertEqual(item["caption"], base_item["caption"])
            self.assertEqual(item["resolution"], (64, 64))
            self.assertNotIn("pixel_values", item)

    def test_precache_stores_canonical_orientation(self):
        """预缓存必须以 _flip=False / _random_crop=False 调用图片处理。"""
        with tempfile.TemporaryDirectory() as root:
            image_path = os.path.join(root, "img.png")
            Image.new("RGB", (64, 64)).save(image_path)
            base = SimpleNamespace(
                samples=[SimpleNamespace(image_path=image_path, source=SimpleNamespace(id="legacy", caption_extension=".txt"))],
                buckets=None,
                resolution=64,
                resolution_h=64,
                calls=[],
            )

            def _load_and_process_image(path, target_w, target_h, **kwargs):
                base.calls.append(kwargs)
                return torch.zeros(3, target_h, target_w), False, 0, 0

            base._load_and_process_image = _load_and_process_image
            cache = MossLatentCache(os.path.join(root, "cache"), "fp")
            precache_latents(base, cache, FakeFlux2Vae(), "cpu", progress_every=0)
            self.assertEqual(base.calls, [{"_flip": False, "_random_crop": False}])

    def test_latent_dataset_flip_is_patch_aware(self):
        """flip_aug 打开时，__getitem__ 必须按 patch 通道序做真实镜像。"""
        with tempfile.TemporaryDirectory() as root:
            image_path = os.path.join(root, "img.png")
            Image.new("RGB", (64, 64)).save(image_path)
            with open(os.path.join(root, "img.txt"), "w", encoding="utf-8") as handle:
                handle.write("caption")
            base = ImageCaptionDataset(data_dir=root, resolution=64, enable_bucket=False, flip_aug=True, cache_latents=False)
            vae = FakeFlux2Vae()
            vae.forced_latent = torch.arange(32 * 8 * 8, dtype=torch.float32).reshape(1, 32, 8, 8)
            cache = MossLatentCache(os.path.join(root, "cache"), "fp")
            precache_latents(base, cache, vae, "cpu", progress_every=0)
            dataset = MossLatentDataset(base, cache)
            sample = base.samples[0]
            raw = cache.get(sample.image_path, 64, 64, sample.source.id)
            with patch("lib.moss_cache.random.random", return_value=0.0):
                item = dataset[0]
            self.assertTrue(torch.equal(item["latents"], flip_dit_latents(raw)))
            self.assertFalse(torch.equal(item["latents"], torch.flip(raw, dims=(-1,))))

    def test_canonical_load_is_deterministic_with_augmentation_on(self):
        """显式 _flip=False / _random_crop=False 时必须得到可复现的原图中心裁剪。"""
        with tempfile.TemporaryDirectory() as root:
            image_path = os.path.join(root, "img.png")
            image = Image.new("RGB", (128, 64), color=(0, 0, 255))
            draw = ImageDraw.Draw(image)
            draw.rectangle([0, 0, 63, 63], fill=(255, 0, 0))
            image.save(image_path)
            with open(os.path.join(root, "img.txt"), "w", encoding="utf-8") as handle:
                handle.write("caption")
            dataset = ImageCaptionDataset(data_dir=root, resolution=(64, 64), enable_bucket=False, flip_aug=True, random_crop=True, cache_latents=False)
            first, did_flip, _, _ = dataset._load_and_process_image(image_path, 64, 64, _flip=False, _random_crop=False)
            second, _, _, _ = dataset._load_and_process_image(image_path, 64, 64, _flip=False, _random_crop=False)
            self.assertFalse(did_flip)
            self.assertTrue(torch.equal(first, second))
            # 左半红、右半蓝：规范朝向不得镜像（红通道左侧更高）。
            self.assertGreater(first[0, :, :8].mean().item(), first[0, :, -8:].mean().item())

    def test_missing_cache_raises(self):
        with tempfile.TemporaryDirectory() as root:
            base = self._make_dataset(root)
            cache = MossLatentCache(os.path.join(root, "cache"), "fp")
            dataset = MossLatentDataset(base, cache)
            with self.assertRaises(KeyError):
                dataset[0]

    def test_bucket_key_delegates_to_base_and_sampler_constructs(self):
        # 默认 enable_bucket=True 时，训练入口直接拿 MossLatentDataset 构造
        # BucketBatchSampler；缺 bucket_key_for_index 会在构造期 AttributeError。
        with tempfile.TemporaryDirectory() as root:
            for index, size in enumerate(((64, 64), (48, 80))):
                Image.new("RGB", size, color=(index * 30, 0, 0)).save(os.path.join(root, f"img{index}.png"))
                with open(os.path.join(root, f"img{index}.txt"), "w", encoding="utf-8") as handle:
                    handle.write(f"caption {index}")
            base = ImageCaptionDataset(
                data_dir=root, resolution=64, enable_bucket=True, min_bucket_reso=32, max_bucket_reso=64, bucket_reso_steps=16, cache_latents=False
            )
            cache = MossLatentCache(os.path.join(root, "cache"), "fp")
            dataset = MossLatentDataset(base, cache)
            self.assertEqual(dataset.bucket_key_for_index(0), base.bucket_key_for_index(0))
            sampler = BucketBatchSampler(dataset, batch_size=1)
            self.assertTrue(sampler.groups)
            self.assertEqual(sum(len(indices) for indices in sampler.groups.values()), len(base))

    def test_dataset_caches_latent_and_caption_reads(self):
        with tempfile.TemporaryDirectory() as root:
            base = self._make_dataset(root)
            vae = FakeFlux2Vae()
            cache = MossLatentCache(os.path.join(root, "cache"), "fp")
            precache_latents(base, cache, vae, "cpu", progress_every=0)
            dataset = MossLatentDataset(base, cache)
            real_get = cache.get
            calls = []

            def counting_get(*args, **kwargs):
                calls.append(args)
                return real_get(*args, **kwargs)

            with (
                patch.object(cache, "get", side_effect=counting_get),
                patch.object(moss_cache_module, "_find_caption", wraps=moss_cache_module._find_caption) as find_caption,
            ):
                first = dataset[0]
                second = dataset[0]
            self.assertEqual(len(calls), 1)
            self.assertEqual(find_caption.call_count, 1)
            self.assertTrue(torch.equal(first["latents"], second["latents"]))
            self.assertEqual(first["caption"], second["caption"])

    def test_dataset_latent_memory_limit_falls_back_to_disk(self):
        with tempfile.TemporaryDirectory() as root:
            base = self._make_dataset(root)
            cache = MossLatentCache(os.path.join(root, "cache"), "fp")
            precache_latents(base, cache, FakeFlux2Vae(), "cpu", progress_every=0)
            dataset = MossLatentDataset(base, cache)
            dataset._latent_memory_limit_bytes = 0
            real_get = cache.get
            calls = []
            with patch.object(cache, "get", side_effect=lambda *a, **k: (calls.append(a), real_get(*a, **k))[1]):
                dataset[0]
                dataset[0]
            self.assertEqual(len(calls), 2)
            self.assertEqual(len(dataset._latent_memory), 0)


if __name__ == "__main__":
    unittest.main()
