"""MOSS 训练入口契约测试 — 辅助函数、停止标志与预检失败路径。

被测对象：moss_train_network
覆盖边界：配置布尔/精度解析；显存计划来自真实配置；LoRA 保存写出可读
safetensors 与 metadata；caption 收集与数据集语义一致；resume 学习率对齐
（含分层启用时按组倍率恢复、组名漂移与解锁锁定层显式拒绝）；分层规格按守卫后
rank 夹紧且早于 DiT 加载失败；停止标志触发中断；
预检错误必须 SystemExit(1) 而不是继续加载模型。
测试约束：CPU、临时目录；不加载真实 MOSS 权重。
"""

import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from accelerate.state import AcceleratorState, GradientState
from safetensors import safe_open
from safetensors.torch import load_file

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "data", "training-scripts"))

import moss_train_network as entry
from lib.moss_lora import sync_resume_lr
from lib.dataset import ImageCaptionDataset
from lib.moss_encoder import MossTextConditioner, MossTextEncoderConfig
from lib.moss_support import MossSupportError
from lib.resume import ResumeCursor, build_training_layout
from lib.saver import find_training_state_path
from lib.moss_vram_guard import TrainingPlan
from moss_fakes import FakeFlux2Vae, FakeTextModel, FakeTokenizer, tiny_moss_model


def reset_accelerate_state() -> None:
    """Accelerate 状态是进程级单例：清空设备和精度，避免跨测试文件残留。"""
    AcceleratorState._reset_state(reset_partial_state=True)
    GradientState._reset_state()


class EntryHelperTest(unittest.TestCase):
    def test_as_bool(self):
        self.assertTrue(entry._as_bool(True))
        self.assertTrue(entry._as_bool("true"))
        self.assertTrue(entry._as_bool("1"))
        self.assertFalse(entry._as_bool("false"))
        self.assertFalse(entry._as_bool(None))

    def test_dtype_of(self):
        self.assertEqual(entry._dtype_of("bf16"), torch.bfloat16)
        self.assertEqual(entry._dtype_of("fp16"), torch.float16)
        self.assertEqual(entry._dtype_of("no"), torch.float32)
        self.assertEqual(entry._dtype_of("unknown"), torch.bfloat16)

    def test_lora_dtype_stays_fp32_for_every_mixed_precision(self):
        # bf16 在权重 0.2 附近的 ULP 与 7e-4 学习率同阶；主权重/梯度必须 fp32。
        self.assertIs(entry._lora_dtype(torch.float16), torch.float32)
        self.assertIs(entry._lora_dtype(torch.bfloat16), torch.float32)
        self.assertIs(entry._lora_dtype(torch.float32), torch.float32)

    def test_normalize_mixed_precision_keeps_fp16_and_coerces_fp8(self):
        # fp16 保留并由训练入口启用 fp32_residual；fp8 没有修复路径，改 bf16。
        self.assertEqual(entry._normalize_mixed_precision("fp16"), ("fp16", False))
        self.assertEqual(entry._normalize_mixed_precision("fp8"), ("bf16", True))
        self.assertEqual(entry._normalize_mixed_precision("bf16"), ("bf16", False))
        self.assertEqual(entry._normalize_mixed_precision("fp32"), ("no", False))
        self.assertEqual(entry._normalize_mixed_precision("no"), ("no", False))
        self.assertEqual(entry._normalize_mixed_precision(None), ("bf16", False))
        self.assertEqual(entry._normalize_mixed_precision("unknown"), ("bf16", False))

    def test_is_finite_number_rejects_non_numbers_and_non_finite(self):
        self.assertTrue(entry._is_finite_number(0))
        self.assertTrue(entry._is_finite_number(0.5))
        self.assertFalse(entry._is_finite_number(float("nan")))
        self.assertFalse(entry._is_finite_number(float("inf")))
        self.assertFalse(entry._is_finite_number(float("-inf")))
        self.assertFalse(entry._is_finite_number(True))
        self.assertFalse(entry._is_finite_number("1"))
        self.assertFalse(entry._is_finite_number(None))

    def test_should_skip_optimizer_step_enumerates_the_input_space(self):
        for group in (False, True):
            for value in (0.0, 0.5, float("nan"), float("inf"), float("-inf")):
                expected = group or not math.isfinite(value)
                self.assertEqual(entry._should_skip_optimizer_step(group, value), expected)

    def test_format_batch_samples_truncates_and_keeps_basenames(self):
        items = [{"path": rf"C:\data\img_{index}.png"} for index in range(6)]
        self.assertEqual(entry._format_batch_samples(items, limit=4), "img_0.png, img_1.png, img_2.png, img_3.png, ...(+2)")
        self.assertEqual(entry._format_batch_samples([{"caption": "no path"}]), "<unknown>")
        self.assertEqual(entry._format_batch_samples([]), "<empty>")

    def test_text_encoder_dtype_does_not_follow_training_precision(self):
        # 文本编码器只做一次前向并写缓存，精度固定 bf16（不支持时 fp16）；
        # 跟随 fp32 会让 9B 编码器卡死文本预缓存，进不了训练。
        self.assertIs(entry._text_encoder_dtype(True), torch.bfloat16)
        self.assertIs(entry._text_encoder_dtype(False), torch.float16)

    def test_cache_targets_only_split_in_cache_only_mode(self):
        # 训练路径两种缓存都必须齐全；只有 cache-only 才按目标裁剪。
        self.assertEqual(entry._cache_targets(False, "text"), (True, True))
        self.assertEqual(entry._cache_targets(True, "both"), (True, True))
        self.assertEqual(entry._cache_targets(True, "text"), (True, False))
        self.assertEqual(entry._cache_targets(True, "latent"), (False, True))
        with self.assertRaises(ValueError):
            entry._cache_targets(True, "unknown")

    def test_resolution_pair_keeps_ui_aspect_ratio(self):
        # UI 的分辨率是权威：宽高原样保留并按 16 对齐，不按最大边强制方形。
        self.assertEqual(entry._resolution_pair([768, 1024]), (768, 1024))
        self.assertEqual(entry._resolution_pair([1024, 768]), (1024, 768))
        self.assertEqual(entry._resolution_pair([500, 1020]), (512, 1024))
        self.assertEqual(entry._resolution_pair(512), (512, 512))

    def test_resolve_final_epoch_reports_last_active_epoch(self):
        # 步数截停发生在 epoch 1 内：current_epoch 仍是 0，最终保存必须报 1。
        self.assertEqual(entry.resolve_final_epoch(0), 1)
        self.assertEqual(entry.resolve_final_epoch(1), 2)

    def test_identity_collate_keeps_per_sample_captions(self):
        batch = [{"caption": "a", "latents": torch.zeros(1)}, {"caption": "b", "latents": torch.ones(1)}]
        collated = entry._identity_collate(batch)
        self.assertEqual([item["caption"] for item in collated], ["a", "b"])
        self.assertIs(collated[0], batch[0])

    def test_resolve_max_epochs_expands_steps_only_config(self):
        # 只给 20 步、每轮 111 个 batch：必须得到非空 epoch 上界。
        self.assertEqual(entry.resolve_max_epochs(20, 0, 111, 1), 2)
        # 显式 epoch 优先。
        self.assertEqual(entry.resolve_max_epochs(20, 3, 111, 1), 3)
        # 两者都缺省时回退 10 轮。
        self.assertEqual(entry.resolve_max_epochs(0, 0, 111, 1), 10)
        # 梯度累积按 mini-batch 换算。
        self.assertEqual(entry.resolve_max_epochs(20, 0, 10, 4), 9)

    def test_activate_training_mode_switches_eval_model_to_train(self):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2)).eval()
        self.assertFalse(model.training)
        entry.activate_training_mode(model)
        self.assertTrue(model.training)
        self.assertTrue(model[0].training)

    def test_build_training_plan(self):
        config = {"optimizer": {"type": "adamw8bit"}}
        plan = entry._build_training_plan(config, resolution=512, rank=8, alpha=8, max_text_length=512, quant="nf4", blocks_to_swap=0)
        self.assertEqual(plan, TrainingPlan())

    def test_network_device_placement_disables_network_move_only_with_swap(self):
        self.assertEqual(entry._network_device_placement(0), [True, True, True, True])
        self.assertEqual(entry._network_device_placement(8), [False, True, True, True])

    def test_resolve_moss_forward_mode_auto_upgrades_swap_batch_combo(self):
        self.assertEqual(entry._resolve_moss_forward_mode({}, 0, 3), ("sequential", []))
        self.assertEqual(entry._resolve_moss_forward_mode({"moss_forward_mode": "batched"}, 8, 1), ("batched", []))
        self.assertEqual(entry._resolve_moss_forward_mode({"moss_forward_mode": "sequential"}, 8, 1), ("sequential", []))
        mode, warnings_out = entry._resolve_moss_forward_mode({"moss_forward_mode": "sequential"}, 8, 3)
        self.assertEqual(mode, "batched")
        self.assertEqual(len(warnings_out), 1)
        self.assertIn("自动切换 batched", warnings_out[0])
        mode, warnings_out = entry._resolve_moss_forward_mode({"moss_forward_mode": "parallel"}, 8, 3)
        self.assertEqual(mode, "batched")
        self.assertEqual(len(warnings_out), 2)
        self.assertIn("非法值", warnings_out[0])
        self.assertIn("自动切换 batched", warnings_out[1])

    def test_runtime_numeric_overrides_validate(self):
        cfg = {"sample_steps": "12", "seed": 7, "sample_guidance_scale": "4.5", "sample_every_n_steps": True}
        self.assertEqual(entry._runtime_int(cfg, "sample_steps", 20, minimum=1), 12)
        self.assertEqual(entry._runtime_int(cfg, "seed", 42), 7)
        self.assertEqual(entry._runtime_float(cfg, "sample_guidance_scale", 3.0), 4.5)
        # 布尔、非法、越界与缺失都回退启动固化值
        self.assertEqual(entry._runtime_int(cfg, "sample_every_n_steps", 5), 5)
        self.assertEqual(entry._runtime_int({"sample_steps": "abc"}, "sample_steps", 20, minimum=1), 20)
        self.assertEqual(entry._runtime_int({"sample_steps": 0}, "sample_steps", 20, minimum=1), 20)
        self.assertEqual(entry._runtime_float({"sample_guidance_scale": "nan"}, "sample_guidance_scale", 3.0), 3.0)
        self.assertEqual(entry._runtime_int(None, "seed", 42), 42)

    def test_resolve_sample_seed_randomizes_only_for_negative(self):
        self.assertEqual(entry._resolve_sample_seed(42, 0), 42)
        self.assertEqual(entry._resolve_sample_seed(42, 2), 44)
        with patch.object(entry.random, "randint", return_value=12345):
            self.assertEqual(entry._resolve_sample_seed(-1, 0), 12345)

    def test_non_finite_streak_resets_and_aborts(self):
        """有限更新清零；连续非有限更新累计到上限才终止（单次只跳过该更新）。"""
        self.assertEqual(entry._next_non_finite_streak(3, "apply"), 0)
        self.assertEqual(entry._next_non_finite_streak(0, "skip_update"), 1)
        self.assertEqual(entry._next_non_finite_streak(8, "skip_update"), 9)
        with self.assertRaises(FloatingPointError):
            entry._next_non_finite_streak(entry.NON_FINITE_UPDATE_LIMIT - 1, "skip_update")

    def test_runtime_unsupported_warnings_are_one_shot(self):
        warned: set[str] = set()
        cfg = {"sample_prompts": "x", "sample_sampler": "heun", "sample_lora_strength": 0.5}
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            entry._warn_runtime_unsupported(cfg, ["y"], warned)
            entry._warn_runtime_unsupported(cfg, ["y"], warned)
        output = buffer.getvalue()
        self.assertEqual(output.count("提示词不会生效"), 1)
        self.assertEqual(output.count("采样器变更不生效"), 1)
        self.assertEqual(output.count("强度 1.0"), 1)
        unchanged = io.StringIO()
        with redirect_stdout(unchanged):
            entry._warn_runtime_unsupported({"sample_prompts": "same"}, ["same"], set())
        self.assertEqual(unchanged.getvalue(), "")

    def test_swap_assertion_accepts_cpu_and_rejects_non_cpu(self):
        cpu_dit = SimpleNamespace(layers=[torch.nn.Linear(2, 2)])
        entry._assert_swap_blocks_on_cpu(cpu_dit)
        meta_dit = SimpleNamespace(layers=[torch.nn.Linear(2, 2, device="meta")])
        with self.assertRaises(RuntimeError):
            entry._assert_swap_blocks_on_cpu(meta_dit)

    def test_build_training_plan_carries_alpha(self):
        plan = entry._build_training_plan(
            {"optimizer": {"type": "adamw8bit"}}, resolution=512, rank=16, alpha=8, max_text_length=256, quant="nf4", blocks_to_swap=0
        )
        self.assertEqual(plan.rank, 16)
        self.assertEqual(plan.alpha, 8)

    def test_save_lora_writes_safetensors(self):
        with tempfile.TemporaryDirectory() as root:
            path = entry._save_lora(
                {"lora_unet_layers_0_proj_q.lora_down.weight": torch.zeros(2, 2), "lora_unet_layers_0_proj_q.alpha": torch.tensor(257.0)},
                root,
                "demo",
                {"ss_network_dim": 8},
                "bf16",
            )
            self.assertTrue(os.path.isfile(path))
            self.assertFalse(os.path.exists(path + ".tmp"))
            with safe_open(path, framework="pt") as handle:
                self.assertEqual(handle.metadata()["ss_network_dim"], "8")
                tensor = handle.get_tensor("lora_unet_layers_0_proj_q.lora_down.weight")
                self.assertEqual(tensor.dtype, torch.bfloat16)
                alpha = handle.get_tensor("lora_unet_layers_0_proj_q.alpha")
                self.assertEqual(alpha.dtype, torch.float32)
                self.assertEqual(alpha.item(), 257.0)

    def test_save_lora_failure_leaves_no_partial_files(self):
        """保存失败时不得留下半截 .safetensors 或 .tmp。"""
        with tempfile.TemporaryDirectory() as root:
            with patch("safetensors.torch.save_file", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    entry._save_lora({"lora_unet_layers_0_proj_q.lora_down.weight": torch.zeros(2, 2)}, root, "demo", {}, "bf16")
            self.assertEqual(os.listdir(root), [])

    def test_lora_metadata(self):
        network = SimpleNamespace(network_dim=8, network_alpha=4.0, include_root=True, dropout=0.1)
        metadata = entry._lora_metadata(network, {"network": {}, "lr_scheduler": {}, "optimizer": {}}, 10, 2)
        self.assertEqual(metadata["ss_network_dim"], 8)
        self.assertEqual(metadata["ss_network_alpha"], 4.0)
        self.assertEqual(metadata["ss_steps"], 10)
        self.assertEqual(metadata["ss_epoch"], 2)

    def test_sync_resume_lr(self):
        optimizer = torch.optim.SGD([{"params": [torch.nn.Parameter(torch.zeros(1))]}, {"params": [torch.nn.Parameter(torch.zeros(1))]}], lr=1e-3)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
        sync_resume_lr(optimizer, scheduler, 1e-4)
        self.assertEqual([group["lr"] for group in optimizer.param_groups], [1e-4, 1e-4])
        self.assertEqual(scheduler.base_lrs, [1e-4, 1e-4])

    def test_save_checkpoint_state_keeps_unsuffixed_base_name(self):
        """状态文件名由 save_training_state 追加 step/epoch；调用方不得先拼一遍。"""
        optimizer = SimpleNamespace(state_dict=lambda: {"opt": 1})
        scheduler = SimpleNamespace(state_dict=lambda: {"sch": 1})
        with patch.object(entry, "save_training_state", return_value="/out/demo_step10_epoch2_state.pt") as save:
            path = entry._save_checkpoint_state(
                optimizer,
                scheduler,
                "/out",
                "demo",
                step=10,
                epoch=2,
                resume_cursor="cursor",
                training_layout="layout",
                sampler_state={"sampler": 1},
                epoch_batch_count=4,
            )
        save.assert_called_once_with(
            {"opt": 1},
            {"sch": 1},
            "/out",
            "demo",
            step=10,
            epoch=2,
            resume_cursor="cursor",
            training_layout="layout",
            sampler_state={"sampler": 1},
            epoch_batch_count=4,
            include_step_epoch=True,
        )
        self.assertEqual(path, "/out/demo_step10_epoch2_state.pt")

    def test_final_state_name_pairs_with_final_weights(self):
        optimizer = SimpleNamespace(state_dict=lambda: {"opt": 1})
        scheduler = SimpleNamespace(state_dict=lambda: {"sch": 1})
        layout = build_training_layout(
            batches_per_epoch=10,
            batch_size=1,
            gradient_accumulation_steps=1,
            num_processes=1,
            bucket_config={"enabled": True, "mode": "discard"},
            dataset_fingerprint="fp",
            sampler_seed=42,
        )
        with tempfile.TemporaryDirectory() as root:
            state_path = entry._save_checkpoint_state(
                optimizer,
                scheduler,
                root,
                "demo_final",
                step=5,
                epoch=1,
                resume_cursor=ResumeCursor(1, 0),
                training_layout=layout,
                sampler_state={"epoch": 1},
                epoch_batch_count=10,
                include_step_epoch=False,
            )
            self.assertEqual(os.path.basename(state_path), "demo_final_state.pt")
            weight_path = os.path.join(root, "demo_final.safetensors")
            with open(weight_path, "wb") as handle:
                handle.write(b"x")
            # 扫描器按 `<权重名>_state.pt` 配对；final 必须能从这里找到 sidecar。
            self.assertEqual(find_training_state_path(weight_path), state_path)

    def test_stop_file_sets_interrupted(self):
        previous_path = entry._stop_file_path
        previous_flag = entry._interrupted
        try:
            with tempfile.TemporaryDirectory() as root:
                stop_file = os.path.join(root, ".stop_training")
                with open(stop_file, "w", encoding="utf-8") as handle:
                    handle.write("stop")
                entry._stop_file_path = stop_file
                entry._interrupted = False
                entry._check_stop_file()
                self.assertTrue(entry._interrupted)
        finally:
            entry._stop_file_path = previous_path
            entry._interrupted = previous_flag


class DatasetCaptionTest(unittest.TestCase):
    def test_captions_include_trigger_and_prefix(self):
        with tempfile.TemporaryDirectory() as root:
            from PIL import Image

            Image.new("RGB", (64, 64)).save(os.path.join(root, "a.png"))
            with open(os.path.join(root, "a.txt"), "w", encoding="utf-8") as handle:
                handle.write("tag one, tag two")
            dataset = ImageCaptionDataset(data_dir=root, resolution=64, enable_bucket=False, cache_latents=False, trigger_word="moss")
            captions = entry._dataset_captions(dataset)
            self.assertEqual(captions, ["moss, tag one, tag two"])


class PreflightFailureTest(unittest.TestCase):
    def test_missing_paths_exit_before_model_load(self):
        config = {
            "model": {"moss_dit_path": "Z:/missing", "moss_text_encoder": "", "moss_vae": ""},
            "dataset": {"resolution": 512},
            "network": {"rank": 8},
            "training": {},
        }
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            with self.assertRaises(SystemExit) as context:
                entry.train(config)
        self.assertEqual(context.exception.code, 1)
        self.assertIn("[ERROR]", buffer.getvalue())


class TrainingLoopEndToEndTest(unittest.TestCase):
    """真实入口 2 步训练：bucket 关闭路径、checkpoint/sidecar、续训与停止。

    外部权重与设备被替换为假对象，但 train() 的数据集、采样器、训练循环、
    保存与续训逻辑全部走真实实现。
    """

    def setUp(self):
        reset_accelerate_state()
        entry._interrupted = False
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.data_dir = os.path.join(self.root, "data")
        os.makedirs(self.data_dir)
        from PIL import Image

        for index in range(2):
            Image.new("RGB", (64, 64), color=(index * 40, 0, 0)).save(os.path.join(self.data_dir, f"img{index}.png"))
            with open(os.path.join(self.data_dir, f"img{index}.txt"), "w", encoding="utf-8") as handle:
                handle.write(f"caption {index}")
        self.out_dir = os.path.join(self.root, "out")
        self.dit_dir = os.path.join(self.root, "dit")
        self.te_dir = os.path.join(self.root, "te")
        self.tok_dir = os.path.join(self.root, "tok")
        self.vae_dir = os.path.join(self.root, "vae")
        for directory in (self.dit_dir, self.te_dir, self.tok_dir, self.vae_dir):
            os.makedirs(directory)
            with open(os.path.join(directory, "config.json"), "w", encoding="utf-8") as handle:
                handle.write("{}")
        with open(os.path.join(self.tok_dir, "tokenizer_config.json"), "w", encoding="utf-8") as handle:
            handle.write("{}")

    def tearDown(self):
        reset_accelerate_state()
        entry._interrupted = False
        self._tmp.cleanup()

    def _config(self, **training_overrides):
        training = {
            "output_dir": self.out_dir,
            "output_name": "demo",
            "max_train_steps": 2,
            "max_train_epochs": 1,
            "mixed_precision": "no",
            "gradient_accumulation_steps": 1,
            "gradient_checkpointing": True,
            "save_every_n_steps": 1,
            "save_last_n_steps": 2,
            "save_precision": "fp32",
            "max_text_length": 64,
            "vram_guard_enabled": False,
        }
        training.update(training_overrides)
        return {
            "model": {
                "moss_dit_path": self.dit_dir,
                "moss_text_encoder": self.te_dir,
                "moss_tokenizer": self.tok_dir,
                "moss_vae": self.vae_dir,
                "moss_quant": "nf4",
                "moss_text_encoder_quant": "nf4",
                "moss_text_cache_dir": os.path.join(self.out_dir, "text-cache"),
                "moss_latent_cache_dir": os.path.join(self.out_dir, "latent-cache"),
            },
            "network": {"rank": 4, "alpha": 4, "network_args": []},
            "training": training,
            "dataset": {
                "train_data_dir": self.data_dir,
                "resolution": [64, 64],
                "enable_bucket": False,
                "batch_size": 1,
                "caption_extension": ".txt",
                "repeats": 1,
            },
            "optimizer": {"type": "AdamW", "learning_rate": 1e-3},
            "lr_scheduler": {"type": "constant", "learning_rate": 1e-3},
        }

    def _run_train(
        self, config, resume_path=None, poison_first_forward=False, poison_all_forwards=False, expect_exit=False, expect_error=None, dit_loader=None
    ):
        conditioner = MossTextConditioner(FakeTextModel(hidden_size=32), FakeTokenizer(), MossTextEncoderConfig(max_length=64))
        fake_vae = FakeFlux2Vae(latent_channels=2, dit_channels=8)
        fake_dit = tiny_moss_model(num_layers=2)
        real_scan = entry.scan_moss_modules
        with ExitStack() as stack:
            stack.enter_context(patch.object(entry, "load_moss_text_encoder", return_value=conditioner))
            if dit_loader is not None:
                stack.enter_context(patch.object(entry, "load_moss_transformer_nf4", dit_loader))
            else:
                stack.enter_context(patch.object(entry, "load_moss_transformer_nf4", return_value=fake_dit))
            stack.enter_context(patch.object(entry, "scan_moss_modules", side_effect=lambda model, num_layers=42: real_scan(model, num_layers=2)))
            stack.enter_context(patch("diffusers.AutoencoderKLFlux2.from_pretrained", return_value=fake_vae))
            stack.enter_context(patch("torch.cuda.reset_peak_memory_stats"))
            stack.enter_context(patch("torch.cuda.max_memory_allocated", return_value=0))
            stack.enter_context(patch("torch.cuda.max_memory_reserved", return_value=0))
            stack.enter_context(patch("torch.cuda.mem_get_info", return_value=(8 * 1024**3, 4 * 1024**3)))
            if poison_first_forward or poison_all_forwards:
                # 训练前的注意力后端验证也会调一次 DiT；跳过它，让注毒落在训练 batch。
                stack.enter_context(patch.object(entry, "verify_moss_sdpa", return_value="math"))
                poisoned = {"done": False}

                def _poison_first_forward(_module, _inputs, output):
                    if not poison_all_forwards:
                        if poisoned["done"]:
                            return None
                        poisoned["done"] = True
                    if isinstance(output, tuple):
                        return (torch.full_like(output[0], float("nan")),) + tuple(output[1:])
                    return torch.full_like(output, float("nan"))

                handle = fake_dit.register_forward_hook(_poison_first_forward)
                stack.callback(handle.remove)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                if expect_exit:
                    with self.assertRaises(SystemExit) as context:
                        entry.train(config, resume_path)
                    self.assertEqual(context.exception.code, 1)
                elif expect_error is not None:
                    with self.assertRaises(expect_error):
                        entry.train(config, resume_path)
                else:
                    entry.train(config, resume_path)
        return buffer.getvalue()

    def _run_cache_only(self, config, target="both"):
        conditioner = MossTextConditioner(FakeTextModel(hidden_size=32), FakeTokenizer(), MossTextEncoderConfig(max_length=64))
        fake_vae = FakeFlux2Vae(latent_channels=2, dit_channels=8)
        with (
            patch.object(entry, "load_moss_text_encoder", return_value=conditioner) as te_loader,
            patch.object(entry, "load_moss_transformer_nf4") as dit_loader,
            patch("diffusers.AutoencoderKLFlux2.from_pretrained", return_value=fake_vae),
            patch("torch.cuda.reset_peak_memory_stats"),
            patch("torch.cuda.max_memory_allocated", return_value=0),
            patch("torch.cuda.max_memory_reserved", return_value=0),
            patch("torch.cuda.mem_get_info", return_value=(8 * 1024**3, 4 * 1024**3)),
        ):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                entry.train(config, cache_only=True, cache_target=target)
        return buffer.getvalue(), te_loader, dit_loader

    def test_accumulation_passes_unscaled_loss_to_accelerate(self):
        """真实入口的 loss 只由 Accelerate 缩放，累积不应重复除以步数。"""
        config = self._config(max_train_steps=1, gradient_accumulation_steps=2)
        losses = []
        backward = entry.Accelerator.backward

        def record_backward(accelerator, loss, **kwargs):
            losses.append(float(loss.detach()))
            return backward(accelerator, loss, **kwargs)

        def constant_loss(pred, target, *args):
            return pred * 0 + 1

        with (
            patch.object(entry.Accelerator, "backward", record_backward),
            patch.object(entry, "conditional_loss", side_effect=constant_loss),
            patch.object(entry, "compute_loss_weighting", return_value=1.0),
        ):
            self._run_train(config)
        self.assertEqual(losses, [1.0, 1.0])

    def test_default_speed_settings_avoid_per_step_empty_cache(self):
        """NF4 默认不再每步 empty_cache；激活卸载仍随梯度检查点保持开启。"""
        output = self._run_train(self._config(max_train_steps=1))
        self.assertNotIn("empty_cache 间隔: 1 步", output)
        self.assertIn("激活重算输入卸载", output)

    def test_adaptive_clean_end_target_constant_within_accumulation_group(self):
        """同一优化器步内的 micro-batch 共用同一 clean-end 目标，bias 只在下一更新步生效。"""
        config = self._config(max_train_steps=1, gradient_accumulation_steps=2, moss_sigma_schedule="auto_adaptive")
        base_state = entry.MossAdaptiveCleanEndState

        class BiasDriftState(base_state):
            def _observe_values(self, losses, sigma_values, mixture_values):
                settled = super()._observe_values(losses, sigma_values, mixture_values)
                self.bias = min(0.08, self.bias + 0.01)
                return settled

        targets = []
        mask_flags = []
        real_sample = entry.sample_moss_sigmas

        def record_sample(*args, **kwargs):
            targets.append(kwargs.get("clean_end_share"))
            mask_flags.append(bool(kwargs.get("return_mixture_mask", False)))
            return real_sample(*args, **kwargs)

        with patch.object(entry, "MossAdaptiveCleanEndState", BiasDriftState), patch.object(entry, "sample_moss_sigmas", side_effect=record_sample):
            self._run_train(config)
        self.assertEqual(len(targets), 2)
        self.assertIsNotNone(targets[0])
        self.assertEqual(targets[1], targets[0])
        self.assertEqual(mask_flags, [True, True])

    def test_adaptive_window_log_printed_when_window_settles(self):
        """累积组在同步边界确认有效后提交并打印 [MOSS adaptive] 充分统计量日志。"""
        config = self._config(
            max_train_steps=1, max_train_epochs=1, gradient_accumulation_steps=2, moss_sigma_schedule="auto_adaptive", moss_clean_end_breathe=False
        )
        real_state_cls = entry.MossAdaptiveCleanEndState
        sample_calls = {"index": 0}

        def fake_sample(batch_size, device, generator=None, clean_end_share=None, *, return_mixture_mask=False):
            self.assertTrue(return_mixture_mask)
            index = sample_calls["index"]
            sample_calls["index"] += 1
            sigma_value = 0.3 if index == 0 else 0.8
            sigmas = torch.full((int(batch_size),), sigma_value, device=device, dtype=torch.float32)
            mask = torch.zeros(int(batch_size), device=device, dtype=torch.bool)
            return sigmas, mask

        with (
            patch.object(entry, "MossAdaptiveCleanEndState", lambda: real_state_cls(window_min_samples=1)),
            patch.object(entry, "sample_moss_sigmas", side_effect=fake_sample),
        ):
            output = self._run_train(config)
        self.assertIn("[MOSS adaptive] window=1", output)
        self.assertIn("action=baseline", output)

    def test_non_finite_gradient_group_discards_adaptive_observations(self):
        """整组梯度非有限被跳过时，同组有限样本不得进入自适应窗口统计。"""
        config = self._config(
            max_train_steps=1, max_train_epochs=1, gradient_accumulation_steps=2, moss_sigma_schedule="auto_adaptive", moss_clean_end_breathe=False
        )
        real_state_cls = entry.MossAdaptiveCleanEndState
        state = real_state_cls(window_min_samples=1)
        sampled = []

        def fake_sample(batch_size, device, generator=None, clean_end_share=None, *, return_mixture_mask=False):
            sigma_value = 0.3 if not sampled else 0.8
            sampled.append(sigma_value)
            sigmas = torch.full((int(batch_size),), sigma_value, device=device, dtype=torch.float32)
            mask = torch.zeros(int(batch_size), device=device, dtype=torch.bool)
            return sigmas, mask

        with (
            patch.object(entry, "MossAdaptiveCleanEndState", return_value=state),
            patch.object(entry, "sample_moss_sigmas", side_effect=fake_sample),
            patch.object(entry, "conditional_loss", side_effect=lambda pred, *_: pred * 0 + 1),
            patch.object(entry, "compute_loss_weighting", return_value=1.0),
            patch.object(entry, "_compute_grad_norm_and_clip", return_value=float("nan")),
        ):
            output = self._run_train(config)
        self.assertEqual(sampled, [0.3, 0.8])
        self.assertEqual(state.settled_windows, 0)
        self.assertEqual(state.window_native_count, 0)
        self.assertEqual(state.window_noisy_count, 0)
        self.assertIn("梯度非有限", output)
        self.assertNotIn("[MOSS adaptive]", output)

    def test_cyclic_clean_end_schedule_propagates_for_both_auto_modes(self):
        """auto_progress/auto_adaptive 均按 cycle_epochs 循环：1 epoch 一轮时 4 步目标交替 0.12/0.38。"""
        for mode in ("auto_progress", "auto_adaptive"):
            with self.subTest(mode=mode):
                config = self._config(
                    max_train_steps=4,
                    max_train_epochs=2,
                    moss_sigma_schedule=mode,
                    moss_clean_end_min=0.12,
                    moss_clean_end_max=0.38,
                    moss_clean_end_breathe=False,
                    moss_clean_end_cycle_epochs=1,
                )
                config["training"]["output_dir"] = os.path.join(self.root, f"out-{mode}")
                targets = []
                mask_flags = []
                real_sample = entry.sample_moss_sigmas

                def record_sample(*args, _targets=targets, _mask_flags=mask_flags, _real_sample=real_sample, **kwargs):
                    _targets.append(kwargs.get("clean_end_share"))
                    _mask_flags.append(bool(kwargs.get("return_mixture_mask", False)))
                    return _real_sample(*args, **kwargs)

                with patch.object(entry, "sample_moss_sigmas", side_effect=record_sample):
                    output = self._run_train(config)
                self.assertEqual(len(targets), 4)
                for target, expected in zip(targets, (0.12, 0.38, 0.12, 0.38), strict=True):
                    self.assertAlmostEqual(target, expected)
                self.assertEqual(mask_flags, [mode == "auto_adaptive"] * 4)
                self.assertIn("cycle_epochs=1", output)

    def test_clean_end_cycle_epochs_zero_keeps_legacy_curve(self):
        """cycle_epochs=0 走旧单次四段曲线（短训 total=4 仍按 0.15/0.35/0.90 推进）。"""
        config = self._config(
            max_train_steps=4,
            max_train_epochs=2,
            moss_sigma_schedule="auto_progress",
            moss_clean_end_min=0.12,
            moss_clean_end_max=0.38,
            moss_clean_end_breathe=False,
            moss_clean_end_cycle_epochs=0,
        )
        targets = []
        real_sample = entry.sample_moss_sigmas

        def record_sample(*args, **kwargs):
            targets.append(kwargs.get("clean_end_share"))
            return real_sample(*args, **kwargs)

        with patch.object(entry, "sample_moss_sigmas", side_effect=record_sample):
            output = self._run_train(config)
        self.assertEqual(len(targets), 4)
        for target, expected in zip(targets, (0.12, 0.25, 0.38, 0.38), strict=True):
            self.assertAlmostEqual(target, expected)
        self.assertIn("cycle_epochs=0", output)

    def test_huber_defaults_use_exponential_and_valid_threshold(self):
        for loss_type in ("huber", "smooth_l1"):
            with self.subTest(loss_type=loss_type):
                config = self._config(max_train_steps=1, loss_type=loss_type)
                captured = []
                real = entry.get_huber_threshold

                def spy(timesteps, kind, c, scale, schedule, num=1000, _captured=captured, _real=real):
                    _captured.append((kind, c, scale, schedule))
                    return _real(timesteps, kind, c, scale, schedule, num)

                with patch.object(entry, "get_huber_threshold", side_effect=spy):
                    self._run_train(config)
                self.assertEqual(captured, [(loss_type, 0.1, 1.0, "exponential")])

    def test_full_resume_rejects_changed_alpha_but_weights_only_allows_it(self):
        config = self._config(max_train_steps=1)
        self._run_train(config)
        checkpoint = os.path.join(self.out_dir, "demo_step1_epoch1.safetensors")
        resumed = self._config(max_train_steps=2)
        resumed["network"]["alpha"] = 2
        output = self._run_train(resumed, resume_path=checkpoint, expect_exit=True)
        self.assertIn("alpha", output.lower())
        output = self._run_train(resumed, resume_path=checkpoint + ":weights")
        self.assertIn("仅加载权重模式", output)

    def test_cache_only_builds_both_caches_without_loading_dit(self):
        config = self._config()
        output, te_loader, dit_loader = self._run_cache_only(config, "both")
        self.assertIn("缓存构建完成: 文本=已构建，latent=已构建", output)
        te_loader.assert_called_once()
        dit_loader.assert_not_called()
        self.assertTrue(any(name.endswith(".npz") for name in os.listdir(config["model"]["moss_text_cache_dir"])))
        self.assertTrue(any(name.endswith(".npz") for name in os.listdir(config["model"]["moss_latent_cache_dir"])))
        self.assertFalse(any(name.endswith(".safetensors") for name in os.listdir(self.out_dir)))

    def test_cache_only_text_skips_latent_cache(self):
        config = self._config()
        output, te_loader, dit_loader = self._run_cache_only(config, "text")
        self.assertIn("文本=已构建，latent=跳过", output)
        te_loader.assert_called_once()
        dit_loader.assert_not_called()
        self.assertTrue(any(name.endswith(".npz") for name in os.listdir(config["model"]["moss_text_cache_dir"])))
        self.assertFalse(any(name.endswith(".npz") for name in os.listdir(config["model"]["moss_latent_cache_dir"])))

    def test_cache_only_latent_skips_text_encoder(self):
        config = self._config()
        output, te_loader, dit_loader = self._run_cache_only(config, "latent")
        self.assertIn("文本=跳过，latent=已构建", output)
        te_loader.assert_not_called()
        dit_loader.assert_not_called()
        self.assertTrue(any(name.endswith(".npz") for name in os.listdir(config["model"]["moss_latent_cache_dir"])))
        self.assertFalse(any(name.endswith(".npz") for name in os.listdir(config["model"]["moss_text_cache_dir"])))

    def test_cache_only_rejects_resume_path(self):
        with self.assertRaises(ValueError):
            entry.train(self._config(), resume_path="whatever", cache_only=True)

    def test_two_step_training_writes_checkpoints_and_final_sidecar(self):
        output = self._run_train(self._config())
        self.assertIn("step 2/2", output)
        step_weight = os.path.join(self.out_dir, "demo_step2_epoch1.safetensors")
        self.assertTrue(os.path.isfile(step_weight))
        self.assertTrue(os.path.isfile(os.path.join(self.out_dir, "demo_step2_epoch1_state.pt")))
        final_weight = os.path.join(self.out_dir, "demo_final.safetensors")
        final_state = os.path.join(self.out_dir, "demo_final_state.pt")
        self.assertTrue(os.path.isfile(final_weight))
        self.assertEqual(find_training_state_path(final_weight), final_state)
        with safe_open(final_weight, framework="pt") as handle:
            keys = list(handle.keys())
            expected = set()
            for layer in range(2):
                for projection in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
                    base = f"lora_unet_layers_{layer}_proj_{projection}"
                    expected.update((base + ".lora_down.weight", base + ".lora_up.weight", base + ".alpha"))
                    self.assertEqual(handle.get_tensor(base + ".alpha").item(), self._config()["network"]["alpha"])
            self.assertEqual(set(keys), expected)
        self.assertTrue(all(key.startswith("lora_unet_") for key in keys))
        self.assertEqual(len(keys), 36)  # 2 层 × 6 投影 × down/up/alpha

    def test_bucket_enabled_constructs_sampler_and_runs(self):
        config = self._config()
        config["dataset"]["enable_bucket"] = True
        config["dataset"]["min_bucket_reso"] = 64
        config["dataset"]["max_bucket_reso"] = 64
        output = self._run_train(config)
        self.assertIn("bucket batch mode:", output)
        self.assertIn("step 2/2", output)

    def test_sample_prompt_overrides_reach_sampler(self):
        """预览提示词行内参数经解析后必须真正进入采样调用（每行一个提示词）。"""
        from PIL import Image

        config = self._config(
            max_train_steps=1,
            sample_every_n_steps=1,
            sample_prompts=["# comment line", "a cat --w 32 --h 48 --s 1 --d 7 --g 2.5 --n blurry", "a dog --ss euler"],
            sample_negative_prompt="low quality",
            sample_width=64,
            sample_height=64,
            sample_steps=2,
            sample_seed=42,
            sample_cfg=3.0,
        )
        sampled = []

        def fake_sample(model, vae, positive_embeds, positive_mask, **kwargs):
            sampled.append(kwargs)
            return [Image.new("RGB", (kwargs["width"], kwargs["height"]))]

        requested = []
        real_get = entry.MossTextCache.get

        def recording_get(self, caption, device, dtype):
            requested.append(caption)
            return real_get(self, caption, device, dtype)

        with patch.object(entry, "sample_moss", side_effect=fake_sample), patch.object(entry.MossTextCache, "get", recording_get):
            output = self._run_train(config)

        self.assertEqual(len(sampled), 2)
        first, second = sampled
        self.assertEqual((first["width"], first["height"], first["steps"]), (32, 48, 1))
        self.assertEqual(first["seed"], 7)
        self.assertEqual(first["guidance_scale"], 2.5)
        self.assertEqual((second["width"], second["height"], second["steps"]), (64, 64, 2))
        self.assertEqual(second["seed"], 43)
        self.assertEqual(second["guidance_scale"], 3.0)
        self.assertIn("blurry", requested)
        self.assertIn("low quality", requested)
        self.assertIn("以下选项 MOSS 预览不支持", output)

    def test_runtime_sample_config_updates_frequency_and_parameters(self):
        """sample_runtime.json 必须实时改变频率、步数、Seed 与 CFG；不可实时字段告警。"""
        from PIL import Image

        config = self._config(max_train_steps=1, sample_every_n_steps=0, sample_prompts=["a cat"], sample_steps=2, sample_seed=42, sample_cfg=3.0)
        os.makedirs(self.out_dir, exist_ok=True)
        with open(os.path.join(self.out_dir, "sample_runtime.json"), "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "sample_every_n_steps": 1,
                    "sample_steps": 5,
                    "seed": 123,
                    "sample_guidance_scale": 4.5,
                    "sample_sampler": "heun",
                    "sample_prompts": "a completely different prompt",
                    "sample_lora_strength": 0.5,
                },
                handle,
            )
        sampled = []

        def fake_sample(model, vae, positive_embeds, positive_mask, **kwargs):
            sampled.append(kwargs)
            return [Image.new("RGB", (kwargs["width"], kwargs["height"]))]

        with patch.object(entry, "sample_moss", side_effect=fake_sample):
            output = self._run_train(config)

        self.assertEqual(len(sampled), 1)
        self.assertEqual(sampled[0]["steps"], 5)
        self.assertEqual(sampled[0]["seed"], 123)
        self.assertEqual(sampled[0]["guidance_scale"], 4.5)
        self.assertIn("训练中修改采样提示词不会生效", output)
        self.assertIn("采样器变更不生效", output)
        self.assertIn("强度 1.0", output)

    def test_resume_from_step_weight_continues_without_replaying_step_one(self):
        self._run_train(self._config(max_train_steps=1))
        step_one_weight = os.path.join(self.out_dir, "demo_step1_epoch1.safetensors")
        self.assertTrue(os.path.isfile(step_one_weight))
        config = self._config(max_train_steps=2)
        output = self._run_train(config, resume_path=step_one_weight)
        self.assertIn("Resume: epoch=0, batch_offset=1, step=1", output)
        self.assertIn("step 2/2", output)

    def test_resume_applies_new_learning_rate_after_scheduler_restore(self):
        self._run_train(self._config(max_train_steps=1))
        step_one_weight = os.path.join(self.out_dir, "demo_step1_epoch1.safetensors")
        config = self._config(max_train_steps=2)
        config["optimizer"]["learning_rate"] = 2e-4
        config["lr_scheduler"]["learning_rate"] = 2e-4
        real_create = entry.create_scheduler
        captured = []

        def _capture(*args, **kwargs):
            scheduler = real_create(*args, **kwargs)
            captured.append(scheduler)
            return scheduler

        with patch.object(entry, "create_scheduler", side_effect=_capture):
            output = self._run_train(config, resume_path=step_one_weight)
        self.assertTrue(captured)
        self.assertEqual([float(value) for value in captured[0].base_lrs], [2e-4])
        self.assertIn("2.00e-04", output)

    @staticmethod
    def _layered_args(lr_weight_first: float = 2.0, rank_first: int = 64, alpha_first: float = 0.0) -> list[str]:
        """构造 42 槽分层 network_args；只覆盖第 0 层的倍率、rank 与 alpha。"""
        return [
            "moss_layered_enabled=1",
            "moss_lr_weights=" + ",".join([str(lr_weight_first)] + ["1.0"] * 41),
            "moss_ranks=" + ",".join([str(rank_first)] + ["0"] * 41),
            "moss_alphas=" + ",".join([str(alpha_first)] + ["0"] * 41),
        ]

    @staticmethod
    def _layered_args_with_weights(weights: list[float]) -> list[str]:
        """构造 42 槽分层 network_args；ranks/alphas 全部沿用全局，只控制倍率与锁层。"""
        assert len(weights) == 42
        return [
            "moss_layered_enabled=1",
            "moss_lr_weights=" + ",".join(str(value) for value in weights),
            "moss_ranks=" + ",".join(["0"] * 42),
            "moss_alphas=" + ",".join(["0"] * 42),
        ]

    def test_resume_rejects_changed_layered_group_names(self):
        """续训时非 1 倍率 block 集合变了但组数不变：必须显式拒绝，不能按位置错配 lr 与动量。"""
        first = self._config(max_train_steps=1)
        first["network"]["network_args"] = self._layered_args_with_weights([2.0] + [1.0] * 41)
        self._run_train(first)
        step_one_weight = os.path.join(self.out_dir, "demo_step1_epoch1.safetensors")
        resumed = self._config(max_train_steps=2)
        resumed["network"]["network_args"] = self._layered_args_with_weights([1.0, 2.0] + [1.0] * 40)
        output = self._run_train(resumed, resume_path=step_one_weight, expect_exit=True)
        self.assertIn("Unsafe resume blocked", output)
        self.assertIn("分层倍率组与检查点不一致", output)
        self.assertIn("blk_0", output)
        self.assertIn("blk_1", output)

    def test_resume_rejects_unlocked_block_without_checkpoint_keys(self):
        """续训解锁原本锁定的 block：缺键必须走可诊断拒绝，而不是未捕获 traceback。"""
        first = self._config(max_train_steps=1)
        first["network"]["network_args"] = self._layered_args_with_weights([0.0] + [1.0] * 41)
        self._run_train(first)
        step_one_weight = os.path.join(self.out_dir, "demo_step1_epoch1.safetensors")
        resumed = self._config(max_train_steps=2)
        resumed["network"]["network_args"] = self._layered_args_with_weights([1.0] * 42)
        output = self._run_train(resumed, resume_path=step_one_weight, expect_exit=True)
        self.assertIn("Unsafe resume blocked", output)
        self.assertIn("LoRA 键与当前分层配置不匹配", output)
        self.assertIn("缺少键", output)

    def test_layered_args_clamp_to_global_rank_and_split_optimizer_groups(self):
        """逐层 rank 超过全局 rank 时按守卫值 clamp，倍率必须落到独立参数组。"""
        config = self._config()
        config["network"]["network_args"] = self._layered_args()
        output = self._run_train(config)
        self.assertIn("[WARN] 逐层 Rank 覆盖超过全局上限 4；block [0] 已 clamp 到该上限：alpha 继承全局，跟随全局 alpha，本层不缩放", output)
        self.assertNotIn("显式 alpha 已按同比例缩放", output)
        self.assertRegex(output, r"\[INFO\] LoRA 参数组 blk_0: \d+ 参数, lr=0\.002\b")
        self.assertRegex(output, r"\[INFO\] LoRA 参数组 blocks: \d+ 参数, lr=0\.001\b")

    def test_layered_clamp_warning_reports_explicit_alpha_scaling(self):
        """显式 alpha 覆盖被 clamp 时 WARN 必须说明已同比例缩放，而非声称继承全局。"""
        config = self._config()
        config["network"]["network_args"] = self._layered_args(lr_weight_first=1.0, rank_first=64, alpha_first=32.0)
        output = self._run_train(config)
        self.assertIn("[WARN] 逐层 Rank 覆盖超过全局上限 4；block [0] 已 clamp 到该上限：显式 alpha 已按同比例缩放", output)
        self.assertNotIn("alpha 继承全局", output)

    def test_layered_spec_errors_fail_before_dit_load(self):
        """分层规格越界必须在加载 DiT 之前暴露：守卫后的 rank 已确定，无需先加载权重。"""
        config = self._config()
        config["network"]["network_args"] = [
            "moss_layered_enabled=1",
            "moss_lr_weights=" + ",".join(["1"] * 42),
            "moss_ranks=" + ",".join(["999"] + ["0"] * 41),
        ]
        dit_loader = Mock(return_value=tiny_moss_model(num_layers=2))
        self._run_train(config, expect_error=MossSupportError, dit_loader=dit_loader)
        dit_loader.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "显存守卫只在 CUDA 下生效")
    def test_guard_rank_drop_scales_layered_alpha_proportionally(self):
        """守卫降 rank 时逐层 alpha 必须同比缩放，导出文件的该层缩放保持不变。"""
        config = self._config()
        config["training"]["vram_guard_enabled"] = True
        config["network"]["network_args"] = self._layered_args(lr_weight_first=1.0, rank_first=8, alpha_first=64.0)

        def _degrade(requested, **_kwargs):
            # 守卫把全局 rank 4 → 2、alpha 4 → 2，与 _scaled_alpha 同比例。
            return replace(requested, rank=2, alpha=2)

        with patch.object(entry, "probe_vram", return_value=(8192, 4096)), patch.object(entry, "fit_plan", side_effect=_degrade):
            output = self._run_train(config)
        self.assertIn("逐层 Rank 覆盖超过全局上限 2", output)
        final = os.path.join(self.out_dir, "demo_final.safetensors")
        with safe_open(final, framework="pt") as handle:
            block0_rank = handle.get_tensor("lora_unet_layers_0_proj_q.lora_down.weight").shape[0]
            block0_alpha = float(handle.get_tensor("lora_unet_layers_0_proj_q.alpha").item())
            block1_alpha = float(handle.get_tensor("lora_unet_layers_1_proj_q.alpha").item())
        self.assertEqual(block0_rank, 2)
        self.assertAlmostEqual(block0_alpha, 16.0)
        self.assertAlmostEqual(block0_alpha / block0_rank, 64 / 8)
        self.assertAlmostEqual(block1_alpha, 2.0)

    def test_layered_resume_restores_group_lr_ratios(self):
        """续训恢复 scheduler 后，各组 base_lrs 必须按组名重新套用分层倍率。"""
        config = self._config(max_train_steps=1)
        config["network"]["network_args"] = self._layered_args()
        self._run_train(config)
        step_one_weight = os.path.join(self.out_dir, "demo_step1_epoch1.safetensors")
        resumed = self._config(max_train_steps=2)
        resumed["network"]["network_args"] = self._layered_args()
        resumed["optimizer"]["learning_rate"] = 2e-4
        resumed["lr_scheduler"]["learning_rate"] = 2e-4
        real_create = entry.create_scheduler
        real_optimizer = entry.create_optimizer
        captured = []
        optimizers = []

        def _capture(*args, **kwargs):
            scheduler = real_create(*args, **kwargs)
            captured.append(scheduler)
            return scheduler

        def _capture_optimizer(params, config):
            optimizer = real_optimizer(params, config)
            optimizers.append(optimizer)
            return optimizer

        with patch.object(entry, "create_scheduler", side_effect=_capture), patch.object(entry, "create_optimizer", side_effect=_capture_optimizer):
            self._run_train(resumed, resume_path=step_one_weight)
        self.assertTrue(captured)
        names = [group.get("group_name") for group in optimizers[0].param_groups]
        base_lrs = [float(value) for value in captured[0].base_lrs]
        self.assertEqual(len(base_lrs), len(names))
        self.assertEqual(dict(zip(names, base_lrs, strict=True)), {"blk_0": 4e-4, "blocks": 2e-4})

    def test_each_applied_update_repairs_second_moment_after_step(self):
        """每个已应用更新后必须调用一次二阶矩修复，且调用时优化器状态已建立。"""
        state_sizes = []
        real_repair = entry.repair_bnb_second_moment

        def _repair_recording(optimizer):
            # 修复若被挪到 optimizer.step 之前，首步状态仍为空。
            state_sizes.append(len(optimizer.state))
            return real_repair(optimizer)

        with patch.object(entry, "repair_bnb_second_moment", side_effect=_repair_recording):
            output = self._run_train(self._config(max_train_steps=1))

        self.assertIn("step 1/1", output)
        self.assertEqual(len(state_sizes), 1)
        self.assertGreater(state_sizes[0], 0)

    def test_resume_repairs_second_moment_after_loading_optimizer_state(self):
        """resume 必须在 load_state_dict 之后修复二阶矩，再进入下一步更新。"""
        self._run_train(self._config(max_train_steps=1))
        step_one_weight = os.path.join(self.out_dir, "demo_step1_epoch1.safetensors")
        state_sizes = []
        real_repair = entry.repair_bnb_second_moment

        def _repair_recording(optimizer):
            # resume 修复若被挪到 load_state_dict 之前，优化器状态仍为空。
            state_sizes.append(len(optimizer.state))
            return real_repair(optimizer)

        with patch.object(entry, "repair_bnb_second_moment", side_effect=_repair_recording):
            output = self._run_train(self._config(max_train_steps=2), resume_path=step_one_weight)

        self.assertIn("step 2/2", output)
        self.assertEqual(len(state_sizes), 2)  # resume 一次 + 下一步更新一次
        self.assertGreater(state_sizes[0], 0)
        self.assertGreater(state_sizes[1], 0)

    def test_non_finite_loss_skips_update_and_training_continues(self):
        """非有限 loss 不 backward、不更新权重；单次跳过后续 batch 继续。"""
        output = self._run_train(self._config(max_train_steps=2), poison_first_forward=True)
        self.assertIn("loss 非有限", output)
        self.assertIn("step 2/2", output)
        final_weight = os.path.join(self.out_dir, "demo_final.safetensors")
        self.assertTrue(os.path.isfile(final_weight))
        for name, tensor in load_file(final_weight).items():
            self.assertTrue(torch.isfinite(tensor).all(), f"{name} 含非有限值")

    def test_ten_consecutive_non_finite_losses_abort_training(self):
        """连续 10 次非有限 loss 必须终止；非有限 loss 路径与精度无关。"""
        config = self._config(max_train_steps=20, max_train_epochs=6)
        with self.assertRaises(FloatingPointError) as ctx:
            self._run_train(config, poison_all_forwards=True)
        self.assertIn("连续 10 次更新检测到非有限数值", str(ctx.exception))

    def test_stop_file_stops_at_step_boundary_and_still_saves_final(self):
        stop_file = os.path.join(self.root, ".stop_training")
        with open(stop_file, "w", encoding="utf-8") as handle:
            handle.write("stop")
        previous = entry._stop_file_path
        try:
            entry._stop_file_path = stop_file
            self._run_train(self._config())
        finally:
            entry._stop_file_path = previous
        self.assertTrue(os.path.isfile(os.path.join(self.out_dir, "demo_final.safetensors")))
        self.assertFalse(os.path.exists(stop_file))


if __name__ == "__main__":
    unittest.main()
