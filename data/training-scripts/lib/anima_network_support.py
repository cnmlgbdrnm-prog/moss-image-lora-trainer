"""Anima network 训练入口支持模块。

职责：承载 LoRA 注入、模型输入适配、flow loss（含 sigma_sqrt 权重下界保护与 Huber 阈值校验）、文本编码缓存及入口通用辅助逻辑；预览采样已拆分至 anima_sampling_support；不负责训练循环与 CLI 编排。
数据链路：训练配置与模型对象 → 网络/损失/缓存辅助处理 → 张量、可训练参数、状态字典。
依赖：PyTorch、safetensors、可选的 LyCORIS，以及随训练脚本分发的 sd-scripts Anima 推理模块。
副作用：按配置动态导入 LoRA/推理后端，可能修改 sys.path 和 LyCORIS 目标预设，打印训练状态。
"""

import glob as _glob
import math
import os
import sys
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch.utils.data import DataLoader


_TRAINING_SCRIPTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cleanup_old_checkpoints(output_dir: str, name: str, keep_n: int) -> None:
    """按修改时间保留指定数量的 checkpoint 与训练状态配对文件。"""
    bases = set()
    for extension in (".safetensors", ".ckpt", ".pt"):
        pattern = os.path.join(output_dir, f"{name}_step*_epoch*{extension}")
        for path in _glob.glob(pattern):
            if not path.endswith("_state.pt"):
                bases.add(path.rsplit(extension, 1)[0])
    ordered = sorted(bases, key=lambda base: os.path.getmtime(base + ".safetensors") if os.path.exists(base + ".safetensors") else 0, reverse=True)
    for base in ordered[keep_n:]:
        for suffix in (".safetensors", ".ckpt", ".pt", "_state.pt"):
            path = base + suffix
            if os.path.exists(path):
                os.remove(path)
                print(f"[INFO] 已清理旧 checkpoint: {os.path.basename(path)}", flush=True)


def resolve_grad_overflow_action(grad_norm: float, has_amp_scaler: bool) -> str:
    """非有限梯度的处置动作：apply / skip_update / abort。

    fp16 的 GradScaler 本就会在发现非有限梯度时跳过 optimizer.step 并降低
    loss scale；训练器若在它之前硬终止，会把一次可恢复的溢出变成整轮训练失败。
    bf16/fp32 没有 scaler，非有限梯度只能视为真实数值故障。
    """
    if isinstance(grad_norm, (int, float)) and math.isfinite(grad_norm):
        return "apply"
    return "skip_update" if has_amp_scaler else "abort"


def apply_grad_overflow_action(grad_norm: float, has_amp_scaler: bool) -> float:
    """按 `resolve_grad_overflow_action` 处置梯度并返回用于日志/裁剪的范数。

    abort 抛 FloatingPointError；skip_update 打一条告警并返回 0（本次更新由
    GradScaler 跳过）；apply 原样返回有限范数。
    """
    action = resolve_grad_overflow_action(grad_norm, has_amp_scaler)
    if action == "abort":
        raise FloatingPointError("检测到非有限梯度，已在 optimizer.step 前终止，避免写坏 LoRA 权重")
    if action == "skip_update":
        print("[WARN] 梯度非有限，GradScaler 跳过本次更新并降低 loss scale", flush=True)
        return 0.0
    return grad_norm


@contextmanager
def _optimizer_eval_mode(optimizer):
    eval_fn = getattr(optimizer, "eval", None)
    train_fn = getattr(optimizer, "train", None)
    if callable(eval_fn):
        eval_fn()
    try:
        yield
    finally:
        if callable(train_fn):
            train_fn()


def _safe_collate(batch):
    """确保所有 tensor 都是 PyTorch 原生存储，避免 numpy-backed storage 导致 collate 失败。"""
    from torch.utils.data._utils.collate import default_collate

    for item in batch:
        for key, val in item.items():
            if isinstance(val, torch.Tensor) and not val.is_contiguous():
                item[key] = val.contiguous()
    try:
        return default_collate(batch)
    except RuntimeError:
        result = {}
        for key in batch[0]:
            values = [item[key] for item in batch]
            if isinstance(values[0], torch.Tensor):
                result[key] = torch.stack([v.contiguous() for v in values])
            else:
                result[key] = values
        return result


def _translate_error(e: Exception) -> str:
    """将常见 Python 异常翻译为中文提示。"""
    msg = str(e)
    etype = type(e).__name__

    if isinstance(e, ModuleNotFoundError) or isinstance(e, ImportError):
        mod = msg.split("'")[1] if "'" in msg else msg
        return f"缺少依赖模块 '{mod}'，请在虚拟环境中执行: pip install {mod}"

    if isinstance(e, FileNotFoundError):
        return f"文件未找到: {msg}"

    if isinstance(e, PermissionError):
        return f"权限不足，无法访问: {msg}。请以管理员身份运行或检查文件权限"

    if isinstance(e, (TypeError, ValueError)):
        return f"参数错误: {msg}。请检查 TOML 配置文件中的参数是否正确"

    if isinstance(e, KeyError):
        return f"配置缺少必要字段: {msg}。请检查 TOML 配置文件"

    if "CUDA out of memory" in msg or "out of memory" in msg.lower():
        return "GPU 显存不足！请尝试: 降低 batch_size / 分辨率 / network_dim，或关闭 gradient_checkpointing"

    if "CUDA error" in msg or "cuda" in msg.lower():
        return f"CUDA 运行时错误: {msg}。请检查 CUDA 驱动和 PyTorch 版本是否匹配"

    if isinstance(e, (ConnectionError, TimeoutError, OSError)) and any(k in msg.lower() for k in ["connection", "timeout", "network", "resolve"]):
        return f"网络连接失败: {msg}。请检查网络或设置 HuggingFace 镜像 HF_ENDPOINT"

    if "MemoryError" in etype or "Cannot allocate" in msg:
        return "系统内存不足！请减少 num_workers 或关闭 latent 缓存"

    if ("state_dict" in msg and ("size mismatch" in msg or "missing key" in msg or "unexpected key" in msg)) or (
        "safetensors" in msg.lower() and ("corrupt" in msg.lower() or "invalid" in msg.lower() or "header" in msg.lower())
    ):
        return f"模型权重加载失败: {msg}。请检查 checkpoint 文件是否完整或与当前模型架构匹配"

    if "oom" in msg.lower() or "allocation" in msg.lower():
        return "内存/显存不足！请减小 batch_size 或 resolution"

    return f"{etype}: {msg}"


def _float_cfg(d: dict, key: str, default: float = 0.0) -> float:
    v = d.get(key)
    return float(v) if v is not None else float(default)


def _int_cfg(d: dict, key: str, default: int = 0) -> int:
    v = d.get(key)
    return int(v) if v is not None else int(default)


def _load_checkpoint_weights(path: str) -> dict:
    lower = str(path).lower()
    if lower.endswith(".safetensors"):
        return load_file(path)
    data = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(data, dict) and isinstance(data.get("state_dict"), dict):
        return data["state_dict"]
    if isinstance(data, dict):
        return data
    raise ValueError(f"Unsupported checkpoint payload type: {type(data).__name__}")


def parse_network_args(network_args: list[str]) -> dict:
    """Parse network_args entries like ['algo=lokr', 'dora_wd=true']."""
    result = {}
    for arg in network_args:
        if "=" not in arg:
            continue
        k, v = arg.split("=", 1)
        v = v.strip()
        if v.lower() in {"true", "false"}:
            result[k.strip()] = v.lower() == "true"
            continue
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        result[k.strip()] = v
    return result


def _bool_network_arg(value) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _stringify_network_arg(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _uses_native_anima_lora(network_args: dict) -> bool:
    """Return True for ordinary Anima LoRA handled by networks.lora_anima.

    LyCORIS remains the backend for LoHa/LoKr/LoCon/DyLoRA and DoRA variants.
    """
    algo = str(network_args.get("algo", "lora")).strip().lower()
    if algo != "lora":
        return False
    return not _bool_network_arg(network_args.get("dora_wd"))


def _native_anima_lora_kwargs(network_args: dict) -> dict:
    supported_keys = {
        "train_llm_adapter",
        "exclude_patterns",
        "include_patterns",
        "rank_dropout",
        "module_dropout",
        "verbose",
        "network_reg_lrs",
        "network_reg_dims",
        "loraplus_lr_ratio",
        "loraplus_unet_lr_ratio",
        "loraplus_text_encoder_lr_ratio",
        "freeze_a",
        "pissa_init",
    }
    return {key: _stringify_network_arg(network_args[key]) for key in supported_keys if key in network_args}


def _create_native_anima_lora(dit, network_cfg: dict, network_args: dict, network_dim: int, network_alpha: float, module_class=None):
    sd_scripts_dir = os.path.join(_TRAINING_SCRIPTS_DIR, "sd-scripts")
    if sd_scripts_dir not in sys.path:
        sys.path.insert(0, sd_scripts_dir)

    from networks.lora_anima import create_network

    kwargs = _native_anima_lora_kwargs(network_args)
    if network_cfg.get("rank_dropout") is not None:
        kwargs.setdefault("rank_dropout", network_cfg.get("rank_dropout"))
    if network_cfg.get("module_dropout") is not None:
        kwargs.setdefault("module_dropout", network_cfg.get("module_dropout"))
    if module_class is not None:
        kwargs["module_class"] = module_class

    network = create_network(
        multiplier=1.0,
        network_dim=network_dim,
        network_alpha=network_alpha,
        vae=None,
        text_encoders=[],
        unet=dit,
        neuron_dropout=network_cfg.get("network_dropout"),
        **kwargs,
    )
    network.apply_to([], dit, apply_text_encoder=False, apply_unet=True)
    return network


@contextmanager
def _anima_target_override(dit, network_args):
    """临时修改 LyCORIS 目标模块为 Anima 专用配置，退出时自动恢复。"""
    is_anima = False
    try:
        is_anima = is_native_anima_model(dit)
    except Exception as exc:
        print(f"[WARN] 检测 Anima 模型类型失败 ({exc})，跳过目标模块覆写", flush=True)
    if not is_anima:
        yield
        return
    from lycoris.wrapper import LycorisNetwork

    orig = {
        "preset": LycorisNetwork.__dict__.get("apply_preset"),
        "module": list(LycorisNetwork.TARGET_REPLACE_MODULE),
        "name": list(LycorisNetwork.TARGET_REPLACE_NAME),
        "exclude": list(getattr(LycorisNetwork, "TARGET_EXCLUDE_NAME", [])),
    }
    try:
        LycorisNetwork.apply_preset = classmethod(lambda cls, p: cls)
        train_llm_adapter = str(network_args.get("train_llm_adapter", "false")).lower() == "true"
        target_modules = ["Block", "PatchEmbed", "TimestepEmbedding", "FinalLayer"]
        if train_llm_adapter:
            target_modules.append("LLMAdapterTransformerBlock")
        LycorisNetwork.TARGET_REPLACE_MODULE = target_modules
        LycorisNetwork.TARGET_REPLACE_NAME = []
        LycorisNetwork.TARGET_EXCLUDE_NAME = [r".*(_modulation|_norm|_embedder|final_layer).*"]
        mode_str = " + LLMAdapter" if train_llm_adapter else ""
        print(f"[INFO] Anima LoRA 目标: {', '.join(target_modules)}{mode_str}", flush=True)
        yield
    finally:
        if orig["preset"] is not None:
            LycorisNetwork.apply_preset = orig["preset"]
        LycorisNetwork.TARGET_REPLACE_MODULE = orig["module"]
        LycorisNetwork.TARGET_REPLACE_NAME = orig["name"]
        LycorisNetwork.TARGET_EXCLUDE_NAME = orig["exclude"]


def _parse_layered_groups(groups_str) -> list:
    """Parse 'group=pattern,group=pattern' metadata (same order as network_reg_lrs entries)."""
    groups = []
    for entry in (groups_str or "").split(","):
        entry = entry.strip()
        if not entry or "=" not in entry:
            continue
        group, pattern = entry.split("=", 1)
        groups.append((group.strip(), pattern.strip()))
    return groups


def resolve_resume_lr_targets(param_groups, learning_rate, groups_meta, reg_lrs_items):
    """分层感知的 resume 学习率对齐：返回需要覆盖的参数组 {index: 目标 lr}。

    分层语义：default 组（group_name 为 None/'default'）目标 = learning_rate；
    reg 组（group_name 非 default）目标 = 当前 reg_lrs 配置值——组名按
    groups_meta 序号映射到 reg_lrs 枚举序号（与 prepare_optimizer_params 的
    reg_idx 对应关系一致）；映射失败回退 learning_rate。
    旧值与目标在 1% 内视为未变更（用户没改该组配置），不覆盖；
    非分层（无 reg 组）时全部对齐 learning_rate，保持原 resume 行为。
    修复依据：旧实现拿 param_groups[0]（分层下是首个 reg 组，lr≠learning_rate
    是常态）与 learning_rate 比较，任何 resume 都误判为"用户改了 lr"，
    把分层 lr 全部拍平（2026-08-07 事故）。
    """
    targets = {}
    for idx, pg in enumerate(param_groups):
        name = pg.get("group_name")
        if name in (None, "default"):
            target = float(learning_rate)
        else:
            meta_idx = next((i for i, (gname, _) in enumerate(groups_meta) if gname == name), None)
            if meta_idx is not None and meta_idx < len(reg_lrs_items):
                target = float(reg_lrs_items[meta_idx][1])
            else:
                target = float(learning_rate)
        old = pg.get("lr", 0)
        if target > 0 and abs(old - target) / max(old, 1e-12) > 0.01:
            targets[idx] = target
    return targets


def log_layered_training_stats(network, network_args: dict, model_type: str) -> None:
    """打印 [layered_training] 匹配统计；启用组 0 匹配时终止训练。

    计数由 lora_anima.LoRANetwork 在模块创建时按原始 pattern 累计（不二次遍历模型）；
    layered_training_groups 元数据由前端生成（group=pattern,group=pattern，与
    network_reg_lrs 条目同序），用于把 pattern 映射回 UI 组名。
    """
    reg_lrs = getattr(network, "reg_lrs", None)
    if not reg_lrs:
        return
    reg_dims = getattr(network, "reg_dims", None) or {}
    reg_lrs_counts = getattr(network, "reg_lrs_match_counts", {}) or {}
    groups = _parse_layered_groups(network_args.get("layered_training_groups", ""))
    pattern_to_group = {pattern: group for group, pattern in groups} if groups else None
    any_zero = False
    for pattern, lr in reg_lrs.items():
        group = pattern_to_group.get(pattern, pattern) if pattern_to_group else pattern
        matched = reg_lrs_counts.get(pattern, 0)
        rank = reg_dims.get(pattern)
        rank_text = str(rank) if rank is not None else "inherit"
        print(f"[layered_training] {group}: matched={matched} rank={rank_text} lr={lr:g}", flush=True)
        if matched == 0:
            any_zero = True
            print(
                f"[ERROR] 分层训练组 '{group}' 匹配 0 个模块（正则 '{pattern}'）。"
                f"模型类型: {model_type}。请检查该组模块在模型中的命名是否与正则一致"
                "（可参考 UI 参数预览），或关闭该模块改用全局 Rank/LR。",
                flush=True,
            )
    if any_zero:
        sys.exit(1)


def _group_name_for_desc(desc, groups_meta):
    """'unet reg_lr_{idx}' 类描述 → layered_training_groups 元数据第 idx 组名；无匹配时用 default。"""
    for token in (desc or "").split():
        if token.startswith("reg_lr_"):
            try:
                idx = int(token.rsplit("_", 1)[1])
                if 0 <= idx < len(groups_meta):
                    return groups_meta[idx][0]
            except (ValueError, IndexError):
                pass
            break
    return "default"


def prepare_layered_optimizer_params(lycoris_net, trainable_params, optimizer_cfg, network_args=None):
    """分层训练时按 network_reg_lrs 构造带独立 lr 的参数组；否则返回原参数列表（单参数组路径）。

    为每个参数组写入稳定名称 group_name（self_attn/cross_attn/mlp/llm_adapter，非分层组 default），
    供监控按名称展示实时学习率；普通路径不命名，监控侧回退 group_0/group_1。
    """
    if not (getattr(lycoris_net, "reg_lrs", None) and hasattr(lycoris_net, "prepare_optimizer_params_with_multiple_te_lrs")):
        return trainable_params, []
    default_lr = float(optimizer_cfg.get("learning_rate", "1e-4"))
    param_groups, descriptions = lycoris_net.prepare_optimizer_params_with_multiple_te_lrs(None, None, default_lr)
    groups_meta = _parse_layered_groups((network_args or {}).get("layered_training_groups", ""))
    for group_data, desc in zip(param_groups, descriptions, strict=False):
        group_data["group_name"] = _group_name_for_desc(desc, groups_meta)
    for desc in descriptions:
        print(f"[INFO] 优化器参数组: {desc or 'default'}", flush=True)
    return param_groups, descriptions


def inject_lora(dit, config: dict):
    """Inject the requested Anima LoRA backend."""
    network_cfg = config.get("network", {})
    network_dim = network_cfg.get("network_dim", 16)
    network_alpha = network_cfg.get("network_alpha", 16)
    network_args = parse_network_args(network_cfg.get("network_args", []))

    use_ortho = _bool_network_arg(network_args.get("use_ortho"))
    if use_ortho:
        sd_scripts_dir = os.path.join(_TRAINING_SCRIPTS_DIR, "sd-scripts")
        if sd_scripts_dir not in sys.path:
            sys.path.insert(0, sd_scripts_dir)
        from networks.lora_modules.ortho import OrthoLoRAModule

        network = _create_native_anima_lora(dit, network_cfg, network_args, network_dim, network_alpha, module_class=OrthoLoRAModule)
        print(f"[INFO] 注入 OrthoLoRA: dim={network_dim}, alpha={network_alpha}", flush=True)
        return network

    # IA³ 直接实例化 — LyCORIS wrapper.py 的 network_module_dict 未注册 ia3
    algo = network_args.get("algo", "lora")
    if algo == "ia3":
        try:
            from lycoris.modules.ia3 import IA3Module
        except ImportError as e:
            print(f"[ERROR] 当前 LyCORIS 版本缺少 IA3Module: {e}", flush=True)
            sys.exit(1)
        train_on_input = _bool_network_arg(network_args.get("train_on_input"))
        print(f"[INFO] 注入 IA³: train_on_input={train_on_input}", flush=True)
        ia3_net = IA3Module(
            "ia3_main",
            dit,
            multiplier=1.0,
            lora_dim=network_dim,
            alpha=network_alpha,
            dropout=network_cfg.get("network_dropout", 0),
            train_on_input=train_on_input,
        )
        ia3_net.apply_to()
        ia3_net.requires_grad_(True)
        return ia3_net

    if _uses_native_anima_lora(network_args):
        network = _create_native_anima_lora(dit, network_cfg, network_args, network_dim, network_alpha)
        print(f"[INFO] 注入 Anima 常规 LoRA: network_module=networks.lora_anima, dim={network_dim}, alpha={network_alpha}", flush=True)
        # 分层训练统计与 0 匹配终止（reg_lrs 为空时静默跳过，命令与旧版本行为一致）
        log_layered_training_stats(network, network_args, dit.__class__.__name__)
        return network

    try:
        from lycoris.wrapper import create_lycoris
    except ImportError as wrapper_error:
        try:
            from lycoris import create_lycoris
        except ImportError as root_error:
            print("[ERROR] 需要 LyCORIS: pip install lycoris-lora", flush=True)
            print(f"[ERROR] LyCORIS 导入失败: wrapper={wrapper_error}; root={root_error}", flush=True)
            sys.exit(1)
    lycoris_kwargs = dict(network_args)
    lycoris_kwargs["algo"] = algo
    lycoris_kwargs["conv_dim"] = lycoris_kwargs.get("conv_dim", network_dim)
    lycoris_kwargs["conv_alpha"] = lycoris_kwargs.get("conv_alpha", network_alpha)
    if "unit" in lycoris_kwargs and "block_size" not in lycoris_kwargs:
        lycoris_kwargs["block_size"] = lycoris_kwargs.pop("unit")

    network_dropout = network_cfg.get("network_dropout", None)
    rank_dropout = network_cfg.get("rank_dropout", lycoris_kwargs.get("rank_dropout", None))
    module_dropout = network_cfg.get("module_dropout", lycoris_kwargs.get("module_dropout", None))
    if network_dropout is not None:
        lycoris_kwargs["dropout"] = network_dropout
    if rank_dropout is not None:
        lycoris_kwargs["rank_dropout"] = rank_dropout
    if module_dropout is not None:
        lycoris_kwargs["module_dropout"] = module_dropout

    mode = f"{algo} + DoRA" if lycoris_kwargs.get("dora_wd") else str(algo)
    print(f"[INFO] 注入 LyCORIS: {mode}, dim={network_dim}, alpha={network_alpha}", flush=True)

    with _anima_target_override(dit, network_args):
        lycoris_net = create_lycoris(dit, 1.0, linear_dim=network_dim, linear_alpha=network_alpha, **lycoris_kwargs)
    if isinstance(lycoris_net, tuple):
        lycoris_net = lycoris_net[0]

    lycoris_net.apply_to()
    return lycoris_net


def collect_trainable_params(lycoris_net):
    """Enable and collect LyCORIS trainable parameters.

    LoRA-FA（freeze_a=true）的 down 权重在 LoRAModule 内标记 requires_grad=False；
    此处全量开启后再按模块标记重新冻结，确保冻结参数不进 optimizer。
    """
    lycoris_net.requires_grad_(True)
    for module in lycoris_net.modules():
        # hasattr 守卫：LoRANetwork 自身也有 freeze_a 标记但无 lora_down
        # （与 prepare_optimizer_params_with_multiple_te_lrs 的兼容逻辑一致）
        if getattr(module, "freeze_a", False) and hasattr(module, "lora_down"):
            module.lora_down.weight.requires_grad_(False)
    return [p for p in lycoris_net.parameters() if p.requires_grad]


def enable_supported_gradient_checkpointing(dit, lycoris_net, cpu_offload=False, unsloth_offload=False):
    """Enable gradient checkpointing only where the current model exposes it."""
    enabled = False
    if hasattr(dit, "gradient_checkpointing_enable"):
        dit.gradient_checkpointing_enable()
        enabled = True
    elif hasattr(dit, "enable_gradient_checkpointing"):
        try:
            dit.enable_gradient_checkpointing(cpu_offload=cpu_offload, unsloth_offload=unsloth_offload)
        except TypeError:
            try:
                dit.enable_gradient_checkpointing(cpu_offload=cpu_offload)
            except TypeError:
                dit.enable_gradient_checkpointing()
        enabled = True

    if hasattr(lycoris_net, "enable_gradient_checkpointing"):
        lycoris_net.enable_gradient_checkpointing()
        enabled = True

    if enabled:
        suffix = ""
        if unsloth_offload:
            suffix = " + unsloth offload"
        elif cpu_offload:
            suffix = " + CPU offload"
        print(f"[INFO] 已启用 gradient checkpointing{suffix}", flush=True)
    else:
        print("[WARN] 当前 Anima 模型不支持 gradient checkpointing，已跳过", flush=True)


def get_lycoris_state_dict(accelerator, lycoris_net):
    unwrapped = accelerator.unwrap_model(lycoris_net)
    return unwrapped.state_dict()


def build_pissa_deploy_state_dict(lycoris_net, state_dict):
    """PiSSA 部署版 state dict：ΔW = BA − B₀A₀ 的 rank 2r 等价拼接。

    训练 checkpoint 保持 rank r（仅 BA 项），部署端挂到未减残差的原始 base W 时
    实际输出 W + BA + B₀A₀ ≈ 2× 主成分 → 噪点。PEFT 官方等价：
    ΔW = BA − B₀A₀ = [B | −B₀]·[A; A₀]ᵀ，即 up [out,2r]、down [2r,in]；
    模块 alpha 翻倍使部署端 scale = alpha/rank 与训练语义一致。
    非 pissa 模块原样保留；网络无 pissa 模块时返回 None（不产出部署文件）。
    """
    from networks.lora_anima import LoRAModule

    pissa_modules = [(name, module) for name, module in lycoris_net.named_modules() if isinstance(module, LoRAModule) and module.pissa]
    if not pissa_modules:
        return None

    deploy = dict(state_dict)
    for name, module in pissa_modules:
        up0 = getattr(module, "_pissa_up0", None)
        down0 = getattr(module, "_pissa_down0", None)
        if up0 is None or down0 is None:
            raise RuntimeError(f"PiSSA 模块 {name} 缺少初始 A₀/B₀ 引用（旧版本代码创建的模块），请重新创建网络后保存")
        up_key = f"{name}.lora_up.weight"
        down_key = f"{name}.lora_down.weight"
        up = deploy[up_key]
        down = deploy[down_key]
        # dim 0 拼接 down（Linear [r,in]；Conv 输出通道维），dim 1 拼接 up（输入通道维）
        deploy[down_key] = torch.cat([down, down0.to(dtype=down.dtype, device=down.device)], dim=0)
        deploy[up_key] = torch.cat([up, -up0.to(dtype=up.dtype, device=up.device)], dim=1)
        alpha_key = f"{name}.alpha"
        if alpha_key in deploy:
            deploy[alpha_key] = deploy[alpha_key].to(down.dtype) * 2

    # 部署端（kohya/ComfyUI loader）从 ss_network_dim/ss_network_alpha 计算
    # scale = alpha/rank；rank 2r、alpha 2α。全局配置下各模块一致，取首模块。
    first_name, first = pissa_modules[0]
    alpha_val = float(deploy[f"{first_name}.alpha"])
    alpha_str = str(int(alpha_val)) if float(alpha_val).is_integer() else str(alpha_val)
    return deploy, {"ss_network_dim": str(2 * first.lora_dim), "ss_network_alpha": alpha_str}


def encode_pixels_to_latents(vae, pixel):
    """Encode image pixels with VAE, supporting Qwen Image 5D VAE wrappers."""
    if hasattr(vae, "encode_pixels_to_latents"):
        return vae.encode_pixels_to_latents(pixel)

    vae_input = pixel.unsqueeze(2) if pixel.dim() == 4 else pixel
    posterior = vae.encode(vae_input).latent_dist
    latents = posterior.sample()
    scaling_factor = getattr(getattr(vae, "config", None), "scaling_factor", 1.0)
    latents = latents * scaling_factor
    if pixel.dim() == 4 and latents.dim() == 5 and latents.shape[2] == 1:
        latents = latents.squeeze(2)
    return latents


def is_native_anima_model(dit):
    return dit.__class__.__name__ == "Anima" or hasattr(dit, "forward_mini_train_dit")


def get_cross_attention_dim(dit, text_encoder=None):
    if hasattr(dit, "config"):
        return getattr(dit.config, "cross_attention_dim", 768)
    if is_native_anima_model(dit):
        return 1024
    if text_encoder is not None and hasattr(text_encoder, "config"):
        return getattr(text_encoder.config, "hidden_size", 768)
    return 768


def prepare_dit_latents(latents, dit):
    if is_native_anima_model(dit) and latents.dim() == 4:
        return latents.unsqueeze(2)
    return latents


_padding_mask_cache = {}


def predict_noise(dit, noisy_input, timesteps, encoder_hidden_states, target_input_ids=None, target_attention_mask=None, source_attention_mask=None):
    if is_native_anima_model(dit):
        timesteps = timesteps.to(device=noisy_input.device, dtype=noisy_input.dtype)
        encoder_hidden_states = encoder_hidden_states.to(device=noisy_input.device, dtype=noisy_input.dtype)
        if noisy_input.dim() == 4:
            noisy_input = noisy_input.unsqueeze(2)
        b, _, t, h, w = noisy_input.shape
        pm_key = (b, h, w, str(noisy_input.device))
        if pm_key not in _padding_mask_cache:
            _padding_mask_cache[pm_key] = torch.zeros(b, 1, h, w, device=noisy_input.device, dtype=noisy_input.dtype)
        padding_mask = _padding_mask_cache[pm_key]
        kwargs = dict(timesteps=timesteps, padding_mask=padding_mask)
        if target_input_ids is not None:
            kwargs["context"] = encoder_hidden_states
            kwargs["target_input_ids"] = target_input_ids.to(device=noisy_input.device, dtype=torch.long)
            if target_attention_mask is not None:
                kwargs["target_attention_mask"] = target_attention_mask.to(device=noisy_input.device)
            if source_attention_mask is not None:
                kwargs["source_attention_mask"] = source_attention_mask.to(device=noisy_input.device)
        else:
            kwargs["context"] = encoder_hidden_states
        return dit(noisy_input, **kwargs)
    return dit(noisy_input, timestep=timesteps, encoder_hidden_states=encoder_hidden_states, return_dict=False)[0]


def sample_flow_timesteps(batch_size, device, training_cfg):
    """Sample Anima flow timesteps with kohya-compatible defaults."""
    sampling = str(training_cfg.get("timestep_sampling", "sigmoid") or "sigmoid").lower()
    sigmoid_scale = float(training_cfg.get("sigmoid_scale", 1.0) or 1.0)
    discrete_flow_shift = float(training_cfg.get("discrete_flow_shift", 1.0) or 1.0)

    if sampling == "uniform":
        return torch.rand(batch_size, device=device)

    sigmas = torch.sigmoid(sigmoid_scale * torch.randn(batch_size, device=device))
    if sampling == "shift" and discrete_flow_shift != 1.0:
        sigmas = (sigmas * discrete_flow_shift) / (1 + (discrete_flow_shift - 1) * sigmas)
    return sigmas.clamp(1e-6, 1.0 - 1e-6)


LOSS_WEIGHTING_SIGMA_FLOOR = 0.1
LOSS_WEIGHTING_WEIGHT_MAX = 100.0


def resolve_flow_loss_settings(training_cfg: dict) -> tuple[str, float, float, str, str]:
    """解析 MOSS/Krea2 共用的 flow loss 配置。

    返回 (loss_type, huber_c, huber_scale, huber_schedule, weighting_scheme)；
    缺省为 l2 / 0.1 / 1.0 / exponential / uniform，字符串统一去空白并转小写。
    数值合法性由 get_huber_threshold 在实际使用 Huber 类损失时校验。
    """
    cfg = training_cfg if isinstance(training_cfg, dict) else {}
    loss_type = str(cfg.get("loss_type", "l2") or "l2").strip().lower()
    huber_c_raw = cfg.get("huber_c", 0.1)
    huber_c = 0.1 if huber_c_raw is None or huber_c_raw == "" else float(huber_c_raw)
    huber_scale_raw = cfg.get("huber_scale", 1.0)
    huber_scale = 1.0 if huber_scale_raw is None or huber_scale_raw == "" else float(huber_scale_raw)
    huber_schedule = str(cfg.get("huber_schedule", "exponential") or "exponential").strip().lower()
    weighting_scheme = str(cfg.get("weighting_scheme", "uniform") or "uniform").strip().lower()
    return loss_type, huber_c, huber_scale, huber_schedule, weighting_scheme


def compute_loss_weighting(weighting_scheme, sigmas):
    """计算逐样本 flow matching loss 权重，对齐 kohya Anima。

    sigma_sqrt 把 sigma 下界夹到 LOSS_WEIGHTING_SIGMA_FLOOR（0.1），权重上限 100；
    MOSS 的 1% uniform 分支可能抽到 1e-6，未夹取时 sigma^-2 会放大到 1e12。
    """
    scheme = str(weighting_scheme or "").strip().lower()
    if scheme == "sigma_sqrt":
        weighting = (sigmas.clamp_min(LOSS_WEIGHTING_SIGMA_FLOOR) ** -2.0).float().clamp_max(LOSS_WEIGHTING_WEIGHT_MAX)
    elif scheme == "cosmap":
        bot = 1 - 2 * sigmas + 2 * sigmas**2
        weighting = 2 / (math.pi * bot)
    else:
        weighting = torch.ones_like(sigmas)
    return weighting


def scheduler_timesteps_from_sigmas(sigmas, num_train_timesteps=1000):
    """把 [0, 1] 的训练 sigma 换回调度器时间步刻度（0..num_train_timesteps）。

    Huber 指数阈值与 T-LoRA 秩掩码都按这个刻度定义；直接喂 [0, 1] 会把阈值
    调度压成常数、把秩掩码钉在 t≈0 的一端。
    """
    return sigmas * float(num_train_timesteps)


def get_huber_threshold(timesteps, loss_type, huber_c, huber_scale, huber_schedule, num_train_timesteps=1000):
    """计算 Huber/smooth_l1 逐样本阈值，对齐 kohya train_util。

    校验 huber_c/huber_scale 为正有限数；schedule 统一小写并兼容 exp 别名，
    未知值直接抛 ValueError，禁止非法阈值进入损失计算。
    """
    if loss_type not in ("huber", "smooth_l1"):
        return None
    try:
        huber_c_value = float(huber_c)
        huber_scale_value = float(huber_scale)
    except (TypeError, ValueError) as error:
        raise ValueError(f"huber_c/huber_scale 必须为有限正数，收到 huber_c={huber_c!r}, huber_scale={huber_scale!r}") from error
    if not (math.isfinite(huber_c_value) and huber_c_value > 0):
        raise ValueError(f"huber_c 必须为有限正数，收到 {huber_c!r}")
    if not (math.isfinite(huber_scale_value) and huber_scale_value > 0):
        raise ValueError(f"huber_scale 必须为有限正数，收到 {huber_scale!r}")
    b_size = timesteps.shape[0]
    schedule = str(huber_schedule or "").strip().lower()
    if schedule in ("exponential", "exp"):
        alpha = -math.log(huber_c_value) / num_train_timesteps
        result = torch.exp(-alpha * timesteps) * huber_scale_value
    elif schedule == "constant":
        result = torch.full((b_size,), huber_c_value * huber_scale_value, device=timesteps.device)
    else:
        raise ValueError(f"Unknown huber_schedule: {huber_schedule}")
    return result


def conditional_loss(model_pred, target, loss_type, reduction, huber_c=None):
    """Loss function dispatch, matching kohya train_util.conditional_loss."""
    if loss_type == "l2":
        return F.mse_loss(model_pred, target, reduction=reduction)
    elif loss_type == "l1":
        return F.l1_loss(model_pred, target, reduction=reduction)
    elif loss_type == "huber":
        if huber_c is None:
            raise ValueError("huber_c required for huber loss")
        huber_c = huber_c.view(-1, *([1] * (model_pred.ndim - 1)))
        loss = 2 * huber_c * (torch.sqrt((model_pred - target) ** 2 + huber_c**2) - huber_c)
        if reduction == "mean":
            loss = torch.mean(loss)
        elif reduction == "sum":
            loss = torch.sum(loss)
        return loss
    elif loss_type == "smooth_l1":
        if huber_c is None:
            raise ValueError("huber_c required for smooth_l1 loss")
        huber_c = huber_c.view(-1, *([1] * (model_pred.ndim - 1)))
        # 与 huber 分支同构的手工分段公式：F.smooth_l1_loss 的 beta 仅接受标量，
        # 传入逐样本张量会在 `beta == 0.0` 处抛 Boolean 歧义错误（2026-08-10 事故）
        diff = model_pred - target
        loss = torch.where(torch.abs(diff) < huber_c, 0.5 * diff.pow(2) / huber_c, torch.abs(diff) - 0.5 * huber_c)
        if reduction == "mean":
            loss = torch.mean(loss)
        elif reduction == "sum":
            loss = torch.sum(loss)
        return loss
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")


def _tensor_cache_key(input_ids, attention_mask=None):
    ids_key = input_ids.detach().cpu().reshape(-1).to(torch.int32).numpy().tobytes()
    if attention_mask is None:
        mask_key = None
    else:
        mask_key = attention_mask.detach().cpu().reshape(-1).to(torch.int32).numpy().tobytes()
    return ids_key, mask_key


def encode_text_with_cache(text_encoder, input_ids, attention_mask, device, dtype, cache=None):
    """Encode captions, optionally caching frozen text encoder outputs by token ids."""
    if cache is None:
        with torch.no_grad():
            text_out = text_encoder(
                input_ids.to(device), attention_mask=attention_mask.to(device) if attention_mask is not None else None, output_hidden_states=True
            )
            return text_out.last_hidden_state if hasattr(text_out, "last_hidden_state") else text_out[0]

    hidden_states = []
    misses = 0
    for i in range(input_ids.shape[0]):
        sample_ids = input_ids[i]
        sample_mask = attention_mask[i] if attention_mask is not None else None
        key = _tensor_cache_key(sample_ids, sample_mask)
        cached = cache.get(key)
        if cached is None:
            misses += 1
            with torch.no_grad():
                text_out = text_encoder(
                    sample_ids.unsqueeze(0).to(device),
                    attention_mask=sample_mask.unsqueeze(0).to(device) if sample_mask is not None else None,
                    output_hidden_states=True,
                )
                encoded = text_out.last_hidden_state if hasattr(text_out, "last_hidden_state") else text_out[0]
            cached = encoded.squeeze(0).detach().to("cpu", dtype=dtype)
            cache[key] = cached
        hidden_states.append(cached.to(device=device, dtype=dtype))

    if misses and len(cache) <= misses * 3:
        print(f"[INFO] Text encoder cache miss: {misses}, cached: {len(cache)}", flush=True)
    return torch.stack(hidden_states, dim=0)


def precache_text_encoder_outputs(dataset, text_encoder, device, dtype):
    """Precompute frozen text encoder outputs before DiT training to avoid Qwen3+DiT sharing VRAM per step."""
    cache = {}
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    print(f"[INFO] 正在缓存 text encoder outputs: {len(dataset)} samples", flush=True)
    for batch_idx, batch in enumerate(loader):
        if "input_ids" not in batch:
            continue
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)
        encode_text_with_cache(text_encoder, input_ids, attention_mask, device, dtype, cache)
        if (batch_idx + 1) % 50 == 0:
            print(f"  text encoder cache progress: {batch_idx + 1}/{len(dataset)}, unique: {len(cache)}", flush=True)
    print(f"[INFO] Text encoder cache complete, unique captions: {len(cache)}", flush=True)
    return cache
