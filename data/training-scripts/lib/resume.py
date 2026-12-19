"""
Anima 精确续训状态解析 — 统一解释版本化 sidecar 与受限 legacy checkpoint。

职责：定义下一训练位置和训练布局的类型化契约，完成序列化、归一化、校验及恢复决策；不负责读取 checkpoint 文件或修改训练状态。
数据链路：训练 sidecar 字典与当前布局 → schema/边界/布局校验或 legacy 公式推导 → 规范化 ResumeDecision。
依赖：仅依赖 Python 标准库 copy、dataclasses、pathlib 与 typing。
副作用：无；模块不访问文件、网络、GPU、随机源或全局训练状态。
"""

from copy import deepcopy
from dataclasses import dataclass, fields
from pathlib import Path
from typing import cast


SIDECAR_SCHEMA_VERSION = 2
OPTIMIZER_CHECKPOINT_BOUNDARY = "optimizer"
LEGACY_RESUME_WARNING = (
    "旧 checkpoint 兼容恢复：原采样顺序未保存，续训样本顺序可能与中断前不同"
)


class ResumeStateError(ValueError):
    """表示 checkpoint 恢复元数据缺失、损坏或与当前训练布局不兼容。"""


def _require_int(
    value: object,
    field_name: str,
    *,
    minimum: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ResumeStateError(f"{field_name} 必须是整数，且不能是 bool")
    if minimum is not None and value < minimum:
        raise ResumeStateError(f"{field_name} 必须大于或等于 {minimum}")
    return value


def _require_string(value: object, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ResumeStateError(f"{field_name} 必须是字符串")
    if not allow_empty and not value:
        raise ResumeStateError(f"{field_name} 不能为空")
    return value


def _require_dict(value: object, field_name: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ResumeStateError(f"{field_name} 必须是字典")
    raw_mapping = cast(dict[object, object], value)
    if any(not isinstance(key, str) for key in raw_mapping):
        raise ResumeStateError(f"{field_name} 的键必须是字符串")
    return deepcopy({cast(str, key): item for key, item in raw_mapping.items()})


def _required_value(state: dict[str, object], field_name: str) -> object:
    if field_name not in state:
        raise ResumeStateError(f"缺少必需字段 {field_name}")
    return state[field_name]


@dataclass(frozen=True)
class ResumeCursor:
    """描述 checkpoint 之后应处理的下一个 0-based epoch 与 batch。"""

    next_epoch_index: int
    next_batch_index: int
    checkpoint_boundary: str = OPTIMIZER_CHECKPOINT_BOUNDARY

    def to_dict(self) -> dict[str, object]:
        return {
            "next_epoch_index": self.next_epoch_index,
            "next_batch_index": self.next_batch_index,
            "checkpoint_boundary": self.checkpoint_boundary,
        }

    @classmethod
    def from_dict(cls, state: dict[str, object]) -> "ResumeCursor":
        return cls(
            next_epoch_index=_require_int(
                _required_value(state, "next_epoch_index"),
                "next_epoch_index",
                minimum=0,
            ),
            next_batch_index=_require_int(
                _required_value(state, "next_batch_index"),
                "next_batch_index",
                minimum=0,
            ),
            checkpoint_boundary=_require_string(
                _required_value(state, "checkpoint_boundary"),
                "checkpoint_boundary",
            ),
        )


@dataclass(frozen=True)
class TrainingLayout:
    """保存会影响 batch 游标解释与 sampler 顺序的稳定训练布局。"""

    batches_per_epoch: int
    batch_size: int
    gradient_accumulation_steps: int
    num_processes: int
    bucket_config: dict[str, object]
    dataset_fingerprint: str
    sampler_seed: int

    def to_dict(self) -> dict[str, object]:
        return {
            "batches_per_epoch": self.batches_per_epoch,
            "batch_size": self.batch_size,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "num_processes": self.num_processes,
            "bucket_config": deepcopy(self.bucket_config),
            "dataset_fingerprint": self.dataset_fingerprint,
            "sampler_seed": self.sampler_seed,
        }

    @classmethod
    def from_dict(cls, state: dict[str, object]) -> "TrainingLayout":
        return build_training_layout(
            batches_per_epoch=_required_value(state, "batches_per_epoch"),
            batch_size=_required_value(state, "batch_size"),
            gradient_accumulation_steps=_required_value(
                state,
                "gradient_accumulation_steps",
            ),
            num_processes=_required_value(state, "num_processes"),
            bucket_config=_required_value(state, "bucket_config"),
            dataset_fingerprint=_required_value(state, "dataset_fingerprint"),
            sampler_seed=_required_value(state, "sampler_seed"),
        )


@dataclass(frozen=True)
class ResumeDecision:
    """返回规范化恢复游标，并标识是否走 legacy 兼容路径及其警告。"""

    cursor: ResumeCursor
    legacy: bool
    warning: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "cursor": self.cursor.to_dict(),
            "legacy": self.legacy,
            "warning": self.warning,
        }

    @classmethod
    def from_dict(cls, state: dict[str, object]) -> "ResumeDecision":
        cursor_state = _require_dict(
            _required_value(state, "cursor"),
            "cursor",
        )
        legacy = _required_value(state, "legacy")
        if not isinstance(legacy, bool):
            raise ResumeStateError("legacy 必须是 bool")
        warning = _required_value(state, "warning")
        if warning is not None and not isinstance(warning, str):
            raise ResumeStateError("warning 必须是字符串或 None")
        return cls(
            cursor=ResumeCursor.from_dict(cursor_state),
            legacy=legacy,
            warning=warning,
        )


def build_training_layout(
    batches_per_epoch: object,
    batch_size: object,
    gradient_accumulation_steps: object,
    num_processes: object,
    bucket_config: object,
    dataset_fingerprint: object,
    sampler_seed: object,
) -> TrainingLayout:
    """验证并复制影响精确恢复语义的训练布局字段。"""

    return TrainingLayout(
        batches_per_epoch=_require_int(
            batches_per_epoch,
            "batches_per_epoch",
            minimum=1,
        ),
        batch_size=_require_int(batch_size, "batch_size", minimum=1),
        gradient_accumulation_steps=_require_int(
            gradient_accumulation_steps,
            "gradient_accumulation_steps",
            minimum=1,
        ),
        num_processes=_require_int(num_processes, "num_processes", minimum=1),
        bucket_config=_require_dict(bucket_config, "bucket_config"),
        dataset_fingerprint=_require_string(
            dataset_fingerprint,
            "dataset_fingerprint",
        ),
        sampler_seed=_require_int(sampler_seed, "sampler_seed", minimum=0),
    )


def _validate_cursor_structure(cursor: ResumeCursor) -> None:
    """校验游标的类型、非负性与 checkpoint 边界，不含批数上界。"""

    _require_int(cursor.next_epoch_index, "next_epoch_index", minimum=0)
    _require_int(cursor.next_batch_index, "next_batch_index", minimum=0)
    if cursor.checkpoint_boundary != OPTIMIZER_CHECKPOINT_BOUNDARY:
        raise ResumeStateError(
            "checkpoint_boundary 必须是 optimizer，不能恢复部分梯度状态"
        )


def validate_resume_cursor(
    cursor: ResumeCursor,
    batches_per_epoch: object,
) -> None:
    """确认游标已规范化且位于 optimizer 边界和有效 epoch 范围内。"""

    batch_count = _require_int(
        batches_per_epoch,
        "batches_per_epoch",
        minimum=1,
    )
    _validate_cursor_structure(cursor)
    if cursor.next_batch_index >= batch_count:
        raise ResumeStateError(
            "next_batch_index 必须小于 batches_per_epoch；epoch 末游标必须先归一化"
        )


def normalize_resume_cursor(
    cursor: ResumeCursor,
    batches_per_epoch: object,
) -> ResumeCursor:
    """把恰好位于 epoch 末的游标转换为下一 epoch 的第 0 个 batch。"""

    batch_count = _require_int(
        batches_per_epoch,
        "batches_per_epoch",
        minimum=1,
    )
    next_epoch_index = _require_int(
        cursor.next_epoch_index,
        "next_epoch_index",
        minimum=0,
    )
    next_batch_index = _require_int(
        cursor.next_batch_index,
        "next_batch_index",
        minimum=0,
    )
    if cursor.checkpoint_boundary != OPTIMIZER_CHECKPOINT_BOUNDARY:
        raise ResumeStateError(
            "checkpoint_boundary 必须是 optimizer，不能恢复部分梯度状态"
        )
    if next_batch_index > batch_count:
        raise ResumeStateError("next_batch_index 超出 batches_per_epoch")
    normalized = cursor
    if next_batch_index == batch_count:
        normalized = ResumeCursor(
            next_epoch_index=next_epoch_index + 1,
            next_batch_index=0,
            checkpoint_boundary=cursor.checkpoint_boundary,
        )
    validate_resume_cursor(normalized, batch_count)
    return normalized


def _validated_layout(layout: TrainingLayout, label: str) -> TrainingLayout:
    try:
        return build_training_layout(**layout.to_dict())
    except ResumeStateError as error:
        raise ResumeStateError(f"{label} 无效：{error}") from error


def validate_resume_state(
    cursor: ResumeCursor,
    training_layout: TrainingLayout,
    *,
    epoch_batch_count: int | None = None,
) -> None:
    """校验游标与训练布局；不要求 batch 索引位于累积同步边界。

    rollover 模式每 epoch 批数随尾巴交替（奇数 bucket 尾巴前置凑满时 +1），
    layout 的 batches_per_epoch 只是 epoch 0 值、不是所有 epoch 的上界；
    传入 epoch_batch_count（该 epoch 实际批数）时用它校验批数上界，
    否则对 rollover 布局只做结构校验，精确上界由调用方在 sampler
    加载后按 len(dataloader) 校验。

    optimizer 同步边界由保存侧保证：检查点只在 sync_gradients 之后的
    optimizer step 处保存，保存的 optimizer 状态始终完整；中断可能停在
    任意 batch 位置，resume 时重跑未 step 的累积窗口即可精确恢复，
    因此中途非边界不是非法状态。曾误拒（要求 next_batch_index % accum
    == 0）导致中断落在非同步位置时 epoch 末保存崩溃。
    """

    layout = _validated_layout(training_layout, "training_layout")
    if epoch_batch_count is not None:
        normalize_resume_cursor(cursor, epoch_batch_count)
    elif layout.bucket_config.get("mode") == "rollover":
        _validate_cursor_structure(cursor)
    else:
        normalize_resume_cursor(cursor, layout.batches_per_epoch)


def validate_training_layout(
    checkpoint_layout: TrainingLayout,
    current_layout: TrainingLayout,
) -> None:
    """逐字段比较 checkpoint 与当前训练布局，并一次报告全部不匹配字段。"""

    saved = _validated_layout(checkpoint_layout, "checkpoint training_layout")
    current = _validated_layout(current_layout, "current_layout")
    mismatched_fields = [
        field.name
        for field in fields(TrainingLayout)
        if getattr(saved, field.name) != getattr(current, field.name)
    ]
    if mismatched_fields:
        joined_fields = ", ".join(mismatched_fields)
        raise ResumeStateError(f"training_layout 字段不匹配：{joined_fields}")


def _resolve_v2_cursor(
    training_state: dict[str, object],
    current_layout: TrainingLayout | None,
) -> ResumeDecision:
    cursor_state = _require_dict(
        _required_value(training_state, "resume_cursor"),
        "resume_cursor",
    )
    layout_state = _require_dict(
        _required_value(training_state, "training_layout"),
        "training_layout",
    )
    sampler_state = _require_dict(
        _required_value(training_state, "sampler_state"),
        "sampler_state",
    )
    if not sampler_state:
        raise ResumeStateError("sampler_state 不能为空")
    if current_layout is None:
        raise ResumeStateError("schema v2 精确恢复必须提供 current_layout")

    checkpoint_layout = TrainingLayout.from_dict(layout_state)
    cursor = ResumeCursor.from_dict(cursor_state)
    validate_resume_state(cursor, checkpoint_layout)
    validate_training_layout(checkpoint_layout, current_layout)
    return ResumeDecision(cursor=cursor, legacy=False, warning=None)


def _validate_legacy_layout_arguments(
    legacy_batches_per_epoch: object,
    gradient_accumulation_steps: object,
    current_layout: TrainingLayout | None,
) -> tuple[int, int]:
    batch_count = _require_int(
        legacy_batches_per_epoch,
        "legacy_batches_per_epoch",
        minimum=1,
    )
    accumulation_steps = _require_int(
        gradient_accumulation_steps,
        "gradient_accumulation_steps",
        minimum=1,
    )
    if current_layout is not None:
        current = _validated_layout(current_layout, "current_layout")
        if current.batches_per_epoch != batch_count:
            raise ResumeStateError(
                "current_layout.batches_per_epoch 与 legacy_batches_per_epoch 不匹配"
            )
        if current.gradient_accumulation_steps != accumulation_steps:
            raise ResumeStateError(
                "current_layout.gradient_accumulation_steps 与恢复参数不匹配"
            )
    return batch_count, accumulation_steps


def _resolve_legacy_cursor(
    training_state: dict[str, object],
    checkpoint_path: str,
    legacy_batches_per_epoch: object,
    gradient_accumulation_steps: object,
    legacy_epoch_size_is_fixed: bool,
    current_layout: TrainingLayout | None,
) -> ResumeDecision:
    if not isinstance(legacy_epoch_size_is_fixed, bool):
        raise ResumeStateError("legacy_epoch_size_is_fixed 必须是 bool")
    if not legacy_epoch_size_is_fixed:
        raise ResumeStateError("legacy checkpoint 仅能在每轮 epoch size 固定时恢复")

    batch_count, accumulation_steps = _validate_legacy_layout_arguments(
        legacy_batches_per_epoch,
        gradient_accumulation_steps,
        current_layout,
    )
    if not isinstance(checkpoint_path, str) or not checkpoint_path:
        raise ResumeStateError("checkpoint_path 必须是非空字符串")
    checkpoint_stem = Path(checkpoint_path).stem
    is_final_checkpoint = checkpoint_stem.endswith("_final") or "_final_step" in checkpoint_stem
    if is_final_checkpoint and accumulation_steps > 1:
        raise ResumeStateError(
            "legacy final checkpoint 在 gradient accumulation 大于 1 时无法确认 optimizer 边界"
        )

    step = _require_int(
        _required_value(training_state, "step"),
        "step",
        minimum=0,
    )
    display_epoch = _require_int(
        _required_value(training_state, "epoch"),
        "epoch",
        minimum=1,
    )
    updates_per_epoch = (
        batch_count + accumulation_steps - 1
    ) // accumulation_steps
    completed_updates = step - (display_epoch - 1) * updates_per_epoch
    if completed_updates < 0 or completed_updates > updates_per_epoch:
        raise ResumeStateError(
            "legacy checkpoint 的 step 与 epoch 无法推导出有效 batch 位置"
        )

    next_batch_index = completed_updates * accumulation_steps
    if completed_updates == updates_per_epoch:
        next_batch_index = batch_count
    cursor = normalize_resume_cursor(
        ResumeCursor(
            next_epoch_index=display_epoch - 1,
            next_batch_index=next_batch_index,
        ),
        batch_count,
    )
    return ResumeDecision(
        cursor=cursor,
        legacy=True,
        warning=LEGACY_RESUME_WARNING,
    )


def resolve_resume_cursor(
    training_state: dict[str, object],
    checkpoint_path: str,
    legacy_batches_per_epoch: object,
    gradient_accumulation_steps: object,
    legacy_epoch_size_is_fixed: bool,
    current_layout: TrainingLayout | None = None,
) -> ResumeDecision:
    """根据 sidecar schema 选择 v2 精确恢复或受限 legacy 游标推导。"""

    if not isinstance(training_state, dict):
        raise ResumeStateError("training_state 必须是字典")
    if "schema_version" not in training_state:
        return _resolve_legacy_cursor(
            training_state=training_state,
            checkpoint_path=checkpoint_path,
            legacy_batches_per_epoch=legacy_batches_per_epoch,
            gradient_accumulation_steps=gradient_accumulation_steps,
            legacy_epoch_size_is_fixed=legacy_epoch_size_is_fixed,
            current_layout=current_layout,
        )

    schema_version = _require_int(
        training_state["schema_version"],
        "schema_version",
        minimum=0,
    )
    if schema_version != SIDECAR_SCHEMA_VERSION:
        raise ResumeStateError(f"不支持的 schema_version：{schema_version}")
    return _resolve_v2_cursor(training_state, current_layout)
