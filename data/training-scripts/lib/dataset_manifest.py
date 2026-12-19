"""Strict parser for the shared multi-source training dataset manifest."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional, Union


PathLike = Union[str, Path]
_MANIFEST_KEYS = {"schemaVersion", "datasets"}
_DATASET_KEYS = {
    "id",
    "imageDir",
    "conditioningDataDir",
    "repeats",
    "classTokens",
    "captionExtension",
    "captionPrefix",
}


@dataclass(frozen=True)
class DatasetSource:
    """Normalized dataset source consumed by all Python training backends."""

    id: str
    image_dir: Path
    conditioning_data_dir: Optional[Path]
    repeats: int
    class_tokens: str
    caption_extension: str
    caption_prefix: str

    @property
    def latent_cache_dir(self) -> Path:
        return self.image_dir / ".latent_cache"


def _require_exact_keys(value: dict, expected: set[str], context: str) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing:
        raise ValueError(f"{context} missing required fields: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{context} has unknown fields: {', '.join(unknown)}")


def _require_string(
    value: object,
    field: str,
    *,
    allow_empty: bool,
    preserve_text: bool = False,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string")
    normalized = value.strip()
    if not allow_empty and not normalized:
        raise ValueError(f"{field} must not be empty")
    return value if preserve_text else normalized


def _resolve_directory(
    value: object,
    field: str,
    base_dir: Path,
    *,
    optional: bool,
) -> Optional[Path]:
    raw_path = _require_string(value, field, allow_empty=optional)
    if not raw_path:
        return None
    path = Path(raw_path).expanduser()
    resolved = (base_dir / path).resolve() if not path.is_absolute() else path.resolve()
    if not resolved.is_dir():
        raise ValueError(f"{field} is not an existing directory: {resolved}")
    return resolved


def _validate_repeats(value: object, field: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be an integer greater than zero")
    return value


def _validate_caption_extension(value: object, field: str) -> str:
    extension = _require_string(value, field, allow_empty=False)
    if not extension.startswith(".") or len(extension) == 1:
        raise ValueError(f"{field} captionExtension must start with '.'")
    if any(separator in extension for separator in ("/", "\\")):
        raise ValueError(f"{field} captionExtension must be a file extension")
    return extension


def _parse_source(value: object, index: int, base_dir: Path) -> DatasetSource:
    context = f"datasets[{index}]"
    if not isinstance(value, dict):
        raise ValueError(f"{context} must be an object")
    data: dict[str, object] = {str(k): v for k, v in value.items()}
    _require_exact_keys(data, _DATASET_KEYS, context)
    source_id = _require_string(data["id"], f"{context}.id", allow_empty=False)
    image_dir = _resolve_directory(
        data["imageDir"], f"{context}.imageDir", base_dir, optional=False
    )
    conditioning_dir = _resolve_directory(
        data["conditioningDataDir"],
        f"{context}.conditioningDataDir",
        base_dir,
        optional=True,
    )
    if image_dir is None:
        raise ValueError(f"{context}.imageDir must not be empty")
    return DatasetSource(
        id=source_id,
        image_dir=image_dir,
        conditioning_data_dir=conditioning_dir,
        repeats=_validate_repeats(data["repeats"], f"{context}.repeats"),
        class_tokens=_require_string(
            data["classTokens"],
            f"{context}.classTokens",
            allow_empty=True,
            preserve_text=True,
        ),
        caption_extension=_validate_caption_extension(data["captionExtension"], context),
        caption_prefix=_require_string(
            data["captionPrefix"],
            f"{context}.captionPrefix",
            allow_empty=True,
            preserve_text=True,
        ),
    )


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"duplicate JSON key: {key}")
        value[key] = item
    return value


def _reject_nonstandard_number(value: str) -> object:
    raise ValueError(f"non-standard JSON number: {value}")


def load_dataset_manifest(manifest_path: PathLike) -> list[DatasetSource]:
    """Load and strictly validate a schemaVersion 1 manifest."""
    if not str(manifest_path):
        raise ValueError("dataset manifest path must not be empty")
    path = Path(manifest_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"dataset manifest is not an existing file: {path}")
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonstandard_number,
        )
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
        raise ValueError(f"failed to read dataset manifest {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("dataset manifest root must be an object")
    _require_exact_keys(payload, _MANIFEST_KEYS, "dataset manifest")
    if type(payload["schemaVersion"]) is not int or payload["schemaVersion"] != 1:
        raise ValueError("dataset manifest schemaVersion must be the integer 1")
    datasets = payload["datasets"]
    if not isinstance(datasets, list) or not datasets:
        raise ValueError("dataset manifest datasets must be a non-empty array")
    sources = [_parse_source(value, index, path.parent) for index, value in enumerate(datasets)]
    source_ids = [source.id for source in sources]
    if len(set(source_ids)) != len(source_ids):
        raise ValueError("dataset manifest contains duplicate dataset id values")
    return sources


def load_dataset_sources(
    manifest_path: Optional[PathLike],
    *,
    data_dir: Optional[PathLike] = None,
    conditioning_data_dir: Optional[PathLike] = None,
    repeats: int = 1,
    caption_extension: str = ".txt",
    class_tokens: str = "",
    caption_prefix: str = "",
) -> list[DatasetSource]:
    """Return manifest sources, or normalize the legacy single-directory arguments."""
    if manifest_path is not None:
        return load_dataset_manifest(manifest_path)
    if data_dir is None or not str(data_dir).strip():
        raise ValueError("data_dir is required when dataset_manifest is not configured")
    base_dir = Path.cwd()
    image_dir = _resolve_directory(str(data_dir), "data_dir", base_dir, optional=False)
    conditioning_dir = _resolve_directory(
        "" if conditioning_data_dir is None else str(conditioning_data_dir),
        "conditioning_data_dir",
        base_dir,
        optional=True,
    )
    if image_dir is None:
        raise ValueError("data_dir must not be empty")
    return [
        DatasetSource(
            id="legacy",
            image_dir=image_dir,
            conditioning_data_dir=conditioning_dir,
            repeats=_validate_repeats(repeats, "legacy.repeats"),
            class_tokens=_require_string(
                class_tokens,
                "class_tokens",
                allow_empty=True,
                preserve_text=True,
            ),
            caption_extension=_validate_caption_extension(caption_extension, "legacy"),
            caption_prefix=_require_string(
                caption_prefix,
                "caption_prefix",
                allow_empty=True,
                preserve_text=True,
            ),
        )
    ]
