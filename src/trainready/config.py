"""Strict configuration models, resource limits, and TOML loading."""

from __future__ import annotations

import math
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from trainready.errors import ConfigError

# Fixed v1 resource limits (§4.2, §6.2, §6.3, §7.2)
MAX_FILE_BYTES: int = 256 * 1024 * 1024  # 256 MiB
MAX_TOTAL_RECORDS: int = 100_000
MAX_RECORD_BYTES: int = 1 * 1024 * 1024  # 1 MiB
MAX_FIELD_CHARS: int = 65_536
MAX_MESSAGES_PER_CONVERSATION: int = 128
MAX_JSON_NESTING: int = 64
MAX_CSV_COLUMNS: int = 256
MAX_PARQUET_ROW_GROUP_BYTES: int = 64 * 1024 * 1024  # 64 MiB
PARQUET_BATCH_SIZE: int = 128

MAX_TEMPLATE_OUTPUT_BYTES: int = 2 * 1024 * 1024  # 2 MiB
MAX_TOKENS_UNTRUNCATED: int = 131_072
MIN_MAX_LENGTH: int = 16
MAX_MAX_LENGTH: int = 131_072
MAX_MODELS: int = 3
MAX_LENGTHS: int = 3
CREDIBLE_MODEL_MAX_LENGTH_UPPER: int = 1_048_576

NEAR_MAX_ROWS: int = 10_000
NEAR_MAX_SHINGLES: int = 2_048
NEAR_MAX_CANDIDATES: int = 100
NEAR_NUM_PERM: int = 128
NEAR_SEED: int = 42

MAX_SPOOL_BYTES: int = 1 * 1024 * 1024 * 1024  # 1 GiB
MAX_ISSUES_LIMIT: int = 10_000
INSPECT_MAX_POSITIONS: int = 4096
INSPECT_EDGE_POSITIONS: int = 2048

DEFAULT_MAX_LENGTH: int = 2048
DEFAULT_LOSS_MODE: Literal["assistant", "all"] = "assistant"
DEFAULT_TRUNCATION: Literal["right", "left"] = "right"
DEFAULT_ALLOW_DOWNLOAD: bool = False
DEFAULT_NEAR: bool = False
DEFAULT_NEAR_THRESHOLD: float = 0.85
DEFAULT_MAX_ISSUES: int = 1000
DEFAULT_FAIL_ON: Literal["error", "warning"] = "error"

ALLOWED_TOML_KEYS: frozenset[str] = frozenset(
    {
        "models",
        "max_lengths",
        "loss_mode",
        "truncation",
        "allow_download",
        "near",
        "near_threshold",
        "max_issues",
        "fail_on",
    }
)


def _ensure_strict_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")
    return int(value)


def _ensure_strict_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean, got {type(value).__name__}")
    return bool(value)


def _ensure_strict_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be finite")
    return fval


def _looks_like_explicit_local_path(spec: str) -> bool:
    if spec.startswith(("./", "../", ".\\", "..\\", "/", "\\", "~")):
        return True
    if "\\" in spec:
        return True
    if len(spec) >= 2 and spec[1] == ":" and spec[0].isalpha():
        return True
    return spec in {".", ".."}


def resolve_toml_model_spec(spec: str, base_dir: Path) -> str:
    """Resolve explicit local relative tokenizer paths relative to TOML file directory."""
    if not isinstance(spec, str) or not spec.strip():
        return spec
    if _looks_like_explicit_local_path(spec):
        p = Path(spec)
        if not p.is_absolute():
            return str((base_dir / p).resolve())
    return spec


class AuditConfig(BaseModel):
    """Strict configuration for dataset and model-aware audits."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    models: tuple[str, ...] = ()
    max_lengths: tuple[int, ...] = (DEFAULT_MAX_LENGTH,)
    loss_mode: Literal["assistant", "all"] = DEFAULT_LOSS_MODE
    truncation: Literal["right", "left"] = DEFAULT_TRUNCATION
    allow_download: bool = DEFAULT_ALLOW_DOWNLOAD
    near: bool = DEFAULT_NEAR
    near_threshold: float = DEFAULT_NEAR_THRESHOLD
    max_issues: int = DEFAULT_MAX_ISSUES
    fail_on: Literal["error", "warning"] = DEFAULT_FAIL_ON

    @field_validator("models", mode="before")
    @classmethod
    def _parse_models(cls, value: Any) -> tuple[str, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValueError("models must be a sequence of strings")
        items: list[str] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("each model entry must be a non-empty string")
            if item in seen:
                raise ValueError("duplicate model entries are not allowed")
            seen.add(item)
            items.append(item)
        if len(items) > MAX_MODELS:
            raise ValueError(f"at most {MAX_MODELS} models may be configured")
        return tuple(items)

    @field_validator("max_lengths", mode="before")
    @classmethod
    def _parse_max_lengths(cls, value: Any) -> tuple[int, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise ValueError("max_lengths must be a sequence of integers")
        items: list[int] = []
        seen: set[int] = set()
        for item in value:
            iv = _ensure_strict_int(item, "max_lengths item")
            if iv < MIN_MAX_LENGTH or iv > MAX_MAX_LENGTH:
                raise ValueError(
                    f"max_length must be between {MIN_MAX_LENGTH} and {MAX_MAX_LENGTH}"
                )
            if iv in seen:
                raise ValueError("duplicate max_lengths values are not allowed")
            seen.add(iv)
            items.append(iv)
        if not (1 <= len(items) <= MAX_LENGTHS):
            raise ValueError(f"between 1 and {MAX_LENGTHS} max_lengths values required")
        return tuple(items)

    @field_validator("allow_download", "near", mode="before")
    @classmethod
    def _parse_bools(cls, value: Any, info: Any) -> bool:
        return _ensure_strict_bool(value, str(info.field_name))

    @field_validator("near_threshold", mode="before")
    @classmethod
    def _parse_threshold(cls, value: Any) -> float:
        fval = _ensure_strict_float(value, "near_threshold")
        if fval < 0.50 or fval > 0.99:
            raise ValueError("near_threshold must be between 0.50 and 0.99")
        return fval

    @field_validator("max_issues", mode="before")
    @classmethod
    def _parse_max_issues(cls, value: Any) -> int:
        iv = _ensure_strict_int(value, "max_issues")
        if iv < 0 or iv > MAX_ISSUES_LIMIT:
            raise ValueError(f"max_issues must be between 0 and {MAX_ISSUES_LIMIT}")
        return iv

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> AuditConfig:
        if not self.models:
            if self.max_lengths != (DEFAULT_MAX_LENGTH,):
                raise ValueError("max_lengths cannot be customized without models")
            if self.loss_mode != DEFAULT_LOSS_MODE:
                raise ValueError("loss_mode cannot be customized without models")
            if self.truncation != DEFAULT_TRUNCATION:
                raise ValueError("truncation cannot be customized without models")
            if self.allow_download is not DEFAULT_ALLOW_DOWNLOAD:
                raise ValueError("allow_download cannot be enabled without models")
        if not self.near and self.near_threshold != DEFAULT_NEAR_THRESHOLD:
            raise ValueError("near_threshold cannot be customized when near is disabled")
        return self


class CleanConfig(BaseModel):
    """Strict configuration for dataset cleaning."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    drop_invalid: bool = False
    dedupe_exact: bool = False
    allow_drop_extra_fields: bool = False
    max_issues: int = DEFAULT_MAX_ISSUES
    fail_on: Literal["error", "warning"] = DEFAULT_FAIL_ON

    @field_validator("drop_invalid", "dedupe_exact", "allow_drop_extra_fields", mode="before")
    @classmethod
    def _parse_bools(cls, value: Any, info: Any) -> bool:
        return _ensure_strict_bool(value, str(info.field_name))

    @field_validator("max_issues", mode="before")
    @classmethod
    def _parse_max_issues(cls, value: Any) -> int:
        iv = _ensure_strict_int(value, "max_issues")
        if iv < 0 or iv > MAX_ISSUES_LIMIT:
            raise ValueError(f"max_issues must be between 0 and {MAX_ISSUES_LIMIT}")
        return iv

    @model_validator(mode="after")
    def _require_action(self) -> CleanConfig:
        if not (self.drop_invalid or self.dedupe_exact):
            raise ValueError("at least one of drop_invalid or dedupe_exact must be enabled")
        return self


def load_toml_audit_dict(path: str | Path) -> dict[str, Any]:
    """Load and validate the [audit] table from an explicit TOML config file."""
    cfg_path = Path(path)
    if not cfg_path.exists() or not cfg_path.is_file():
        raise ConfigError("CONFIG_NOT_FOUND", "Configuration file does not exist or is not a file.")
    try:
        raw_bytes = cfg_path.read_bytes()
        parsed = tomllib.loads(raw_bytes.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(
            "CONFIG_PARSE_ERROR", "Configuration file is not valid UTF-8 TOML."
        ) from exc

    if not isinstance(parsed, dict) or set(parsed.keys()) != {"audit"}:
        raise ConfigError(
            "CONFIG_INVALID_SCHEMA",
            "Configuration TOML must contain only the [audit] root table.",
        )
    audit_section = parsed["audit"]
    if not isinstance(audit_section, dict):
        raise ConfigError("CONFIG_INVALID_SCHEMA", "TOML [audit] must be a table.")

    unknown = set(audit_section.keys()) - ALLOWED_TOML_KEYS
    if unknown:
        raise ConfigError(
            "CONFIG_UNKNOWN_KEYS",
            f"Unsupported configuration keys in [audit]: {', '.join(sorted(unknown))}.",
        )

    resolved: dict[str, Any] = dict(audit_section)
    if "models" in resolved:
        models_val = resolved["models"]
        if isinstance(models_val, (str, bytes)) or not isinstance(models_val, list):
            raise ConfigError("CONFIG_INVALID_VALUE", "TOML models must be an array of strings.")
        base_dir = cfg_path.resolve().parent
        resolved["models"] = [
            resolve_toml_model_spec(m, base_dir) if isinstance(m, str) else m for m in models_val
        ]

    # Validate individual field types eagerly via AuditConfig if standalone
    return resolved


def build_audit_config(values: dict[str, Any]) -> AuditConfig:
    """Construct AuditConfig and translate ValidationError into ConfigError."""
    try:
        return AuditConfig.model_validate(values)
    except ValidationError as exc:
        raise ConfigError(
            "CONFIG_INVALID_VALUE", f"Invalid configuration: {exc.errors()[0]['msg']}"
        ) from exc


def sanitize_config_for_report(
    config: AuditConfig,
    model_labels: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Serialize config without exposing raw local filesystem paths (§11)."""
    dumped = config.model_dump(mode="json")
    if not config.models:
        dumped["models"] = []
        dumped["max_lengths"] = []
    elif model_labels is not None:
        dumped["models"] = [model_labels.get(i, f"m{i + 1}") for i in range(len(config.models))]
    else:
        dumped["models"] = [
            f"local:{Path(m).name}" if _looks_like_explicit_local_path(m) or Path(m).exists() else m
            for m in config.models
        ]
    dumped["packing"] = False
    dumped["padding"] = False
    return dumped
