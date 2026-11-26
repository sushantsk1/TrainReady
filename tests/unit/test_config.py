"""Unit tests for strict configuration, validation, and TOML loading."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from trainready.config import (
    AuditConfig,
    CleanConfig,
    load_toml_audit_dict,
    sanitize_config_for_report,
)
from trainready.errors import ConfigError


def test_audit_config_defaults_and_strict_types() -> None:
    cfg = AuditConfig()
    assert cfg.models == ()
    assert cfg.max_lengths == (2048,)
    assert cfg.loss_mode == "assistant"
    assert cfg.near is False

    # Reject bool-as-int and extra keys
    with pytest.raises(ValidationError):
        AuditConfig(max_issues=True)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AuditConfig(models=("./tok",), max_lengths=(True,))  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AuditConfig(unknown_key=1)  # type: ignore[call-arg]


def test_audit_config_rejects_model_and_near_customizations_without_enablers() -> None:
    with pytest.raises(ValidationError):
        AuditConfig(loss_mode="all")
    with pytest.raises(ValidationError):
        AuditConfig(truncation="left")
    with pytest.raises(ValidationError):
        AuditConfig(allow_download=True)
    with pytest.raises(ValidationError):
        AuditConfig(max_lengths=(512,))
    with pytest.raises(ValidationError):
        AuditConfig(near=False, near_threshold=0.80)


def test_audit_config_bounds() -> None:
    with pytest.raises(ValidationError):
        AuditConfig(models=("a", "b", "c", "d"))
    with pytest.raises(ValidationError):
        AuditConfig(models=("a", "a"))
    with pytest.raises(ValidationError):
        AuditConfig(models=("a",), max_lengths=(15,))
    with pytest.raises(ValidationError):
        AuditConfig(models=("a",), max_lengths=(131_073,))
    with pytest.raises(ValidationError):
        AuditConfig(models=("a",), max_lengths=(512, 512))
    with pytest.raises(ValidationError):
        AuditConfig(near=True, near_threshold=0.49)
    with pytest.raises(ValidationError):
        AuditConfig(near=True, near_threshold=1.0)
    with pytest.raises(ValidationError):
        AuditConfig(max_issues=-1)
    with pytest.raises(ValidationError):
        AuditConfig(max_issues=10_001)


def test_clean_config_requires_action() -> None:
    with pytest.raises(ValidationError):
        CleanConfig()
    cfg = CleanConfig(drop_invalid=True)
    assert cfg.drop_invalid is True


def test_toml_config_loading_and_path_resolution(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    toml_file = cfg_dir / "trainready.toml"
    toml_file.write_text(
        '[audit]\nmodels = ["./tok", "org/repo@main"]\nmax_lengths = [512, 1024]\nnear = true\n',
        encoding="utf-8",
    )
    loaded = load_toml_audit_dict(toml_file)
    assert loaded["models"][0] == str((cfg_dir / "tok").resolve())
    assert loaded["models"][1] == "org/repo@main"

    # Unknown table or unknown key rejected
    bad_toml = cfg_dir / "bad.toml"
    bad_toml.write_text("[other]\nx = 1\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_toml_audit_dict(bad_toml)

    bad_key_toml = cfg_dir / "bad_key.toml"
    bad_key_toml.write_text('[audit]\ntrain = "x.jsonl"\n', encoding="utf-8")
    with pytest.raises(ConfigError):
        load_toml_audit_dict(bad_key_toml)


def test_sanitize_config_hides_local_paths(tmp_path: Path) -> None:
    local_dir = tmp_path / "secret_dir_name"
    local_dir.mkdir()
    cfg = AuditConfig(models=(str(local_dir), "org/public-model"))
    sanitized = sanitize_config_for_report(cfg)
    assert sanitized["models"][0] == "local:secret_dir_name"
    assert str(tmp_path) not in str(sanitized)
    assert sanitized["models"][1] == "org/public-model"
