"""Security, offline isolation, symlink hazard, escaping, and cleanup tests (§12)."""

from __future__ import annotations

import json
import os
import socket
import stat
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from trainready import AuditConfig, CleanConfig, audit, clean
from trainready.errors import InputError, OutputError
from trainready.io.readers import validate_input_file
from trainready.io.spool import PrivateWorkspace
from trainready.model.adapter import ensure_model_dependencies
from trainready.reporting.aggregate import publish_staged_files


def test_offline_audits_block_all_outbound_network(
    tmp_path: Path, tok_with_gen_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dataset-only, near, clean, and local-tokenizer audits must make zero network calls."""

    def _forbid_network(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Outbound network call attempted during offline audit!")

    monkeypatch.setattr(socket, "create_connection", _forbid_network)
    monkeypatch.setattr(socket.socket, "connect", _forbid_network)
    monkeypatch.setattr(urllib.request, "urlopen", _forbid_network)

    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    train_p.write_text(
        json.dumps({"prompt": "hello world one two", "completion": "three four"}) + "\n",
        encoding="utf-8",
    )
    eval_p.write_text(
        json.dumps({"prompt": "question alpha beta", "completion": "answer gamma"}) + "\n",
        encoding="utf-8",
    )

    rep_ds = audit(train_p, eval_path=eval_p, config=AuditConfig(near=True))
    assert rep_ds.status == "ready"

    rep_mod = audit(
        train_p,
        eval_path=eval_p,
        config=AuditConfig(models=(str(tok_with_gen_dir),), max_lengths=(32,)),
    )
    assert rep_mod.status == "ready"

    res_clean = clean(
        train_p,
        eval_path=eval_p,
        out_dir=tmp_path / "cleaned",
        config=CleanConfig(dedupe_exact=True),
    )
    assert res_clean.manifest.post_audit_status == "ready"


def test_hf_telemetry_disabled_and_safe_from_pretrained_kwargs(
    tmp_path: Path, tok_with_gen_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_HUB_DISABLE_TELEMETRY", raising=False)
    monkeypatch.delenv("DISABLE_TELEMETRY", raising=False)
    ensure_model_dependencies()
    assert os.environ.get("HF_HUB_DISABLE_TELEMETRY") == "1"
    assert os.environ.get("DISABLE_TELEMETRY") == "1"

    import transformers

    captured_kwargs: list[dict[str, Any]] = []
    orig_from_pretrained = transformers.AutoTokenizer.from_pretrained

    def spy_from_pretrained(*args: Any, **kwargs: Any) -> Any:
        captured_kwargs.append(dict(kwargs))
        return orig_from_pretrained(*args, **kwargs)

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", spy_from_pretrained)

    train_p = tmp_path / "train.jsonl"
    train_p.write_text('{"prompt":"hello","completion":"world"}\n', encoding="utf-8")
    audit(train_p, config=AuditConfig(models=(str(tok_with_gen_dir),)))

    assert len(captured_kwargs) == 1
    kw = captured_kwargs[0]
    assert kw["local_files_only"] is True
    assert kw["trust_remote_code"] is False
    assert kw["token"] is False
    assert kw["use_fast"] is True


def test_symlink_hazards_and_special_file_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_file = tmp_path / "real.jsonl"
    real_file.write_text('{"prompt":"hello","completion":"world"}\n', encoding="utf-8")

    # Directory passed as dataset input -> rejected
    with pytest.raises(InputError):
        validate_input_file(tmp_path)

    # Mocked FIFO st_mode -> rejected as non-regular file
    class _FifoStat:
        st_mode = stat.S_IFIFO | 0o600
        st_size = 0

    monkeypatch.setattr(Path, "stat", lambda self: _FifoStat())
    with pytest.raises(InputError):
        validate_input_file(real_file)
    monkeypatch.undo()

    # Symlink out_dir hazard (when platform supports symlinks)
    sym_out = tmp_path / "sym_out"
    try:
        sym_out.symlink_to(tmp_path / "nonexistent_target", target_is_directory=True)
    except OSError:
        # Windows without Developer Mode / symlink privilege: test directory conflict directly
        sym_out.mkdir()
    with pytest.raises(OutputError):
        publish_staged_files(out_dir=sym_out, files={"report.json": b"{}"})


def test_html_and_json_escape_malicious_strings_and_hide_paths(tmp_path: Path) -> None:
    secret_dir = tmp_path / "private_secret_folder"
    secret_dir.mkdir()
    train_p = secret_dir / "train.jsonl"
    train_p.write_text(
        json.dumps({"prompt": '<img src=x onerror="alert(1)">', "completion": "ok"}) + "\n",
        encoding="utf-8",
    )

    rep = audit(train_p, config=AuditConfig(models=("org/public-model",)))
    # Inject an untrusted XSS string into model_id on a copy to verify HTML escaping of model IDs
    malicious_model = rep.models[0].model_copy(
        update={"model_id": 'org/<script>alert("xss")</script>'}
    )
    rep_xss = rep.model_copy(update={"models": [malicious_model]})

    out_dir = tmp_path / "sec_out"
    rep_xss.write(out_dir)

    json_txt = (out_dir / "report.json").read_text(encoding="utf-8")
    html_txt = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "private_secret_folder" not in json_txt
    assert "private_secret_folder" not in html_txt
    assert "<script>" not in html_txt
    assert "onerror=" not in html_txt
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in html_txt


def test_temp_workspace_and_stage_cleanup_on_error_and_keyboard_interrupt(tmp_path: Path) -> None:
    ws_path: Path | None = None
    with pytest.raises(KeyboardInterrupt), PrivateWorkspace(parent_dir=tmp_path) as ws:
        ws_path = ws.path
        assert ws_path is not None and ws_path.exists()
        raise KeyboardInterrupt()
    assert ws_path is not None and not ws_path.exists()

    # publish_staged_files cleans up stage dir on invalid filename error
    before_entries = set(tmp_path.iterdir())
    with pytest.raises(OutputError):
        publish_staged_files(out_dir=tmp_path / "new_out", files={"../escape.json": b"{}"})
    after_entries = set(tmp_path.iterdir())
    assert before_entries == after_entries
