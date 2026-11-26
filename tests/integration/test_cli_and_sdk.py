"""Integration tests for CLI commands, exit codes, inspect, clean, and HTML/JSON reports."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from trainready import AuditConfig, CleanConfig, audit, clean, inspect_sample
from trainready.cli import app
from trainready.errors import InputError, OutputError

runner = CliRunner()


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "trainready", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_version_and_help() -> None:
    res_v = _run_cli("--version")
    assert res_v.returncode == 0
    assert "trainready" in res_v.stdout

    res_h = _run_cli("--help")
    assert res_h.returncode == 0
    assert "audit" in res_h.stdout
    assert "inspect" in res_h.stdout
    assert "clean" in res_h.stdout


def test_cli_audit_exit_codes_0_1_2_3_4(
    tmp_path: Path, tok_with_gen_dir: Path, tok_without_gen_dir: Path
) -> None:
    clean_train = tmp_path / "clean.jsonl"
    clean_train.write_text('{"prompt":"hello","completion":"world"}\n', encoding="utf-8")

    # Exit 0 (ready) + out-dir writes report.json and report.html
    out0 = tmp_path / "out0"
    res0 = _run_cli("audit", str(clean_train), "--out-dir", str(out0), "--json")
    assert res0.returncode == 0
    payload0 = json.loads(res0.stdout)
    assert payload0["status"] == "ready"
    assert payload0["scope"] == "dataset_only"
    assert len(payload0["limitations"]) >= 1
    assert (out0 / "report.json").is_file()
    assert (out0 / "report.html").is_file()

    # Exit 1 when --out-dir already exists (operational error, sanitized JSON)
    res1 = _run_cli("audit", str(clean_train), "--out-dir", str(out0), "--json")
    assert res1.returncode == 1
    err1 = json.loads(res1.stdout)
    assert err1["schema_version"] == "1.0"
    assert err1["error"]["code"] == "OUTPUT_EXISTS"

    # Exit 2 when model-only flag used without --model or --near-threshold without --near
    res2a = _run_cli("audit", str(clean_train), "--loss-mode", "all")
    assert res2a.returncode == 2
    res2b = _run_cli("audit", str(clean_train), "--near-threshold", "0.8")
    assert res2b.returncode == 2

    # Exit 3 on warning when --fail-on warning, exit 0 when --fail-on error
    dup_train = tmp_path / "dup.jsonl"
    dup_train.write_text(
        '{"prompt":"hello","completion":"world"}\n{"prompt":"hello","completion":"world"}\n',
        encoding="utf-8",
    )
    res_warn_ok = _run_cli("audit", str(dup_train))
    assert res_warn_ok.returncode == 0
    res_warn_fail = _run_cli("audit", str(dup_train), "--fail-on", "warning")
    assert res_warn_fail.returncode == 3

    # Exit 4 takes precedence over Exit 3 when both ERROR and incomplete coverage occur!
    err_and_incomplete = tmp_path / "err_inc.jsonl"
    err_and_incomplete.write_text(
        '{"prompt":"hello","completion":"world"}\n{"bad_json"\n',
        encoding="utf-8",
    )
    out4 = tmp_path / "out4"
    res4 = _run_cli(
        "audit",
        str(err_and_incomplete),
        "--model",
        str(tok_without_gen_dir),
        "--loss-mode",
        "assistant",
        "--out-dir",
        str(out4),
        "--json",
    )
    assert res4.returncode == 4
    p4 = json.loads(res4.stdout)
    assert p4["status"] == "not_ready"  # error present, incomplete takes CLI exit precedence
    assert p4["coverage"]["targets"] == "incomplete"
    assert (out4 / "report.json").is_file()


def test_cli_runner_in_process_branches(
    tmp_path: Path, tok_with_gen_dir: Path, tok_without_gen_dir: Path
) -> None:
    """Exercise CliRunner branches for audit, inspect, clean, and error handling."""
    r_ver = runner.invoke(app, ["--version"])
    assert r_ver.exit_code == 0
    assert "trainready" in r_ver.stdout

    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    train_p.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "hello world", "completion": "one two"}),
                json.dumps({"prompt": "hello world", "completion": "one two"}),
                json.dumps({"prompt": "question alpha", "completion": "answer beta"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    eval_p.write_text(
        json.dumps({"prompt": "hello world", "completion": "one two"}) + "\n",
        encoding="utf-8",
    )

    # Human terminal audit with out-dir, top issue codes, recommendations, limitations
    out_h = tmp_path / "out_human"
    r_h = runner.invoke(
        app,
        [
            "audit",
            str(train_p),
            "--eval",
            str(eval_p),
            "--model",
            str(tok_with_gen_dir),
            "--max-length",
            "16",
            "--loss-mode",
            "assistant",
            "--truncation",
            "right",
            "--no-allow-download",
            "--no-near",
            "--max-issues",
            "100",
            "--fail-on",
            "error",
            "--out-dir",
            str(out_h),
        ],
    )
    assert r_h.exit_code == 3
    assert "Top issue codes:" in r_h.stdout
    assert "Output files: report.json, report.html" in r_h.stdout

    # Human terminal audit with --near
    r_near = runner.invoke(
        app,
        [
            "audit",
            str(train_p),
            "--near",
            "--near-threshold",
            "0.80",
            "--json",
        ],
    )
    assert r_near.exit_code == 0
    near_json = json.loads(r_near.stdout)
    assert near_json["coverage"]["near"] == "completed"
    assert near_json["near_summary"]["approximate"] is True

    # Audit exit 4 via CliRunner, ConfigError in --json mode (exit 2), and OperationalError (exit 1)
    r_inc = runner.invoke(
        app,
        [
            "audit",
            str(train_p),
            "--model",
            str(tok_without_gen_dir),
            "--loss-mode",
            "assistant",
        ],
    )
    assert r_inc.exit_code == 4

    r_cfg_err = runner.invoke(app, ["audit", str(train_p), "--loss-mode", "all", "--json"])
    assert r_cfg_err.exit_code == 2

    # Operational error in non-JSON and JSON mode -> exit 1
    r_err = runner.invoke(app, ["audit", str(tmp_path / "missing.jsonl")])
    assert r_err.exit_code == 1
    r_err_json = runner.invoke(app, ["audit", str(tmp_path / "missing.jsonl"), "--json"])
    assert r_err_json.exit_code == 1
    assert json.loads(r_err_json.stdout)["error"]["code"] == "INPUT_NOT_FOUND"

    # Inspect via CliRunner (--json, --config, human modes, plus incomplete exit 4)
    cfg_insp = tmp_path / "insp.toml"
    cfg_insp.write_text(
        f'[audit]\nmodels = ["{tok_with_gen_dir.as_posix()}"]\nmax_lengths = [16]\n',
        encoding="utf-8",
    )
    r_insp_json = runner.invoke(
        app,
        [
            "inspect",
            str(train_p),
            "--row",
            "1",
            "--config",
            str(cfg_insp),
            "--loss-mode",
            "assistant",
            "--truncation",
            "left",
            "--no-allow-download",
            "--show-text",
            "--json",
        ],
    )
    assert r_insp_json.exit_code == 0
    insp_data = json.loads(r_insp_json.stdout)
    assert insp_data["messages"] is not None

    r_insp_inc = runner.invoke(
        app,
        [
            "inspect",
            str(train_p),
            "--row",
            "1",
            "--model",
            str(tok_without_gen_dir),
            "--max-length",
            "16",
            "--loss-mode",
            "assistant",
        ],
    )
    assert r_insp_inc.exit_code == 4

    # Clean via CliRunner human output, --config, and --json
    cfg_clean = tmp_path / "clean.toml"
    cfg_clean.write_text('[audit]\nmax_issues = 50\nfail_on = "error"\n', encoding="utf-8")
    clean_out = tmp_path / "cli_clean"
    r_clean = runner.invoke(
        app,
        [
            "clean",
            str(train_p),
            "--eval",
            str(eval_p),
            "--config",
            str(cfg_clean),
            "--dedupe-exact",
            "--max-issues",
            "50",
            "--fail-on",
            "error",
            "--out-dir",
            str(clean_out),
        ],
    )
    assert r_clean.exit_code == 3  # eval leakage remains
    assert "row_map.jsonl" in r_clean.stdout

    clean_out2 = tmp_path / "cli_clean_json"
    r_clean_json = runner.invoke(
        app,
        [
            "clean",
            str(train_p),
            "--dedupe-exact",
            "--out-dir",
            str(clean_out2),
            "--json",
        ],
    )
    assert r_clean_json.exit_code == 0
    assert json.loads(r_clean_json.stdout)["post_audit_status"] == "ready"


def test_cli_config_override_and_list_replacement(tmp_path: Path, tok_with_gen_dir: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    train_p.write_text('{"prompt":"hello","completion":"world"}\n', encoding="utf-8")

    cfg_p = tmp_path / "trainready.toml"
    cfg_p.write_text(
        f'[audit]\nmodels = ["{tok_with_gen_dir.as_posix()}"]\n'
        'max_lengths = [16, 32]\nloss_mode = "all"\n',
        encoding="utf-8",
    )
    # CLI --max-length replaces whole configured list [16, 32] -> [64]
    res = _run_cli("audit", str(train_p), "--config", str(cfg_p), "--max-length", "64", "--json")
    assert res.returncode == 0
    data = json.loads(res.stdout)
    assert [c["max_length"] for c in data["comparison"]] == [64]

    # Verify committed examples/trainready.toml resolves ./tokenizer relative to TOML file
    repo_root = Path(__file__).resolve().parent.parent.parent
    toml_dir = tmp_path / "toml_demo"
    toml_dir.mkdir()
    (toml_dir / "trainready.toml").write_text(
        (repo_root / "examples" / "trainready.toml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    from tests.conftest import build_offline_fast_tokenizer

    build_offline_fast_tokenizer(
        toml_dir / "tokenizer",
        chat_template=(
            "{% for m in messages %}{{ '<|' + m.role + '|>' }}"
            "{% if m.role == 'assistant' %}{% generation %}{{ m.content }}{% endgeneration %}"
            "{% else %}{{ m.content }}{% endif %}{{ ' ' }}{% endfor %}"
        ),
        model_max_length=2048,
    )
    res_ex_toml = _run_cli(
        "audit", str(train_p), "--config", str(toml_dir / "trainready.toml"), "--json"
    )
    assert res_ex_toml.returncode == 0
    ex_data = json.loads(res_ex_toml.stdout)
    assert ex_data["scope"] == "model_aware"
    assert [c["max_length"] for c in ex_data["comparison"]] == [512, 2048]


def test_inspect_privacy_long_sequence_and_errors(tmp_path: Path, tok_with_gen_dir: Path) -> None:
    # Row 1: short valid; Row 2: >4096 tokens; Row 3: invalid
    long_content = " ".join(["hello"] * 4200)
    train_p = tmp_path / "train.jsonl"
    train_p.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "hello world", "completion": "one two"}),
                json.dumps({"prompt": long_content, "completion": "three"}),
                json.dumps({"prompt": " ", "completion": "x"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # show_text=False hides token IDs, token pieces, and messages
    res_priv = inspect_sample(
        train_p,
        row=1,
        config=AuditConfig(
            models=(str(tok_with_gen_dir),), max_lengths=(16,), loss_mode="assistant"
        ),
        show_text=False,
    )
    assert res_priv.valid is True
    assert res_priv.messages is None
    assert all(
        p.token_id is None and p.label_id is None and p.token_piece is None
        for p in res_priv.positions
    )
    assert any(p.label_kind == "active" for p in res_priv.positions)

    # show_text=True includes token IDs, -100 masked labels, token pieces, and messages
    res_show = inspect_sample(
        train_p,
        row=1,
        config=AuditConfig(
            models=(str(tok_with_gen_dir),), max_lengths=(16,), loss_mode="assistant"
        ),
        show_text=True,
    )
    assert res_show.messages is not None
    assert any(p.label_id == -100 for p in res_show.positions)
    assert any(p.token_id is not None and p.token_piece is not None for p in res_show.positions)

    # >4096 positions -> shows first 2048 and last 2048 in original order
    res_long = inspect_sample(
        train_p,
        row=2,
        config=AuditConfig(
            models=(str(tok_with_gen_dir),), max_lengths=(16,), loss_mode="assistant"
        ),
        show_text=False,
    )
    assert len(res_long.positions) == 4096
    assert res_long.tokens_omitted == res_long.full_tokens - 4096  # type: ignore[operator]
    assert res_long.positions[0].position == 0
    assert res_long.positions[2047].position == 2047
    assert res_long.positions[2048].position == res_long.full_tokens - 2048  # type: ignore[operator]
    assert res_long.positions[-1].position == res_long.full_tokens - 1  # type: ignore[operator]

    # CLI inspect on invalid row -> exit 3; missing row -> exit 2
    cli_inv = _run_cli(
        "inspect",
        str(train_p),
        "--row",
        "3",
        "--model",
        str(tok_with_gen_dir),
        "--max-length",
        "16",
    )
    assert cli_inv.returncode == 3

    cli_miss = _run_cli(
        "inspect",
        str(train_p),
        "--row",
        "99",
        "--model",
        str(tok_with_gen_dir),
        "--max-length",
        "16",
    )
    assert cli_miss.returncode == 2


def test_clean_extra_fields_consent_row_map_and_zero_remaining_abort(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    train_p.write_text(
        "\n".join(
            [
                json.dumps({"prompt": "q1", "completion": "a1", "source": "internal"}),
                json.dumps({"prompt": "q1", "completion": "a1", "source": "internal"}),
                json.dumps({"prompt": "q1", "completion": "a2"}),
                '{"bad": ',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    eval_p.write_text(
        json.dumps({"prompt": "eval_q", "completion": "eval_a"}) + "\n", encoding="utf-8"
    )

    # Rejects cleaning without drop_invalid when invalid rows exist
    with pytest.raises(InputError):
        clean(
            train_p,
            eval_path=eval_p,
            out_dir=tmp_path / "cleaned_fail1",
            config=CleanConfig(dedupe_exact=True),
        )

    # Rejects dropping extra fields without explicit consent
    with pytest.raises(InputError):
        clean(
            train_p,
            eval_path=eval_p,
            out_dir=tmp_path / "cleaned_fail2",
            config=CleanConfig(drop_invalid=True, dedupe_exact=True, allow_drop_extra_fields=False),
        )

    # Aborts with InputError if no valid train rows would remain
    all_bad_p = tmp_path / "all_bad.jsonl"
    all_bad_p.write_text('{"bad":\n', encoding="utf-8")
    out_zero = tmp_path / "cleaned_zero"
    with pytest.raises(InputError):
        clean(all_bad_p, out_dir=out_zero, config=CleanConfig(drop_invalid=True))
    assert not out_zero.exists()

    # Succeeds with explicit consent and emits all 6 §10 artifacts
    out_clean = tmp_path / "cleaned_ok"
    res = clean(
        train_p,
        eval_path=eval_p,
        out_dir=out_clean,
        config=CleanConfig(drop_invalid=True, dedupe_exact=True, allow_drop_extra_fields=True),
    )
    m = res.manifest
    assert m.training_performed is False
    assert m.train_rows_in == 4
    assert m.train_rows_invalid_dropped == 1
    assert m.train_rows_duplicate_dropped == 1
    assert m.train_rows_written == 2
    assert m.extra_fields_discarded_rows == 1
    assert len(m.cleaned_file_sha256) == 64

    for fname in (
        "cleaned.jsonl",
        "before.json",
        "after.json",
        "after.html",
        "manifest.json",
        "row_map.jsonl",
    ):
        assert (out_clean / fname).is_file(), f"Missing clean artifact: {fname}"

    # Verify manifest.json contains no absolute path
    manifest_text = (out_clean / "manifest.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in manifest_text

    # Verify row_map.jsonl entries
    row_map_entries = [
        json.loads(line)
        for line in (out_clean / "row_map.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert row_map_entries == [
        {"source_row": 1, "output_row": 1, "action": "kept", "duplicate_of": None},
        {
            "source_row": 2,
            "output_row": None,
            "action": "exact_duplicate_dropped",
            "duplicate_of": 1,
        },
        {"source_row": 3, "output_row": 2, "action": "kept", "duplicate_of": None},
        {"source_row": 4, "output_row": None, "action": "invalid_dropped", "duplicate_of": None},
    ]

    # Rejects existing directory (even empty)
    empty_dir = tmp_path / "already_there"
    empty_dir.mkdir()
    with pytest.raises(OutputError):
        clean(
            train_p,
            out_dir=empty_dir,
            config=CleanConfig(drop_invalid=True, allow_drop_extra_fields=True),
        )


def test_clean_error_branches_for_digest_change_and_os_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import errno
    import os

    from trainready.errors import ConfigError

    train_p = tmp_path / "train.jsonl"
    train_p.write_text('{"prompt":"q1","completion":"a1"}\n', encoding="utf-8")

    with pytest.raises(ConfigError):
        clean(train_p, out_dir=tmp_path / "bad_cfg", config="bad")  # type: ignore[arg-type]

    # Simulated file change between pre-audit and clean pass
    hashes = iter(["hash1", "hash2"])
    monkeypatch.setattr("trainready.cleaning._file_sha256", lambda _p: next(hashes))
    with pytest.raises(InputError):
        clean(train_p, out_dir=tmp_path / "changed", config=CleanConfig(dedupe_exact=True))
    monkeypatch.undo()

    # Simulated ENOSPC during atomic rename cleans up staging dir
    def enospc_rename(src: object, dst: object) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "rename", enospc_rename)
    with pytest.raises(OutputError) as exc_info:
        clean(train_p, out_dir=tmp_path / "enospc", config=CleanConfig(dedupe_exact=True))
    assert exc_info.value.code == "DISK_FULL"
    assert not list(tmp_path.glob(".trainready_clean_*"))

    # Simulated concurrent target appearance before atomic rename
    target_race = tmp_path / "race_out"

    def create_during_audit(*args: object, **kwargs: object) -> object:
        target_race.mkdir(exist_ok=True)
        return orig_audit(*args, **kwargs)  # type: ignore[arg-type]

    from trainready import audit as orig_audit

    monkeypatch.undo()
    monkeypatch.setattr("trainready.cleaning.audit", create_during_audit)
    with pytest.raises(OutputError) as exc_race:
        clean(train_p, out_dir=target_race, config=CleanConfig(dedupe_exact=True))
    assert exc_race.value.code == "OUTPUT_EXISTS"

    # Simulated EEXIST and generic OSError during atomic rename
    monkeypatch.undo()
    monkeypatch.setattr(
        os,
        "rename",
        lambda _s, _d: (_ for _ in ()).throw(OSError(errno.EEXIST, "File exists")),
    )
    with pytest.raises(OutputError) as exc_eexist:
        clean(train_p, out_dir=tmp_path / "eexist_out", config=CleanConfig(dedupe_exact=True))
    assert exc_eexist.value.code == "OUTPUT_EXISTS"

    monkeypatch.setattr(
        os,
        "rename",
        lambda _s, _d: (_ for _ in ()).throw(OSError(errno.EACCES, "Permission denied")),
    )
    with pytest.raises(OutputError) as exc_eacces:
        clean(train_p, out_dir=tmp_path / "eacces_out", config=CleanConfig(dedupe_exact=True))
    assert exc_eacces.value.code == "CLEAN_FAILED"
    monkeypatch.undo()

    # Simulated _file_sha256 OSError -> InputError
    from trainready.cleaning import _file_sha256

    monkeypatch.setattr("builtins.open", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("io")))
    with pytest.raises(InputError) as exc_sha:
        _file_sha256(train_p)
    assert exc_sha.value.code == "INPUT_READ_FAILED"
    monkeypatch.undo()

    # Simulated parent.mkdir OSError -> OutputError
    monkeypatch.setattr(
        Path, "mkdir", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("mkdir fail"))
    )
    with pytest.raises(OutputError) as exc_mkdir:
        clean(
            train_p,
            out_dir=tmp_path / "new_parent" / "out",
            config=CleanConfig(dedupe_exact=True),
        )
    assert exc_mkdir.value.code == "OUTPUT_CREATE_FAILED"
    monkeypatch.undo()

    # Clean config validation error via CLI returns exit 2
    res_bad_clean_cli = runner.invoke(
        app,
        ["clean", str(train_p), "--out-dir", str(tmp_path / "bad_clean_cli")],
    )
    assert res_bad_clean_cli.exit_code == 2


def test_html_report_is_offline_and_escapes_untrusted_strings(
    tmp_path: Path, tok_with_gen_dir: Path
) -> None:
    train_p = tmp_path / "train.jsonl"
    train_p.write_text(
        json.dumps({"prompt": "<script>alert(1)</script>", "completion": "safe"}) + "\n",
        encoding="utf-8",
    )
    rep = audit(
        train_p,
        config=AuditConfig(
            models=(str(tok_with_gen_dir),), max_lengths=(16,), loss_mode="assistant"
        ),
    )
    out_dir = tmp_path / "html_out"
    rep.write(out_dir)
    html_text = (out_dir / "report.html").read_text(encoding="utf-8")
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert "<script>" not in html_text
    assert "No model training performed" in html_text
    assert "Unassessed is not zero" in html_text
    assert "Coverage &amp; Limitations" in html_text
    assert "semantic_supervision_verified=False" in html_text
    assert "Native-Mask Effective Target Retention" in html_text
