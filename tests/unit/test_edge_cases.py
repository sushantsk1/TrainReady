"""Additional edge-case tests for schema totals, priority collector, limits, and terminal."""

from __future__ import annotations

import builtins
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from tests.conftest import build_offline_fast_tokenizer

from trainready import AuditConfig, audit, inspect_sample
from trainready.errors import AuditFailedError, DependencyError, IncompleteAnalysisError
from trainready.io.normalize import make_issue
from trainready.model.adapter import LoadedModelAdapter, parse_model_spec
from trainready.reporting.aggregate import IssueCollector
from trainready.reporting.terminal import print_audit_terminal, print_inspect_terminal
from trainready.types import RowRef


def test_empty_dataset_and_no_valid_rows(tmp_path: Path) -> None:
    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("\n   \n", encoding="utf-8")
    rep_empty = audit(empty_jsonl)
    assert rep_empty.status == "not_ready"
    assert rep_empty.issues.examples[0].code == "EMPTY_DATASET"
    assert rep_empty.issues.examples[0].detail["split"] == "train"

    hdr_csv = tmp_path / "hdr.csv"
    hdr_csv.write_text("prompt,completion\n", encoding="utf-8")
    rep_csv = audit(hdr_csv)
    assert rep_csv.status == "not_ready"
    assert rep_csv.issues.examples[0].code == "EMPTY_DATASET"

    bad_train = tmp_path / "bad_train.jsonl"
    bad_train.write_text("{bad}\n", encoding="utf-8")
    bad_eval = tmp_path / "bad_eval.jsonl"
    bad_eval.write_text('{"prompt":"   ","completion":"ok"}\n', encoding="utf-8")
    rep_bad = audit(bad_train, eval_path=bad_eval)
    codes = {i.code for i in rep_bad.issues.examples}
    assert "NO_VALID_TRAIN_ROWS" in codes
    assert "NO_VALID_EVAL_ROWS" in codes


def test_issue_collector_prioritizes_errors_over_warnings_and_info() -> None:
    collector = IssueCollector(max_issues=3)
    collector.add(
        make_issue(code="REPEATED_PROMPT", check="exact", row=RowRef(split="train", row=1))
    )
    collector.add(
        make_issue(code="EXACT_DUPLICATE", check="exact", row=RowRef(split="train", row=2))
    )
    collector.add(
        make_issue(code="EXACT_DUPLICATE", check="exact", row=RowRef(split="train", row=3))
    )
    collector.add(make_issue(code="INVALID_JSON", check="schema", row=RowRef(split="train", row=4)))
    collector.add(
        make_issue(code="EMPTY_CONTENT", check="schema", row=RowRef(split="train", row=5))
    )

    summary = collector.finalize()
    assert summary.by_severity == {"ERROR": 2, "WARNING": 2, "INFO": 1}
    assert summary.examples_omitted == 2
    # Both ERRORs emitted later must survive ahead of earlier WARNING/INFO
    assert [(e.severity, e.row.row if e.row else None) for e in summary.examples] == [
        ("ERROR", 4),
        ("ERROR", 5),
        ("WARNING", 2),
    ]


def test_raise_for_issues_with_max_issues_zero_and_precedence(
    tmp_path: Path, tok_without_gen_dir: Path
) -> None:
    train_p = tmp_path / "train.jsonl"
    train_p.write_text(
        '{"prompt":"hello","completion":"world"}\n{"prompt":"hello","completion":"world"}\n',
        encoding="utf-8",
    )
    rep_warn = audit(train_p, config=AuditConfig(max_issues=0))
    assert rep_warn.issues.examples == []
    assert rep_warn.issues.examples_omitted == 1
    assert rep_warn.status == "review"
    rep_warn.raise_for_issues(fail_on="error")  # does not raise
    with pytest.raises(AuditFailedError):
        rep_warn.raise_for_issues(fail_on="warning")

    # Incomplete takes precedence over AuditFailedError
    err_train = tmp_path / "err.jsonl"
    err_train.write_text('{"prompt":"hello","completion":"world"}\n{bad}\n', encoding="utf-8")
    rep_both = audit(
        err_train,
        config=AuditConfig(models=(str(tok_without_gen_dir),), loss_mode="assistant"),
    )
    assert rep_both.status == "not_ready"
    with pytest.raises(IncompleteAnalysisError):
        rep_both.raise_for_issues(fail_on="error")


def test_empty_native_target_and_tokenization_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Template renders assistant content OUTSIDE {% generation %}, so valid mask is all zeros
    zero_mask_tpl = (
        "{% generation %}{% endgeneration %}{% for m in messages %}{{ m.content }}{% endfor %}"
    )
    tok_dir = build_offline_fast_tokenizer(tmp_path / "tok_zero", chat_template=zero_mask_tpl)
    train_p = tmp_path / "train.jsonl"
    train_p.write_text('{"prompt":"hello","completion":"world"}\n', encoding="utf-8")

    rep_zero = audit(
        train_p,
        config=AuditConfig(models=(str(tok_dir),), max_lengths=(16,), loss_mode="assistant"),
    )
    assert rep_zero.status == "not_ready"
    assert any(i.code == "EMPTY_NATIVE_TARGET" for i in rep_zero.issues.examples)

    # Tokenization limit > 131,072
    adapter = LoadedModelAdapter.from_spec(
        model_key="m1",
        spec=parse_model_spec(str(tok_dir)),
        allow_download=False,
    )

    def huge_apply(*args: object, **kwargs: object) -> dict[str, Any]:
        return {"input_ids": [1] * 131_073}

    monkeypatch.setattr(adapter._tokenizer, "apply_chat_template", huge_apply)
    res = adapter.tokenize_messages(
        [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}],
        loss_mode="all",
    )
    assert res.status == "tokenization_limit"


def test_cli_clean_and_inspect_incompatible_config_and_terminal(
    tmp_path: Path, tok_with_gen_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train_p = tmp_path / "train.jsonl"
    train_p.write_text('{"prompt":"hello","completion":"world"}\n', encoding="utf-8")

    cfg_near = tmp_path / "near.toml"
    cfg_near.write_text(
        f'[audit]\nmodels = ["{tok_with_gen_dir.as_posix()}"]\nmax_lengths = [16]\nnear = true\n',
        encoding="utf-8",
    )
    res_insp = subprocess.run(
        [
            sys.executable,
            "-m",
            "trainready",
            "inspect",
            str(train_p),
            "--row",
            "1",
            "--config",
            str(cfg_near),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_insp.returncode == 2

    res_clean_bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "trainready",
            "clean",
            str(train_p),
            "--out-dir",
            str(tmp_path / "out_bad"),
            "--dedupe-exact",
            "--config",
            str(cfg_near),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_clean_bad.returncode == 2

    res_clean_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "trainready",
            "clean",
            str(train_p),
            "--out-dir",
            str(tmp_path / "out_ok"),
            "--dedupe-exact",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_clean_ok.returncode == 0
    assert json.loads(res_clean_ok.stdout)["post_audit_status"] == "ready"

    # Terminal printing smoke (including literal [role] and Rich-like brackets preserved)
    msg_train_p = tmp_path / "msg_train.jsonl"
    msg_train_p.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "Use [bold]literal[/bold] tags."},
                    {"role": "user", "content": "hello [red]world[/red]"},
                    {"role": "assistant", "content": "ok"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    rep = audit(
        msg_train_p,
        config=AuditConfig(
            models=(str(tok_with_gen_dir),), max_lengths=(16,), loss_mode="assistant"
        ),
    )
    print_audit_terminal(rep, out_dir=tmp_path / "dummy_out")
    insp = inspect_sample(
        msg_train_p,
        row=1,
        config=AuditConfig(
            models=(str(tok_with_gen_dir),), max_lengths=(16,), loss_mode="assistant"
        ),
        show_text=True,
    )
    print_inspect_terminal(insp)
    captured = capsys.readouterr()
    assert "TrainReady" in captured.out
    assert "No model training performed" in captured.out
    assert "Unassessed is not zero" in captured.out
    assert "Limitations:" in captured.out
    assert "Row train:1" in captured.out
    assert "[system]: Use [bold]literal[/bold] tags." in captured.out
    assert "[user]: hello [red]world[/red]" in captured.out
    assert "[assistant]: ok" in captured.out


def test_missing_optional_dependencies_raise_dependency_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    train_p = tmp_path / "train.jsonl"
    train_p.write_text('{"prompt":"hello","completion":"world"}\n', encoding="utf-8")

    real_import = builtins.__import__

    def block_optional(name: str, *args: Any, **kwargs: Any) -> Any:
        if name in {"datasketch", "transformers"}:
            raise ImportError(f"blocked {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_optional)
    with pytest.raises(DependencyError):
        audit(train_p, config=AuditConfig(near=True))
    with pytest.raises(DependencyError):
        audit(train_p, config=AuditConfig(models=("org/repo",)))


def test_row_ref_model() -> None:
    r = RowRef(split="train", row=1, line=2)
    assert r.split == "train" and r.row == 1 and r.line == 2
