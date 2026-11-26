"""Golden schema, schema.json validation, and invariant tests on repository examples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from tests.conftest import build_offline_fast_tokenizer

from trainready import AuditConfig, audit

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _validate_against_json_schema(instance: dict[str, Any], schema: dict[str, Any]) -> None:
    """Validate serialized report structure, required keys, and $defs against report.schema.json."""
    defs = schema.get("$defs", {})

    def _resolve_ref(subschema: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in subschema:
            ref_name = subschema["$ref"].split("/")[-1]
            return defs[ref_name]
        return subschema

    def _check(val: Any, sch: dict[str, Any], path: str) -> None:
        sch = _resolve_ref(sch)
        if "anyOf" in sch:
            errs: list[str] = []
            for branch in sch["anyOf"]:
                try:
                    _check(val, branch, path)
                    return
                except AssertionError as exc:
                    errs.append(str(exc))
            raise AssertionError(f"{path}: failed anyOf ({errs})")

        if "const" in sch:
            assert val == sch["const"], f"{path}: expected const {sch['const']!r}, got {val!r}"
        if "enum" in sch:
            assert val in sch["enum"], f"{path}: {val!r} not in enum {sch['enum']}"

        expected_type = sch.get("type")
        if expected_type == "null":
            assert val is None, f"{path}: expected null, got {type(val).__name__}"
        elif expected_type == "boolean":
            assert isinstance(val, bool), f"{path}: expected bool, got {type(val).__name__}"
        elif expected_type == "integer":
            assert isinstance(val, int) and not isinstance(val, bool), (
                f"{path}: expected int, got {type(val).__name__}"
            )
        elif expected_type == "number":
            assert isinstance(val, (int, float)) and not isinstance(val, bool), (
                f"{path}: expected number, got {type(val).__name__}"
            )
        elif expected_type == "string":
            assert isinstance(val, str), f"{path}: expected str, got {type(val).__name__}"
        elif expected_type == "array":
            assert isinstance(val, list), f"{path}: expected list, got {type(val).__name__}"
            item_sch = sch.get("items")
            if item_sch is not None:
                for idx, item in enumerate(val):
                    _check(item, item_sch, f"{path}[{idx}]")
        elif expected_type == "object":
            assert isinstance(val, dict), f"{path}: expected dict, got {type(val).__name__}"
            for req in sch.get("required", []):
                assert req in val, f"{path}: missing required key {req!r}"
            props = sch.get("properties", {})
            for k, v in val.items():
                if k in props:
                    _check(v, props[k], f"{path}.{k}")
                elif isinstance(sch.get("additionalProperties"), dict):
                    _check(v, sch["additionalProperties"], f"{path}.{k}")

    _check(instance, schema, "$")


def test_examples_golden_audit_invariants(tmp_path: Path) -> None:
    train_p = REPO_ROOT / "examples" / "train.jsonl"
    eval_p = REPO_ROOT / "examples" / "eval.jsonl"
    report = audit(train_p, eval_path=eval_p)

    # Independently verified counts for intentionally flawed examples/train.jsonl & eval.jsonl
    assert report.schema_version == "1.0"
    assert report.profile == "native-sft-v1"
    assert report.status == "not_ready"
    assert report.scope == "dataset_only"
    assert report.config.packing is False
    assert report.config.padding is False
    assert report.config.max_lengths == []
    assert report.training_performed is False
    assert report.semantic_supervision_verified is False
    assert report.assistant_answer_preservation_verified is False
    assert report.near_summary is None

    assert report.coverage.schema == "completed"
    assert report.coverage.exact == "completed"
    assert report.coverage.leakage == "completed"
    assert report.coverage.near == "not_requested"
    assert report.coverage.model == "not_requested"
    assert report.coverage.targets == "not_requested"

    assert report.datasets["train"].rows == 7
    assert report.datasets["train"].valid == 6
    assert report.datasets["train"].invalid == 1
    assert report.datasets["train"].exact_duplicate_rows == 1
    assert report.datasets["train"].repeated_prompt_rows == 1
    assert report.datasets["train"].source_formats == {
        "messages": 3,
        "instruction": 1,
        "prompt_completion": 2,
    }
    assert report.datasets["eval"].rows == 3
    assert report.datasets["eval"].valid == 3
    assert report.datasets["eval"].invalid == 0

    assert report.issues.by_severity == {"ERROR": 2, "WARNING": 2, "INFO": 1}
    assert report.issues.by_code == {
        "INVALID_RECORD": 1,
        "EXACT_DUPLICATE": 1,
        "REPEATED_PROMPT": 1,
        "EXACT_SPLIT_LEAKAGE": 1,
        "PROMPT_SPLIT_LEAKAGE": 1,
    }
    assert report.issues.examples_omitted == 0
    # Priority ordering: ERRORs first, then WARNINGs, then INFO
    assert [i.severity for i in report.issues.examples] == [
        "ERROR",
        "ERROR",
        "WARNING",
        "WARNING",
        "INFO",
    ]
    assert len(report.recommendations) == 5
    assert len(report.limitations) >= 2

    out_dir = tmp_path / "golden_out"
    report.write(out_dir)
    dumped = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    schema = json.loads((REPO_ROOT / "examples" / "report.schema.json").read_text(encoding="utf-8"))
    _validate_against_json_schema(dumped, schema)


def test_golden_model_aware_report_matches_schema_and_exact_metrics(tmp_path: Path) -> None:
    tpl = (
        "{% for m in messages %}"
        "{{ '<|' + m.role + '|>' }}"
        "{% if m.role == 'assistant' %}"
        "{% generation %}{{ m.content }}{% endgeneration %}"
        "{% else %}{{ m.content }}{% endif %}"
        "{{ ' ' }}"
        "{% endfor %}"
    )
    tok_dir = build_offline_fast_tokenizer(tmp_path / "tok", chat_template=tpl, model_max_length=64)
    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    train_p.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "hello world"},
                            {"role": "assistant", "content": "one two three four"},
                        ]
                    }
                ),
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": "question alpha"},
                            {"role": "assistant", "content": "answer beta gamma"},
                        ]
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    eval_p.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "hello one"},
                    {"role": "assistant", "content": "five six"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )

    rep = audit(
        train_p,
        eval_path=eval_p,
        config=AuditConfig(
            models=(str(tok_dir),),
            max_lengths=(16, 32),
            loss_mode="assistant",
            truncation="right",
        ),
    )

    assert rep.scope == "model_aware"
    assert rep.status == "ready"
    assert rep.semantic_supervision_verified is False
    assert rep.assistant_answer_preservation_verified is False
    assert rep.coverage.model == "completed"
    assert rep.coverage.targets == "completed"
    assert rep.models[0].key == "m1"
    assert rep.models[0].source_kind == "local"
    assert rep.models[0].model_id is None
    assert rep.models[0].native_assistant_mask_supported is True
    assert rep.models[0].status == "available"
    assert rep.models[0].failure_code is None
    assert rep.models[0].tokenizer_fingerprint is not None
    assert rep.models[0].template_sha256 is not None
    assert rep.models[0].declared_max_length == 64

    # Deterministic repeated audit must yield identical JSON
    rep2 = audit(
        train_p,
        eval_path=eval_p,
        config=AuditConfig(
            models=(str(tok_dir),),
            max_lengths=(16, 32),
            loss_mode="assistant",
            truncation="right",
        ),
    )
    dumped1 = rep.model_dump(mode="json")
    dumped2 = rep2.model_dump(mode="json")
    assert dumped1 == dumped2

    schema = json.loads((REPO_ROOT / "examples" / "report.schema.json").read_text(encoding="utf-8"))
    _validate_against_json_schema(dumped1, schema)
    assert len(rep.comparison) == 4
    for cell in rep.comparison:
        assert cell.coverage_tokenization == "completed"
        assert cell.coverage_targets == "completed"
        assert cell.supervision_retained_ratio == 1.0
        assert cell.assistant_mask_valid_rows == cell.valid_rows
        assert cell.assistant_mask_unavailable_rows == 0
