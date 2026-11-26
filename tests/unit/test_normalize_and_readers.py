"""Unit tests for record normalization, precedence, and streaming readers."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from trainready.errors import InputError
from trainready.io.normalize import normalize_record
from trainready.io.readers import (
    StreamState,
    TotalRecordCounter,
    stream_dataset,
    validate_input_paths,
)
from trainready.types import RowRef


def _ref(row: int = 1) -> RowRef:
    return RowRef(split="train", row=row, line=row)


def test_normalize_shapes_and_whitespace_preservation() -> None:
    rec1, iss1 = normalize_record(
        {
            "messages": [
                {"role": "system", "content": " Be concise. "},
                {"role": "user", "content": "Hello\u00a0world"},
                {"role": "assistant", "content": "Hi!"},
            ]
        },
        _ref(1),
    )
    assert rec1 is not None
    assert iss1 == []
    assert rec1.messages[0] == ("system", " Be concise. ")
    assert rec1.messages[1] == ("user", "Hello\u00a0world")

    rec2, iss2 = normalize_record(
        {"instruction": "Translate", "input": "Good morning", "output": "Bonjour", "meta": 1},
        _ref(2),
    )
    assert rec2 is not None
    assert rec2.messages == (("user", "Translate\n\nGood morning"), ("assistant", "Bonjour"))
    assert rec2.has_extra_fields is True
    assert len(iss2) == 1 and iss2[0].code == "EXTRA_FIELDS_IGNORED"

    rec3, iss3 = normalize_record(
        {"instruction": "Say hi", "input": "   ", "output": "Hi"},
        _ref(3),
    )
    assert rec3 is not None
    assert rec3.messages == (("user", "Say hi"), ("assistant", "Hi"))
    assert iss3 == []

    rec4, iss4 = normalize_record({"prompt": "2+2", "completion": "4"}, _ref(4))
    assert rec4 is not None
    assert rec4.messages == (("user", "2+2"), ("assistant", "4"))
    assert iss4 == []


def test_normalize_error_precedence() -> None:
    # Size limit beats role error and empty content
    rec, iss = normalize_record(
        {"messages": [{"role": "tool", "content": "x" * 70_000}]},
        _ref(),
    )
    assert rec is None and iss[0].code == "ROW_LIMIT_EXCEEDED"

    # Shape error beats role error
    rec, iss = normalize_record(
        {"messages": [{"role": "tool", "content": "ok", "name": "fn"}]},
        _ref(),
    )
    assert rec is None and iss[0].code == "INVALID_RECORD"

    # Role error beats empty content
    rec, iss = normalize_record(
        {"messages": [{"role": "assistant", "content": "   "}]},
        _ref(),
    )
    assert rec is None and iss[0].code == "INVALID_ROLE_SEQUENCE"

    # Empty content
    rec, iss = normalize_record(
        {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "\t\n"}]},
        _ref(),
    )
    assert rec is None and iss[0].code == "EMPTY_CONTENT"

    # Null / numeric coercion rejected
    rec, iss = normalize_record(
        {"instruction": "hi", "input": None, "output": "ok"},
        _ref(),
    )
    assert rec is None and iss[0].code == "INVALID_RECORD"

    # Ambiguous discriminator rejected
    rec, iss = normalize_record(
        {"instruction": "a", "output": "b", "prompt": "c", "completion": "d"},
        _ref(),
    )
    assert rec is None and iss[0].code == "INVALID_RECORD"


def test_jsonl_streaming_edge_cases(tmp_path: Path) -> None:
    p = tmp_path / "train.jsonl"
    oversized_payload = json.dumps({"prompt": "a" * (1024 * 1024 + 50), "completion": "b"}).encode(
        "utf-8"
    )
    raw_bytes = (
        b"\xef\xbb\xbf"
        + b"\n   \n"
        + b'{"prompt":"q1","completion":"a1"}\n'
        + b'{"prompt":"q1","prompt":"q2","completion":"a2"}\n'
        + b"\xff\xfe\n"
        + oversized_payload
        + b"\n"
        + b'{"prompt":"q3","completion":"a3"}\n'
    )
    p.write_bytes(raw_bytes)

    state = StreamState()
    outcomes = list(stream_dataset(p, "train", state, TotalRecordCounter()))
    assert state.blank_lines == 2
    assert state.logical_rows == 5
    assert state.valid_rows == 2
    assert state.invalid_rows == 3
    assert outcomes[0].record is not None
    assert outcomes[0].ref.row == 1 and outcomes[0].ref.line == 3
    assert outcomes[1].issues[0].code == "INVALID_JSON"
    assert outcomes[2].issues[0].code == "INVALID_RECORD"
    assert outcomes[3].issues[0].code == "ROW_LIMIT_EXCEEDED"
    assert outcomes[4].record is not None and outcomes[4].ref.row == 5


def test_json_array_streaming_surrogates_dups_and_nesting(tmp_path: Path) -> None:
    p = tmp_path / "train.json"
    deep = {"a": 1}
    cur = deep
    for _ in range(70):
        nxt: dict[str, object] = {}
        cur["k"] = nxt  # type: ignore[assignment]
        cur = nxt

    content = (
        '\ufeff[{"prompt":"ok","completion":"yes"},'
        '{"prompt":"dup","prompt":"dup2","completion":"no"},'
        '{"prompt":"surr\\ud800","completion":"no"},'
        + json.dumps({"prompt": "deep", "completion": "no", "extra": deep})
        + "]"
    )
    p.write_bytes(content.encode("utf-8"))

    state = StreamState()
    outcomes = list(stream_dataset(p, "train", state, TotalRecordCounter()))
    assert state.logical_rows == 4
    assert outcomes[0].record is not None
    assert outcomes[1].issues[0].code == "INVALID_JSON"
    assert outcomes[2].issues[0].code == "INVALID_RECORD"
    assert outcomes[3].issues[0].code == "ROW_LIMIT_EXCEEDED"

    # Non-array container must raise operational InputError
    bad = tmp_path / "obj.json"
    bad.write_text('{"a": 1}', encoding="utf-8")
    with pytest.raises(InputError):
        list(stream_dataset(bad, "train", StreamState(), TotalRecordCounter()))


def test_csv_streaming_multiline_messages_and_errors(tmp_path: Path) -> None:
    p = tmp_path / "train.csv"
    p.write_bytes(b'instruction,input,output\n"line1\nline2","","ok"\n"bad_row","only_two"\n')
    state = StreamState()
    outcomes = list(stream_dataset(p, "train", state, TotalRecordCounter()))
    assert state.logical_rows == 2
    assert outcomes[0].record is not None
    assert outcomes[0].record.messages == (("user", "line1\nline2"), ("assistant", "ok"))
    assert outcomes[1].issues[0].code == "INVALID_RECORD"

    # CSV messages column
    mp = tmp_path / "msgs.csv"
    mp.write_text(
        'messages\n"[{""role"":""user"",""content"":""hi""},{""role"":""assistant"",""content"":""yo""}]"\n"{bad}"\n',
        encoding="utf-8",
    )
    m_out = list(stream_dataset(mp, "train", StreamState(), TotalRecordCounter()))
    assert m_out[0].record is not None
    assert m_out[1].issues[0].code == "INVALID_JSON"

    # Duplicate header rejected
    dh = tmp_path / "dup_hdr.csv"
    dh.write_text("a,a\n1,2\n", encoding="utf-8")
    with pytest.raises(InputError):
        list(stream_dataset(dh, "train", StreamState(), TotalRecordCounter()))


def test_parquet_streaming_mixed_and_unsupported(tmp_path: Path) -> None:
    p = tmp_path / "train.parquet"
    table = pa.table(
        {
            "instruction": pa.array(["Translate", None], type=pa.string()),
            "input": pa.array([None, None], type=pa.string()),
            "output": pa.array(["Bonjour", None], type=pa.string()),
            "prompt": pa.array([None, "2+2"], type=pa.string()),
            "completion": pa.array([None, "4"], type=pa.string()),
        }
    )
    pq.write_table(table, p)
    state = StreamState()
    outcomes = list(stream_dataset(p, "train", state, TotalRecordCounter()))
    assert state.valid_rows == 2
    assert outcomes[0].record is not None and outcomes[0].record.source_format == "instruction"
    assert (
        outcomes[1].record is not None and outcomes[1].record.source_format == "prompt_completion"
    )

    bad_pq = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"blob": pa.array([b"abc"], type=pa.binary())}), bad_pq)
    with pytest.raises(InputError):
        list(stream_dataset(bad_pq, "train", StreamState(), TotalRecordCounter()))


def test_validate_input_paths_samefile_and_extension(tmp_path: Path) -> None:
    f = tmp_path / "data.jsonl"
    f.write_text('{"prompt":"a","completion":"b"}\n', encoding="utf-8")
    with pytest.raises(InputError):
        validate_input_paths(f, f)

    bad_ext = tmp_path / "data.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    with pytest.raises(InputError):
        validate_input_paths(bad_ext)


def test_normalize_additional_validation_branches() -> None:
    # Non-object root
    rec, iss = normalize_record(["not", "a", "dict"], _ref())
    assert rec is None and iss[0].code == "INVALID_RECORD"

    # Non-finite float
    rec, iss = normalize_record({"prompt": "a", "completion": "b", "x": float("nan")}, _ref())
    assert rec is None and iss[0].code == "INVALID_JSON"

    # Surrogate in key
    rec, iss = normalize_record({"prompt\ud800": "a", "completion": "b"}, _ref())
    assert rec is None and iss[0].code == "INVALID_RECORD"

    # Too many messages (>128)
    long_msgs = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "hi"} for i in range(130)
    ]
    rec, iss = normalize_record({"messages": long_msgs}, _ref())
    assert rec is None and iss[0].code == "ROW_LIMIT_EXCEEDED"

    # Non-dict message item & wrong message keys & non-str message content
    rec, iss = normalize_record({"messages": ["bad"]}, _ref())
    assert rec is None and iss[0].code == "INVALID_RECORD"
    rec, iss = normalize_record({"messages": [{"role": "user"}]}, _ref())
    assert rec is None and iss[0].code == "INVALID_RECORD"
    rec, iss = normalize_record({"messages": [{"role": "user", "content": 123}]}, _ref())
    assert rec is None and iss[0].code == "INVALID_RECORD"

    # Unexpected role order (user -> user) & empty instruction/output/prompt/completion
    rec, iss = normalize_record(
        {
            "messages": [
                {"role": "user", "content": "a"},
                {"role": "user", "content": "b"},
            ]
        },
        _ref(),
    )
    assert rec is None and iss[0].code == "INVALID_ROLE_SEQUENCE"

    for payload in (
        {"instruction": "   ", "output": "ok"},
        {"instruction": "ok", "output": "   "},
        {"prompt": "ok", "completion": "   "},
        {"prompt": "   ", "completion": "ok"},
    ):
        rec, iss = normalize_record(payload, _ref())
        assert rec is None and iss[0].code == "EMPTY_CONTENT"

    # Missing instruction/output or prompt/completion pairs & non-str field types
    for payload in (
        {"instruction": "only"},
        {"prompt": "only"},
        {"instruction": 1, "output": "ok"},
        {"prompt": "ok", "completion": 2},
    ):
        rec, iss = normalize_record(payload, _ref())
        assert rec is None and iss[0].code == "INVALID_RECORD"


def test_readers_json_array_csv_parquet_and_counter_limits(tmp_path: Path) -> None:
    # TotalRecordCounter exceeded
    counter = TotalRecordCounter(limit=1)
    counter.increment()
    with pytest.raises(InputError):
        counter.increment()

    # Malformed JSON array containers (empty, truncated, trailing garbage, scalar element)
    for name, body in (
        ("empty.json", ""),
        ("trunc.json", '[{"prompt":"a","completion":"b"}'),
        ("trail.json", '[{"prompt":"a","completion":"b"}] garbage'),
    ):
        fp = tmp_path / name
        fp.write_text(body, encoding="utf-8")
        with pytest.raises(InputError):
            list(stream_dataset(fp, "train", StreamState(), TotalRecordCounter()))

    # JSON array with oversized element (>1 MiB) and non-object element
    big_el = tmp_path / "big.json"
    big_el.write_text(
        json.dumps([{"prompt": "x" * (1024 * 1024 + 100), "completion": "y"}, 42]),
        encoding="utf-8",
    )
    out_big = list(stream_dataset(big_el, "train", StreamState(), TotalRecordCounter()))
    assert out_big[0].issues[0].code == "ROW_LIMIT_EXCEEDED"
    assert out_big[1].issues[0].code == "INVALID_RECORD"

    # JSON array with oversized top-level scalar (>1 MiB) followed by scalar and valid object
    big_scalar = tmp_path / "big_scalar.json"
    big_scalar.write_text(
        json.dumps(["z" * (1024 * 1024 + 100), "second", {"prompt": "ok", "completion": "yes"}]),
        encoding="utf-8",
    )
    scalar_state = StreamState()
    out_scalar = list(stream_dataset(big_scalar, "train", scalar_state, TotalRecordCounter()))
    assert scalar_state.logical_rows == 3
    assert scalar_state.valid_rows == 1
    assert scalar_state.invalid_rows == 2
    assert out_scalar[0].issues[0].code == "ROW_LIMIT_EXCEEDED"
    assert out_scalar[1].issues[0].code == "INVALID_RECORD"
    assert out_scalar[2].record is not None

    # CSV too wide (>256 cols), empty header name, invalid UTF-8, oversized row
    wide_csv = tmp_path / "wide.csv"
    wide_csv.write_text(",".join(f"c{i}" for i in range(260)) + "\n", encoding="utf-8")
    with pytest.raises(InputError):
        list(stream_dataset(wide_csv, "train", StreamState(), TotalRecordCounter()))

    empty_hdr = tmp_path / "empty_hdr.csv"
    empty_hdr.write_text("prompt,\na,b\n", encoding="utf-8")
    with pytest.raises(InputError):
        list(stream_dataset(empty_hdr, "train", StreamState(), TotalRecordCounter()))

    bad_utf8_csv = tmp_path / "bad_utf8.csv"
    bad_utf8_csv.write_bytes(b"prompt,completion\n\xff\xfe,ok\n")
    with pytest.raises(InputError):
        list(stream_dataset(bad_utf8_csv, "train", StreamState(), TotalRecordCounter()))

    big_csv = tmp_path / "big.csv"
    big_csv.write_text(
        f'prompt,completion\n"{"a" * (1024 * 1024 + 50)}","ok"\n',
        encoding="utf-8",
    )
    out_csv_big = list(stream_dataset(big_csv, "train", StreamState(), TotalRecordCounter()))
    assert out_csv_big[0].issues[0].code == "ROW_LIMIT_EXCEEDED"

    # Parquet list-of-struct messages support + invalid container
    pq_msgs = tmp_path / "msgs.parquet"
    tbl = pa.table(
        {
            "messages": pa.array(
                [[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]],
                type=pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())])),
            )
        }
    )
    pq.write_table(tbl, pq_msgs)
    out_pq = list(stream_dataset(pq_msgs, "train", StreamState(), TotalRecordCounter()))
    assert len(out_pq) == 1 and out_pq[0].record is not None

    bad_pq_file = tmp_path / "corrupt.parquet"
    bad_pq_file.write_bytes(b"not a parquet file")
    with pytest.raises(InputError):
        list(stream_dataset(bad_pq_file, "train", StreamState(), TotalRecordCounter()))


def test_json_report_compact_and_error_helpers(tmp_path: Path) -> None:
    from trainready import AuditConfig, audit, inspect_sample
    from trainready.reporting.json_report import (
        render_audit_json,
        render_error_json,
        render_inspect_json,
    )
    from trainready.types import ModelMetadata

    train_p = tmp_path / "t.jsonl"
    train_p.write_text('{"prompt":"hello","completion":"world"}\n', encoding="utf-8")
    rep = audit(train_p)
    compact = render_audit_json(rep, pretty=False)
    assert "\n" not in compact
    assert json.loads(compact)["status"] == "ready"

    err_json = render_error_json("ERR_CODE", "safe msg")
    assert json.loads(err_json) == {
        "schema_version": "1.0",
        "error": {"code": "ERR_CODE", "message": "safe msg"},
    }
    _ = ModelMetadata(key="m1", source_kind="local", status="available")
    # Ensure render_inspect_json works cleanly too
    from tests.conftest import build_offline_fast_tokenizer

    tok = build_offline_fast_tokenizer(
        tmp_path / "tok", chat_template="{% for m in messages %}{{ m.content }}{% endfor %}"
    )
    insp = inspect_sample(
        train_p, row=1, config=AuditConfig(models=(str(tok),), max_lengths=(16,), loss_mode="all")
    )
    assert json.loads(render_inspect_json(insp, pretty=False))["valid"] is True
