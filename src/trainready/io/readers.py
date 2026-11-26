"""Streaming dataset readers for JSONL, JSON arrays, CSV, and optional Parquet."""

from __future__ import annotations

import csv
import io
import os
import stat
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, cast

import ijson.backends.python as ijson_py
from ijson.common import JSONError as IjsonJSONError

from trainready.config import (
    MAX_CSV_COLUMNS,
    MAX_FILE_BYTES,
    MAX_JSON_NESTING,
    MAX_PARQUET_ROW_GROUP_BYTES,
    MAX_RECORD_BYTES,
    MAX_TOTAL_RECORDS,
    PARQUET_BATCH_SIZE,
)
from trainready.errors import DependencyError, InputError
from trainready.io.normalize import (
    has_unpaired_surrogate,
    make_issue,
    normalize_record,
    strict_json_loads,
)
from trainready.types import CanonicalRecord, Issue, RowRef, SplitName

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".jsonl", ".json", ".csv", ".parquet"})
_UTF8_BOM = b"\xef\xbb\xbf"
_CSV_LIMIT_LOCK = threading.Lock()


@dataclass(slots=True)
class ReadOutcome:
    """Single logical record outcome emitted by a streaming reader."""

    ref: RowRef
    record: CanonicalRecord | None
    issues: list[Issue]


@dataclass(slots=True)
class StreamState:
    """Mutable counters updated while streaming a split."""

    logical_rows: int = 0
    valid_rows: int = 0
    invalid_rows: int = 0
    blank_lines: int = 0


class TotalRecordCounter:
    """Shared counter enforcing MAX_TOTAL_RECORDS across train and eval splits."""

    def __init__(self, limit: int = MAX_TOTAL_RECORDS) -> None:
        self.limit = limit
        self.count = 0

    def increment(self) -> None:
        self.count += 1
        if self.count > self.limit:
            raise InputError(
                "RECORD_LIMIT_EXCEEDED",
                f"Total record count across splits exceeds limit of {self.limit}.",
            )


class _BoundedBinaryStream(io.RawIOBase):
    """Binary stream wrapper enforcing MAX_FILE_BYTES and stripping optional UTF-8 BOM."""

    def __init__(self, raw_fh: io.BufferedReader, max_bytes: int = MAX_FILE_BYTES) -> None:
        super().__init__()
        self._fh = raw_fh
        self._max_bytes = max_bytes
        self.bytes_read = 0
        self._bom_checked = False
        self._pending = b""

    def readable(self) -> bool:
        return True

    def _consume_from_underlying(self, size: int) -> bytes:
        chunk = self._fh.read(size)
        if chunk:
            self.bytes_read += len(chunk)
            if self.bytes_read > self._max_bytes:
                raise InputError(
                    "INPUT_LIMIT_EXCEEDED",
                    f"Input file exceeds maximum size of {self._max_bytes} bytes.",
                )
        return chunk

    def read(self, size: int = -1) -> bytes:
        if not self._bom_checked:
            self._bom_checked = True
            head = self._consume_from_underlying(3)
            if head != _UTF8_BOM:
                self._pending = head

        if size == 0:
            return b""
        if size < 0:
            rest = self._consume_from_underlying(self._max_bytes - self.bytes_read + 1)
            out = self._pending + rest
            self._pending = b""
            return out

        out_parts: list[bytes] = []
        if self._pending:
            take = self._pending[:size]
            self._pending = self._pending[size:]
            out_parts.append(take)
            size -= len(take)
        if size > 0:
            more = self._consume_from_underlying(size)
            if more:
                out_parts.append(more)
        return b"".join(out_parts)

    def readinto(self, buffer: Any) -> int:
        data = self.read(len(buffer))
        n = len(data)
        buffer[:n] = data
        return n


def validate_input_file(path: Path) -> Path:
    """Validate that path is an existing regular file with supported extension and size."""
    try:
        st = path.stat()
    except OSError as exc:
        raise InputError(
            "INPUT_NOT_FOUND", "Input file does not exist or cannot be accessed."
        ) from exc

    if not stat.S_ISREG(st.st_mode):
        raise InputError("INPUT_NOT_REGULAR_FILE", "Input path must resolve to a regular file.")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise InputError(
            "UNSUPPORTED_FORMAT",
            f"Unsupported dataset file extension '{ext}'. Allowed: .jsonl, .json, .csv, .parquet.",
        )

    if st.st_size > MAX_FILE_BYTES:
        raise InputError(
            "INPUT_LIMIT_EXCEEDED",
            f"Input file exceeds maximum size of {MAX_FILE_BYTES} bytes.",
        )

    if ext == ".parquet":
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError as exc:
            raise DependencyError(
                "MISSING_PARQUET_DEPENDENCY",
                "Parquet inputs require optional dependency 'pyarrow'. "
                "Install with: pip install 'trainready[parquet]'",
            ) from exc

    return path


def validate_input_paths(
    train_path: str | Path,
    eval_path: str | Path | None = None,
) -> tuple[Path, Path | None]:
    """Validate train and optional eval input paths."""
    train = validate_input_file(Path(train_path))
    eval_p: Path | None = None
    if eval_path is not None:
        eval_p = validate_input_file(Path(eval_path))
        try:
            if os.path.samefile(train, eval_p):
                raise InputError(
                    "SAME_TRAIN_AND_EVAL", "Train and eval paths must be different files."
                )
        except OSError as exc:
            raise InputError("INPUT_NOT_FOUND", "Unable to compare train and eval files.") from exc
    return train, eval_p


def _stream_jsonl(
    path: Path,
    split: SplitName,
    state: StreamState,
    counter: TotalRecordCounter,
) -> Iterator[ReadOutcome]:
    total_bytes = 0
    physical_line = 0
    try:
        with open(path, "rb") as raw_fh:
            first_three = raw_fh.read(3)
            if first_three == _UTF8_BOM:
                total_bytes = 3
            else:
                raw_fh.seek(0)
                total_bytes = 0

            while True:
                line = raw_fh.readline(MAX_RECORD_BYTES + 1)

                if not line:
                    break

                total_bytes += len(line)
                if total_bytes > MAX_FILE_BYTES:
                    raise InputError("INPUT_LIMIT_EXCEEDED", "Input file exceeds 256 MiB limit.")

                physical_line += 1
                oversized = len(line) > MAX_RECORD_BYTES and not line.endswith(b"\n")

                if oversized:
                    # Drain until newline or EOF in bounded 64 KiB chunks
                    while True:
                        drain = raw_fh.readline(65_536)
                        if not drain:
                            break
                        total_bytes += len(drain)
                        if total_bytes > MAX_FILE_BYTES:
                            raise InputError(
                                "INPUT_LIMIT_EXCEEDED", "Input file exceeds 256 MiB limit."
                            )
                        if drain.endswith(b"\n"):
                            break
                    counter.increment()
                    state.logical_rows += 1
                    state.invalid_rows += 1
                    ref = RowRef(split=split, row=state.logical_rows, line=physical_line)
                    yield ReadOutcome(
                        ref=ref,
                        record=None,
                        issues=[
                            make_issue(
                                code="ROW_LIMIT_EXCEEDED",
                                check="schema",
                                row=ref,
                                detail={"limit": "record_bytes"},
                            )
                        ],
                    )
                    continue

                stripped = line.rstrip(b"\r\n")
                if stripped.strip(b" \t") == b"":
                    state.blank_lines += 1
                    continue

                counter.increment()
                state.logical_rows += 1
                ref = RowRef(split=split, row=state.logical_rows, line=physical_line)

                if len(stripped) > MAX_RECORD_BYTES:
                    state.invalid_rows += 1
                    yield ReadOutcome(
                        ref=ref,
                        record=None,
                        issues=[
                            make_issue(
                                code="ROW_LIMIT_EXCEEDED",
                                check="schema",
                                row=ref,
                                detail={"limit": "record_bytes"},
                            )
                        ],
                    )
                    continue

                try:
                    text = stripped.decode("utf-8", errors="strict")
                except UnicodeDecodeError:
                    state.invalid_rows += 1
                    yield ReadOutcome(
                        ref=ref,
                        record=None,
                        issues=[
                            make_issue(
                                code="INVALID_RECORD",
                                check="schema",
                                row=ref,
                                detail={"reason": "invalid_utf8"},
                            )
                        ],
                    )
                    continue

                try:
                    parsed = strict_json_loads(text)
                except RecursionError:
                    state.invalid_rows += 1
                    yield ReadOutcome(
                        ref=ref,
                        record=None,
                        issues=[
                            make_issue(
                                code="ROW_LIMIT_EXCEEDED",
                                check="schema",
                                row=ref,
                                detail={"limit": "json_nesting"},
                            )
                        ],
                    )
                    continue
                except ValueError:
                    state.invalid_rows += 1
                    yield ReadOutcome(
                        ref=ref,
                        record=None,
                        issues=[
                            make_issue(
                                code="INVALID_JSON",
                                check="schema",
                                row=ref,
                                detail={"reason": "malformed_json"},
                            )
                        ],
                    )
                    continue

                record, issues = normalize_record(parsed, ref, raw_byte_len=len(stripped))
                if record is None:
                    state.invalid_rows += 1
                else:
                    state.valid_rows += 1
                yield ReadOutcome(ref=ref, record=record, issues=issues)
    except InputError:
        raise
    except OSError as exc:
        raise InputError("INPUT_READ_FAILED", "Failed to read JSONL input file.") from exc


def _estimate_scalar_bytes(event: str, value: Any) -> int:
    if event == "string":
        return len(str(value).encode("utf-8", errors="surrogatepass")) + 2
    if event in {"number", "boolean", "null"}:
        return 8
    return 2


def _stream_json_array(
    path: Path,
    split: SplitName,
    state: StreamState,
    counter: TotalRecordCounter,
) -> Iterator[ReadOutcome]:
    try:
        with open(path, "rb") as raw_fh:
            bounded = _BoundedBinaryStream(raw_fh, MAX_FILE_BYTES)
            events = ijson_py.basic_parse(bounded)

            try:
                first_event, _ = next(events)
            except StopIteration as exc:
                raise InputError(
                    "INVALID_JSON_CONTAINER", "JSON file is empty; expected a JSON array."
                ) from exc
            except InputError:
                raise
            except (IjsonJSONError, UnicodeDecodeError, ValueError) as exc:
                raise InputError(
                    "INVALID_JSON_CONTAINER", "JSON file is not a valid UTF-8 JSON array."
                ) from exc

            if first_event != "start_array":
                raise InputError(
                    "INVALID_JSON_CONTAINER", "JSON root value must be a top-level array."
                )

            while True:
                try:
                    ev, val = next(events)
                except StopIteration as exc:
                    raise InputError(
                        "INVALID_JSON_CONTAINER", "Unexpected end of JSON array."
                    ) from exc
                except InputError:
                    raise
                except (IjsonJSONError, UnicodeDecodeError, ValueError) as exc:
                    raise InputError(
                        "INVALID_JSON_CONTAINER", "Malformed JSON array container."
                    ) from exc

                if ev == "end_array":
                    # Drain to ensure no trailing garbage after closing ']'
                    try:
                        for _ in events:
                            pass
                    except InputError:
                        raise
                    except (IjsonJSONError, UnicodeDecodeError, ValueError) as exc:
                        raise InputError(
                            "INVALID_JSON_CONTAINER", "Trailing invalid data after JSON array."
                        ) from exc
                    break

                counter.increment()
                state.logical_rows += 1
                ref = RowRef(split=split, row=state.logical_rows, line=None)

                # Consume one top-level element with bounded stack & size tracking
                has_dup_key = False
                over_limit = False
                has_surrogate = False
                est_bytes = 0
                depth = 0
                stack: list[tuple[str, Any, set[str] | None, str | None]] = []
                root_value: Any = None
                finished_element = False

                def _attach(
                    container_stack: list[tuple[str, Any, set[str] | None, str | None]], item: Any
                ) -> None:
                    nonlocal root_value
                    if not container_stack:
                        root_value = item
                        return
                    kind, parent, keys_set, pending_key = container_stack[-1]
                    if kind == "list":
                        parent.append(item)
                    else:
                        assert pending_key is not None
                        parent[pending_key] = item
                        container_stack[-1] = (kind, parent, keys_set, None)

                cur_ev, cur_val = ev, val
                while not finished_element:
                    if over_limit:
                        # Drain events without allocating until depth returns to 0
                        if cur_ev in {"start_map", "start_array"}:
                            depth += 1
                        elif cur_ev in {"end_map", "end_array"}:
                            depth -= 1
                            if depth == 0:
                                finished_element = True
                                break
                    else:
                        if cur_ev == "start_map":
                            depth += 1
                            est_bytes += 2
                            if depth > MAX_JSON_NESTING or est_bytes > MAX_RECORD_BYTES:
                                over_limit = True
                                stack.clear()
                                root_value = None
                            else:
                                stack.append(("dict", {}, set(), None))
                        elif cur_ev == "start_array":
                            depth += 1
                            est_bytes += 2
                            if depth > MAX_JSON_NESTING or est_bytes > MAX_RECORD_BYTES:
                                over_limit = True
                                stack.clear()
                                root_value = None
                            else:
                                stack.append(("list", [], None, None))
                        elif cur_ev == "map_key":
                            assert isinstance(cur_val, str)
                            if has_unpaired_surrogate(cur_val):
                                has_surrogate = True
                            est_bytes += len(cur_val.encode("utf-8", errors="surrogatepass")) + 4
                            if est_bytes > MAX_RECORD_BYTES:
                                over_limit = True
                                stack.clear()
                                root_value = None
                            else:
                                kind, parent, keys_set, _ = stack[-1]
                                assert keys_set is not None
                                if cur_val in keys_set:
                                    has_dup_key = True
                                else:
                                    keys_set.add(cur_val)
                                stack[-1] = (kind, parent, keys_set, cur_val)
                        elif cur_ev == "end_map":
                            depth -= 1
                            _, finished_obj, _, _ = stack.pop()
                            _attach(stack, finished_obj)
                            if depth == 0:
                                finished_element = True
                                break
                        elif cur_ev == "end_array":
                            depth -= 1
                            _, finished_list, _, _ = stack.pop()
                            _attach(stack, finished_list)
                            if depth == 0:
                                finished_element = True
                                break
                        else:
                            # Scalar value
                            if (
                                cur_ev == "string"
                                and isinstance(cur_val, str)
                                and has_unpaired_surrogate(cur_val)
                            ):
                                has_surrogate = True
                            est_bytes += _estimate_scalar_bytes(cur_ev, cur_val)
                            if est_bytes > MAX_RECORD_BYTES:
                                over_limit = True
                                stack.clear()
                                root_value = None
                                if depth == 0:
                                    finished_element = True
                                    break
                            else:
                                _attach(stack, cur_val)
                                if depth == 0:
                                    finished_element = True
                                    break

                    try:
                        cur_ev, cur_val = next(events)
                    except StopIteration as exc:
                        raise InputError(
                            "INVALID_JSON_CONTAINER", "Unexpected end of JSON array."
                        ) from exc
                    except InputError:
                        raise
                    except (IjsonJSONError, UnicodeDecodeError, ValueError) as exc:
                        raise InputError(
                            "INVALID_JSON_CONTAINER", "Malformed JSON array container."
                        ) from exc

                # Precedence: parse (dup key) > size/encoding > normalize
                if has_dup_key:
                    state.invalid_rows += 1
                    yield ReadOutcome(
                        ref=ref,
                        record=None,
                        issues=[
                            make_issue(
                                code="INVALID_JSON",
                                check="schema",
                                row=ref,
                                detail={"reason": "duplicate_key"},
                            )
                        ],
                    )
                    continue
                if over_limit:
                    state.invalid_rows += 1
                    yield ReadOutcome(
                        ref=ref,
                        record=None,
                        issues=[
                            make_issue(
                                code="ROW_LIMIT_EXCEEDED",
                                check="schema",
                                row=ref,
                                detail={"limit": "record_or_nesting"},
                            )
                        ],
                    )
                    continue
                if has_surrogate:
                    state.invalid_rows += 1
                    yield ReadOutcome(
                        ref=ref,
                        record=None,
                        issues=[
                            make_issue(
                                code="INVALID_RECORD",
                                check="schema",
                                row=ref,
                                detail={"reason": "unpaired_surrogate"},
                            )
                        ],
                    )
                    continue

                record, issues = normalize_record(root_value, ref)
                if record is None:
                    state.invalid_rows += 1
                else:
                    state.valid_rows += 1
                yield ReadOutcome(ref=ref, record=record, issues=issues)
    except InputError:
        raise
    except OSError as exc:
        raise InputError("INPUT_READ_FAILED", "Failed to read JSON input file.") from exc


def _stream_csv(
    path: Path,
    split: SplitName,
    state: StreamState,
    counter: TotalRecordCounter,
) -> Iterator[ReadOutcome]:
    with _CSV_LIMIT_LOCK:
        previous_limit = csv.field_size_limit()
        csv.field_size_limit(MAX_RECORD_BYTES + 4096)
        try:
            with open(path, "rb") as raw_fh:
                bounded = _BoundedBinaryStream(raw_fh, MAX_FILE_BYTES)
                text_stream = io.TextIOWrapper(
                    cast(BinaryIO, bounded), encoding="utf-8", errors="strict", newline=""
                )
                reader = csv.reader(
                    text_stream, delimiter=",", quotechar='"', doublequote=True, strict=True
                )

                try:
                    header = next(reader, None)
                except InputError:
                    raise
                except (UnicodeDecodeError, csv.Error) as exc:
                    raise InputError(
                        "INVALID_CSV_CONTAINER", "CSV header could not be parsed."
                    ) from exc

                if header is None:
                    return

                if len(header) > MAX_CSV_COLUMNS:
                    raise InputError(
                        "CSV_TOO_WIDE",
                        f"CSV exceeds maximum allowed column count of {MAX_CSV_COLUMNS}.",
                    )

                seen_cols: set[str] = set()
                for col in header:
                    if col == "" or col.strip() == "":
                        raise InputError("INVALID_CSV_HEADER", "CSV contains an empty column name.")
                    if col in seen_cols:
                        raise InputError(
                            "INVALID_CSV_HEADER", "CSV contains duplicate column names."
                        )
                    seen_cols.add(col)

                num_cols = len(header)
                while True:
                    try:
                        cells = next(reader, None)
                    except InputError:
                        raise
                    except (UnicodeDecodeError, csv.Error) as exc:
                        raise InputError(
                            "INVALID_CSV_CONTAINER", "CSV container error while reading rows."
                        ) from exc

                    if cells is None:
                        break

                    counter.increment()
                    state.logical_rows += 1
                    ref = RowRef(split=split, row=state.logical_rows, line=None)

                    if len(cells) != num_cols:
                        state.invalid_rows += 1
                        yield ReadOutcome(
                            ref=ref,
                            record=None,
                            issues=[
                                make_issue(
                                    code="INVALID_RECORD",
                                    check="schema",
                                    row=ref,
                                    detail={
                                        "reason": "csv_column_mismatch",
                                        "expected": num_cols,
                                        "actual": len(cells),
                                    },
                                )
                            ],
                        )
                        continue

                    row_byte_est = sum(len(c.encode("utf-8")) for c in cells)
                    if row_byte_est > MAX_RECORD_BYTES:
                        state.invalid_rows += 1
                        yield ReadOutcome(
                            ref=ref,
                            record=None,
                            issues=[
                                make_issue(
                                    code="ROW_LIMIT_EXCEEDED",
                                    check="schema",
                                    row=ref,
                                    detail={"limit": "record_bytes"},
                                )
                            ],
                        )
                        continue

                    row_dict = dict(zip(header, cells, strict=True))
                    record, issues = normalize_record(row_dict, ref, from_csv=True)
                    if record is None:
                        state.invalid_rows += 1
                    else:
                        state.valid_rows += 1
                    yield ReadOutcome(ref=ref, record=record, issues=issues)
        except InputError:
            raise
        except OSError as exc:
            raise InputError("INPUT_READ_FAILED", "Failed to read CSV input file.") from exc
        finally:
            csv.field_size_limit(previous_limit)


def _is_supported_parquet_field(field: Any) -> bool:
    import pyarrow as pa

    t = field.type
    if pa.types.is_string(t) or pa.types.is_large_string(t) or pa.types.is_null(t):
        return True
    if pa.types.is_integer(t) or pa.types.is_floating(t) or pa.types.is_boolean(t):
        return True
    if field.name == "messages" and (pa.types.is_list(t) or pa.types.is_large_list(t)):
        elem = t.value_type
        if pa.types.is_struct(elem):
            return all(
                pa.types.is_string(sub.type)
                or pa.types.is_large_string(sub.type)
                or pa.types.is_null(sub.type)
                for sub in elem
            )
    return False


def _stream_parquet(
    path: Path,
    split: SplitName,
    state: StreamState,
    counter: TotalRecordCounter,
) -> Iterator[ReadOutcome]:
    try:
        import pyarrow.parquet as pq

        pq_mod: Any = pq
    except ImportError as exc:
        raise DependencyError(
            "MISSING_PARQUET_DEPENDENCY",
            "Parquet inputs require optional dependency 'pyarrow'.",
        ) from exc

    try:
        pf: Any = pq_mod.ParquetFile(path, memory_map=False)
        meta = pf.metadata
        for rg_idx in range(meta.num_row_groups):
            rg = meta.row_group(rg_idx)
            if rg.total_byte_size > MAX_PARQUET_ROW_GROUP_BYTES:
                raise InputError(
                    "PARQUET_ROW_GROUP_TOO_LARGE",
                    f"Parquet row group exceeds {MAX_PARQUET_ROW_GROUP_BYTES} byte "
                    "uncompressed limit.",
                )

        schema = pf.schema_arrow
        for field in schema:
            if not _is_supported_parquet_field(field):
                raise InputError(
                    "UNSUPPORTED_PARQUET_SCHEMA",
                    "Parquet file contains unsupported nested or binary column layout.",
                )

        for batch in pf.iter_batches(batch_size=PARQUET_BATCH_SIZE, use_threads=False):
            rows = batch.to_pylist()
            for raw_row in rows:
                counter.increment()
                state.logical_rows += 1
                ref = RowRef(split=split, row=state.logical_rows, line=None)
                if not isinstance(raw_row, dict):
                    state.invalid_rows += 1
                    yield ReadOutcome(
                        ref=ref,
                        record=None,
                        issues=[
                            make_issue(
                                code="INVALID_RECORD",
                                check="schema",
                                row=ref,
                                detail={"reason": "non_object_record"},
                            )
                        ],
                    )
                    continue
                # Omit None values only when column is null in Parquet row
                cleaned_row = {k: v for k, v in raw_row.items() if v is not None}
                record, issues = normalize_record(cleaned_row, ref)
                if record is None:
                    state.invalid_rows += 1
                else:
                    state.valid_rows += 1
                yield ReadOutcome(ref=ref, record=record, issues=issues)
    except (InputError, DependencyError):
        raise
    except Exception as exc:
        raise InputError("INVALID_PARQUET_CONTAINER", "Failed to parse Parquet file.") from exc


def stream_dataset(
    path: Path,
    split: SplitName,
    state: StreamState,
    counter: TotalRecordCounter,
) -> Iterator[ReadOutcome]:
    """Stream normalized records and structural issues from any supported format."""
    ext = path.suffix.lower()
    if ext == ".jsonl":
        yield from _stream_jsonl(path, split, state, counter)
    elif ext == ".json":
        yield from _stream_json_array(path, split, state, counter)
    elif ext == ".csv":
        yield from _stream_csv(path, split, state, counter)
    elif ext == ".parquet":
        yield from _stream_parquet(path, split, state, counter)
    else:
        raise InputError("UNSUPPORTED_FORMAT", f"Unsupported file extension '{ext}'.")
