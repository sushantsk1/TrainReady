"""Safe dataset cleaning with pre/post audits, row mapping, and atomic output publication."""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import shutil
import tempfile
from os import PathLike
from pathlib import Path

from trainready.api import audit
from trainready.config import MAX_SPOOL_BYTES, AuditConfig, CleanConfig
from trainready.errors import ConfigError, InputError, OutputError
from trainready.io import StreamState, TotalRecordCounter, stream_dataset, validate_input_paths
from trainready.io.spool import WorkspaceBudget
from trainready.reporting import render_audit_html, render_audit_json, validate_new_out_dir
from trainready.types import CleanManifest, CleanResult, RowMapEntry

CLEANED_FILENAME = "cleaned.jsonl"
BEFORE_JSON_FILENAME = "before.json"
AFTER_JSON_FILENAME = "after.json"
AFTER_HTML_FILENAME = "after.html"
MANIFEST_FILENAME = "manifest.json"
ROW_MAP_FILENAME = "row_map.jsonl"


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            while chunk := fh.read(65_536):
                hasher.update(chunk)
    except OSError as exc:
        raise InputError(
            "INPUT_READ_FAILED", "Failed to read file for SHA-256 digest verification."
        ) from exc
    return hasher.hexdigest()


def run_clean(
    *,
    train_path: str | PathLike[str],
    eval_path: str | PathLike[str] | None,
    out_dir: str | PathLike[str],
    config: CleanConfig,
) -> CleanResult:
    """Validate, clean training rows into canonical JSONL, post-audit, and atomically publish."""
    if not isinstance(config, CleanConfig):
        raise ConfigError("CONFIG_INVALID_TYPE", "config must be a CleanConfig instance.")

    target = validate_new_out_dir(out_dir)
    train_p, eval_p = validate_input_paths(Path(train_path), Path(eval_path) if eval_path else None)

    digest_before = _file_sha256(train_p)
    audit_cfg = AuditConfig(max_issues=config.max_issues, fail_on=config.fail_on)
    pre_audit = audit(train_p, eval_path=eval_p, config=audit_cfg)

    train_stats = pre_audit.datasets["train"]
    if train_stats.invalid > 0 and not config.drop_invalid:
        raise InputError(
            "INVALID_ROWS_PRESENT",
            "Training dataset contains invalid rows; pass drop_invalid=True "
            "(--drop-invalid) to drop them.",
        )

    digest_second = _file_sha256(train_p)
    if digest_second != digest_before:
        raise InputError(
            "INPUT_CHANGED_DURING_CLEAN",
            "Training input file changed between pre-audit and clean export; aborting.",
        )

    parent = target.parent if str(target.parent) != "" else Path(".")
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OutputError(
            "OUTPUT_CREATE_FAILED", "Failed to create output parent directory."
        ) from exc

    stage_dir = Path(tempfile.mkdtemp(prefix=".trainready_clean_", dir=str(parent)))
    renamed = False
    budget = WorkspaceBudget(max_bytes=MAX_SPOOL_BYTES)

    try:
        with contextlib.suppress(OSError):
            os.chmod(stage_dir, 0o700)

        cleaned_path = stage_dir / CLEANED_FILENAME
        row_map_path = stage_dir / ROW_MAP_FILENAME
        seen_hashes: dict[str, int] = {}
        rows_in = 0
        rows_valid = 0
        invalid_dropped = 0
        dup_dropped = 0
        rows_written = 0
        extra_dropped = 0
        source_formats_in: dict[str, int] = {}
        source_formats_written: dict[str, int] = {}

        state = StreamState()
        counter = TotalRecordCounter()

        with (
            open(cleaned_path, "wb") as out_fh,
            open(row_map_path, "wb") as map_fh,
        ):
            for outcome in stream_dataset(train_p, "train", state, counter):
                rows_in += 1
                rec = outcome.record
                if rec is None:
                    if not config.drop_invalid:
                        raise InputError(
                            "INVALID_ROWS_PRESENT",
                            "Encountered invalid training row without drop_invalid=True.",
                        )
                    invalid_dropped += 1
                    map_entry = RowMapEntry(
                        source_row=outcome.ref.row,
                        output_row=None,
                        action="invalid_dropped",
                        duplicate_of=None,
                    )
                    map_bytes = (
                        json.dumps(
                            map_entry.model_dump(mode="json"),
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        + "\n"
                    ).encode("utf-8")
                    budget.reserve(len(map_bytes))
                    map_fh.write(map_bytes)
                    continue

                rows_valid += 1
                source_formats_in[rec.source_format] = (
                    source_formats_in.get(rec.source_format, 0) + 1
                )

                if config.dedupe_exact and rec.full_hash in seen_hashes:
                    dup_dropped += 1
                    map_entry = RowMapEntry(
                        source_row=outcome.ref.row,
                        output_row=None,
                        action="exact_duplicate_dropped",
                        duplicate_of=seen_hashes[rec.full_hash],
                    )
                    map_bytes = (
                        json.dumps(
                            map_entry.model_dump(mode="json"),
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        )
                        + "\n"
                    ).encode("utf-8")
                    budget.reserve(len(map_bytes))
                    map_fh.write(map_bytes)
                    continue

                if rec.full_hash not in seen_hashes:
                    seen_hashes[rec.full_hash] = outcome.ref.row

                if rec.has_extra_fields:
                    if not config.allow_drop_extra_fields:
                        raise InputError(
                            "EXTRA_FIELDS_CONSENT_REQUIRED",
                            "Retained training rows contain unknown top-level fields that "
                            "canonical JSONL output will omit; pass allow_drop_extra_fields=True "
                            "(--allow-drop-extra-fields) to proceed.",
                        )
                    extra_dropped += 1

                line_bytes = (
                    json.dumps(
                        {"messages": rec.as_chat_dicts()},
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                ).encode("utf-8")
                budget.reserve(len(line_bytes))
                out_fh.write(line_bytes)
                rows_written += 1
                source_formats_written[rec.source_format] = (
                    source_formats_written.get(rec.source_format, 0) + 1
                )

                map_entry = RowMapEntry(
                    source_row=outcome.ref.row,
                    output_row=rows_written,
                    action="kept",
                    duplicate_of=None,
                )
                map_bytes = (
                    json.dumps(
                        map_entry.model_dump(mode="json"),
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                ).encode("utf-8")
                budget.reserve(len(map_bytes))
                map_fh.write(map_bytes)

            out_fh.flush()
            map_fh.flush()

        if rows_written == 0:
            raise InputError(
                "NO_VALID_TRAIN_ROWS",
                "Cleaning would leave zero valid training rows; aborting without output.",
            )

        cleaned_sha256 = _file_sha256(cleaned_path)
        post_audit = audit(cleaned_path, eval_path=eval_p, config=audit_cfg)

        before_bytes = render_audit_json(pre_audit).encode("utf-8")
        after_json_bytes = render_audit_json(post_audit).encode("utf-8")
        after_html_bytes = render_audit_html(post_audit).encode("utf-8")
        budget.reserve(len(before_bytes) + len(after_json_bytes) + len(after_html_bytes))

        with open(stage_dir / BEFORE_JSON_FILENAME, "wb") as fh:
            fh.write(before_bytes)
        with open(stage_dir / AFTER_JSON_FILENAME, "wb") as fh:
            fh.write(after_json_bytes)
        with open(stage_dir / AFTER_HTML_FILENAME, "wb") as fh:
            fh.write(after_html_bytes)

        manifest = CleanManifest(
            actions={
                "drop_invalid": config.drop_invalid,
                "dedupe_exact": config.dedupe_exact,
                "allow_drop_extra_fields": config.allow_drop_extra_fields,
            },
            train_rows_in=rows_in,
            train_rows_valid=rows_valid,
            train_rows_invalid_dropped=invalid_dropped,
            train_rows_duplicate_dropped=dup_dropped,
            train_rows_written=rows_written,
            source_formats_in=dict(sorted(source_formats_in.items())),
            source_formats_written=dict(sorted(source_formats_written.items())),
            extra_fields_discarded_rows=extra_dropped,
            pre_audit_status=pre_audit.status,
            post_audit_status=post_audit.status,
            cleaned_file_sha256=cleaned_sha256,
            files={
                "cleaned": CLEANED_FILENAME,
                "before_json": BEFORE_JSON_FILENAME,
                "after_json": AFTER_JSON_FILENAME,
                "after_html": AFTER_HTML_FILENAME,
                "manifest": MANIFEST_FILENAME,
                "row_map": ROW_MAP_FILENAME,
            },
            notes=[
                "before.json and after.json reflect different input files (original vs "
                "cleaned.jsonl) with different file SHA-256 digests and re-numbered output row "
                "ordinals; consult row_map.jsonl to trace output_row back to source_row.",
                "No model training was performed (training_performed=false); cleaning drops only "
                "selected invalid/exact-duplicate training rows and does not remove eval leakage "
                "or near-duplicates.",
            ],
        )
        manifest_bytes = (
            json.dumps(
                manifest.model_dump(mode="json"), ensure_ascii=False, indent=2, allow_nan=False
            )
            + "\n"
        ).encode("utf-8")
        budget.reserve(len(manifest_bytes))
        with open(stage_dir / MANIFEST_FILENAME, "wb") as fh:
            fh.write(manifest_bytes)

        if target.is_symlink() or os.path.lexists(target):
            raise OutputError(
                "OUTPUT_EXISTS",
                "Output directory appeared before publication; aborting without overwrite.",
            )

        os.rename(stage_dir, target)
        renamed = True
        return CleanResult(
            out_dir=str(target),
            manifest=manifest,
            pre_audit=pre_audit,
            post_audit=post_audit,
        )
    except (InputError, OutputError, ConfigError):
        raise
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise OutputError(
                "DISK_FULL", "Insufficient disk space while cleaning dataset."
            ) from exc
        if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
            raise OutputError("OUTPUT_EXISTS", "Output directory already exists.") from exc
        raise OutputError("CLEAN_FAILED", "Failed to write cleaned dataset artifacts.") from exc
    finally:
        if not renamed:
            shutil.rmtree(stage_dir, ignore_errors=True)
