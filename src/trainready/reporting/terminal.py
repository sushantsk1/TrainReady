"""Rich terminal summary rendering respecting NO_COLOR and non-TTY stdout."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from trainready.types import AuditReport, CleanResult, InspectResult


def _make_console() -> Console:
    no_color = "NO_COLOR" in os.environ
    is_tty = sys.stdout.isatty()
    return Console(
        no_color=no_color,
        force_terminal=False if not is_tty else None,
        highlight=False,
        markup=False,
    )


def print_audit_terminal(report: AuditReport, *, out_dir: Path | None = None) -> None:
    console = _make_console()
    console.print(
        f"TrainReady v{report.trainready_version} | Status: {report.status} | "
        f"Scope: {report.scope} | Profile: {report.profile}"
    )
    console.print(
        "No model training performed (training_performed=false) | Unassessed is not zero | "
        "semantic_supervision_verified=false | assistant_answer_preservation_verified=false | "
        f"packing={report.config.packing} | padding={report.config.padding}"
    )
    console.print(
        "Coverage: " + ", ".join(f"{k}={v}" for k, v in report.coverage.model_dump().items())
    )

    split_tbl = Table(title="Datasets")
    split_tbl.add_column("Split")
    split_tbl.add_column("Rows", justify="right")
    split_tbl.add_column("Valid", justify="right")
    split_tbl.add_column("Invalid", justify="right")
    split_tbl.add_column("Exact Dupes", justify="right")
    split_tbl.add_column("Repeated Prompts", justify="right")
    for name, st in report.datasets.items():
        split_tbl.add_row(
            name,
            str(st.rows),
            str(st.valid),
            str(st.invalid),
            str(st.exact_duplicate_rows),
            str(st.repeated_prompt_rows),
        )
    console.print(split_tbl)

    if report.comparison:
        cmp_tbl = Table(title="Model & Length Comparison")
        cmp_tbl.add_column("Split")
        cmp_tbl.add_column("Model")
        cmp_tbl.add_column("MaxLen", justify="right")
        cmp_tbl.add_column("Tokenized", justify="right")
        cmp_tbl.add_column("Assessed", justify="right")
        cmp_tbl.add_column("Truncated", justify="right")
        cmp_tbl.add_column("Target Retention", justify="right")
        for c in report.comparison:
            ret_str = (
                f"{c.supervision_retained_ratio * 100:.1f}%"
                if c.supervision_retained_ratio is not None
                else "n/a"
            )
            cmp_tbl.add_row(
                c.split,
                c.model_key,
                str(c.max_length),
                f"{c.tokenized_rows}/{c.valid_rows}",
                f"{c.target_assessed_rows}/{c.valid_rows}",
                str(c.truncated_rows),
                ret_str,
            )
        console.print(cmp_tbl)

    sev = report.issues.by_severity
    total_issues = sum(sev.values())
    console.print(
        f"Issues: {total_issues} total (ERROR={sev.get('ERROR', 0)}, "
        f"WARNING={sev.get('WARNING', 0)}, INFO={sev.get('INFO', 0)}; "
        f"{report.issues.examples_omitted} omitted)"
    )

    if report.issues.by_code:
        top5 = sorted(report.issues.by_code.items(), key=lambda kv: (-kv[1], kv[0]))[:5]
        console.print("Top issue codes: " + ", ".join(f"{code}={cnt}" for code, cnt in top5))

    if report.has_incomplete_coverage():
        reasons: list[str] = []
        for m in report.models:
            if m.status != "available" or m.failure_code is not None:
                reasons.append(f"{m.key}:{m.failure_code or m.status}")
        if report.coverage.near == "incomplete" and report.near_summary is not None:
            reasons.append(
                f"near:skipped_limits={report.near_summary.skipped_limits},"
                f"capped={report.near_summary.candidate_queries_capped}"
            )
        if report.coverage.targets == "incomplete":
            reasons.append("targets:unavailable_mask_or_unassessed_rows")
        if reasons:
            console.print("Incomplete reasons: " + "; ".join(reasons))

    if report.recommendations:
        console.print("Recommendations:")
        for rec in report.recommendations[:5]:
            console.print(f"  - [{rec.code}] {rec.message}")

    console.print("Limitations:")
    for lim in report.limitations:
        console.print(f"  - {lim}")

    if out_dir is not None:
        console.print("Output files: report.json, report.html")


def print_inspect_terminal(result: InspectResult) -> None:
    console = _make_console()
    model_label = result.model.model_id or f"{result.model.key} (local)"
    console.print(
        f"Row {result.row.split}:{result.row.row} | valid={result.valid} | "
        f"model={model_label} | max_length={result.max_length} | "
        f"loss_mode={result.loss_mode} | truncation={result.truncation}"
    )
    console.print(
        f"Coverage: {result.coverage} | "
        f"assistant_mask_validation={result.assistant_mask_validation} | "
        "No model training performed | "
        "semantic_supervision_verified=false | assistant_answer_preservation_verified=false"
    )
    console.print(
        f"Tokens: full={result.full_tokens}, retained={result.retained_tokens}, "
        f"effective_targets_before={result.effective_targets_before}, "
        f"effective_targets_after={result.effective_targets_after}, "
        f"retention={result.supervision_retained_ratio}, omitted={result.tokens_omitted}"
    )
    console.print(
        "Limitations: Reference profile native-sft-v1 (packing=false, padding=false); "
        "native mask validation is structural, not semantic assistant-answer verification."
    )
    if result.messages is not None:
        console.print("Messages:")
        for msg in result.messages:
            console.print(f"  [{msg['role']}]: {msg['content']}")
    if result.issues:
        console.print("Issues: " + ", ".join(i.code for i in result.issues))


def print_clean_terminal(result: CleanResult) -> None:
    console = _make_console()
    m = result.manifest
    console.print(
        f"Clean complete | in={m.train_rows_in} | valid={m.train_rows_valid} | "
        f"invalid_dropped={m.train_rows_invalid_dropped} | "
        f"duplicate_dropped={m.train_rows_duplicate_dropped} | "
        f"written={m.train_rows_written} | pre_status={m.pre_audit_status} | "
        f"post_status={m.post_audit_status}"
    )
    console.print(
        "Output files: cleaned.jsonl, before.json, after.json, after.html, "
        "manifest.json, row_map.jsonl"
    )
