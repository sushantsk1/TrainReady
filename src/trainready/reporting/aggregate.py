"""Issue aggregation, recommendations, limitations, status, and atomic publication."""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from os import PathLike
from pathlib import Path
from typing import get_args

from trainready.config import MAX_SPOOL_BYTES
from trainready.errors import OutputError
from trainready.reporting.html_report import render_audit_html
from trainready.reporting.json_report import render_audit_json
from trainready.types import (
    ISSUE_SEVERITIES,
    AuditReport,
    AuditScope,
    AuditStatus,
    CheckCoverage,
    Issue,
    IssueCode,
    IssueSummary,
    LossMode,
    NearSummary,
    Recommendation,
    Severity,
    SplitName,
)

RECOMMENDATION_MESSAGES: dict[IssueCode, str] = {
    "INVALID_JSON": (
        "Fix malformed JSON syntax, duplicate keys, or non-finite values, or run clean with "
        "--drop-invalid."
    ),
    "INVALID_RECORD": (
        "Repair invalid record shapes, encoding, or mismatched CSV columns, or run clean with "
        "--drop-invalid."
    ),
    "INVALID_ROLE_SEQUENCE": (
        "Ensure optional single leading system message followed by alternating user and assistant "
        "turns."
    ),
    "EMPTY_CONTENT": (
        "Populate non-whitespace content for every required message or field, or run clean with "
        "--drop-invalid."
    ),
    "ROW_LIMIT_EXCEEDED": (
        "Split or trim records exceeding size, field character, message count, or nesting limits."
    ),
    "EMPTY_DATASET": ("Provide a non-empty dataset file containing at least one logical record."),
    "NO_VALID_TRAIN_ROWS": (
        "Fix structural errors in the training dataset so at least one valid record remains."
    ),
    "NO_VALID_EVAL_ROWS": (
        "Fix structural errors in the evaluation dataset or supply a valid evaluation split."
    ),
    "EXTRA_FIELDS_IGNORED": (
        "Review ignored top-level fields; pass --allow-drop-extra-fields to clean if omitting "
        "them is intended."
    ),
    "EXACT_DUPLICATE": "Review duplicate training rows or run clean with --dedupe-exact.",
    "REPEATED_PROMPT": (
        "Inspect repeated prompts with differing assistant completions for label consistency."
    ),
    "EXACT_SPLIT_LEAKAGE": (
        "Remove leaked evaluation examples from training or regenerate splits before training."
    ),
    "PROMPT_SPLIT_LEAKAGE": (
        "Review evaluation prompts that overlap training prompts even when completions differ."
    ),
    "NEAR_DUPLICATE": (
        "Inspect near-duplicate training prompts flagged by MinHash/LSH before deduplicating "
        "manually."
    ),
    "NEAR_SPLIT_LEAKAGE": (
        "Inspect potential lexical train/eval prompt overlap flagged by MinHash/LSH."
    ),
    "NEAR_LIMIT_REACHED": (
        "Reduce corpus size or prompt shingle length to stay within near-search limits for "
        "complete coverage."
    ),
    "TEMPLATE_UNAVAILABLE": (
        "Provide a tokenizer with a valid, deterministic default chat template."
    ),
    "TEMPLATE_RENDER_FAILED": (
        "Inspect failing rows with trainready inspect to fix message/template rendering "
        "incompatibilities."
    ),
    "TEMPLATE_OUTPUT_LIMIT": (
        "Shorten inputs or inspect template loops that exceed the 2 MiB rendered UTF-8 preflight "
        "cap."
    ),
    "TEMPLATE_PREFLIGHT_UNAVAILABLE": (
        "Use a supported Transformers fast tokenizer and chat template compatible with streaming "
        "preflight."
    ),
    "TOKENIZATION_LIMIT": (
        "Split or shorten inputs that exceed the 131,072 untruncated token limit."
    ),
    "MODEL_CONTEXT_EXCEEDED": (
        "Lower --max-length to fit within the tokenizer's declared model_max_length."
    ),
    "ASSISTANT_MASK_UNAVAILABLE": (
        "Use a chat template with {% generation %} blocks or switch to --loss-mode all."
    ),
    "EMPTY_NATIVE_TARGET": (
        "Inspect template generation blocks or content because zero effective target positions "
        "exist before truncation."
    ),
    "SEQUENCE_TRUNCATED": (
        "Increase --max-length or shorten conversations that exceed the configured sequence limit."
    ),
    "TARGET_TRUNCATED": (
        "Increase --max-length or adjust --truncation side to retain more effective target "
        "positions."
    ),
    "EMPTY_TRAINING_TARGET": (
        "Increase --max-length or switch --truncation side so at least one effective target "
        "survives truncation."
    ),
}

_REGISTRY_ORDER: tuple[IssueCode, ...] = tuple(get_args(IssueCode))
_SEVERITY_RANK: dict[Severity, int] = {"ERROR": 0, "WARNING": 1, "INFO": 2}


class IssueCollector:
    """Bounds stored issue examples (prioritizing ERROR > WARNING > INFO) with exact counts."""

    def __init__(self, max_issues: int) -> None:
        self.max_issues = max_issues
        self.issues_total = 0
        self.by_severity: dict[Severity, int] = {"ERROR": 0, "WARNING": 0, "INFO": 0}
        self._by_code: dict[str, int] = defaultdict(int)
        self._errors: list[Issue] = []
        self._warnings: list[Issue] = []
        self._infos: list[Issue] = []

    @property
    def has_error(self) -> bool:
        return self.by_severity["ERROR"] > 0

    @property
    def has_warning(self) -> bool:
        return self.by_severity["WARNING"] > 0

    def add(self, issue: Issue) -> None:
        self.issues_total += 1
        self.by_severity[issue.severity] += 1
        self._by_code[issue.code] += 1

        if self.max_issues == 0:
            return

        if issue.severity == "ERROR":
            if len(self._errors) < self.max_issues:
                self._errors.append(issue)
        elif issue.severity == "WARNING":
            if len(self._warnings) < self.max_issues:
                self._warnings.append(issue)
        elif len(self._infos) < self.max_issues:
            self._infos.append(issue)

    def extend(self, issues: Iterable[Issue]) -> None:
        for iss in issues:
            self.add(iss)

    def by_code_sorted(self) -> dict[str, int]:
        order_idx: dict[str, int] = {code: idx for idx, code in enumerate(_REGISTRY_ORDER)}
        return dict(
            sorted(
                self._by_code.items(),
                key=lambda kv: (order_idx.get(kv[0], 999), kv[0]),
            )
        )

    def finalize(self) -> IssueSummary:
        examples: list[Issue] = []
        if self.max_issues > 0:
            examples.extend(self._errors[: self.max_issues])
            rem = self.max_issues - len(examples)
            if rem > 0:
                examples.extend(self._warnings[:rem])
                rem = self.max_issues - len(examples)
            if rem > 0:
                examples.extend(self._infos[:rem])

        omitted = self.issues_total - len(examples)
        return IssueSummary(
            by_severity=dict(self.by_severity),
            by_code=self.by_code_sorted(),
            examples=examples,
            examples_omitted=omitted,
        )


def build_recommendations(by_code: dict[str, int]) -> list[Recommendation]:
    """Build deterministic static actionable recommendations for triggered issue codes."""
    order_idx: dict[str, int] = {code: idx for idx, code in enumerate(_REGISTRY_ORDER)}
    triggered: list[IssueCode] = [
        code
        for code in _REGISTRY_ORDER
        if by_code.get(code, 0) > 0 and code in RECOMMENDATION_MESSAGES
    ]
    triggered.sort(
        key=lambda c: (_SEVERITY_RANK[ISSUE_SEVERITIES[c]], order_idx.get(c, 999)),
    )
    return [Recommendation(code=code, message=RECOMMENDATION_MESSAGES[code]) for code in triggered]


def build_limitations(
    *,
    scope: AuditScope,
    coverage: CheckCoverage,
    near_summary: NearSummary | None,
    loss_mode: LossMode,
    unequal_splits: list[SplitName],
) -> list[str]:
    """Assemble explicit scope, parity, approximation, and coverage limitation statements (§11)."""
    limitations: list[str] = []

    if coverage.leakage == "not_requested":
        limitations.append("Split leakage checks were not requested (no --eval dataset supplied).")
    if coverage.near == "not_requested":
        limitations.append("Lexical near-duplicate and near-leakage checks were not requested.")
    if coverage.model == "not_requested":
        limitations.append("Model checks were not requested.")

    if coverage.near == "incomplete":
        limitations.append(
            "Near-duplicate checks were incomplete because shingle, row-cap, or candidate-query "
            "limits were reached."
        )
    if coverage.model == "incomplete":
        limitations.append(
            "Model tokenization coverage is incomplete because one or more tokenizers, templates, "
            "or rows could not be assessed."
        )
    if coverage.targets == "incomplete":
        limitations.append(
            "Target-retention coverage is incomplete because native assistant masks or row "
            "tokenizations were unavailable for one or more rows."
        )
    elif coverage.targets == "not_applicable" and scope == "model_aware":
        limitations.append(
            "Target-retention analysis is not applicable because no valid rows were present."
        )

    if near_summary is not None:
        limitations.append(
            "Near-duplicate and near-leakage checks use approximate lexical MinHash/LSH "
            "(128 permutations, seed 42) over normalized prompts; they are not semantic "
            "equivalence and can miss similar pairs even when coverage is completed."
        )

    if scope == "model_aware":
        limitations.append(
            "Model checks use reference profile native-sft-v1 (packing=false, padding=false, "
            "add_generation_prompt=false) and do not emulate trainer-specific template patches, "
            "packing, padding, or label collators."
        )
        limitations.append(
            "Native generation-block validation checks mask availability and shape only, not "
            "semantic supervision correctness (semantic_supervision_verified=false, "
            "assistant_answer_preservation_verified=false)."
        )
        if loss_mode == "all":
            limitations.append(
                "In loss_mode='all', target retention counts all causal next-token positions and "
                "does not verify assistant-answer preservation."
            )
        else:
            limitations.append(
                "Native-mask effective target retention measures active native mask positions, not "
                "semantic assistant-answer preservation."
            )
        if unequal_splits:
            limitations.append(
                f"Unequal comparison coverage in split(s) {', '.join(unequal_splits)}: assessed "
                "row sets differ across compared model/length cells; metrics are not directly "
                "comparable across unequal row subsets."
            )
        limitations.append(
            "Streaming template preflight (2 MiB UTF-8 cap) and post-tokenization cap "
            "(131,072 tokens) are acceptance guards for trusted deterministic templates, not a "
            "hard CPU/memory isolation sandbox."
        )

    limitations.append(
        "No model training was performed (training_performed=false); dataset readiness does not "
        "guarantee fine-tuning quality or trainer parity."
    )
    return limitations


def compute_audit_status(
    *,
    has_error: bool,
    has_incomplete: bool,
    has_warning: bool,
) -> AuditStatus:
    """Determine report status per §5 precedence: not_ready > incomplete > review > ready."""
    if has_error:
        return "not_ready"
    if has_incomplete:
        return "incomplete"
    if has_warning:
        return "review"
    return "ready"


def validate_new_out_dir(out_dir: str | PathLike[str]) -> Path:
    """Ensure out_dir does not exist and is not a symlink."""
    target = Path(out_dir)
    if target.is_symlink() or os.path.lexists(target):
        raise OutputError(
            "OUTPUT_EXISTS",
            "Output directory already exists or is a symlink; choose a new path.",
        )
    if target.parent != Path("") and target.parent.is_symlink():
        raise OutputError(
            "OUTPUT_SYMLINK_HAZARD",
            "Output parent path cannot be a symlink.",
        )
    return target


def publish_staged_files(
    *,
    out_dir: str | PathLike[str],
    files: dict[str, bytes],
) -> Path:
    """Stage fixed-filename artifacts in a private sibling temp dir and atomically rename."""
    target = validate_new_out_dir(out_dir)

    total_bytes = sum(len(data) for data in files.values())
    if total_bytes > MAX_SPOOL_BYTES:
        raise OutputError(
            "WORKSPACE_BUDGET_EXCEEDED",
            "Staged output size exceeds 1 GiB workspace budget.",
        )

    parent = target.parent if str(target.parent) != "" else Path(".")
    try:
        parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OutputError(
            "OUTPUT_CREATE_FAILED", "Failed to create output parent directory."
        ) from exc

    stage_dir = Path(tempfile.mkdtemp(prefix=".trainready_stage_", dir=str(parent)))
    renamed = False
    try:
        with contextlib.suppress(OSError):
            os.chmod(stage_dir, 0o700)

        for filename, data in files.items():
            # Enforce safe fixed filenames without path traversal
            if "/" in filename or "\\" in filename or filename in {"", ".", ".."}:
                raise OutputError("INVALID_OUTPUT_FILENAME", "Unsafe staged filename.")
            dest = stage_dir / filename
            with open(dest, "wb") as fh:
                fh.write(data)
                fh.flush()

        # Re-check target immediately before atomic rename
        if target.is_symlink() or os.path.lexists(target):
            raise OutputError(
                "OUTPUT_EXISTS",
                "Output directory appeared before publication; aborting without overwrite.",
            )

        os.rename(stage_dir, target)
        renamed = True
        return target
    except OutputError:
        raise
    except OSError as exc:
        if exc.errno == errno.ENOSPC:
            raise OutputError(
                "DISK_FULL", "Insufficient disk space while writing report artifacts."
            ) from exc
        if exc.errno in (errno.EEXIST, errno.ENOTEMPTY):
            raise OutputError("OUTPUT_EXISTS", "Output directory already exists.") from exc
        raise OutputError("OUTPUT_WRITE_FAILED", "Failed to publish output directory.") from exc
    finally:
        if not renamed:
            shutil.rmtree(stage_dir, ignore_errors=True)


def write_audit_artifacts(report: AuditReport, out_dir: str | PathLike[str]) -> Path:
    """Render and atomically publish report.json and report.html."""
    json_bytes = render_audit_json(report).encode("utf-8")
    html_bytes = render_audit_html(report).encode("utf-8")
    return publish_staged_files(
        out_dir=out_dir,
        files={
            "report.json": json_bytes,
            "report.html": html_bytes,
        },
    )
