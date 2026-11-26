"""Public data contracts and internal normalized record types for TrainReady."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from os import PathLike
from typing import Literal

from pydantic import BaseModel, ConfigDict

from trainready.errors import AuditFailedError, IncompleteAnalysisError

SplitName = Literal["train", "eval"]
SourceFormat = Literal["messages", "instruction", "prompt_completion"]
RoleName = Literal["system", "user", "assistant"]
Severity = Literal["ERROR", "WARNING", "INFO"]
CoverageStatus = Literal["completed", "not_requested", "incomplete", "not_applicable"]
AuditStatus = Literal["ready", "review", "incomplete", "not_ready"]
AuditScope = Literal["dataset_only", "model_aware"]
MaskValidationStatus = Literal["valid", "unavailable", "not_requested"]
LossMode = Literal["assistant", "all"]
TruncationSide = Literal["right", "left"]
FailOnLevel = Literal["error", "warning"]
ModelSourceKind = Literal["local", "hub"]
ModelAvailabilityStatus = Literal["available", "unavailable"]
RowMapAction = Literal["kept", "invalid_dropped", "exact_duplicate_dropped"]

IssueCode = Literal[
    "INVALID_JSON",
    "INVALID_RECORD",
    "INVALID_ROLE_SEQUENCE",
    "EMPTY_CONTENT",
    "ROW_LIMIT_EXCEEDED",
    "EMPTY_DATASET",
    "NO_VALID_TRAIN_ROWS",
    "NO_VALID_EVAL_ROWS",
    "EXTRA_FIELDS_IGNORED",
    "EXACT_DUPLICATE",
    "REPEATED_PROMPT",
    "EXACT_SPLIT_LEAKAGE",
    "PROMPT_SPLIT_LEAKAGE",
    "NEAR_DUPLICATE",
    "NEAR_SPLIT_LEAKAGE",
    "NEAR_LIMIT_REACHED",
    "TEMPLATE_UNAVAILABLE",
    "TEMPLATE_RENDER_FAILED",
    "TEMPLATE_OUTPUT_LIMIT",
    "TEMPLATE_PREFLIGHT_UNAVAILABLE",
    "TOKENIZATION_LIMIT",
    "MODEL_CONTEXT_EXCEEDED",
    "ASSISTANT_MASK_UNAVAILABLE",
    "EMPTY_NATIVE_TARGET",
    "SEQUENCE_TRUNCATED",
    "TARGET_TRUNCATED",
    "EMPTY_TRAINING_TARGET",
]

ISSUE_SEVERITIES: dict[IssueCode, Severity] = {
    "INVALID_JSON": "ERROR",
    "INVALID_RECORD": "ERROR",
    "INVALID_ROLE_SEQUENCE": "ERROR",
    "EMPTY_CONTENT": "ERROR",
    "ROW_LIMIT_EXCEEDED": "ERROR",
    "EMPTY_DATASET": "ERROR",
    "NO_VALID_TRAIN_ROWS": "ERROR",
    "NO_VALID_EVAL_ROWS": "ERROR",
    "EXTRA_FIELDS_IGNORED": "WARNING",
    "EXACT_DUPLICATE": "WARNING",
    "REPEATED_PROMPT": "INFO",
    "EXACT_SPLIT_LEAKAGE": "ERROR",
    "PROMPT_SPLIT_LEAKAGE": "WARNING",
    "NEAR_DUPLICATE": "WARNING",
    "NEAR_SPLIT_LEAKAGE": "WARNING",
    "NEAR_LIMIT_REACHED": "WARNING",
    "TEMPLATE_UNAVAILABLE": "WARNING",
    "TEMPLATE_RENDER_FAILED": "ERROR",
    "TEMPLATE_OUTPUT_LIMIT": "WARNING",
    "TEMPLATE_PREFLIGHT_UNAVAILABLE": "WARNING",
    "TOKENIZATION_LIMIT": "WARNING",
    "MODEL_CONTEXT_EXCEEDED": "WARNING",
    "ASSISTANT_MASK_UNAVAILABLE": "WARNING",
    "EMPTY_NATIVE_TARGET": "ERROR",
    "SEQUENCE_TRUNCATED": "WARNING",
    "TARGET_TRUNCATED": "WARNING",
    "EMPTY_TRAINING_TARGET": "ERROR",
}


class RowRef(BaseModel):
    """Stable logical reference to a dataset row."""

    model_config = ConfigDict(frozen=True)

    split: SplitName
    row: int
    line: int | None = None


@dataclass(frozen=True, slots=True)
class CanonicalRecord:
    """Internal normalized SFT conversation record with precomputed digests."""

    ref: RowRef
    source_format: SourceFormat
    messages: tuple[tuple[RoleName, str], ...]
    has_extra_fields: bool
    full_hash: str
    prompt_hash: str
    target_hash: str

    def as_chat_dicts(self) -> list[dict[str, str]]:
        return [{"role": role, "content": content} for role, content in self.messages]

    def total_content_chars(self) -> int:
        return sum(len(content) for _, content in self.messages)

    def turn_count(self) -> int:
        return sum(1 for role, _ in self.messages if role == "user")


DetailScalar = str | int | float | bool


class Issue(BaseModel):
    """Structured issue emitted by a preflight check (never contains raw text/paths/hashes)."""

    model_config = ConfigDict(frozen=True)

    code: IssueCode
    severity: Severity
    check: str
    row: RowRef | None = None
    related_row: RowRef | None = None
    model_key: str | None = None
    max_length: int | None = None
    detail: dict[str, DetailScalar]


class TurnStats(BaseModel):
    """Conversation turn-count summary across valid rows."""

    min: int | None
    max: int | None
    mean: float | None


class ContentCharStats(BaseModel):
    """Valid content character-length summary across valid rows."""

    total: int
    min: int | None
    max: int | None
    mean: float | None


class SplitStats(BaseModel):
    """Aggregate statistics for a dataset split (§11)."""

    rows: int
    valid: int
    invalid: int
    blank_lines: int
    source_formats: dict[str, int]
    turns: TurnStats
    content_chars: ContentCharStats
    exact_duplicate_rows: int
    repeated_prompt_rows: int
    issue_rows_by_code: dict[str, int]


class NearSummary(BaseModel):
    """Summary of optional MinHash/LSH near-duplicate and near-leakage analysis (§11)."""

    eligible_unique_prompts: int
    indexed_train_prompts: int
    assessed_unique_prompts: int
    skipped_short: int
    skipped_limits: int
    unassessed_eval_rows: int
    candidate_queries_capped: int
    threshold: float
    num_perm: int
    seed: int
    approximate: Literal[True] = True
    near_duplicate_pairs: int = 0
    near_leakage_pairs: int = 0


class ModelMetadata(BaseModel):
    """Sanitized metadata and capability flags for one requested tokenizer (§11)."""

    key: str
    source_kind: ModelSourceKind
    model_id: str | None = None
    requested_revision: str | None = None
    resolved_revision: str | None = None
    transformers_version: str | None = None
    tokenizers_version: str | None = None
    jinja2_version: str | None = None
    tokenizer_fingerprint: str | None = None
    template_sha256: str | None = None
    declared_max_length: int | None = None
    native_assistant_mask_supported: bool | None = None
    status: ModelAvailabilityStatus
    failure_code: str | None = None

    @property
    def template_available(self) -> bool:
        return self.status == "available" and self.failure_code not in {
            "TEMPLATE_UNAVAILABLE",
            "NONDETERMINISTIC_TEMPLATE",
        }

    @property
    def nondeterministic_template_rejected(self) -> bool:
        return self.failure_code == "NONDETERMINISTIC_TEMPLATE"

    @property
    def is_fast_tokenizer(self) -> bool | None:
        if self.failure_code == "SLOW_TOKENIZER_UNSUPPORTED":
            return False
        if self.status == "available":
            return True
        return None


class ComparisonCell(BaseModel):
    """Aggregated tokenization and target retention metrics for one (split, model, length)."""

    split: SplitName
    model_key: str
    max_length: int
    loss_mode: LossMode
    truncation: TruncationSide
    coverage_tokenization: CoverageStatus
    coverage_targets: CoverageStatus
    valid_rows: int
    tokenized_rows: int
    target_assessed_rows: int
    unassessed_tokenization_rows: int
    unassessed_target_rows: int
    assistant_mask_valid_rows: int
    assistant_mask_unavailable_rows: int
    full_tokens_sum: int | None
    retained_tokens_sum: int | None
    full_tokens_min: int | None
    full_tokens_max: int | None
    full_tokens_mean: float | None
    full_tokens_p50: int | None
    full_tokens_p95: int | None
    retained_tokens_min: int | None
    retained_tokens_max: int | None
    retained_tokens_mean: float | None
    retained_tokens_p50: int | None
    retained_tokens_p95: int | None
    truncated_rows: int
    truncation_rate: float | None
    rows_partially_lost_target: int
    rows_fully_lost_target: int
    original_label_tokens: int | None
    retained_label_tokens: int | None
    original_effective_targets: int | None
    retained_effective_targets: int | None
    supervision_retained_ratio: float | None
    rows_with_original_targets: int
    rows_retaining_any_targets: int
    rows_retaining_all_targets: int
    rows_retaining_any_targets_ratio: float | None
    rows_retaining_all_targets_ratio: float | None
    tokenized_row_set_sha256: str | None
    target_assessed_row_set_sha256: str | None


with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)

    class CheckCoverage(BaseModel):
        """Coverage status per check family (§11)."""

        schema: CoverageStatus  # type: ignore[assignment]
        exact: CoverageStatus
        leakage: CoverageStatus
        near: CoverageStatus
        model: CoverageStatus
        targets: CoverageStatus


class ReportConfig(BaseModel):
    """Sanitized configuration embedded in AuditReport (§11)."""

    models: list[str]
    loss_mode: LossMode
    max_lengths: list[int]
    truncation: TruncationSide
    near: bool
    near_threshold: float
    allow_download: bool
    max_issues: int
    fail_on: FailOnLevel
    packing: Literal[False] = False
    padding: Literal[False] = False


class IssueSummary(BaseModel):
    """Aggregated issue counts and bounded, severity-prioritized issue examples (§11)."""

    by_severity: dict[Severity, int]
    by_code: dict[str, int]
    examples: list[Issue]
    examples_omitted: int


class Recommendation(BaseModel):
    """Static actionable recommendation mapped from a triggered issue code."""

    code: IssueCode
    message: str


class AuditReport(BaseModel):
    """Complete dataset preflight audit report (schema v1.0, §11)."""

    schema_version: Literal["1.0"] = "1.0"
    trainready_version: str
    profile: Literal["native-sft-v1"] = "native-sft-v1"
    status: AuditStatus
    training_performed: Literal[False] = False
    semantic_supervision_verified: Literal[False] = False
    assistant_answer_preservation_verified: Literal[False] = False
    scope: AuditScope
    config: ReportConfig
    datasets: dict[SplitName, SplitStats]
    coverage: CheckCoverage
    near_summary: NearSummary | None
    models: list[ModelMetadata]
    comparison: list[ComparisonCell]
    issues: IssueSummary
    recommendations: list[Recommendation]
    limitations: list[str]

    def has_incomplete_coverage(self) -> bool:
        return any(
            val == "incomplete"
            for val in (
                self.coverage.schema,
                self.coverage.exact,
                self.coverage.leakage,
                self.coverage.near,
                self.coverage.model,
                self.coverage.targets,
            )
        )

    def write(self, out_dir: str | PathLike[str]) -> None:
        """Atomically publish JSON and static HTML report files into a new directory."""
        from trainready.reporting.aggregate import write_audit_artifacts

        write_audit_artifacts(self, out_dir)

    def raise_for_issues(self, *, fail_on: FailOnLevel = "error") -> None:
        """Raise IncompleteAnalysisError first if incomplete, else AuditFailedError on threshold."""
        if self.has_incomplete_coverage() or self.status == "incomplete":
            raise IncompleteAnalysisError(
                "INCOMPLETE_ANALYSIS",
                "One or more requested audit checks did not complete.",
            )
        error_count = self.issues.by_severity.get("ERROR", 0)
        if error_count > 0 or self.status == "not_ready":
            raise AuditFailedError(
                "AUDIT_FAILED",
                "Audit detected blocking ERROR issues.",
            )
        if fail_on == "warning":
            warning_count = self.issues.by_severity.get("WARNING", 0)
            if warning_count > 0 or self.status == "review":
                raise AuditFailedError(
                    "AUDIT_FAILED_WARNING",
                    "Audit detected WARNING issues under fail_on='warning'.",
                )


class InspectPosition(BaseModel):
    """Per-token position inspection record."""

    position: int
    retained: bool
    effective_target_after_truncation: bool | None
    label_kind: Literal["masked", "active", "unknown"]
    token_id: int | None = None
    label_id: int | None = None
    token_piece: str | None = None


class InspectResult(BaseModel):
    """Single-row inspection output."""

    schema_version: Literal["1.0"] = "1.0"
    row: RowRef
    source_format: SourceFormat | None
    valid: bool
    issues: list[Issue]
    model: ModelMetadata
    max_length: int
    loss_mode: LossMode
    truncation: TruncationSide
    assistant_mask_validation: MaskValidationStatus
    semantic_supervision_verified: Literal[False] = False
    assistant_answer_preservation_verified: Literal[False] = False
    packing: Literal[False] = False
    padding: Literal[False] = False
    training_performed: Literal[False] = False
    coverage: CoverageStatus
    full_tokens: int | None
    retained_tokens: int | None
    label_tokens_before: int | None
    label_tokens_after: int | None
    effective_targets_before: int | None
    effective_targets_after: int | None
    supervision_retained_ratio: float | None
    tokens_omitted: int
    positions: list[InspectPosition]
    messages: list[dict[str, str]] | None = None


class RowMapEntry(BaseModel):
    """Single train logical row mapping written to row_map.jsonl (§10)."""

    source_row: int
    output_row: int | None
    action: RowMapAction
    duplicate_of: int | None


class CleanManifest(BaseModel):
    """Exported manifest written to manifest.json without absolute paths (§10)."""

    schema_version: Literal["1.0"] = "1.0"
    training_performed: Literal[False] = False
    actions: dict[str, bool]
    train_rows_in: int
    train_rows_valid: int
    train_rows_invalid_dropped: int
    train_rows_duplicate_dropped: int
    train_rows_written: int
    source_formats_in: dict[str, int]
    source_formats_written: dict[str, int]
    extra_fields_discarded_rows: int
    pre_audit_status: AuditStatus
    post_audit_status: AuditStatus
    cleaned_file_sha256: str
    files: dict[str, str]
    notes: list[str]


class CleanResult(BaseModel):
    """Summary and artifacts produced by safe cleaning (§10)."""

    schema_version: Literal["1.0"] = "1.0"
    out_dir: str
    manifest: CleanManifest
    pre_audit: AuditReport
    post_audit: AuditReport
