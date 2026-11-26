"""Pure causal supervision and truncation analysis helpers."""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass

from trainready.io.normalize import make_issue
from trainready.types import (
    ComparisonCell,
    CoverageStatus,
    Issue,
    LossMode,
    RowRef,
    SplitName,
    TruncationSide,
)


@dataclass(frozen=True, slots=True)
class SliceTargetResult:
    """Computed token and causal target metrics for one sequence at one max_length."""

    full_tokens: int
    retained_tokens: int
    truncated: bool
    slice_start: int
    slice_end: int
    label_tokens_before: int | None
    label_tokens_after: int | None
    effective_targets_before: int | None
    effective_targets_after: int | None


def compute_prefix_sums(mask: list[int]) -> list[int]:
    """Build prefix sums of length len(mask) + 1."""
    prefix = [0] * (len(mask) + 1)
    acc = 0
    for idx, val in enumerate(mask):
        acc += val
        prefix[idx + 1] = acc
    return prefix


def analyze_sequence_slice(
    *,
    seq_len: int,
    max_length: int,
    truncation: TruncationSide,
    loss_mode: LossMode,
    mask_prefix: list[int] | None,
) -> SliceTargetResult:
    """Compute exact pre/post-truncation label and causal effective target counts."""
    truncated = seq_len > max_length
    if truncated:
        if truncation == "right":
            start = 0
            end = max_length
        else:
            start = seq_len - max_length
            end = seq_len
    else:
        start = 0
        end = seq_len

    retained_tokens = end - start

    if loss_mode == "all":
        label_before = seq_len
        eff_before = max(0, seq_len - 1)
        label_after = retained_tokens
        eff_after = max(0, retained_tokens - 1)
        return SliceTargetResult(
            full_tokens=seq_len,
            retained_tokens=retained_tokens,
            truncated=truncated,
            slice_start=start,
            slice_end=end,
            label_tokens_before=label_before,
            label_tokens_after=label_after,
            effective_targets_before=eff_before,
            effective_targets_after=eff_after,
        )

    if mask_prefix is None:
        return SliceTargetResult(
            full_tokens=seq_len,
            retained_tokens=retained_tokens,
            truncated=truncated,
            slice_start=start,
            slice_end=end,
            label_tokens_before=None,
            label_tokens_after=None,
            effective_targets_before=None,
            effective_targets_after=None,
        )

    label_before = mask_prefix[seq_len]
    eff_before = (mask_prefix[seq_len] - mask_prefix[1]) if seq_len > 1 else 0
    label_after = mask_prefix[end] - mask_prefix[start]
    eff_after = (mask_prefix[end] - mask_prefix[start + 1]) if retained_tokens > 1 else 0

    return SliceTargetResult(
        full_tokens=seq_len,
        retained_tokens=retained_tokens,
        truncated=truncated,
        slice_start=start,
        slice_end=end,
        label_tokens_before=label_before,
        label_tokens_after=label_after,
        effective_targets_before=eff_before,
        effective_targets_after=eff_after,
    )


def evaluate_slice_issues(
    *,
    ref: RowRef,
    model_key: str,
    max_length: int,
    loss_mode: LossMode,
    truncation: TruncationSide,
    res: SliceTargetResult,
) -> list[Issue]:
    """Generate per-length truncation and target-loss issues for one row."""
    issues: list[Issue] = []
    if res.truncated:
        issues.append(
            make_issue(
                code="SEQUENCE_TRUNCATED",
                check="model",
                row=ref,
                model_key=model_key,
                max_length=max_length,
                detail={
                    "full_tokens": res.full_tokens,
                    "max_length": max_length,
                    "truncation": truncation,
                },
            )
        )

    if (
        res.effective_targets_before is not None
        and res.effective_targets_after is not None
        and res.effective_targets_before > 0
    ):
        if res.effective_targets_after == 0:
            issues.append(
                make_issue(
                    code="EMPTY_TRAINING_TARGET",
                    check="targets",
                    row=ref,
                    model_key=model_key,
                    max_length=max_length,
                    detail={
                        "effective_targets_before": res.effective_targets_before,
                        "effective_targets_after": 0,
                        "loss_mode": loss_mode,
                    },
                )
            )
        elif res.effective_targets_after < res.effective_targets_before:
            issues.append(
                make_issue(
                    code="TARGET_TRUNCATED",
                    check="targets",
                    row=ref,
                    model_key=model_key,
                    max_length=max_length,
                    detail={
                        "effective_targets_before": res.effective_targets_before,
                        "effective_targets_after": res.effective_targets_after,
                        "lost": res.effective_targets_before - res.effective_targets_after,
                        "loss_mode": loss_mode,
                    },
                )
            )
    return issues


def nearest_rank_percentile(hist: Counter[int], total: int, quantile: float) -> int | None:
    """Compute exact nearest-rank percentile from a token length frequency map."""
    if total <= 0:
        return None
    target_rank = max(1, math.ceil(quantile * total))
    cumulative = 0
    for length in sorted(hist.keys()):
        cumulative += hist[length]
        if cumulative >= target_rank:
            return length
    return None


class CellAccumulator:
    """Streaming accumulator for one (split, model_key, max_length) ComparisonCell."""

    def __init__(
        self,
        *,
        split: SplitName,
        model_key: str,
        max_length: int,
        loss_mode: LossMode,
        truncation: TruncationSide,
    ) -> None:
        self.split = split
        self.model_key = model_key
        self.max_length = max_length
        self.loss_mode = loss_mode
        self.truncation = truncation

        self.valid_rows = 0
        self.tokenized_rows = 0
        self.target_assessed_rows = 0
        self.unassessed_tokenization_rows = 0
        self.unassessed_target_rows = 0
        self.assistant_mask_valid_rows = 0
        self.assistant_mask_unavailable_rows = 0

        self.full_tokens_sum = 0
        self.retained_tokens_sum = 0
        self._full_hist: Counter[int] = Counter()
        self._retained_hist: Counter[int] = Counter()
        self._full_min: int | None = None
        self._full_max: int | None = None
        self._ret_min: int | None = None
        self._ret_max: int | None = None

        self.truncated_rows = 0
        self.rows_partially_lost_target = 0
        self.rows_fully_lost_target = 0
        self.original_label_tokens = 0
        self.retained_label_tokens = 0
        self.original_effective_targets = 0
        self.retained_effective_targets = 0

        self.rows_with_original_targets = 0
        self.rows_retaining_any_targets = 0
        self.rows_retaining_all_targets = 0

        self._tok_hasher = hashlib.sha256()
        self._target_hasher = hashlib.sha256()

    def record_unassessed_tokenization(self) -> None:
        self.valid_rows += 1
        self.unassessed_tokenization_rows += 1
        self.unassessed_target_rows += 1

    def record_row(
        self,
        *,
        ref: RowRef,
        res: SliceTargetResult,
        mask_status: str,
    ) -> None:
        self.valid_rows += 1
        self.tokenized_rows += 1
        row_line = f"{ref.split}:{ref.row}\n".encode()
        self._tok_hasher.update(row_line)

        if mask_status == "valid":
            self.assistant_mask_valid_rows += 1
        elif mask_status == "unavailable":
            self.assistant_mask_unavailable_rows += 1

        self.full_tokens_sum += res.full_tokens
        self.retained_tokens_sum += res.retained_tokens
        self._full_hist[res.full_tokens] += 1
        self._retained_hist[res.retained_tokens] += 1
        self._full_min = (
            res.full_tokens if self._full_min is None else min(self._full_min, res.full_tokens)
        )
        self._full_max = (
            res.full_tokens if self._full_max is None else max(self._full_max, res.full_tokens)
        )
        self._ret_min = (
            res.retained_tokens
            if self._ret_min is None
            else min(self._ret_min, res.retained_tokens)
        )
        self._ret_max = (
            res.retained_tokens
            if self._ret_max is None
            else max(self._ret_max, res.retained_tokens)
        )

        if res.truncated:
            self.truncated_rows += 1

        if (
            res.effective_targets_before is None
            or res.effective_targets_after is None
            or res.label_tokens_before is None
            or res.label_tokens_after is None
        ):
            self.unassessed_target_rows += 1
            return

        self.target_assessed_rows += 1
        self._target_hasher.update(row_line)

        self.original_label_tokens += res.label_tokens_before
        self.retained_label_tokens += res.label_tokens_after
        self.original_effective_targets += res.effective_targets_before
        self.retained_effective_targets += res.effective_targets_after

        if res.effective_targets_before > 0:
            self.rows_with_original_targets += 1
            if res.effective_targets_after > 0:
                self.rows_retaining_any_targets += 1
            if res.effective_targets_after == res.effective_targets_before:
                self.rows_retaining_all_targets += 1
            elif res.effective_targets_after == 0:
                self.rows_fully_lost_target += 1
            else:
                self.rows_partially_lost_target += 1

    def build_cell(self, *, model_available: bool = True) -> ComparisonCell:
        tok_n = self.tokenized_rows
        tgt_n = self.target_assessed_rows
        full_mean = round(self.full_tokens_sum / tok_n, 4) if tok_n > 0 else None
        ret_mean = round(self.retained_tokens_sum / tok_n, 4) if tok_n > 0 else None
        trunc_rate = round(self.truncated_rows / tok_n, 6) if tok_n > 0 else None

        sup_ratio = (
            round(self.retained_effective_targets / self.original_effective_targets, 6)
            if tgt_n > 0 and self.original_effective_targets > 0
            else None
        )
        any_ratio = (
            round(self.rows_retaining_any_targets / self.rows_with_original_targets, 6)
            if self.rows_with_original_targets > 0
            else None
        )
        all_ratio = (
            round(self.rows_retaining_all_targets / self.rows_with_original_targets, 6)
            if self.rows_with_original_targets > 0
            else None
        )

        if self.valid_rows == 0:
            cov_tok: CoverageStatus = "incomplete" if not model_available else "not_applicable"
            cov_tgt: CoverageStatus = "not_applicable"
        else:
            cov_tok = "completed" if self.unassessed_tokenization_rows == 0 else "incomplete"
            cov_tgt = "completed" if self.unassessed_target_rows == 0 else "incomplete"

        return ComparisonCell(
            split=self.split,
            model_key=self.model_key,
            max_length=self.max_length,
            loss_mode=self.loss_mode,
            truncation=self.truncation,
            coverage_tokenization=cov_tok,
            coverage_targets=cov_tgt,
            valid_rows=self.valid_rows,
            tokenized_rows=self.tokenized_rows,
            target_assessed_rows=self.target_assessed_rows,
            unassessed_tokenization_rows=self.unassessed_tokenization_rows,
            unassessed_target_rows=self.unassessed_target_rows,
            assistant_mask_valid_rows=self.assistant_mask_valid_rows,
            assistant_mask_unavailable_rows=self.assistant_mask_unavailable_rows,
            full_tokens_sum=self.full_tokens_sum if tok_n > 0 else None,
            retained_tokens_sum=self.retained_tokens_sum if tok_n > 0 else None,
            full_tokens_min=self._full_min,
            full_tokens_max=self._full_max,
            full_tokens_mean=full_mean,
            full_tokens_p50=nearest_rank_percentile(self._full_hist, tok_n, 0.50),
            full_tokens_p95=nearest_rank_percentile(self._full_hist, tok_n, 0.95),
            retained_tokens_min=self._ret_min,
            retained_tokens_max=self._ret_max,
            retained_tokens_mean=ret_mean,
            retained_tokens_p50=nearest_rank_percentile(self._retained_hist, tok_n, 0.50),
            retained_tokens_p95=nearest_rank_percentile(self._retained_hist, tok_n, 0.95),
            truncated_rows=self.truncated_rows,
            truncation_rate=trunc_rate,
            rows_partially_lost_target=self.rows_partially_lost_target,
            rows_fully_lost_target=self.rows_fully_lost_target,
            original_label_tokens=self.original_label_tokens if tgt_n > 0 else None,
            retained_label_tokens=self.retained_label_tokens if tgt_n > 0 else None,
            original_effective_targets=self.original_effective_targets if tgt_n > 0 else None,
            retained_effective_targets=self.retained_effective_targets if tgt_n > 0 else None,
            supervision_retained_ratio=sup_ratio,
            rows_with_original_targets=self.rows_with_original_targets,
            rows_retaining_any_targets=self.rows_retaining_any_targets,
            rows_retaining_all_targets=self.rows_retaining_all_targets,
            rows_retaining_any_targets_ratio=any_ratio,
            rows_retaining_all_targets_ratio=all_ratio,
            tokenized_row_set_sha256=self._tok_hasher.hexdigest() if tok_n > 0 else None,
            target_assessed_row_set_sha256=(self._target_hasher.hexdigest() if tgt_n > 0 else None),
        )
