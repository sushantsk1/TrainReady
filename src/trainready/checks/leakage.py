"""Cross-split exact full and exact prompt leakage detection."""

from __future__ import annotations

from trainready.checks.exact import ExactSplitTracker
from trainready.io.normalize import make_issue
from trainready.types import CanonicalRecord, Issue


def check_exact_split_leakage(
    eval_record: CanonicalRecord,
    train_tracker: ExactSplitTracker,
) -> list[Issue]:
    """Compare one valid eval record against indexed train full and prompt hashes."""
    matched_full = train_tracker.first_full_by_hash.get(eval_record.full_hash)
    if matched_full is not None:
        return [
            make_issue(
                code="EXACT_SPLIT_LEAKAGE",
                check="leakage",
                row=eval_record.ref,
                related_row=matched_full,
                detail={"match": "full"},
            )
        ]

    matched_prompt = train_tracker.first_prompt_by_hash.get(eval_record.prompt_hash)
    if matched_prompt is not None:
        return [
            make_issue(
                code="PROMPT_SPLIT_LEAKAGE",
                check="leakage",
                row=eval_record.ref,
                related_row=matched_prompt,
                detail={"match": "prompt"},
            )
        ]
    return []
