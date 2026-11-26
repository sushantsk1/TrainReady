"""Dataset-level structural checks (empty dataset / no valid rows)."""

from __future__ import annotations

from trainready.io.normalize import make_issue
from trainready.types import Issue, SplitName


def check_split_structural_totals(
    split: SplitName,
    *,
    logical_rows: int,
    valid_rows: int,
) -> list[Issue]:
    """Emit dataset-level structural errors when a split is empty or has zero valid rows."""
    if logical_rows == 0:
        return [
            make_issue(
                code="EMPTY_DATASET",
                check="schema",
                row=None,
                detail={"split": split},
            )
        ]
    if valid_rows == 0:
        code = "NO_VALID_TRAIN_ROWS" if split == "train" else "NO_VALID_EVAL_ROWS"
        return [
            make_issue(
                code=code,  # type: ignore[arg-type]
                check="schema",
                row=None,
                detail={"split": split, "logical_rows": logical_rows},
            )
        ]
    return []
