"""Within-split exact duplicate and repeated prompt detection."""

from __future__ import annotations

from trainready.io.normalize import make_issue
from trainready.types import CanonicalRecord, Issue, RowRef


class ExactSplitTracker:
    """Tracks earliest occurrences of full hashes and prompt hashes within one split."""

    def __init__(self) -> None:
        self.first_full_by_hash: dict[str, RowRef] = {}
        self.first_prompt_by_hash: dict[str, RowRef] = {}
        self.exact_duplicate_rows: int = 0
        self.repeated_prompt_rows: int = 0

    def observe(self, record: CanonicalRecord) -> list[Issue]:
        issues: list[Issue] = []
        earliest_full = self.first_full_by_hash.get(record.full_hash)
        if earliest_full is not None:
            self.exact_duplicate_rows += 1
            issues.append(
                make_issue(
                    code="EXACT_DUPLICATE",
                    check="exact",
                    row=record.ref,
                    related_row=earliest_full,
                    detail={"source_format": record.source_format},
                )
            )
            # Ensure prompt map also knows earliest prompt if not yet recorded
            if record.prompt_hash not in self.first_prompt_by_hash:
                self.first_prompt_by_hash[record.prompt_hash] = earliest_full
            return issues

        self.first_full_by_hash[record.full_hash] = record.ref

        earliest_prompt = self.first_prompt_by_hash.get(record.prompt_hash)
        if earliest_prompt is not None:
            self.repeated_prompt_rows += 1
            issues.append(
                make_issue(
                    code="REPEATED_PROMPT",
                    check="exact",
                    row=record.ref,
                    related_row=earliest_prompt,
                    detail={"source_format": record.source_format},
                )
            )
        else:
            self.first_prompt_by_hash[record.prompt_hash] = record.ref
        return issues
