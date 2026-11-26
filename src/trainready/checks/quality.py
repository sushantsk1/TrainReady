"""Per-split statistics accumulation for structural, content, and issue metrics."""

from __future__ import annotations

from collections import defaultdict

from trainready.types import (
    CanonicalRecord,
    ContentCharStats,
    Issue,
    SplitStats,
    TurnStats,
)


class SplitAccumulator:
    """Streaming accumulator producing exact SplitStats without retaining row text."""

    def __init__(self) -> None:
        self.logical_rows = 0
        self.valid_rows = 0
        self.invalid_rows = 0
        self.blank_lines = 0
        self.source_format_counts: dict[str, int] = {
            "messages": 0,
            "instruction": 0,
            "prompt_completion": 0,
        }
        self._turn_sum = 0
        self._turn_min: int | None = None
        self._turn_max: int | None = None
        self._char_sum = 0
        self._char_min: int | None = None
        self._char_max: int | None = None
        self.exact_duplicate_rows = 0
        self.repeated_prompt_rows = 0
        self.issue_counts_by_code: dict[str, int] = defaultdict(int)
        self._rows_by_code: dict[str, set[int]] = defaultdict(set)

    def observe_valid(self, record: CanonicalRecord) -> None:
        self.source_format_counts[record.source_format] += 1
        turns = record.turn_count()
        chars = record.total_content_chars()

        self._turn_sum += turns
        self._turn_min = turns if self._turn_min is None else min(self._turn_min, turns)
        self._turn_max = turns if self._turn_max is None else max(self._turn_max, turns)

        self._char_sum += chars
        self._char_min = chars if self._char_min is None else min(self._char_min, chars)
        self._char_max = chars if self._char_max is None else max(self._char_max, chars)

    def record_issue(self, issue: Issue) -> None:
        self.issue_counts_by_code[issue.code] += 1
        if issue.row is not None:
            self._rows_by_code[issue.code].add(issue.row.row)

    def build_stats(self) -> SplitStats:
        valid_n = self.valid_rows
        turn_mean = round(self._turn_sum / valid_n, 4) if valid_n > 0 else None
        char_mean = round(self._char_sum / valid_n, 4) if valid_n > 0 else None
        formats = {k: v for k, v in self.source_format_counts.items() if v > 0}
        return SplitStats(
            rows=self.logical_rows,
            valid=self.valid_rows,
            invalid=self.invalid_rows,
            blank_lines=self.blank_lines,
            source_formats=formats,
            turns=TurnStats(
                min=self._turn_min,
                max=self._turn_max,
                mean=turn_mean,
            ),
            content_chars=ContentCharStats(
                total=self._char_sum,
                min=self._char_min,
                max=self._char_max,
                mean=char_mean,
            ),
            exact_duplicate_rows=self.exact_duplicate_rows,
            repeated_prompt_rows=self.repeated_prompt_rows,
            issue_rows_by_code={
                code: len(rows) for code, rows in sorted(self._rows_by_code.items())
            },
        )
