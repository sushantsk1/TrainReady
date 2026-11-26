"""Optional lexical near-duplicate and near-split-leakage engine (MinHash + LSH)."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from trainready.config import (
    NEAR_MAX_CANDIDATES,
    NEAR_MAX_ROWS,
    NEAR_MAX_SHINGLES,
    NEAR_NUM_PERM,
    NEAR_SEED,
)
from trainready.errors import DependencyError
from trainready.io.normalize import make_issue
from trainready.io.spool import JsonlSpool
from trainready.types import CanonicalRecord, Issue, NearSummary, RoleName, RowRef

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_WS_RE = re.compile(r"\s+")

NEAR_DISCLAIMER = (
    "Approximate lexical MinHash/LSH matching is not semantic equivalence and can miss "
    "similar pairs even when coverage is completed."
)


def ensure_near_dependency() -> tuple[Any, Any]:
    """Import datasketch lazily or raise DependencyError with install guidance."""
    try:
        from datasketch import MinHash, MinHashLSH
    except ImportError as exc:
        raise DependencyError(
            "MISSING_NEAR_DEPENDENCY",
            "Near-duplicate detection requires optional dependency 'datasketch'. "
            "Install with: pip install 'trainready[near]'",
        ) from exc
    return MinHash, MinHashLSH


def _stable_hash32(data: bytes) -> int:
    return int.from_bytes(hashlib.sha256(data).digest()[:4], "big")


def _normalize_text(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFKC", text).casefold()).strip()


def build_shingles(norm_text: str) -> set[str] | None:
    """Build word 3-grams, falling back to char 5-grams; None if too short (<3 shingles)."""
    words = _WORD_RE.findall(norm_text)
    if len(words) >= 3:
        shingles = {" ".join(words[i : i + 3]) for i in range(len(words) - 2)}
    elif len(norm_text) >= 5:
        shingles = {norm_text[i : i + 5] for i in range(len(norm_text) - 4)}
    else:
        return None

    if len(shingles) < 3:
        return None
    return shingles


def build_prompt_shingles(
    prompt_messages: tuple[tuple[RoleName, str], ...] | list[list[str]],
) -> tuple[list[list[str]], set[str]] | None:
    """Normalize role-bounded prompt messages and build lexical shingles (§6.2)."""
    norm_pairs: list[list[str]] = []
    shingles: set[str] = set()
    tagged_words: list[str] = []

    for role, content in prompt_messages:
        norm_c = _normalize_text(content)
        norm_pairs.append([role, norm_c])
        words = _WORD_RE.findall(norm_c)
        for w in words:
            tagged_words.append(f"{role}:{w}")
        if len(words) >= 3:
            for i in range(len(words) - 2):
                shingles.add(f"{role}:{' '.join(words[i : i + 3])}")
        elif len(norm_c) >= 5:
            for i in range(len(norm_c) - 4):
                shingles.add(f"{role}:{norm_c[i : i + 5]}")

    if not shingles and len(tagged_words) >= 3:
        for i in range(len(tagged_words) - 2):
            shingles.add(" ".join(tagged_words[i : i + 3]))

    if len(shingles) < 3:
        return None
    return norm_pairs, shingles


@dataclass(slots=True)
class _IndexedTrainPrompt:
    idx: int
    row_ref: RowRef
    prompt_hash: str
    spool_idx: int


class NearDuplicateEngine:
    """Bounded MinHash + LSH near-duplicate and near-split-leakage detector."""

    def __init__(self, *, threshold: float, spool: JsonlSpool) -> None:
        minhash_cls, lsh_cls = ensure_near_dependency()
        self._minhash_cls = minhash_cls
        self.threshold = threshold
        self._spool = spool
        self._lsh = lsh_cls(threshold=threshold, num_perm=NEAR_NUM_PERM)

        self._indexed_train: list[_IndexedTrainPrompt] = []
        self._train_prompt_cache: dict[str, tuple[RowRef, float] | None] = {}
        self._eval_prompt_cache: dict[str, tuple[RowRef, float] | None] = {}
        self._seen_train_hashes: set[str] = set()
        self._seen_eval_hashes: set[str] = set()
        self._seen_all_train_hashes: set[str] = set()
        self._seen_all_eval_hashes: set[str] = set()

        self.eligible_train_prompts = 0
        self.eligible_eval_prompts = 0
        self.assessed_unique_prompts = 0
        self.skipped_short_train = 0
        self.skipped_short_eval = 0
        self.skipped_shingle_limit = 0
        self.skipped_eval_shingle_limit = 0
        self.skipped_row_cap_train = 0
        self.skipped_row_cap_eval = 0
        self.candidate_queries_capped = 0
        self.near_duplicate_pairs = 0
        self.near_leakage_pairs = 0
        self.incomplete = False

    def _make_minhash(self, shingles: set[str]) -> Any:
        mh = self._minhash_cls(num_perm=NEAR_NUM_PERM, seed=NEAR_SEED, hashfunc=_stable_hash32)
        for sh in shingles:
            mh.update(sh.encode("utf-8"))
        return mh

    def _query_best_match(
        self,
        *,
        shingles: set[str],
        minhash: Any,
        query_prompt_hash: str,
    ) -> tuple[RowRef, float] | None:
        raw_candidates = self._lsh.query(minhash)
        sorted_ids = sorted(int(cid) for cid in raw_candidates)
        filtered = [
            cid for cid in sorted_ids if self._indexed_train[cid].prompt_hash != query_prompt_hash
        ]
        if len(filtered) > NEAR_MAX_CANDIDATES:
            self.candidate_queries_capped += 1
            self.incomplete = True
            filtered = filtered[:NEAR_MAX_CANDIDATES]

        best_row: RowRef | None = None
        best_sim = -1.0
        for cid in filtered:
            entry = self._indexed_train[cid]
            cand_pairs = self._spool.read(entry.spool_idx)
            cand_built = build_prompt_shingles(cand_pairs)
            if cand_built is None:
                continue
            _, cand_shingles = cand_built
            union_len = len(shingles | cand_shingles)
            if union_len == 0:
                continue
            sim = len(shingles & cand_shingles) / union_len
            if sim >= self.threshold and (
                sim > best_sim
                or (sim == best_sim and best_row is not None and entry.row_ref.row < best_row.row)
            ):
                best_sim = sim
                best_row = entry.row_ref

        if best_row is None:
            return None
        return best_row, round(best_sim, 6)

    def observe_train(self, record: CanonicalRecord) -> list[Issue]:
        self.eligible_train_prompts += 1
        self._seen_all_train_hashes.add(record.prompt_hash)

        if record.prompt_hash in self._seen_train_hashes:
            cached = self._train_prompt_cache.get(record.prompt_hash)
            if cached is not None:
                rel_row, sim = cached
                self.near_duplicate_pairs += 1
                return [
                    make_issue(
                        code="NEAR_DUPLICATE",
                        check="near",
                        row=record.ref,
                        related_row=rel_row,
                        detail={"similarity": sim, "threshold": self.threshold},
                    )
                ]
            return []

        built = build_prompt_shingles(record.messages[:-1])
        if built is None:
            self.skipped_short_train += 1
            return []
        norm_pairs, shingles = built

        if len(shingles) > NEAR_MAX_SHINGLES:
            self.skipped_shingle_limit += 1
            self.incomplete = True
            return []

        if self.assessed_unique_prompts >= NEAR_MAX_ROWS:
            self.skipped_row_cap_train += 1
            self.incomplete = True
            return []

        self._seen_train_hashes.add(record.prompt_hash)
        self.assessed_unique_prompts += 1

        mh = self._make_minhash(shingles)
        best = self._query_best_match(
            shingles=shingles,
            minhash=mh,
            query_prompt_hash=record.prompt_hash,
        )
        self._train_prompt_cache[record.prompt_hash] = best

        idx = len(self._indexed_train)
        spool_idx = self._spool.append(norm_pairs)
        self._indexed_train.append(
            _IndexedTrainPrompt(
                idx=idx,
                row_ref=record.ref,
                prompt_hash=record.prompt_hash,
                spool_idx=spool_idx,
            )
        )
        self._lsh.insert(str(idx), mh)

        if best is not None:
            rel_row, sim = best
            self.near_duplicate_pairs += 1
            return [
                make_issue(
                    code="NEAR_DUPLICATE",
                    check="near",
                    row=record.ref,
                    related_row=rel_row,
                    detail={"similarity": sim, "threshold": self.threshold},
                )
            ]
        return []

    def observe_eval(self, record: CanonicalRecord) -> list[Issue]:
        self.eligible_eval_prompts += 1
        self._seen_all_eval_hashes.add(record.prompt_hash)

        if record.prompt_hash in self._seen_eval_hashes:
            cached = self._eval_prompt_cache.get(record.prompt_hash)
            if cached is not None:
                rel_row, sim = cached
                self.near_leakage_pairs += 1
                return [
                    make_issue(
                        code="NEAR_SPLIT_LEAKAGE",
                        check="near",
                        row=record.ref,
                        related_row=rel_row,
                        detail={"similarity": sim, "threshold": self.threshold},
                    )
                ]
            return []

        built = build_prompt_shingles(record.messages[:-1])
        if built is None:
            self.skipped_short_eval += 1
            return []
        _, shingles = built

        if len(shingles) > NEAR_MAX_SHINGLES:
            self.skipped_shingle_limit += 1
            self.skipped_eval_shingle_limit += 1
            self.incomplete = True
            return []

        if self.assessed_unique_prompts >= NEAR_MAX_ROWS:
            self.skipped_row_cap_eval += 1
            self.incomplete = True
            return []

        self._seen_eval_hashes.add(record.prompt_hash)
        self.assessed_unique_prompts += 1

        mh = self._make_minhash(shingles)
        best = self._query_best_match(
            shingles=shingles,
            minhash=mh,
            query_prompt_hash=record.prompt_hash,
        )
        self._eval_prompt_cache[record.prompt_hash] = best

        if best is not None:
            rel_row, sim = best
            self.near_leakage_pairs += 1
            return [
                make_issue(
                    code="NEAR_SPLIT_LEAKAGE",
                    check="near",
                    row=record.ref,
                    related_row=rel_row,
                    detail={"similarity": sim, "threshold": self.threshold},
                )
            ]
        return []

    def finalize_issues(self) -> list[Issue]:
        if not self.incomplete:
            return []
        return [
            make_issue(
                code="NEAR_LIMIT_REACHED",
                check="near",
                row=None,
                detail={
                    "skipped_shingle_limit": self.skipped_shingle_limit,
                    "skipped_row_cap_train": self.skipped_row_cap_train,
                    "skipped_row_cap_eval": self.skipped_row_cap_eval,
                    "candidate_queries_capped": self.candidate_queries_capped,
                },
            )
        ]

    def summary(self) -> NearSummary:
        return NearSummary(
            eligible_unique_prompts=(
                len(self._seen_all_train_hashes) + len(self._seen_all_eval_hashes)
            ),
            indexed_train_prompts=len(self._indexed_train),
            assessed_unique_prompts=self.assessed_unique_prompts,
            skipped_short=self.skipped_short_train + self.skipped_short_eval,
            skipped_limits=(
                self.skipped_shingle_limit + self.skipped_row_cap_train + self.skipped_row_cap_eval
            ),
            unassessed_eval_rows=self.skipped_eval_shingle_limit + self.skipped_row_cap_eval,
            candidate_queries_capped=self.candidate_queries_capped,
            threshold=self.threshold,
            num_perm=NEAR_NUM_PERM,
            seed=NEAR_SEED,
            approximate=True,
            near_duplicate_pairs=self.near_duplicate_pairs,
            near_leakage_pairs=self.near_leakage_pairs,
        )
