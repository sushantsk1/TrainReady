"""Unit tests for exact duplicates, split leakage, near-duplicate engine, and spool budget."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from trainready import AuditConfig, audit
from trainready.checks.near import build_prompt_shingles, build_shingles
from trainready.errors import OutputError
from trainready.io.spool import PrivateWorkspace


def test_exact_duplicate_repeated_prompt_and_split_leakage(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    train_rows = [
        {
            "messages": [
                {"role": "user", "content": "What is AI?"},
                {"role": "assistant", "content": "A1"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is AI?"},
                {"role": "assistant", "content": "A1"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is AI?"},
                {"role": "assistant", "content": "A2"},
            ]
        },
        # Whitespace differs -> NOT an exact duplicate
        {
            "messages": [
                {"role": "user", "content": "What  is AI?"},
                {"role": "assistant", "content": "A1"},
            ]
        },
    ]
    eval_rows = [
        {
            "messages": [
                {"role": "user", "content": "What is AI?"},
                {"role": "assistant", "content": "A1"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What is AI?"},
                {"role": "assistant", "content": "A3"},
            ]
        },
    ]
    train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    eval_p.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

    report = audit(train_p, eval_path=eval_p)
    assert report.status == "not_ready"
    assert report.near_summary is None
    codes = [
        (i.code, i.row.split if i.row else None, i.row.row if i.row else None)
        for i in report.issues.examples
    ]
    assert ("EXACT_DUPLICATE", "train", 2) in codes
    assert ("REPEATED_PROMPT", "train", 3) in codes
    assert ("EXACT_SPLIT_LEAKAGE", "eval", 1) in codes
    assert ("PROMPT_SPLIT_LEAKAGE", "eval", 2) in codes
    assert report.datasets["train"].exact_duplicate_rows == 1
    assert report.datasets["train"].repeated_prompt_rows == 1


def test_near_duplicate_and_near_leakage(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    p1 = (
        "Explain the fundamental difference between supervised fine tuning and "
        "reinforcement learning from human feedback in detail."
    )
    p2 = (
        "Explain the fundamental difference between supervised fine tuning and "
        "reinforcement learning from human feedback in depth."
    )
    p3 = "Hi"  # short prompt skipped

    train_rows = [
        {"prompt": p1, "completion": "c1"},
        {"prompt": p2, "completion": "c2"},
        {"prompt": p3, "completion": "c3"},
    ]
    eval_rows = [
        {
            "prompt": (
                "Explain the fundamental difference between supervised fine tuning and "
                "reinforcement learning from human feedback in practice."
            ),
            "completion": "ce",
        },
        # exact prompt match excluded from near leakage against p1, but can still near-match p2
        {"prompt": p1, "completion": "ce2"},
    ]
    train_p.write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
    eval_p.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n", encoding="utf-8")

    report = audit(train_p, eval_path=eval_p, config=AuditConfig(near=True, near_threshold=0.70))
    assert report.coverage.near == "completed"
    assert report.near_summary is not None
    assert report.near_summary.approximate is True
    assert report.near_summary.num_perm == 128
    assert report.near_summary.seed == 42
    assert report.near_summary.skipped_short == 1
    assert report.near_summary.near_duplicate_pairs == 1
    assert report.near_summary.near_leakage_pairs >= 1
    near_codes = [i.code for i in report.issues.examples if i.check == "near"]
    assert "NEAR_DUPLICATE" in near_codes
    assert "NEAR_SPLIT_LEAKAGE" in near_codes


def test_near_shingle_limit_marks_incomplete(tmp_path: Path) -> None:
    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    long_prompt = " ".join(f"word{i}" for i in range(2500))
    train_p.write_text(
        json.dumps({"prompt": long_prompt, "completion": "ok"}) + "\n", encoding="utf-8"
    )
    eval_p.write_text(
        json.dumps({"prompt": long_prompt + " extra", "completion": "ok"}) + "\n", encoding="utf-8"
    )

    report = audit(train_p, eval_path=eval_p, config=AuditConfig(near=True))
    assert report.coverage.near == "incomplete"
    assert report.status == "incomplete"
    assert report.near_summary is not None
    assert report.near_summary.skipped_limits == 2
    assert report.near_summary.unassessed_eval_rows == 1
    assert any(i.code == "NEAR_LIMIT_REACHED" for i in report.issues.examples)


def test_near_candidate_retrieval_recall_vs_exhaustive_jaccard(tmp_path: Path) -> None:
    """Measure LSH candidate retrieval recall against exhaustive exact Jaccard (§14)."""
    rng = random.Random(42)
    base_words = [f"tok{i}" for i in range(40)]
    prompts: list[str] = []
    # Create 5 dense clusters of near-duplicate prompts + 20 distinct prompts
    for c in range(5):
        anchor = [f"cluster{c}"] + [rng.choice(base_words) for _ in range(24)]
        prompts.append(" ".join(anchor))
        for v in range(3):
            mod = list(anchor)
            # Small edit (~0.75-0.88 Jaccard on 3-grams)
            mod[-1] = f"variant{c}_{v}"
            prompts.append(" ".join(mod))
    for d in range(20):
        prompts.append(" ".join([f"distinct{d}_{k}" for k in range(20)]))

    train_p = tmp_path / "recall_train.jsonl"
    train_p.write_text(
        "\n".join(json.dumps({"prompt": p, "completion": f"a{i}"}) for i, p in enumerate(prompts))
        + "\n",
        encoding="utf-8",
    )

    threshold = 0.70
    # Compute exhaustive ground truth: rows i > 0 with max exact Jaccard >= threshold
    shingle_sets: list[set[str]] = []
    for p in prompts:
        built = build_prompt_shingles((("user", p),))
        assert built is not None
        shingle_sets.append(built[1])

    exhaustive_positives: set[int] = set()
    for i in range(1, len(shingle_sets)):
        for j in range(i):
            union_n = len(shingle_sets[i] | shingle_sets[j])
            if union_n > 0 and (len(shingle_sets[i] & shingle_sets[j]) / union_n) >= threshold:
                exhaustive_positives.add(i + 1)  # 1-based row
                break

    rep = audit(train_p, config=AuditConfig(near=True, near_threshold=threshold))
    detected_rows = {
        iss.row.row for iss in rep.issues.examples if iss.code == "NEAR_DUPLICATE" and iss.row
    }
    # Every detected pair must be a true positive (since LSH verifies exact Jaccard)
    assert detected_rows.issubset(exhaustive_positives)
    recall = len(detected_rows) / max(1, len(exhaustive_positives))
    # Record/sanity-check nontrivial recall on dense clusters without asserting 1.0 perfect recall
    assert len(exhaustive_positives) >= 10
    assert recall >= 0.50


def test_build_shingles_char_fallback() -> None:
    assert build_shingles("hi") is None
    assert build_shingles("abcde") is None  # only 1 char 5-gram (< 3)
    sh = build_shingles("<user> abcdefgh")
    assert sh is not None and len(sh) >= 3


def test_workspace_budget_enforcement_and_cleanup() -> None:
    ws_path: Path | None = None
    with pytest.raises(OutputError), PrivateWorkspace(max_bytes=128) as ws:
        ws_path = ws.path
        spool = ws.open_spool()
        try:
            spool.append({"text": "a" * 200})
        finally:
            spool.close()
    assert ws_path is not None and not ws_path.exists()
