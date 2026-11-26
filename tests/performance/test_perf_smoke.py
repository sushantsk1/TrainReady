"""Performance smoke and §13 marked benchmark tests."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from trainready import audit

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_streaming_audit_2000_rows_throughput_smoke(tmp_path: Path) -> None:
    train_p = tmp_path / "perf.jsonl"
    with open(train_p, "w", encoding="utf-8") as fh:
        for i in range(2000):
            fh.write(
                json.dumps(
                    {
                        "messages": [
                            {"role": "user", "content": f"Prompt {i} for streaming benchmark."},
                            {"role": "assistant", "content": f"Answer {i}."},
                        ]
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )

    t0 = time.perf_counter()
    report = audit(train_p)
    elapsed = time.perf_counter() - t0
    assert report.status == "ready"
    assert report.datasets["train"].valid == 2000
    assert elapsed < 5.0


@pytest.mark.performance
def test_benchmark_generator_and_quick_runner(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from benchmark import run_benchmarks
    from generate_benchmark import generate_benchmark_corpus

    manifest = generate_benchmark_corpus(tmp_path / "corp", total_rows=1000, seed=42)
    assert manifest["total_rows"] == 1000
    assert 700 <= manifest["avg_row_bytes"] <= 1400
    res = run_benchmarks(quick=True)
    assert res["scenarios"]["cold_start_help"]["median_s"] <= 5.0
