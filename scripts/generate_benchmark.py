"""Generate deterministic synthetic SFT datasets and ground-truth manifests (seed=42)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

_TOPICS = (
    "compilers",
    "databases",
    "networking",
    "cryptography",
    "distributed systems",
    "operating systems",
    "linear algebra",
    "software testing",
)


def _pad_text(rng: random.Random, prefix: str, target_chars: int) -> str:
    words = [
        "token",
        "stream",
        "schema",
        "causal",
        "gradient",
        "prefix",
        "window",
        "batch",
        "latency",
        "buffer",
        "vector",
        "index",
        "policy",
        "module",
        "kernel",
        "parser",
    ]
    parts = [prefix]
    cur_len = len(prefix)
    while cur_len < target_chars:
        w = rng.choice(words)
        parts.append(w)
        cur_len += len(w) + 1
    return " ".join(parts)[:target_chars]


def generate_benchmark_corpus(
    out_dir: Path,
    *,
    total_rows: int,
    seed: int = 42,
    eval_fraction: float = 0.10,
    dup_rate: float = 0.05,
    invalid_rate: float = 0.01,
    leak_rate: float = 0.01,
    target_row_bytes: int = 1024,
) -> dict[str, Any]:
    """Generate deterministic train/eval JSONL files (~1 KiB/row) with ground-truth manifest."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    eval_path = out_dir / "eval.jsonl"

    eval_rows = max(1, round(total_rows * eval_fraction)) if total_rows >= 10 else 0
    train_rows = total_rows - eval_rows

    invalid_count = (
        round(train_rows * invalid_rate) if train_rows >= 100 else (1 if train_rows >= 20 else 0)
    )
    dup_count = round(train_rows * dup_rate) if train_rows >= 20 else 0
    leak_count = round(eval_rows * leak_rate) if eval_rows >= 10 else 0

    unique_valid_train_target = max(1, train_rows - invalid_count - dup_count)

    # Reserve exact indices deterministically
    train_indices = list(range(train_rows))
    invalid_indices = set(rng.sample(train_indices[1:], min(invalid_count, max(0, train_rows - 1))))
    remaining_for_dups = [i for i in train_indices[1:] if i not in invalid_indices]
    dup_indices = set(rng.sample(remaining_for_dups, min(dup_count, len(remaining_for_dups))))

    valid_train_records: list[str] = []
    train_bytes_sum = 0
    train_valid_count = 0
    train_invalid_count = 0
    train_dup_count = 0

    prompt_chars = max(80, (target_row_bytes - 140) // 2)
    answer_chars = max(80, (target_row_bytes - 140) // 2)

    with open(train_path, "wb") as tfh:
        for idx in range(train_rows):
            if idx in invalid_indices:
                line = f'{{"prompt":"invalid_row_{idx}"}}\n'.encode()
                tfh.write(line)
                train_bytes_sum += len(line)
                train_invalid_count += 1
                continue

            if idx in dup_indices and valid_train_records:
                src_line = valid_train_records[idx % len(valid_train_records)]
                line_b = (src_line + "\n").encode("utf-8")
                tfh.write(line_b)
                train_bytes_sum += len(line_b)
                train_valid_count += 1
                train_dup_count += 1
                continue

            topic = _TOPICS[idx % len(_TOPICS)]
            q = _pad_text(rng, f"Train question {idx} on {topic}:", prompt_chars)
            a = _pad_text(rng, f"Train answer {idx} explaining {topic}:", answer_chars)
            rec = {
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ]
            }
            raw_str = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
            if len(valid_train_records) < unique_valid_train_target:
                valid_train_records.append(raw_str)
            line_b = (raw_str + "\n").encode("utf-8")
            tfh.write(line_b)
            train_bytes_sum += len(line_b)
            train_valid_count += 1

    eval_bytes_sum = 0
    eval_leak_count = 0
    eval_leak_indices = (
        set(rng.sample(range(eval_rows), min(leak_count, eval_rows))) if eval_rows > 0 else set()
    )
    with open(eval_path, "wb") as efh:
        for idx in range(eval_rows):
            if idx in eval_leak_indices and valid_train_records:
                raw_str = valid_train_records[idx % len(valid_train_records)]
                eval_leak_count += 1
            else:
                topic = _TOPICS[(idx + 3) % len(_TOPICS)]
                q = _pad_text(rng, f"Eval question {idx} on {topic}:", prompt_chars)
                a = _pad_text(rng, f"Eval answer {idx} explaining {topic}:", answer_chars)
                rec = {
                    "messages": [
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a},
                    ]
                }
                raw_str = json.dumps(rec, ensure_ascii=False, separators=(",", ":"))
            line_b = (raw_str + "\n").encode("utf-8")
            efh.write(line_b)
            eval_bytes_sum += len(line_b)

    total_actual_rows = train_rows + eval_rows
    avg_bytes = round((train_bytes_sum + eval_bytes_sum) / max(1, total_actual_rows), 2)
    manifest: dict[str, Any] = {
        "seed": seed,
        "total_rows": total_actual_rows,
        "train_rows": train_rows,
        "eval_rows": eval_rows,
        "avg_row_bytes": avg_bytes,
        "expected_train_valid": train_valid_count,
        "expected_train_invalid": train_invalid_count,
        "expected_train_exact_dupes": train_dup_count,
        "expected_eval_exact_leakage": eval_leak_count,
        "train_file": train_path.name,
        "eval_file": eval_path.name,
    }
    (out_dir / "fixture_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def generate_near_corpus(out_path: Path, *, rows: int = 10_000, seed: int = 42) -> Path:
    """Generate unique ~40-word prompts for near-search benchmarking."""
    rng = random.Random(seed)
    vocab = [f"term{i}" for i in range(500)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        for idx in range(rows):
            words = [f"prompt{idx}"] + [rng.choice(vocab) for _ in range(39)]
            rec = {"prompt": " ".join(words), "completion": f"answer {idx}"}
            fh.write((json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8"))
    return out_path


def generate_model_corpus(out_path: Path, *, rows: int = 10_000, seed: int = 42) -> Path:
    """Generate ~256-token valid conversations for local fast tokenizer benchmarking."""
    rng = random.Random(seed)
    words = ["hello", "world", "question", "answer", "one", "two", "three", "four", "alpha", "beta"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as fh:
        for _idx in range(rows):
            u_words = [rng.choice(words) for _ in range(120)]
            a_words = [rng.choice(words) for _ in range(125)]
            rec = {
                "messages": [
                    {"role": "user", "content": " ".join(u_words)},
                    {"role": "assistant", "content": " ".join(a_words)},
                ]
            }
            fh.write((json.dumps(rec, separators=(",", ":")) + "\n").encode("utf-8"))
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic TrainReady benchmark corpora.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--rows", type=int, default=10_000, help="Total synthetic rows.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    args = parser.parse_args()
    manifest = generate_benchmark_corpus(args.out_dir, total_rows=args.rows, seed=args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
