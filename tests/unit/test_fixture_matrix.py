"""Minimum §14 fixture matrix with independently calculated expected counts."""

from __future__ import annotations

import json
from pathlib import Path

from trainready import AuditConfig, audit


def test_minimum_fixture_matrix_exact_and_near_counts(tmp_path: Path) -> None:
    """Verify exact counts against independently calculated fixture totals (§14)."""
    # Train construction:
    # - 15 distinct valid conversations (multilingual, code, embedded newlines, mixed formats)
    # - 3 exact duplicates of valid train rows
    # - 3 repeated prompts with different answers (from distinct train rows)
    # - 5 malformed rows (bad JSON, dup key, invalid role sequence, empty content, missing disc)
    # Total train logical rows = 15 + 3 + 3 + 5 = 26; valid = 21; invalid = 5.
    distinct_valid_train: list[dict[str, object]] = [
        # 1..3: messages (multilingual, code, newlines)
        {
            "messages": [
                {"role": "system", "content": "Respond in Japanese politely."},
                {"role": "user", "content": "東京の天気はどうですか\uff1f"},
                {"role": "assistant", "content": "今日は晴れで過ごしやすい天気です。"},
            ]
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": "Write Python fibonacci:\n```python\ndef fib(n):\n    ...\n```",
                },
                {
                    "role": "assistant",
                    "content": (
                        "```python\ndef fib(n):\n    return n if n < 2 "
                        "else fib(n-1) + fib(n-2)\n```"
                    ),
                },
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "Expliquez la gravité en français\nsimplement."},
                {"role": "assistant", "content": "La gravité attire les masses entre elles."},
            ]
        },
        # 4..6: instruction format
        {
            "instruction": "Summarize SQL joins",
            "input": "INNER vs LEFT",
            "output": "INNER keeps matches; LEFT keeps all left rows.",
        },
        {"instruction": "Convert Celsius to Kelvin", "input": "0 C", "output": "273.15 K"},
        {
            "instruction": "Explain the common Arabic greeting phrase",
            "input": "",
            "output": "مرحبا means hello.",
        },
        # 7..9: prompt_completion format
        {
            "prompt": "Define idempotence in REST APIs clearly.",
            "completion": "Repeated identical requests have the same server state effect.",
        },
        {
            "prompt": "What is a deterministic finite automaton in computer science?",
            "completion": "A state machine with unique transitions per symbol.",
        },
        {
            "prompt": "List three common HTTP status codes and their meanings.",
            "completion": "200 OK, 404 Not Found, 500 Internal Server Error.",
        },
        # 10..15: additional distinct valid rows including near-positive anchor & short prompt
        {
            "prompt": (
                "Explain the core trade-off between row-oriented and column-oriented "
                "analytical storage engines for large data warehouse workloads in detail."
            ),
            "completion": (
                "Row stores optimize point writes; column stores optimize analytical scans."
            ),
        },
        {
            "prompt": (
                "Explain the core trade-off between row-oriented and column-oriented "
                "analytical storage engines for large data warehouse workloads in practice."
            ),
            "completion": "Columnar compression reduces scan I/O for aggregations.",
        },
        {
            "prompt": (
                "Compare symmetric AES encryption with asymmetric RSA key exchange algorithms."
            ),
            "completion": "AES uses a shared key; RSA uses public/private keys.",
        },
        {"prompt": "Hi", "completion": "Hello!"},  # short prompt skipped by near
        {
            "prompt": "Summarize CAP theorem in distributed databases.",
            "completion": "Consistency, Availability, Partition tolerance.",
        },
        {
            "prompt": "Explain why unit tests should isolate external network I/O.",
            "completion": "Network isolation keeps tests deterministic and fast.",
        },
    ]
    assert len(distinct_valid_train) == 15

    # 3 exact duplicates (copying rows 1, 4, 7)
    exact_dups = [distinct_valid_train[0], distinct_valid_train[3], distinct_valid_train[6]]
    # 3 repeated prompts with different answers (same prompt as rows 5, 8, 9)
    repeated_prompts = [
        {"instruction": "Convert Celsius to Kelvin", "input": "0 C", "output": "273.15 Kelvin"},
        {
            "prompt": "What is a deterministic finite automaton in computer science?",
            "completion": "An abstract machine accepting regular languages.",
        },
        {
            "prompt": "List three common HTTP status codes and their meanings.",
            "completion": "201 Created, 400 Bad Request, 503 Unavailable.",
        },
    ]
    # 5 malformed lines
    malformed_lines = [
        '{"prompt": "broken json"',  # 1: INVALID_JSON
        '{"prompt":"dup","prompt":"dup2","completion":"ok"}',  # 2: INVALID_JSON (dup key)
        json.dumps(
            {"messages": [{"role": "assistant", "content": "wrong start"}]}
        ),  # 3: INVALID_ROLE_SEQUENCE
        json.dumps({"prompt": "   \t\n", "completion": "nonempty"}),  # 4: EMPTY_CONTENT
        json.dumps({"only_unknown": 123}),  # 5: INVALID_RECORD
    ]

    train_lines = (
        [json.dumps(r, ensure_ascii=False) for r in distinct_valid_train]
        + [json.dumps(r, ensure_ascii=False) for r in exact_dups]
        + [json.dumps(r, ensure_ascii=False) for r in repeated_prompts]
        + malformed_lines
    )
    train_p = tmp_path / "matrix_train.jsonl"
    train_p.write_text("\n".join(train_lines) + "\n", encoding="utf-8")

    # Eval construction:
    # - 3 exact eval leaks (rows 1, 4, 7 from distinct_valid_train)
    # - 2 prompt-only leaks (prompt from rows 12, 14 with different answers)
    # - 1 near-positive eval leak (close to row 10)
    # - 1 near-negative clean eval row
    # - 1 short prompt eval row
    # Total eval logical rows = 8, valid = 8, invalid = 0.
    eval_rows = [
        distinct_valid_train[0],
        distinct_valid_train[3],
        distinct_valid_train[6],
        {
            "prompt": (
                "Compare symmetric AES encryption with asymmetric RSA key exchange algorithms."
            ),
            "completion": "Different eval answer A.",
        },
        {
            "prompt": "Summarize CAP theorem in distributed databases.",
            "completion": "Different eval answer B.",
        },
        {
            "prompt": (
                "Explain the core trade-off between row-oriented and column-oriented "
                "analytical storage engines for large data warehouse workloads in depth."
            ),
            "completion": "Different near-leak answer.",
        },
        {
            "prompt": (
                "Describe how B-tree page splits affect write amplification in relational "
                "databases."
            ),
            "completion": "Page splits rewrite sibling pages and parent pointers.",
        },
        {"prompt": "Ok", "completion": "Sure."},
    ]
    eval_p = tmp_path / "matrix_eval.jsonl"
    eval_p.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n", encoding="utf-8"
    )

    rep = audit(train_p, eval_path=eval_p, config=AuditConfig(near=True, near_threshold=0.75))

    # Independent ground-truth assertions
    assert rep.status == "not_ready"
    assert rep.datasets["train"].rows == 26
    assert rep.datasets["train"].valid == 21
    assert rep.datasets["train"].invalid == 5
    assert rep.datasets["train"].exact_duplicate_rows == 3
    assert rep.datasets["train"].repeated_prompt_rows == 3

    assert rep.datasets["eval"].rows == 8
    assert rep.datasets["eval"].valid == 8
    assert rep.datasets["eval"].invalid == 0

    by_code = rep.issues.by_code
    assert by_code["EXACT_DUPLICATE"] == 3
    assert by_code["REPEATED_PROMPT"] == 3
    assert by_code["EXACT_SPLIT_LEAKAGE"] == 3
    assert by_code["PROMPT_SPLIT_LEAKAGE"] == 2
    assert by_code["INVALID_JSON"] == 2
    assert by_code["INVALID_ROLE_SEQUENCE"] == 1
    assert by_code["EMPTY_CONTENT"] == 1
    assert by_code["INVALID_RECORD"] == 1
    assert by_code["NEAR_DUPLICATE"] >= 1
    assert by_code["NEAR_SPLIT_LEAKAGE"] >= 1
    assert rep.near_summary is not None
    assert rep.near_summary.skipped_short == 2  # "Hi" in train + "Ok" in eval
