# TrainReady

**TrainReady** is a local-first, CPU-first dataset preflight tool for **text-based supervised fine-tuning (SFT) of causal language models**.

## What It Does & Does Not Do

**What TrainReady does:**
1. Validates structural integrity across `.jsonl`, `.json` (streamed arrays), `.csv`, and optional `.parquet` inputs in three text SFT schemas (`messages`, `instruction`, `prompt`+`completion`).
2. Detects exact full-row duplicates, repeated prompts with differing completions, and cross-split exact/prompt leakage using SHA-256 digests.
3. Optionally runs bounded lexical MinHash/LSH near-duplicate and near-split-leakage detection (`--near`).
4. Optionally loads up to 3 local or explicitly downloaded fast tokenizers (`--model`, `trust_remote_code=False`, `token=False`) and compares up to 3 sequence lengths under reference profile `native-sft-v1` (`packing=false`, `padding=false`).
5. Inspects per-token native `{% generation %}` loss masks and causal next-token effective targets (`inspect`), and safely exports canonical `cleaned.jsonl` with a full `row_map.jsonl` and pre/post audits (`clean`).

**What TrainReady does NOT do:**
- **No model training, weights, GPU orchestration, or LLM calls**: `training_performed=false` always. Dataset readiness does not guarantee fine-tuning convergence or model quality.
- **No semantic verification**: Native mask validation checks structural `{% generation %}` support and shape only. `semantic_supervision_verified=false` and `assistant_answer_preservation_verified=false` are always reported.
- **No trainer patching or parity guarantee**: Does not emulate TRL/Unsloth/Axolotl template patches, packing, padding, or custom collators.
- **No DPO/RL/multimodal/tool-call schemas**: Text-only causal SFT in v1.
- **No automatic PII redaction or silent deduplication of near matches / eval leakage**.

## Architecture

```text
  Inputs (.jsonl / .json / .csv / .parquet)
         │
         ▼
  Streaming Readers (io/readers.py)  ──▶  Normalizer & Canonical Hash (io/normalize.py)
         │                                       │
         ▼                                       ▼
  Checks (schema, exact, leakage, optional near w/ PrivateWorkspace spool)
         │
         ▼
  Optional Model Comparison Engine (model/adapter.py -> 2 MiB Jinja preflight -> apply_chat_template -> prefix-sum slice analysis)
         │
         ▼
  Aggregated Reporting (reporting/aggregate.py -> JSON, self-contained HTML, Rich terminal)
```

## Installation

```bash
# Base install (dataset-only audit and clean; zero Transformers/NumPy/PyTorch/network)
pip install .

# Optional extras
pip install '.[model,near]'
pip install '.[all]'
```

For local development:

```bash
uv sync --all-extras --group dev
uv run trainready --help
```

## 30-Second Offline Quickstart

```bash
# 1. Dataset-only audit on the intentionally flawed example dataset (exits 3 on errors)
trainready audit examples/train.jsonl --eval examples/eval.jsonl --out-dir reports/basic

# 2. Safe explicit cleaning (writes cleaned.jsonl, before.json, after.json, after.html, manifest.json, row_map.jsonl)
trainready clean examples/train.jsonl --eval examples/eval.jsonl --drop-invalid --dedupe-exact --out-dir reports/cleaned
```

## Supported Row Schemas

TrainReady auto-detects per row (mixed formats allowed within a file):

```json
{"messages":[{"role":"system","content":"Be concise."},{"role":"user","content":"Capital of France?"},{"role":"assistant","content":"Paris."}]}
{"instruction":"Translate to French","input":"Good morning","output":"Bonjour"}
{"prompt":"Capital of France?","completion":"Paris."}
```

- `messages`: optional single `system` at index 0, followed by alternating `user`/`assistant` turns ending in `assistant` with non-whitespace string content.
- `instruction` + `output` (+ optional `input`): converted to `[user, assistant]` (`instruction + "\n\n" + input` when `input` is nonblank).
- `prompt` + `completion`: explicitly converted to one `[user, assistant]` pair.

## CLI Reference & Exit Codes

```bash
# Optional lexical near-duplicate and near-leakage audit
trainready audit examples/train.jsonl --eval examples/eval.jsonl --near --near-threshold 0.85 --out-dir reports/near

# Model-aware comparison (local tokenizer dir, or HF repo[@rev] with explicit --allow-download)
trainready audit examples/train.jsonl --eval examples/eval.jsonl \
  --model ./tokenizer --max-length 16 --max-length 512 --loss-mode assistant --out-dir reports/model

# Single-row inspection (use --show-text only locally)
trainready inspect examples/train.jsonl --row 6 --model ./tokenizer --max-length 16 --loss-mode assistant --show-text
```

Optional TOML config (`--config examples/trainready.toml`, root `[audit]` table only): CLI flags override TOML keys, and repeated CLI lists replace configured lists.

| Exit Code | Meaning |
|---:|---|
| `0` | Requested checks completed; severity below `--fail-on` threshold (`ready`, or `review` when `--fail-on error`) |
| `1` | Operational failure (missing/invalid container, global limit, missing extra, existing `--out-dir`) |
| `2` | CLI or TOML configuration usage error |
| `3` | Audit completed with `ERROR` issues (or `WARNING` when `--fail-on warning`) |
| `4` | Requested analysis incomplete (unavailable tokenizer/template/mask, preflight/token limits, capped near search); takes precedence over `3` |
| `130` | Interrupted (`SIGINT`) |

## Example Generated Report Output

Running `trainready audit examples/train.jsonl --eval examples/eval.jsonl --out-dir reports/basic --json` produces `report.json` (conforming to [`examples/report.schema.json`](examples/report.schema.json)) and self-contained offline `report.html`:

```json
{
  "schema_version": "1.0",
  "trainready_version": "0.1.0",
  "profile": "native-sft-v1",
  "status": "not_ready",
  "training_performed": false,
  "semantic_supervision_verified": false,
  "assistant_answer_preservation_verified": false,
  "scope": "dataset_only",
  "datasets": {
    "train": {
      "rows": 7, "valid": 6, "invalid": 1, "blank_lines": 0,
      "source_formats": {"messages": 3, "instruction": 1, "prompt_completion": 2},
      "exact_duplicate_rows": 1, "repeated_prompt_rows": 1
    },
    "eval": {
      "rows": 3, "valid": 3, "invalid": 0, "blank_lines": 0,
      "source_formats": {"messages": 1, "instruction": 1, "prompt_completion": 1}
    }
  },
  "coverage": {
    "schema": "completed", "exact": "completed", "leakage": "completed",
    "near": "not_requested", "model": "not_requested", "targets": "not_requested"
  },
  "issues": {
    "by_severity": {"ERROR": 2, "WARNING": 2, "INFO": 1},
    "by_code": {
      "INVALID_RECORD": 1, "EXACT_SPLIT_LEAKAGE": 1,
      "EXACT_DUPLICATE": 1, "PROMPT_SPLIT_LEAKAGE": 1, "REPEATED_PROMPT": 1
    },
    "examples_omitted": 0
  }
}
```

The static `report.html` renders status/scope badges, `"No model training performed"`, `"Unassessed is not zero"`, check coverage, split metrics, model comparisons, static recommendations, limitations (even when `status == "ready"`), and escaped issue examples with zero JavaScript or external requests.

## Interpreting Results, Similarity & Supervision Semantics

- **`status` vs `coverage`**: `not_ready` (any `ERROR`) > `incomplete` (any requested check `incomplete`) > `review` (any `WARNING`) > `ready`. Incomplete checks never count as passing; **unassessed is not zero**.
- **Exact vs Lexical Similarity**: Exact duplicate/leakage checks use SHA-256 over canonicalized message bytes (`exact` preserves whitespace/casing). Optional `--near` uses MinHash (128 permutations, seed 42) + LSH over NFKC/casefolded/whitespace-collapsed role-tagged prompt shingles, verified by exact Jaccard (`>= near_threshold`). Approximate LSH can miss similar pairs even when coverage is `completed`, and does not detect semantic paraphrases.
- **Native Mask & Causal Targets (`native-sft-v1`)**:
  - In `assistant` mode, TrainReady checks Jinja AST for `{% generation %}` blocks and requests `return_assistant_tokens_mask=True`. Active positions at sequence index `>= 1` count as **effective causal targets** (index 0 has no prior token).
  - Neither native mask validity nor retained target counts verify semantic correctness or assistant-answer preservation (`semantic_supervision_verified=false`, `assistant_answer_preservation_verified=false`). In `all` mode, every retained position at index `>= 1` counts even if the assistant answer was truncated away.
  - Always compare with your actual trainer (`TRL`, `Axolotl`, `Unsloth`, etc.) before fine-tuning.

## Privacy, Resource Limits & Execution Risks

- **Privacy & Telemetry**: Reports and error messages never export raw dataset text, prompt hashes, token IDs, or local paths. `HF_HUB_DISABLE_TELEMETRY=1` and `DISABLE_TELEMETRY=1` are set before importing `transformers` / `huggingface_hub`. Note that `cleaned.jsonl` and `inspect --show-text` intentionally emit dataset text locally; TrainReady has no PII detector and does not anonymize data.
- **Fixed v1 Limits**: 256 MiB per input file; 100,000 total records; 1 MiB per record; 65,536 chars/field; 128 messages/conversation; JSON nesting depth 64; 256 CSV columns; 64 MiB Parquet row groups; 2 MiB UTF-8 streaming render preflight cap; 131,072 untruncated tokens; up to 3 models × 3 lengths (16–131,072); 10,000 unique prompts / 2,048 shingles / 100 candidates for `--near`; 1 GiB combined temporary workspace budget.
- **Remaining Allocation & Execution Risks**: The 2 MiB streaming preflight check, 131,072 token cap, and 1 GiB workspace budget are **acceptance guards for trusted deterministic templates and local files**, not a hard worker-process sandbox. Large single Jinja chunks, expensive intermediate Jinja expressions, CSV/Parquet decoder internals, and tokenizer internals may allocate beyond logical record bounds before checks reject them.

## 5-Minute Portfolio Demo

```bash
# 1. Inspect the intentionally flawed synthetic dataset inventory
cat examples/README.md

# 2. Run dataset-only CLI audit to surface invalid row, duplicate, and eval leakage (exits 3)
trainready audit examples/train.jsonl --eval examples/eval.jsonl --out-dir reports/demo_basic

# 3. Build a local offline fast tokenizer and compare two sequence lengths
python examples/make_local_tokenizer.py --out-dir tokenizer
trainready audit examples/train.jsonl --eval examples/eval.jsonl \
  --model ./tokenizer --max-length 16 --max-length 512 --loss-mode assistant --out-dir reports/demo_model

# 4. Inspect row 6 at max_length=16 to see native mask vs causal effective targets
trainready inspect examples/train.jsonl --row 6 --model ./tokenizer --max-length 16 --loss-mode assistant --show-text

# 5. Clean invalid & exact-duplicate training rows; observe post-audit still flags eval leakage
trainready clean examples/train.jsonl --eval examples/eval.jsonl --drop-invalid --dedupe-exact --out-dir reports/demo_cleaned

# 6. Open reports/demo_model/report.html offline and run tests
pytest -m "not performance"
```

## Measured Benchmark Snapshot (`scripts/benchmark.py`)

Measured on `Windows-11-10.0.26200-SP0` (12 logical CPUs, Python `3.12.16`, `pydantic 2.14.4`, `ijson 3.6.0`, `transformers 4.57.6`, `datasketch 2.0.0`, `psutil 7.2.2`), 1 warm-up + 3 measured fresh-process runs with synthetic seed-42 data (~954 B/row, 5% exact dupes, 1% invalid, 1% eval overlap):

| Scenario | Measured Result | Reference Target (§13) |
|---|---|---|
| Cold start (`python -m trainready --help`) | `2.27 s` median (`5.2 MiB` max RSS) | `<= 2 s` on 4-core Linux SSD |
| Dataset-only 1k / 10k / 100k | `1.82 s` / `4.26 s` / `43.69 s` median; `116.4 MiB` max RSS (`10.25×` 10k→100k scaling) | `<= 30 s` on Linux SSD; `<= 300 MiB`; `<= 15×` scaling |
| Near search (`10k` unique ~40-word prompts) | `44.59 s` median; `132.6 MiB` max RSS; `0` capped queries | `<= 180 s`; `<= 600 MiB` |
| Model analysis (`10k` ~256-tok rows, local fast tok, 3 lengths) | `34.40 s` median; `86.4 MiB` max RSS | `<= 120 s`; `<= 600 MiB` |
| Report size (`100k` rows / `199,999` issue events, 1,000 examples) | `0.597 MiB` combined (`405,316` B JSON + `220,679` B HTML) | `<= 5 MiB` combined |

Note: Cold start (`2.27 s`) and 100k dataset-only wall time (`43.69 s`) exceeded the Linux reference targets on this Windows 11 environment due to Python process startup overhead and per-row JSON duplicate-key hook / Pydantic validation overhead; memory (`116.4 MiB`) and 10k→100k scaling (`10.25×`) remained well within bounds.

## Contributing & Roadmap

See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`SECURITY.md`](SECURITY.md).

**Potential post-v1 roadmap (explicitly out of v1.0 scope):**
- Worker-process sandboxing with OS memory/CPU timeouts for untrusted chat templates
- Streaming C-accelerated JSON duplicate-key parsing to improve 100k dataset-only wall time
- Optional trainer-specific adapter profiles and preference/multimodal schema extensions
