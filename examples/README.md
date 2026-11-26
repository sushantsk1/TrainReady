# TrainReady Examples

`examples/train.jsonl` and `examples/eval.jsonl` are **intentionally flawed synthetic datasets** designed for offline preflight demonstration and testing.

## Documented Issue Inventory

### `examples/train.jsonl` (7 logical rows: 6 valid, 1 invalid)
- **Row 1** (`messages`): Valid multi-turn (`system`, `user`, `assistant`) conversation.
- **Row 2** (`instruction`): Valid `instruction` + `input` + `output` example.
- **Row 3** (`prompt_completion`): Valid `prompt` + `completion` pair.
- **Row 4** (`messages`): Exact canonical duplicate of Row 1 (`EXACT_DUPLICATE`, `WARNING`, `related_row=train:1`).
- **Row 5** (`prompt_completion`): Same prompt as Row 3 with a different completion (`REPEATED_PROMPT`, `INFO`, `related_row=train:3`).
- **Row 6** (`messages`): Valid longer conversation useful for demonstrating sequence/target truncation under short `--max-length` values.
- **Row 7** (`invalid`): Missing `completion` field (`INVALID_RECORD`, `ERROR`).

### `examples/eval.jsonl` (3 logical rows: 3 valid, 0 invalid)
- **Row 1** (`messages`): Clean evaluation example (no overlap with train).
- **Row 2** (`instruction`): Exact match with `train:2` (`EXACT_SPLIT_LEAKAGE`, `ERROR`, `related_row=train:2`).
- **Row 3** (`prompt_completion`): Prompt matches `train:3` with a different completion (`PROMPT_SPLIT_LEAKAGE`, `WARNING`, `related_row=train:3`).

## Offline Demo Commands

1. Dataset-only audit (works with base install, exits 3 because of errors):

```bash
trainready audit examples/train.jsonl --eval examples/eval.jsonl --out-dir reports/basic
```

2. Optional lexical near-duplicate and near-leakage audit (`trainready[near]`):

```bash
trainready audit examples/train.jsonl --eval examples/eval.jsonl --near --near-threshold 0.85 --out-dir reports/near
```

3. Build an offline local tokenizer (`trainready[model]`) and compare two lengths:

```bash
python examples/make_local_tokenizer.py --out-dir tokenizer
trainready audit examples/train.jsonl --eval examples/eval.jsonl \
  --model ./tokenizer --max-length 16 --max-length 512 --loss-mode assistant --out-dir reports/model
```

4. Inspect row 6 with `--show-text` locally:

```bash
trainready inspect examples/train.jsonl --row 6 --model ./tokenizer --max-length 16 --loss-mode assistant --show-text
```

5. Safe explicit cleaning (drops invalid Row 7 and exact duplicate Row 4; eval leakage remains in post-audit):

```bash
trainready clean examples/train.jsonl --eval examples/eval.jsonl --drop-invalid --dedupe-exact --out-dir reports/cleaned
```

## Schema Reference

`examples/report.schema.json` contains the generated JSON Schema (Draft 2020-12) for `AuditReport` (`schema_version: "1.0"`).
