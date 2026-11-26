# Contributing to TrainReady

Thank you for your interest in contributing to TrainReady!

## Development Setup

```bash
uv sync --all-extras --group dev
uv run pytest
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run mypy src/trainready
```

## Design Principles

- **Base-only guarantee**: The core package (`trainready`) must import and run dataset-only
  audits and `clean` without `transformers`, `jinja2`, `datasketch`, `pyarrow`, `numpy`, or
  network access.
- **No model weights or training**: Core checks operate only on datasets and tokenizer/template
  artifacts (`trust_remote_code=False`, `token=False`).
- **Explicit limitations**: Native mask validity and target retention are structural checks,
  not proof of semantic supervision correctness.
