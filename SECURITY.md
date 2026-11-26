# Security Policy

## Scope and Trust Model

TrainReady is a local-first CLI and Python SDK for preflight auditing of local text SFT datasets and trusted tokenizer configurations.

- **No network access by default**: Tokenizer loading defaults to `local_files_only=True`, `trust_remote_code=False`, `token=False`. Network downloads from Hugging Face Hub occur only when `--allow-download` (`allow_download=True`) is explicitly passed.
- **Telemetry disabled**: Before importing `transformers` or `huggingface_hub` inside `trainready.model.adapter`, TrainReady sets `HF_HUB_DISABLE_TELEMETRY=1` and `DISABLE_TELEMETRY=1` (via `os.environ.setdefault`) and never initializes any TrainReady telemetry.
- **No raw sample leakage in audit reports**: Audit JSON/HTML reports and operational errors do not include raw dataset text, cryptographic hashes, exception tracebacks, or local filesystem paths. Use `trainready inspect --show-text` and `trainready clean` (`cleaned.jsonl`) only locally when explicit text output is desired; TrainReady does not include a PII detector or claim anonymization.
- **Template execution boundary**: Jinja chat templates execute via Transformers' sandboxed Jinja environment with a 2 MiB streaming UTF-8 output guard during preflight and a 131,072 untruncated token cap. Only trusted deterministic tokenizer artifacts are supported; v1 does not provide worker-process sandboxing against hostile templates, expensive intermediate Jinja expressions, or adversarial CSV/Parquet/tokenizer decoder allocations.
- **Temporary workspace cleanup**: Temporary spools and staging directories are created with restrictive permissions (`0700` on POSIX) and removed on normal exit, error, or Ctrl-C (`SIGINT`). Abrupt `SIGKILL` or power loss may leave temporary `trainready_*` directories in the system temporary directory, which can be safely deleted.

## Reporting a Vulnerability

Please report suspected security issues privately to the maintainers before public disclosure.
