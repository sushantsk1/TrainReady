"""Typer CLI wrapper for TrainReady (thin layer over the Python SDK)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated, Any, NoReturn

import typer

from trainready.api import audit, clean, get_trainready_version, inspect_sample
from trainready.config import (
    DEFAULT_ALLOW_DOWNLOAD,
    DEFAULT_FAIL_ON,
    DEFAULT_LOSS_MODE,
    DEFAULT_MAX_ISSUES,
    DEFAULT_MAX_LENGTH,
    DEFAULT_NEAR,
    DEFAULT_NEAR_THRESHOLD,
    DEFAULT_TRUNCATION,
    CleanConfig,
    build_audit_config,
    load_toml_audit_dict,
)
from trainready.errors import (
    AuditFailedError,
    ConfigError,
    IncompleteAnalysisError,
    TrainReadyError,
)
from trainready.reporting import (
    print_audit_terminal,
    print_clean_terminal,
    print_inspect_terminal,
    render_audit_json,
    render_error_json,
    render_inspect_json,
    validate_new_out_dir,
)
from trainready.types import FailOnLevel, LossMode, TruncationSide

app = typer.Typer(
    name="trainready",
    help="Local-first, CPU-first dataset preflight tool for text SFT of causal language models.",
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"trainready {get_trainready_version()}")
        raise typer.Exit(code=0)


@app.callback()
def _root_callback(
    version: Annotated[
        bool,
        typer.Option(
            "--version",
            callback=_version_callback,
            is_eager=True,
            help="Show TrainReady version and exit.",
        ),
    ] = False,
) -> None:
    _ = version


def _is_cli_supplied(ctx: typer.Context, param_name: str) -> bool:
    src = ctx.get_parameter_source(param_name)
    return src is not None and src.name == "COMMANDLINE"


def _exit_with_error(exc: TrainReadyError, *, json_mode: bool) -> NoReturn:
    code_num = 2 if isinstance(exc, ConfigError) else 1
    if json_mode and code_num == 1:
        sys.stdout.write(render_error_json(exc.code, exc.message) + "\n")
        sys.stdout.flush()
    else:
        sys.stderr.write(f"Error [{exc.code}]: {exc.message}\n")
        sys.stderr.flush()
    raise typer.Exit(code=code_num)


def _exit_unexpected(*, json_mode: bool) -> NoReturn:
    if json_mode:
        sys.stdout.write(
            render_error_json("INTERNAL_ERROR", "An unexpected operational error occurred.") + "\n"
        )
        sys.stdout.flush()
    else:
        sys.stderr.write("Error [INTERNAL_ERROR]: An unexpected operational error occurred.\n")
        sys.stderr.flush()
    raise typer.Exit(code=1)


@app.command("audit")
def audit_command(
    ctx: typer.Context,
    train_path: Annotated[Path, typer.Argument(help="Path to local training dataset file.")],
    eval_path: Annotated[
        Path | None,
        typer.Option("--eval", help="Optional path to local evaluation dataset file."),
    ] = None,
    models: Annotated[
        list[str] | None,
        typer.Option("--model", help="Local tokenizer dir or HF repo ID[@rev] (up to 3)."),
    ] = None,
    max_lengths: Annotated[
        list[int] | None,
        typer.Option("--max-length", help="Configured sequence max length (up to 3)."),
    ] = None,
    loss_mode: Annotated[
        LossMode,
        typer.Option("--loss-mode", help="Supervision loss policy: assistant or all."),
    ] = DEFAULT_LOSS_MODE,
    truncation: Annotated[
        TruncationSide,
        typer.Option("--truncation", help="Truncation side: right or left."),
    ] = DEFAULT_TRUNCATION,
    allow_download: Annotated[
        bool,
        typer.Option(
            "--allow-download/--no-allow-download",
            help="Permit downloading public tokenizer/template files from Hugging Face Hub.",
        ),
    ] = DEFAULT_ALLOW_DOWNLOAD,
    near: Annotated[
        bool,
        typer.Option(
            "--near/--no-near",
            help="Enable optional lexical MinHash near-duplicate and near-leakage checks.",
        ),
    ] = DEFAULT_NEAR,
    near_threshold: Annotated[
        float,
        typer.Option("--near-threshold", help="Jaccard threshold for --near (0.50-0.99)."),
    ] = DEFAULT_NEAR_THRESHOLD,
    max_issues: Annotated[
        int,
        typer.Option("--max-issues", help="Maximum issue examples retained in report (0-10000)."),
    ] = DEFAULT_MAX_ISSUES,
    fail_on: Annotated[
        FailOnLevel,
        typer.Option("--fail-on", help="Exit 3 threshold: error or warning."),
    ] = DEFAULT_FAIL_ON,
    out_dir: Annotated[
        Path | None,
        typer.Option("--out-dir", help="New directory path for report.json and report.html."),
    ] = None,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON report to stdout with no human text."),
    ] = False,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Optional TOML configuration file."),
    ] = None,
) -> None:
    """Audit a training dataset (and optional eval split / tokenizers)."""
    try:
        merged: dict[str, Any] = {}
        if config_path is not None:
            merged.update(load_toml_audit_dict(config_path))

        if _is_cli_supplied(ctx, "models"):
            merged["models"] = list(models or [])
        if _is_cli_supplied(ctx, "max_lengths"):
            merged["max_lengths"] = list(max_lengths or [])
        if _is_cli_supplied(ctx, "loss_mode"):
            merged["loss_mode"] = loss_mode
        if _is_cli_supplied(ctx, "truncation"):
            merged["truncation"] = truncation
        if _is_cli_supplied(ctx, "allow_download"):
            merged["allow_download"] = allow_download
        if _is_cli_supplied(ctx, "near"):
            merged["near"] = near
        if _is_cli_supplied(ctx, "near_threshold"):
            merged["near_threshold"] = near_threshold
        if _is_cli_supplied(ctx, "max_issues"):
            merged["max_issues"] = max_issues
        if _is_cli_supplied(ctx, "fail_on"):
            merged["fail_on"] = fail_on

        resolved_models = merged.get("models", [])
        if not resolved_models:
            for p_name in ("max_lengths", "loss_mode", "truncation", "allow_download"):
                if _is_cli_supplied(ctx, p_name):
                    raise ConfigError(
                        "MODEL_OPTION_WITHOUT_MODEL",
                        f"Option '--{p_name.replace('_', '-')}' cannot be used without '--model'.",
                    )

        resolved_near = merged.get("near", DEFAULT_NEAR)
        if not resolved_near and _is_cli_supplied(ctx, "near_threshold"):
            raise ConfigError(
                "NEAR_THRESHOLD_WITHOUT_NEAR",
                "Option '--near-threshold' requires '--near'.",
            )

        cfg = build_audit_config(merged)

        if out_dir is not None:
            validate_new_out_dir(out_dir)

        report = audit(train_path, eval_path=eval_path, config=cfg)

        if out_dir is not None:
            report.write(out_dir)

        if json_output:
            sys.stdout.write(render_audit_json(report))
            sys.stdout.flush()
        else:
            print_audit_terminal(report, out_dir=out_dir)

        try:
            report.raise_for_issues(fail_on=cfg.fail_on)
        except IncompleteAnalysisError:
            raise typer.Exit(code=4) from None
        except AuditFailedError:
            raise typer.Exit(code=3) from None

    except typer.Exit:
        raise
    except KeyboardInterrupt:
        sys.stderr.write("Interrupted.\n")
        raise typer.Exit(code=130) from None
    except TrainReadyError as exc:
        _exit_with_error(exc, json_mode=json_output)
    except Exception:
        _exit_unexpected(json_mode=json_output)


@app.command("inspect")
def inspect_command(
    ctx: typer.Context,
    train_path: Annotated[Path, typer.Argument(help="Path to local training dataset file.")],
    row: Annotated[int, typer.Option("--row", help="1-based logical row index to inspect.")],
    models: Annotated[
        list[str] | None,
        typer.Option("--model", help="Exactly one local tokenizer dir or HF repo ID[@rev]."),
    ] = None,
    max_lengths: Annotated[
        list[int] | None,
        typer.Option("--max-length", help="Exactly one sequence max length."),
    ] = None,
    loss_mode: Annotated[
        LossMode,
        typer.Option("--loss-mode", help="Supervision loss policy: assistant or all."),
    ] = DEFAULT_LOSS_MODE,
    truncation: Annotated[
        TruncationSide,
        typer.Option("--truncation", help="Truncation side: right or left."),
    ] = DEFAULT_TRUNCATION,
    allow_download: Annotated[
        bool,
        typer.Option(
            "--allow-download/--no-allow-download",
            help="Permit downloading public tokenizer/template files from Hugging Face Hub.",
        ),
    ] = DEFAULT_ALLOW_DOWNLOAD,
    show_text: Annotated[
        bool,
        typer.Option(
            "--show-text", help="Include raw messages, token IDs, and decoded tokens on stdout."
        ),
    ] = False,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON inspection result to stdout."),
    ] = False,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Optional TOML configuration file."),
    ] = None,
) -> None:
    """Inspect tokenization, loss mask, and truncation for a single logical row."""
    try:
        merged: dict[str, Any] = {}
        if config_path is not None:
            toml_dict = load_toml_audit_dict(config_path)
            incompatible = set(toml_dict.keys()) - {
                "models",
                "max_lengths",
                "loss_mode",
                "truncation",
                "allow_download",
            }
            if incompatible:
                raise ConfigError(
                    "INCOMPATIBLE_INSPECT_CONFIG",
                    f"TOML keys incompatible with inspect: {', '.join(sorted(incompatible))}.",
                )
            merged.update(toml_dict)

        if _is_cli_supplied(ctx, "models"):
            merged["models"] = list(models or [])
        if _is_cli_supplied(ctx, "max_lengths"):
            merged["max_lengths"] = list(max_lengths or [])
        if _is_cli_supplied(ctx, "loss_mode"):
            merged["loss_mode"] = loss_mode
        if _is_cli_supplied(ctx, "truncation"):
            merged["truncation"] = truncation
        if _is_cli_supplied(ctx, "allow_download"):
            merged["allow_download"] = allow_download

        resolved_models = merged.get("models", [])
        if len(resolved_models) != 1:
            raise ConfigError(
                "INVALID_INSPECT_CONFIG",
                "inspect requires exactly one --model (from CLI or --config).",
            )
        resolved_lengths = merged.get("max_lengths", [DEFAULT_MAX_LENGTH])
        if len(resolved_lengths) != 1:
            raise ConfigError(
                "INVALID_INSPECT_CONFIG",
                "inspect requires exactly one --max-length (from CLI or --config).",
            )

        cfg = build_audit_config(merged)
        result = inspect_sample(train_path, row=row, config=cfg, show_text=show_text)

        if json_output:
            sys.stdout.write(render_inspect_json(result))
            sys.stdout.flush()
        else:
            print_inspect_terminal(result)

        if result.coverage == "incomplete":
            raise typer.Exit(code=4)
        if not result.valid or any(i.severity == "ERROR" for i in result.issues):
            raise typer.Exit(code=3)

    except typer.Exit:
        raise
    except KeyboardInterrupt:
        sys.stderr.write("Interrupted.\n")
        raise typer.Exit(code=130) from None
    except TrainReadyError as exc:
        _exit_with_error(exc, json_mode=json_output)
    except Exception:
        _exit_unexpected(json_mode=json_output)


@app.command("clean")
def clean_command(
    ctx: typer.Context,
    train_path: Annotated[Path, typer.Argument(help="Path to local training dataset file.")],
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="New output directory for cleaned files.")
    ],
    eval_path: Annotated[
        Path | None,
        typer.Option(
            "--eval", help="Optional read-only evaluation dataset path for pre/post audit."
        ),
    ] = None,
    drop_invalid: Annotated[
        bool,
        typer.Option("--drop-invalid", help="Drop structurally invalid training rows."),
    ] = False,
    dedupe_exact: Annotated[
        bool,
        typer.Option(
            "--dedupe-exact", help="Keep earliest canonical training row and drop exact duplicates."
        ),
    ] = False,
    allow_drop_extra_fields: Annotated[
        bool,
        typer.Option(
            "--allow-drop-extra-fields",
            help="Explicitly consent to omitting unknown top-level metadata in canonical export.",
        ),
    ] = False,
    max_issues: Annotated[
        int,
        typer.Option("--max-issues", help="Maximum issue examples retained in report (0-10000)."),
    ] = DEFAULT_MAX_ISSUES,
    fail_on: Annotated[
        FailOnLevel,
        typer.Option("--fail-on", help="Exit 3 threshold for post-audit: error or warning."),
    ] = DEFAULT_FAIL_ON,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit JSON CleanResult manifest to stdout."),
    ] = False,
    config_path: Annotated[
        Path | None,
        typer.Option("--config", help="Optional TOML configuration file (dataset-only keys only)."),
    ] = None,
) -> None:
    """Safely drop invalid rows and/or exact duplicates into a new output directory."""
    try:
        merged: dict[str, Any] = {}
        if config_path is not None:
            toml_dict = load_toml_audit_dict(config_path)
            disallowed = set(toml_dict.keys()) & {
                "models",
                "max_lengths",
                "loss_mode",
                "truncation",
                "allow_download",
                "near",
                "near_threshold",
            }
            if disallowed:
                raise ConfigError(
                    "INCOMPATIBLE_CLEAN_CONFIG",
                    f"TOML keys not supported by clean: {', '.join(sorted(disallowed))}.",
                )
            merged.update(toml_dict)

        if _is_cli_supplied(ctx, "max_issues"):
            merged["max_issues"] = max_issues
        if _is_cli_supplied(ctx, "fail_on"):
            merged["fail_on"] = fail_on

        try:
            clean_cfg = CleanConfig.model_validate(
                {
                    "drop_invalid": drop_invalid,
                    "dedupe_exact": dedupe_exact,
                    "allow_drop_extra_fields": allow_drop_extra_fields,
                    "max_issues": merged.get("max_issues", DEFAULT_MAX_ISSUES),
                    "fail_on": merged.get("fail_on", DEFAULT_FAIL_ON),
                }
            )
        except Exception as exc:
            msg = (
                exc.errors()[0]["msg"]
                if hasattr(exc, "errors") and callable(exc.errors) and exc.errors()
                else str(exc)
            )
            raise ConfigError(
                "CONFIG_INVALID_VALUE", f"Invalid clean configuration: {msg}"
            ) from exc

        result = clean(train_path, eval_path=eval_path, out_dir=out_dir, config=clean_cfg)

        if json_output:
            sys.stdout.write(
                json.dumps(
                    result.manifest.model_dump(mode="json"),
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                + "\n"
            )
            sys.stdout.flush()
        else:
            print_clean_terminal(result)

        try:
            result.post_audit.raise_for_issues(fail_on=clean_cfg.fail_on)
        except IncompleteAnalysisError:
            raise typer.Exit(code=4) from None
        except AuditFailedError:
            raise typer.Exit(code=3) from None

    except typer.Exit:
        raise
    except KeyboardInterrupt:
        sys.stderr.write("Interrupted.\n")
        raise typer.Exit(code=130) from None
    except TrainReadyError as exc:
        _exit_with_error(exc, json_mode=json_output)
    except Exception:
        _exit_unexpected(json_mode=json_output)


def main() -> None:
    """CLI entrypoint registered in pyproject.toml."""
    try:
        rv = app(standalone_mode=False)
        if isinstance(rv, int):
            sys.exit(rv)
    except typer.Exit as exc:
        sys.exit(exc.exit_code)
    except typer.TyperException as exc:
        show_fn = getattr(exc, "show", None)
        if callable(show_fn):
            show_fn()
        else:
            sys.stderr.write(f"Usage error: {exc}\n")
        exit_code = getattr(exc, "exit_code", 2)
        sys.exit(exit_code if isinstance(exit_code, int) else 2)
    except KeyboardInterrupt:
        sys.stderr.write("Interrupted.\n")
        sys.exit(130)
