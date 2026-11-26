"""Public Python SDK entrypoints: audit(), inspect_sample(), and clean()."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from os import PathLike
from pathlib import Path

from trainready.checks import (
    ExactSplitTracker,
    NearDuplicateEngine,
    SplitAccumulator,
    check_exact_split_leakage,
    check_split_structural_totals,
    ensure_near_dependency,
)
from trainready.config import (
    INSPECT_EDGE_POSITIONS,
    INSPECT_MAX_POSITIONS,
    AuditConfig,
    CleanConfig,
    sanitize_config_for_report,
)
from trainready.errors import ConfigError
from trainready.io import (
    PrivateWorkspace,
    StreamState,
    TotalRecordCounter,
    make_issue,
    stream_dataset,
    validate_input_paths,
)
from trainready.model import (
    LoadedModelAdapter,
    ModelComparisonEngine,
    analyze_sequence_slice,
    compute_prefix_sums,
    ensure_model_dependencies,
    evaluate_slice_issues,
    parse_model_spec,
)
from trainready.reporting import (
    IssueCollector,
    build_limitations,
    build_recommendations,
    compute_audit_status,
)
from trainready.types import (
    AuditReport,
    AuditScope,
    CheckCoverage,
    CleanResult,
    CoverageStatus,
    InspectPosition,
    InspectResult,
    Issue,
    MaskValidationStatus,
    NearSummary,
    ReportConfig,
    SplitName,
    SplitStats,
)


def get_trainready_version() -> str:
    try:
        return version("trainready")
    except PackageNotFoundError:
        return "0.1.0"


def audit(
    train_path: str | PathLike[str],
    *,
    eval_path: str | PathLike[str] | None = None,
    config: AuditConfig | None = None,
) -> AuditReport:
    """Run a local-first dataset (and optional model-aware) preflight audit."""
    cfg = config if config is not None else AuditConfig()
    if not isinstance(cfg, AuditConfig):
        raise ConfigError("CONFIG_INVALID_TYPE", "config must be an AuditConfig instance.")

    # Fail fast on missing optional extras or invalid model specs before streaming
    if cfg.near:
        ensure_near_dependency()
    if cfg.models:
        ensure_model_dependencies()
        for spec in cfg.models:
            parse_model_spec(spec)

    train_p, eval_p = validate_input_paths(Path(train_path), Path(eval_path) if eval_path else None)
    splits: tuple[SplitName, ...] = ("train", "eval") if eval_p is not None else ("train",)

    model_engine: ModelComparisonEngine | None = (
        ModelComparisonEngine(cfg, splits) if cfg.models else None
    )

    collector = IssueCollector(cfg.max_issues)
    if model_engine is not None:
        collector.extend(model_engine.initial_issues)

    split_accs: dict[SplitName, SplitAccumulator] = {sp: SplitAccumulator() for sp in splits}
    train_exact = ExactSplitTracker()
    eval_exact = ExactSplitTracker() if eval_p is not None else None
    total_counter = TotalRecordCounter()

    def _run_passes(near_engine: NearDuplicateEngine | None) -> None:
        # Stream train
        train_state = StreamState()
        train_acc = split_accs["train"]
        for outcome in stream_dataset(train_p, "train", train_state, total_counter):
            for iss in outcome.issues:
                collector.add(iss)
                train_acc.record_issue(iss)

            if outcome.record is not None:
                rec = outcome.record
                train_acc.observe_valid(rec)

                for iss in train_exact.observe(rec):
                    collector.add(iss)
                    train_acc.record_issue(iss)

                if near_engine is not None:
                    for iss in near_engine.observe_train(rec):
                        collector.add(iss)
                        train_acc.record_issue(iss)

                if model_engine is not None:
                    for iss in model_engine.observe_valid_record(rec):
                        collector.add(iss)
                        train_acc.record_issue(iss)

        train_acc.logical_rows = train_state.logical_rows
        train_acc.valid_rows = train_state.valid_rows
        train_acc.invalid_rows = train_state.invalid_rows
        train_acc.blank_lines = train_state.blank_lines
        train_acc.exact_duplicate_rows = train_exact.exact_duplicate_rows
        train_acc.repeated_prompt_rows = train_exact.repeated_prompt_rows

        for iss in check_split_structural_totals(
            "train",
            logical_rows=train_state.logical_rows,
            valid_rows=train_state.valid_rows,
        ):
            collector.add(iss)
            train_acc.record_issue(iss)

        # Stream eval if supplied
        if eval_p is not None and eval_exact is not None:
            eval_state = StreamState()
            eval_acc = split_accs["eval"]
            for outcome in stream_dataset(eval_p, "eval", eval_state, total_counter):
                for iss in outcome.issues:
                    collector.add(iss)
                    eval_acc.record_issue(iss)

                if outcome.record is not None:
                    rec = outcome.record
                    eval_acc.observe_valid(rec)

                    for iss in eval_exact.observe(rec):
                        collector.add(iss)
                        eval_acc.record_issue(iss)

                    for iss in check_exact_split_leakage(rec, train_exact):
                        collector.add(iss)
                        eval_acc.record_issue(iss)

                    if near_engine is not None:
                        for iss in near_engine.observe_eval(rec):
                            collector.add(iss)
                            eval_acc.record_issue(iss)

                    if model_engine is not None:
                        for iss in model_engine.observe_valid_record(rec):
                            collector.add(iss)
                            eval_acc.record_issue(iss)

            eval_acc.logical_rows = eval_state.logical_rows
            eval_acc.valid_rows = eval_state.valid_rows
            eval_acc.invalid_rows = eval_state.invalid_rows
            eval_acc.blank_lines = eval_state.blank_lines
            eval_acc.exact_duplicate_rows = eval_exact.exact_duplicate_rows
            eval_acc.repeated_prompt_rows = eval_exact.repeated_prompt_rows

            for iss in check_split_structural_totals(
                "eval",
                logical_rows=eval_state.logical_rows,
                valid_rows=eval_state.valid_rows,
            ):
                collector.add(iss)
                eval_acc.record_issue(iss)

    near_summary: NearSummary | None
    if cfg.near:
        with PrivateWorkspace() as ws:
            spool = ws.open_spool("near_prompts.jsonl")
            try:
                near_engine = NearDuplicateEngine(threshold=cfg.near_threshold, spool=spool)
                _run_passes(near_engine)
                collector.extend(near_engine.finalize_issues())
                near_summary = near_engine.summary()
                near_cov: CoverageStatus = "incomplete" if near_engine.incomplete else "completed"
            finally:
                spool.close()
    else:
        _run_passes(None)
        near_summary = None
        near_cov = "not_requested"

    leakage_cov: CoverageStatus = "completed" if eval_p is not None else "not_requested"
    total_valid_rows = sum(acc.valid_rows for acc in split_accs.values())

    if model_engine is not None:
        model_cov, target_cov = model_engine.coverages(total_valid_rows=total_valid_rows)
        models_meta = model_engine.model_metadata_list()
        comparison_cells = model_engine.build_comparison()
        unequal_splits = model_engine.has_unequal_cell_coverage(comparison_cells)
        model_labels = {i: a.sanitized_id for i, a in enumerate(model_engine.adapters)}
    else:
        model_cov = "not_requested"
        target_cov = "not_requested"
        models_meta = []
        comparison_cells = []
        unequal_splits = []
        model_labels = {}

    coverage = CheckCoverage(
        schema="completed",
        exact="completed",
        leakage=leakage_cov,
        near=near_cov,
        model=model_cov,
        targets=target_cov,
    )

    has_incomplete = any(
        c == "incomplete"
        for c in (
            coverage.schema,
            coverage.exact,
            coverage.leakage,
            coverage.near,
            coverage.model,
            coverage.targets,
        )
    )
    status = compute_audit_status(
        has_error=collector.has_error,
        has_incomplete=has_incomplete,
        has_warning=collector.has_warning,
    )

    scope: AuditScope = "model_aware" if cfg.models else "dataset_only"
    report_config = ReportConfig.model_validate(
        sanitize_config_for_report(cfg, model_labels=model_labels)
    )
    datasets_stats: dict[SplitName, SplitStats] = {
        sp: acc.build_stats() for sp, acc in split_accs.items()
    }
    issues_summary = collector.finalize()
    recommendations = build_recommendations(issues_summary.by_code)
    limitations = build_limitations(
        scope=scope,
        coverage=coverage,
        near_summary=near_summary,
        loss_mode=cfg.loss_mode,
        unequal_splits=unequal_splits,
    )

    return AuditReport(
        trainready_version=get_trainready_version(),
        status=status,
        scope=scope,
        config=report_config,
        datasets=datasets_stats,
        coverage=coverage,
        near_summary=near_summary,
        models=models_meta,
        comparison=comparison_cells,
        issues=issues_summary,
        recommendations=recommendations,
        limitations=limitations,
    )


def inspect_sample(
    train_path: str | PathLike[str],
    *,
    row: int,
    config: AuditConfig,
    show_text: bool = False,
) -> InspectResult:
    """Inspect tokenization, mask, and slice retention for a single logical row."""
    if isinstance(row, bool) or not isinstance(row, int) or row < 1:
        raise ConfigError("INVALID_ROW", "row must be a positive integer (>= 1).")
    if not isinstance(config, AuditConfig):
        raise ConfigError("CONFIG_INVALID_TYPE", "config must be an AuditConfig instance.")
    if len(config.models) != 1 or len(config.max_lengths) != 1:
        raise ConfigError(
            "INVALID_INSPECT_CONFIG",
            "inspect_sample requires exactly one model and exactly one max_length.",
        )

    ensure_model_dependencies()
    parsed_spec = parse_model_spec(config.models[0])
    train_p, _ = validate_input_paths(Path(train_path), None)

    adapter = LoadedModelAdapter.from_spec(
        model_key="m1",
        spec=parsed_spec,
        allow_download=config.allow_download,
    )

    state = StreamState()
    counter = TotalRecordCounter()
    target_outcome = None
    for outcome in stream_dataset(train_p, "train", state, counter):
        if outcome.ref.row == row:
            target_outcome = outcome
            break

    if target_outcome is None:
        raise ConfigError(
            "ROW_NOT_FOUND",
            f"Requested row {row} was not found (dataset has {state.logical_rows} logical rows).",
        )

    max_len = config.max_lengths[0]
    if target_outcome.record is None:
        return InspectResult(
            row=target_outcome.ref,
            source_format=None,
            valid=False,
            issues=list(target_outcome.issues),
            model=adapter.metadata,
            max_length=max_len,
            loss_mode=config.loss_mode,
            truncation=config.truncation,
            assistant_mask_validation="not_requested",
            coverage="not_applicable",
            full_tokens=None,
            retained_tokens=None,
            label_tokens_before=None,
            label_tokens_after=None,
            effective_targets_before=None,
            effective_targets_after=None,
            supervision_retained_ratio=None,
            tokens_omitted=0,
            positions=[],
            messages=None,
        )

    rec = target_outcome.record
    issues: list[Issue] = list(target_outcome.issues)
    messages_out = rec.as_chat_dicts() if show_text else None

    if adapter.metadata.status != "available" or not adapter.metadata.template_available:
        if adapter.metadata.status == "available" and not adapter.metadata.template_available:
            issues.append(
                make_issue(
                    code="TEMPLATE_UNAVAILABLE",
                    check="model",
                    row=None,
                    model_key="m1",
                    detail={
                        "nondeterministic": adapter.metadata.nondeterministic_template_rejected
                    },
                )
            )
        mask_val: MaskValidationStatus = (
            "unavailable" if config.loss_mode == "assistant" else "not_requested"
        )
        return InspectResult(
            row=rec.ref,
            source_format=rec.source_format,
            valid=True,
            issues=issues,
            model=adapter.metadata,
            max_length=max_len,
            loss_mode=config.loss_mode,
            truncation=config.truncation,
            assistant_mask_validation=mask_val,
            coverage="incomplete",
            full_tokens=None,
            retained_tokens=None,
            label_tokens_before=None,
            label_tokens_after=None,
            effective_targets_before=None,
            effective_targets_after=None,
            supervision_retained_ratio=None,
            tokens_omitted=0,
            positions=[],
            messages=messages_out,
        )

    if (
        adapter.metadata.declared_max_length is not None
        and max_len > adapter.metadata.declared_max_length
    ):
        issues.append(
            make_issue(
                code="MODEL_CONTEXT_EXCEEDED",
                check="model",
                row=None,
                model_key="m1",
                max_length=max_len,
                detail={
                    "declared_model_max_length": adapter.metadata.declared_max_length,
                    "configured_max_length": max_len,
                },
            )
        )

    tok_res = adapter.tokenize_messages(rec.as_chat_dicts(), loss_mode=config.loss_mode)
    if tok_res.status != "ok" or tok_res.input_ids is None:
        cov: CoverageStatus = "incomplete"
        if tok_res.status == "output_limit":
            issues.append(
                make_issue(
                    code="TEMPLATE_OUTPUT_LIMIT",
                    check="model",
                    row=rec.ref,
                    model_key="m1",
                    detail={"limit_bytes": 2 * 1024 * 1024},
                )
            )
        elif tok_res.status == "preflight_unavailable":
            issues.append(
                make_issue(
                    code="TEMPLATE_PREFLIGHT_UNAVAILABLE",
                    check="model",
                    row=rec.ref,
                    model_key="m1",
                    detail={},
                )
            )
        elif tok_res.status == "tokenization_limit":
            issues.append(
                make_issue(
                    code="TOKENIZATION_LIMIT",
                    check="model",
                    row=rec.ref,
                    model_key="m1",
                    detail={"limit_tokens": 131_072},
                )
            )
        else:
            issues.append(
                make_issue(
                    code="TEMPLATE_RENDER_FAILED",
                    check="model",
                    row=rec.ref,
                    model_key="m1",
                    detail={},
                )
            )
        return InspectResult(
            row=rec.ref,
            source_format=rec.source_format,
            valid=True,
            issues=issues,
            model=adapter.metadata,
            max_length=max_len,
            loss_mode=config.loss_mode,
            truncation=config.truncation,
            assistant_mask_validation="unavailable"
            if config.loss_mode == "assistant"
            else "not_requested",
            coverage=cov,
            full_tokens=None,
            retained_tokens=None,
            label_tokens_before=None,
            label_tokens_after=None,
            effective_targets_before=None,
            effective_targets_after=None,
            supervision_retained_ratio=None,
            tokens_omitted=0,
            positions=[],
            messages=messages_out,
        )

    input_ids = tok_res.input_ids
    seq_len = len(input_ids)
    if tok_res.mask_status == "unavailable":
        issues.append(
            make_issue(
                code="ASSISTANT_MASK_UNAVAILABLE",
                check="targets",
                row=rec.ref,
                model_key="m1",
                detail={"loss_mode": config.loss_mode},
            )
        )

    prefix = (
        compute_prefix_sums(tok_res.assistant_mask) if tok_res.assistant_mask is not None else None
    )
    slice_res = analyze_sequence_slice(
        seq_len=seq_len,
        max_length=max_len,
        truncation=config.truncation,
        loss_mode=config.loss_mode,
        mask_prefix=prefix,
    )

    if slice_res.effective_targets_before == 0:
        issues.append(
            make_issue(
                code="EMPTY_NATIVE_TARGET",
                check="targets",
                row=rec.ref,
                model_key="m1",
                detail={"loss_mode": config.loss_mode, "seq_len": seq_len},
            )
        )

    issues.extend(
        evaluate_slice_issues(
            ref=rec.ref,
            model_key="m1",
            max_length=max_len,
            loss_mode=config.loss_mode,
            truncation=config.truncation,
            res=slice_res,
        )
    )

    if seq_len <= INSPECT_MAX_POSITIONS:
        selected_indices = list(range(seq_len))
        tokens_omitted = 0
    else:
        selected_indices = list(range(INSPECT_EDGE_POSITIONS)) + list(
            range(seq_len - INSPECT_EDGE_POSITIONS, seq_len)
        )
        tokens_omitted = seq_len - INSPECT_MAX_POSITIONS

    positions: list[InspectPosition] = []
    for pos in selected_indices:
        retained = slice_res.slice_start <= pos < slice_res.slice_end
        if config.loss_mode == "all":
            label_kind = "active"
            eff_after: bool | None = slice_res.slice_start < pos < slice_res.slice_end
            active = True
        elif tok_res.assistant_mask is not None:
            active = tok_res.assistant_mask[pos] == 1
            label_kind = "active" if active else "masked"
            eff_after = (slice_res.slice_start < pos < slice_res.slice_end) and active
        else:
            label_kind = "unknown"
            eff_after = None
            active = False

        if show_text:
            tok_id: int | None = input_ids[pos]
            piece: str | None = adapter.decode_single_token(input_ids[pos])
            if label_kind == "active":
                lbl_id: int | None = input_ids[pos]
            elif label_kind == "masked":
                lbl_id = -100
            else:
                lbl_id = None
        else:
            tok_id = None
            piece = None
            lbl_id = None

        positions.append(
            InspectPosition(
                position=pos,
                retained=retained,
                effective_target_after_truncation=eff_after,
                label_kind=label_kind,  # type: ignore[arg-type]
                token_id=tok_id,
                label_id=lbl_id,
                token_piece=piece,
            )
        )

    sup_ratio: float | None = None
    if (
        slice_res.effective_targets_before is not None
        and slice_res.effective_targets_after is not None
        and slice_res.effective_targets_before > 0
    ):
        sup_ratio = round(slice_res.effective_targets_after / slice_res.effective_targets_before, 6)

    final_cov: CoverageStatus = (
        "incomplete" if tok_res.mask_status == "unavailable" else "completed"
    )
    return InspectResult(
        row=rec.ref,
        source_format=rec.source_format,
        valid=True,
        issues=issues,
        model=adapter.metadata,
        max_length=max_len,
        loss_mode=config.loss_mode,
        truncation=config.truncation,
        assistant_mask_validation=tok_res.mask_status,
        coverage=final_cov,
        full_tokens=slice_res.full_tokens,
        retained_tokens=slice_res.retained_tokens,
        label_tokens_before=slice_res.label_tokens_before,
        label_tokens_after=slice_res.label_tokens_after,
        effective_targets_before=slice_res.effective_targets_before,
        effective_targets_after=slice_res.effective_targets_after,
        supervision_retained_ratio=sup_ratio,
        tokens_omitted=tokens_omitted,
        positions=positions,
        messages=messages_out,
    )


def clean(
    train_path: str | PathLike[str],
    *,
    eval_path: str | PathLike[str] | None = None,
    out_dir: str | PathLike[str],
    config: CleanConfig,
) -> CleanResult:
    """Safely clean valid canonical training rows into a new atomic output directory."""
    from trainready.cleaning import run_clean

    return run_clean(
        train_path=train_path,
        eval_path=eval_path,
        out_dir=out_dir,
        config=config,
    )
