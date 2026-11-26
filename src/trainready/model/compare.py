"""Multi-model, multi-length comparison coordinator."""

from __future__ import annotations

from trainready.config import AuditConfig
from trainready.io.normalize import make_issue
from trainready.model.adapter import LoadedModelAdapter, parse_model_spec
from trainready.model.analysis import (
    CellAccumulator,
    analyze_sequence_slice,
    compute_prefix_sums,
    evaluate_slice_issues,
)
from trainready.types import (
    CanonicalRecord,
    ComparisonCell,
    CoverageStatus,
    Issue,
    ModelMetadata,
    SplitName,
)


class ModelComparisonEngine:
    """Evaluates up to 3 tokenizers x up to 3 max lengths in one streaming pass."""

    def __init__(self, config: AuditConfig, splits: tuple[SplitName, ...]) -> None:
        self.config = config
        self.splits = splits
        self.adapters: list[LoadedModelAdapter] = []
        self._cells: dict[tuple[SplitName, str, int], CellAccumulator] = {}
        self.model_incomplete = False
        self.target_incomplete = False
        self.initial_issues: list[Issue] = []

        for idx, raw_spec in enumerate(config.models):
            model_key = f"m{idx + 1}"
            parsed = parse_model_spec(raw_spec)
            adapter = LoadedModelAdapter.from_spec(
                model_key=model_key,
                spec=parsed,
                allow_download=config.allow_download,
            )
            self.adapters.append(adapter)

            if adapter.metadata.status != "available":
                self.model_incomplete = True
                self.target_incomplete = True
            elif not adapter.metadata.template_available:
                self.model_incomplete = True
                self.target_incomplete = True
                self.initial_issues.append(
                    make_issue(
                        code="TEMPLATE_UNAVAILABLE",
                        check="model",
                        row=None,
                        model_key=model_key,
                        detail={
                            "nondeterministic": adapter.metadata.nondeterministic_template_rejected
                        },
                    )
                )
            else:
                declared = adapter.metadata.declared_max_length
                if declared is not None:
                    for max_len in config.max_lengths:
                        if max_len > declared:
                            self.initial_issues.append(
                                make_issue(
                                    code="MODEL_CONTEXT_EXCEEDED",
                                    check="model",
                                    row=None,
                                    model_key=model_key,
                                    max_length=max_len,
                                    detail={
                                        "declared_model_max_length": declared,
                                        "configured_max_length": max_len,
                                    },
                                )
                            )

            for sp in splits:
                for max_len in config.max_lengths:
                    self._cells[(sp, model_key, max_len)] = CellAccumulator(
                        split=sp,
                        model_key=model_key,
                        max_length=max_len,
                        loss_mode=config.loss_mode,
                        truncation=config.truncation,
                    )

    def observe_valid_record(self, record: CanonicalRecord) -> list[Issue]:
        issues: list[Issue] = []
        chat_dicts = record.as_chat_dicts()
        split = record.ref.split

        for adapter in self.adapters:
            mk = adapter.model_key
            if adapter.metadata.status != "available" or not adapter.metadata.template_available:
                for max_len in self.config.max_lengths:
                    self._cells[(split, mk, max_len)].record_unassessed_tokenization()
                continue

            tok_res = adapter.tokenize_messages(chat_dicts, loss_mode=self.config.loss_mode)
            if tok_res.status != "ok" or tok_res.input_ids is None:
                for max_len in self.config.max_lengths:
                    self._cells[(split, mk, max_len)].record_unassessed_tokenization()

                if tok_res.status == "output_limit":
                    self.model_incomplete = True
                    self.target_incomplete = True
                    issues.append(
                        make_issue(
                            code="TEMPLATE_OUTPUT_LIMIT",
                            check="model",
                            row=record.ref,
                            model_key=mk,
                            detail={"limit_bytes": 2 * 1024 * 1024},
                        )
                    )
                elif tok_res.status == "preflight_unavailable":
                    self.model_incomplete = True
                    self.target_incomplete = True
                    issues.append(
                        make_issue(
                            code="TEMPLATE_PREFLIGHT_UNAVAILABLE",
                            check="model",
                            row=record.ref,
                            model_key=mk,
                            detail={},
                        )
                    )
                elif tok_res.status == "tokenization_limit":
                    self.model_incomplete = True
                    self.target_incomplete = True
                    issues.append(
                        make_issue(
                            code="TOKENIZATION_LIMIT",
                            check="model",
                            row=record.ref,
                            model_key=mk,
                            detail={"limit_tokens": 131_072},
                        )
                    )
                else:
                    self.model_incomplete = True
                    self.target_incomplete = True
                    issues.append(
                        make_issue(
                            code="TEMPLATE_RENDER_FAILED",
                            check="model",
                            row=record.ref,
                            model_key=mk,
                            detail={},
                        )
                    )
                continue

            seq_len = len(tok_res.input_ids)
            if tok_res.mask_status == "unavailable":
                self.target_incomplete = True
                issues.append(
                    make_issue(
                        code="ASSISTANT_MASK_UNAVAILABLE",
                        check="targets",
                        row=record.ref,
                        model_key=mk,
                        detail={"loss_mode": self.config.loss_mode},
                    )
                )

            prefix = (
                compute_prefix_sums(tok_res.assistant_mask)
                if tok_res.assistant_mask is not None
                else None
            )

            # Check untruncated EMPTY_NATIVE_TARGET
            if self.config.loss_mode == "all":
                eff_before: int | None = max(0, seq_len - 1)
            elif prefix is not None:
                eff_before = (prefix[seq_len] - prefix[1]) if seq_len > 1 else 0
            else:
                eff_before = None

            if eff_before == 0:
                issues.append(
                    make_issue(
                        code="EMPTY_NATIVE_TARGET",
                        check="targets",
                        row=record.ref,
                        model_key=mk,
                        detail={"loss_mode": self.config.loss_mode, "seq_len": seq_len},
                    )
                )

            for max_len in self.config.max_lengths:
                slice_res = analyze_sequence_slice(
                    seq_len=seq_len,
                    max_length=max_len,
                    truncation=self.config.truncation,
                    loss_mode=self.config.loss_mode,
                    mask_prefix=prefix,
                )
                self._cells[(split, mk, max_len)].record_row(
                    ref=record.ref,
                    res=slice_res,
                    mask_status=tok_res.mask_status,
                )
                issues.extend(
                    evaluate_slice_issues(
                        ref=record.ref,
                        model_key=mk,
                        max_length=max_len,
                        loss_mode=self.config.loss_mode,
                        truncation=self.config.truncation,
                        res=slice_res,
                    )
                )

        return issues

    def model_metadata_list(self) -> list[ModelMetadata]:
        return [a.metadata for a in self.adapters]

    def build_comparison(self) -> list[ComparisonCell]:
        """Build comparison cells in split order, model request order, length request order."""
        cells: list[ComparisonCell] = []
        for sp in self.splits:
            for adapter in self.adapters:
                model_avail = (
                    adapter.metadata.status == "available" and adapter.metadata.template_available
                )
                for max_len in self.config.max_lengths:
                    cells.append(
                        self._cells[(sp, adapter.model_key, max_len)].build_cell(
                            model_available=model_avail
                        )
                    )
        return cells

    def has_unequal_cell_coverage(self, cells: list[ComparisonCell]) -> list[SplitName]:
        """Return splits where compared model/length cells assessed different row sets."""
        unequal_splits: list[SplitName] = []
        if len(cells) <= 1:
            return unequal_splits
        for sp in self.splits:
            sp_cells = [c for c in cells if c.split == sp]
            if len(sp_cells) <= 1:
                continue
            tok_hashes = {c.tokenized_row_set_sha256 for c in sp_cells}
            tgt_hashes = {c.target_assessed_row_set_sha256 for c in sp_cells}
            if len(tok_hashes) > 1 or len(tgt_hashes) > 1:
                unequal_splits.append(sp)
        return unequal_splits

    def coverages(self, *, total_valid_rows: int) -> tuple[CoverageStatus, CoverageStatus]:
        model_cov: CoverageStatus = "incomplete" if self.model_incomplete else "completed"
        if total_valid_rows == 0:
            target_cov: CoverageStatus = "not_applicable"
        elif self.target_incomplete:
            target_cov = "incomplete"
        else:
            target_cov = "completed"
        return model_cov, target_cov
