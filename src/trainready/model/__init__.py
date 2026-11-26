"""Optional model-aware tokenization, preflight, and target-retention analysis."""

from trainready.model.adapter import (
    LoadedModelAdapter,
    ParsedModelSpec,
    RowTokenizationResult,
    ensure_model_dependencies,
    parse_model_spec,
)
from trainready.model.analysis import (
    CellAccumulator,
    SliceTargetResult,
    analyze_sequence_slice,
    compute_prefix_sums,
    evaluate_slice_issues,
    nearest_rank_percentile,
)
from trainready.model.compare import ModelComparisonEngine

__all__ = [
    "CellAccumulator",
    "LoadedModelAdapter",
    "ModelComparisonEngine",
    "ParsedModelSpec",
    "RowTokenizationResult",
    "SliceTargetResult",
    "analyze_sequence_slice",
    "compute_prefix_sums",
    "ensure_model_dependencies",
    "evaluate_slice_issues",
    "nearest_rank_percentile",
    "parse_model_spec",
]
