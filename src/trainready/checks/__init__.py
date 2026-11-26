"""Dataset quality, structural, exact, leakage, and near-duplicate checks."""

from trainready.checks.exact import ExactSplitTracker
from trainready.checks.leakage import check_exact_split_leakage
from trainready.checks.near import (
    NearDuplicateEngine,
    build_shingles,
    ensure_near_dependency,
)
from trainready.checks.quality import SplitAccumulator
from trainready.checks.schema import check_split_structural_totals

__all__ = [
    "ExactSplitTracker",
    "NearDuplicateEngine",
    "SplitAccumulator",
    "build_shingles",
    "check_exact_split_leakage",
    "check_split_structural_totals",
    "ensure_near_dependency",
]
