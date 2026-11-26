"""Reporting aggregation, JSON/HTML rendering, and terminal summaries."""

from trainready.reporting.aggregate import (
    RECOMMENDATION_MESSAGES,
    IssueCollector,
    build_limitations,
    build_recommendations,
    compute_audit_status,
    publish_staged_files,
    validate_new_out_dir,
    write_audit_artifacts,
)
from trainready.reporting.html_report import render_audit_html
from trainready.reporting.json_report import (
    render_audit_json,
    render_error_json,
    render_inspect_json,
)
from trainready.reporting.terminal import (
    print_audit_terminal,
    print_clean_terminal,
    print_inspect_terminal,
)

__all__ = [
    "RECOMMENDATION_MESSAGES",
    "IssueCollector",
    "build_limitations",
    "build_recommendations",
    "compute_audit_status",
    "print_audit_terminal",
    "print_clean_terminal",
    "print_inspect_terminal",
    "publish_staged_files",
    "render_audit_html",
    "render_audit_json",
    "render_error_json",
    "render_inspect_json",
    "validate_new_out_dir",
    "write_audit_artifacts",
]
