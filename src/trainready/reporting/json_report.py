"""JSON report serialization."""

from __future__ import annotations

import json
from typing import Any

from trainready.types import AuditReport, InspectResult


def render_audit_json(report: AuditReport, *, pretty: bool = True) -> str:
    """Serialize an AuditReport to strict UTF-8 JSON (no NaN, no ANSI)."""
    payload = report.model_dump(mode="json")
    if pretty:
        return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def render_inspect_json(result: InspectResult, *, pretty: bool = True) -> str:
    """Serialize an InspectResult to strict UTF-8 JSON."""
    payload = result.model_dump(mode="json")
    if pretty:
        return json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def render_error_json(code: str, message: str) -> str:
    """Serialize a sanitized operational error JSON payload for --json stdout."""
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "error": {
            "code": code,
            "message": message,
        },
    }
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)
