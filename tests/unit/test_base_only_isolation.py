"""Unit tests for base-only isolation (no optional deps imported on base import)."""

from __future__ import annotations

import subprocess
import sys


def test_base_import_does_not_import_optional_dependencies() -> None:
    code = """
import sys
import trainready
forbidden = {"transformers", "jinja2", "datasketch", "pyarrow", "numpy", "torch"}
loaded = forbidden.intersection(sys.modules.keys())
assert not loaded, f"Optional deps imported on base import: {loaded}"
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
