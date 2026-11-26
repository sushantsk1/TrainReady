"""Local release readiness verification script (lint, types, tests, wheel build, smoke)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import venv
from pathlib import Path


def _run(cmd: list[str], cwd: Path | None = None, *, expected_codes: tuple[int, ...] = (0,)) -> str:
    print("+", " ".join(cmd))
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    if proc.stdout:
        print(proc.stdout.rstrip())
    if proc.stderr:
        print(proc.stderr.rstrip(), file=sys.stderr)
    if proc.returncode not in expected_codes:
        raise RuntimeError(
            f"Command failed with exit code {proc.returncode} (expected {expected_codes}): "
            + " ".join(cmd)
        )
    return proc.stdout


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    _run([sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"], cwd=root)
    _run([sys.executable, "-m", "ruff", "format", "--check", "src", "tests", "scripts"], cwd=root)
    _run([sys.executable, "-m", "mypy", "src/trainready"], cwd=root)
    _run([sys.executable, "-m", "pytest"], cwd=root)

    with tempfile.TemporaryDirectory(prefix="trainready_release_check_") as tmpdir:
        tmp = Path(tmpdir)
        dist_dir = tmp / "dist"
        _run([sys.executable, "-m", "build", "--wheel", "--outdir", str(dist_dir)], cwd=root)
        wheels = list(dist_dir.glob("*.whl"))
        if not wheels:
            raise RuntimeError("No wheel produced by build.")
        _run([sys.executable, "-m", "twine", "check", str(wheels[0])], cwd=root)

        # Base-only clean venv smoke test (no optional extras)
        venv_dir = tmp / "base_venv"
        venv.create(venv_dir, with_pip=True)
        py_bin = venv_dir / ("Scripts" if sys.platform == "win32" else "bin") / "python"
        _run([str(py_bin), "-m", "pip", "install", "--quiet", str(wheels[0])], cwd=root)
        _run([str(py_bin), "-m", "trainready", "--version"], cwd=root)

        # Clean dataset exits 0
        clean_p = tmp / "clean.jsonl"
        clean_p.write_text('{"prompt":"hello","completion":"world"}\n', encoding="utf-8")
        out_clean = _run(
            [str(py_bin), "-m", "trainready", "audit", str(clean_p), "--json"],
            cwd=root,
        )
        assert json.loads(out_clean)["status"] == "ready"

        # Intentionally flawed examples/ dataset exits 3 with valid JSON
        out_ex = _run(
            [
                str(py_bin),
                "-m",
                "trainready",
                "audit",
                str(root / "examples" / "train.jsonl"),
                "--eval",
                str(root / "examples" / "eval.jsonl"),
                "--json",
            ],
            cwd=root,
            expected_codes=(3,),
        )
        assert json.loads(out_ex)["status"] == "not_ready"

    print("Release check passed.")


if __name__ == "__main__":
    main()
