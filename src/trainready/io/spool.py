"""Private temporary workspace and bounded JSONL spool management."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import tempfile
from pathlib import Path
from types import TracebackType
from typing import Any

from trainready.config import MAX_SPOOL_BYTES
from trainready.errors import OutputError


class WorkspaceBudget:
    """Tracks logical bytes written across TrainReady-created temporary files."""

    def __init__(self, max_bytes: int = MAX_SPOOL_BYTES) -> None:
        self.max_bytes = max_bytes
        self.used_bytes = 0

    def reserve(self, additional_bytes: int) -> None:
        if additional_bytes < 0:
            return
        if self.used_bytes + additional_bytes > self.max_bytes:
            raise OutputError(
                "WORKSPACE_BUDGET_EXCEEDED",
                "Temporary workspace byte budget (1 GiB) exceeded.",
            )
        self.used_bytes += additional_bytes


class PrivateWorkspace:
    """Context-managed private temporary directory with strict 1 GiB logical byte budget."""

    def __init__(self, parent_dir: Path | None = None, max_bytes: int = MAX_SPOOL_BYTES) -> None:
        self._parent_dir = parent_dir
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self.path: Path | None = None
        self.budget = WorkspaceBudget(max_bytes=max_bytes)

    def __enter__(self) -> PrivateWorkspace:
        try:
            self._tmpdir = tempfile.TemporaryDirectory(
                prefix="trainready_",
                dir=str(self._parent_dir) if self._parent_dir is not None else None,
            )
            self.path = Path(self._tmpdir.name)
            with contextlib.suppress(OSError):
                os.chmod(self.path, 0o700)
            return self
        except OSError as exc:
            raise OutputError(
                "WORKSPACE_CREATE_FAILED", "Failed to create temporary workspace."
            ) from exc

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        if self._tmpdir is not None:
            try:
                self._tmpdir.cleanup()
            except OSError:
                pass
            finally:
                self._tmpdir = None
                self.path = None

    def open_spool(self, filename: str = "spool.jsonl") -> JsonlSpool:
        if self.path is None:
            raise OutputError("WORKSPACE_NOT_OPEN", "Workspace is not active.")
        return JsonlSpool(self.path / filename, self.budget)


class JsonlSpool:
    """Append-only UTF-8 JSONL spool with O(1) offset lookup."""

    def __init__(self, file_path: Path, budget: WorkspaceBudget) -> None:
        self.file_path = file_path
        self.budget = budget
        self._offsets: list[tuple[int, int]] = []
        self._write_pos = 0
        try:
            self._fh = open(self.file_path, "w+b")  # noqa: SIM115
        except OSError as exc:
            raise OutputError("SPOOL_OPEN_FAILED", "Failed to open temporary spool file.") from exc

    def append(self, obj: Any) -> int:
        payload = (
            json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
        ).encode("utf-8")
        self.budget.reserve(len(payload))
        offset = self._write_pos
        try:
            self._fh.seek(offset)
            self._fh.write(payload)
        except OSError as exc:
            if exc.errno == errno.ENOSPC:
                raise OutputError(
                    "DISK_FULL", "Insufficient disk space for temporary spool."
                ) from exc
            raise OutputError("SPOOL_WRITE_FAILED", "Failed to write temporary spool.") from exc
        self._write_pos += len(payload)
        idx = len(self._offsets)
        self._offsets.append((offset, len(payload)))
        return idx

    def read(self, idx: int) -> Any:
        offset, length = self._offsets[idx]
        try:
            self._fh.seek(offset)
            raw = self._fh.read(length)
        except OSError as exc:
            raise OutputError("SPOOL_READ_FAILED", "Failed to read temporary spool.") from exc
        return json.loads(raw.decode("utf-8"))

    def flush(self) -> None:
        try:
            self._fh.flush()
        except OSError as exc:
            raise OutputError("SPOOL_WRITE_FAILED", "Failed to flush temporary spool.") from exc

    def close(self) -> None:
        with contextlib.suppress(OSError):
            self._fh.close()
