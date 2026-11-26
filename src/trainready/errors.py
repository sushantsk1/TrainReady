"""Operational and outcome exceptions for TrainReady."""

from __future__ import annotations


class TrainReadyError(Exception):
    """Base exception for all TrainReady operational and audit failures."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ConfigError(TrainReadyError):
    """Raised when configuration, CLI arguments, or TOML settings are invalid."""


class InputError(TrainReadyError):
    """Raised on invalid input files, unreadable containers, or global input limits."""


class OutputError(TrainReadyError):
    """Raised on output conflicts, symlink hazards, or workspace budget failures."""


class DependencyError(TrainReadyError):
    """Raised when an explicitly requested optional dependency is missing."""


class IncompleteAnalysisError(TrainReadyError):
    """Raised by raise_for_issues() when requested analysis coverage is incomplete."""


class AuditFailedError(TrainReadyError):
    """Raised by raise_for_issues() when audit severity meets the failure threshold."""
