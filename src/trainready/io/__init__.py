"""Streaming readers, normalization, and temporary spool helpers."""

from trainready.io.normalize import (
    canonical_messages_bytes,
    make_issue,
    normalize_prompt_for_near,
    normalize_record,
    sha256_hex,
)
from trainready.io.readers import (
    ReadOutcome,
    StreamState,
    TotalRecordCounter,
    stream_dataset,
    validate_input_file,
    validate_input_paths,
)
from trainready.io.spool import JsonlSpool, PrivateWorkspace

__all__ = [
    "JsonlSpool",
    "PrivateWorkspace",
    "ReadOutcome",
    "StreamState",
    "TotalRecordCounter",
    "canonical_messages_bytes",
    "make_issue",
    "normalize_prompt_for_near",
    "normalize_record",
    "sha256_hex",
    "stream_dataset",
    "validate_input_file",
    "validate_input_paths",
]
