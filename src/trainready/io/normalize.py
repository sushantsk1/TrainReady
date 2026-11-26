"""Record normalization, validation precedence, and canonical hashing."""

from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from typing import Any

from trainready.config import (
    MAX_FIELD_CHARS,
    MAX_JSON_NESTING,
    MAX_MESSAGES_PER_CONVERSATION,
    MAX_RECORD_BYTES,
)
from trainready.types import (
    ISSUE_SEVERITIES,
    CanonicalRecord,
    Issue,
    IssueCode,
    RoleName,
    RowRef,
    SourceFormat,
)

_ALLOWED_ROLES: frozenset[str] = frozenset({"system", "user", "assistant"})
_MESSAGE_KEYS: frozenset[str] = frozenset({"role", "content"})
_WHITESPACE_RE = re.compile(r"\s+")


def has_unpaired_surrogate(text: str) -> bool:
    """Return True if text contains any UTF-16 surrogate code point (U+D800..U+DFFF)."""
    return any(0xD800 <= ord(ch) <= 0xDFFF for ch in text)


def reject_non_finite_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {token}")


def reject_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key}")
        obj[key] = value
    return obj


def strict_json_loads(raw_text: str) -> Any:
    """Parse JSON rejecting duplicate keys and non-finite numbers (NaN/Infinity)."""
    return json.loads(
        raw_text,
        parse_constant=reject_non_finite_json_constant,
        object_pairs_hook=reject_duplicate_keys_hook,
    )


def canonical_messages_bytes(messages: tuple[tuple[RoleName, str], ...]) -> bytes:
    """Serialize canonical messages per §4.1 without Unicode normalization or whitespace edits."""
    payload = [{"role": role, "content": content} for role, content in messages]
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_prompt_for_near(prompt_messages: tuple[tuple[RoleName, str], ...]) -> str:
    """Normalize role-bounded prompt text strictly for near-duplicate similarity only (§6.2)."""
    parts: list[str] = []
    for role, content in prompt_messages:
        nfkc = unicodedata.normalize("NFKC", content).casefold()
        collapsed = _WHITESPACE_RE.sub(" ", nfkc).strip()
        parts.append(f"<{role}> {collapsed}")
    return "\n".join(parts)


def make_issue(
    *,
    code: IssueCode,
    check: str,
    row: RowRef | None = None,
    related_row: RowRef | None = None,
    model_key: str | None = None,
    max_length: int | None = None,
    detail: dict[str, str | int | float | bool] | None = None,
) -> Issue:
    return Issue(
        code=code,
        severity=ISSUE_SEVERITIES[code],
        check=check,
        row=row,
        related_row=related_row,
        model_key=model_key,
        max_length=max_length,
        detail=detail or {},
    )


def _inspect_value_tree(root: Any, *, initial_depth: int = 1) -> IssueCode | None:
    """Iteratively validate nesting depth (<=64), surrogates, and finite floats."""
    stack: list[tuple[Any, int]] = [(root, initial_depth)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, dict):
            if depth > MAX_JSON_NESTING:
                return "ROW_LIMIT_EXCEEDED"
            for key, val in node.items():
                if isinstance(key, str) and has_unpaired_surrogate(key):
                    return "INVALID_RECORD"
                if isinstance(val, (dict, list, str, float)):
                    stack.append((val, depth + 1))
        elif isinstance(node, list):
            if depth > MAX_JSON_NESTING:
                return "ROW_LIMIT_EXCEEDED"
            for item in node:
                if isinstance(item, (dict, list, str, float)):
                    stack.append((item, depth + 1))
        elif isinstance(node, str):
            if has_unpaired_surrogate(node):
                return "INVALID_RECORD"
        elif isinstance(node, float) and (math.isnan(node) or math.isinf(node)):
            return "INVALID_JSON"
    return None


def _check_string_length_limit(val: Any) -> bool:
    return isinstance(val, str) and len(val) > MAX_FIELD_CHARS


def _structural_error(
    ref: RowRef,
    code: IssueCode,
    detail: dict[str, str | int | float | bool],
) -> tuple[None, list[Issue]]:
    return None, [make_issue(code=code, check="schema", row=ref, detail=detail)]


def normalize_record(
    raw: Any,
    ref: RowRef,
    *,
    from_csv: bool = False,
    raw_byte_len: int | None = None,
) -> tuple[CanonicalRecord | None, list[Issue]]:
    """Validate and normalize one raw record following strict precedence (§4.1, §5)."""
    if raw_byte_len is not None and raw_byte_len > MAX_RECORD_BYTES:
        return _structural_error(ref, "ROW_LIMIT_EXCEEDED", {"limit": "record_bytes"})

    # 1. Tree-level checks (parse/non-finite, nesting > 64, unpaired surrogates)
    tree_err = _inspect_value_tree(raw, initial_depth=1)
    if tree_err is not None:
        detail_map: dict[str, str | int | float | bool] = (
            {"limit": "json_nesting"}
            if tree_err == "ROW_LIMIT_EXCEEDED"
            else {"reason": "invalid_unicode_or_value"}
        )
        return _structural_error(ref, tree_err, detail_map)

    if not isinstance(raw, dict):
        return _structural_error(ref, "INVALID_RECORD", {"reason": "non_object_record"})

    # Check exact serialized record byte limit if not already verified by raw_byte_len
    if raw_byte_len is None:
        try:
            serialized_len = len(
                json.dumps(
                    raw, ensure_ascii=False, separators=(",", ":"), allow_nan=False, default=str
                ).encode("utf-8")
            )
        except Exception:
            serialized_len = MAX_RECORD_BYTES + 1
        if serialized_len > MAX_RECORD_BYTES:
            return _structural_error(ref, "ROW_LIMIT_EXCEEDED", {"limit": "record_bytes"})

    keys = set(raw.keys())

    # Discriminator detection
    has_messages = "messages" in keys
    has_instruction = "instruction" in keys or "output" in keys
    has_prompt = "prompt" in keys or "completion" in keys

    shape_count = int(has_messages) + int(has_instruction) + int(has_prompt)
    if shape_count == 0:
        return _structural_error(ref, "INVALID_RECORD", {"reason": "missing_discriminator"})
    if shape_count > 1:
        return _structural_error(ref, "INVALID_RECORD", {"reason": "ambiguous_discriminator"})

    messages_tuple: tuple[tuple[RoleName, str], ...]
    source_format: SourceFormat
    recognized_keys: frozenset[str]

    if has_messages:
        source_format = "messages"
        recognized_keys = frozenset({"messages"})
        msgs_raw = raw["messages"]

        if from_csv:
            if not isinstance(msgs_raw, str):
                return _structural_error(
                    ref, "INVALID_RECORD", {"reason": "messages_must_be_json_string"}
                )
            if len(msgs_raw.encode("utf-8")) > MAX_RECORD_BYTES:
                return _structural_error(ref, "ROW_LIMIT_EXCEEDED", {"limit": "record_bytes"})
            try:
                msgs_raw = strict_json_loads(msgs_raw)
            except RecursionError:
                return _structural_error(ref, "ROW_LIMIT_EXCEEDED", {"limit": "json_nesting"})
            except ValueError:
                return _structural_error(ref, "INVALID_JSON", {"reason": "invalid_messages_json"})
            sub_err = _inspect_value_tree(msgs_raw, initial_depth=2)
            if sub_err is not None:
                return _structural_error(
                    ref,
                    sub_err,
                    {"limit": "json_nesting"}
                    if sub_err == "ROW_LIMIT_EXCEEDED"
                    else {"reason": "invalid_unicode_or_value"},
                )

        if not isinstance(msgs_raw, list) or len(msgs_raw) == 0:
            return _structural_error(
                ref, "INVALID_RECORD", {"reason": "messages_must_be_nonempty_list"}
            )

        if len(msgs_raw) > MAX_MESSAGES_PER_CONVERSATION:
            return _structural_error(
                ref,
                "ROW_LIMIT_EXCEEDED",
                {"limit": "messages_count", "count": len(msgs_raw)},
            )

        # Precedence across messages: size > shape > role > empty content
        for idx, item in enumerate(msgs_raw):
            if not isinstance(item, dict):
                return _structural_error(
                    ref, "INVALID_RECORD", {"reason": "message_not_object", "index": idx}
                )
            if set(item.keys()) != _MESSAGE_KEYS:
                return _structural_error(
                    ref, "INVALID_RECORD", {"reason": "invalid_message_keys", "index": idx}
                )
            role_val = item["role"]
            content_val = item["content"]
            if _check_string_length_limit(role_val) or _check_string_length_limit(content_val):
                return _structural_error(
                    ref, "ROW_LIMIT_EXCEEDED", {"limit": "field_chars", "index": idx}
                )
            if not isinstance(role_val, str) or not isinstance(content_val, str):
                return _structural_error(
                    ref, "INVALID_RECORD", {"reason": "message_field_not_string", "index": idx}
                )

        # Role sequence validation
        roles = [item["role"] for item in msgs_raw]
        for idx, r in enumerate(roles):
            if r not in _ALLOWED_ROLES:
                return _structural_error(
                    ref, "INVALID_ROLE_SEQUENCE", {"reason": "unsupported_role", "index": idx}
                )
        pos = 0
        if roles[0] == "system":
            pos = 1
        rem = roles[pos:]
        if len(rem) < 2 or len(rem) % 2 != 0:
            return _structural_error(
                ref, "INVALID_ROLE_SEQUENCE", {"reason": "invalid_turn_sequence"}
            )
        for idx, r in enumerate(rem):
            expected = "user" if idx % 2 == 0 else "assistant"
            if r != expected:
                return _structural_error(
                    ref,
                    "INVALID_ROLE_SEQUENCE",
                    {"reason": "unexpected_role_order", "index": pos + idx},
                )

        # Empty content check (lowest precedence among structural errors)
        normalized_msgs: list[tuple[RoleName, str]] = []
        for idx, item in enumerate(msgs_raw):
            role_str: RoleName = item["role"]
            content_str: str = item["content"]
            if content_str.strip() == "":
                return _structural_error(ref, "EMPTY_CONTENT", {"field": "content", "index": idx})
            normalized_msgs.append((role_str, content_str))
        messages_tuple = tuple(normalized_msgs)

    elif has_instruction:
        source_format = "instruction"
        recognized_keys = frozenset({"instruction", "input", "output"})
        if "instruction" not in raw or "output" not in raw:
            return _structural_error(
                ref, "INVALID_RECORD", {"reason": "missing_instruction_or_output"}
            )
        instr = raw["instruction"]
        out = raw["output"]
        inp = raw.get("input", "")
        has_input_key = "input" in raw

        # Size limits before shape type errors? Check string lengths on str values first.
        for val in (instr, out, inp if has_input_key else ""):
            if _check_string_length_limit(val):
                return _structural_error(ref, "ROW_LIMIT_EXCEEDED", {"limit": "field_chars"})

        if (
            not isinstance(instr, str)
            or not isinstance(out, str)
            or (has_input_key and not isinstance(inp, str))
        ):
            return _structural_error(
                ref, "INVALID_RECORD", {"reason": "instruction_fields_must_be_string"}
            )

        if instr.strip() == "":
            return _structural_error(ref, "EMPTY_CONTENT", {"field": "instruction"})
        if out.strip() == "":
            return _structural_error(ref, "EMPTY_CONTENT", {"field": "output"})

        user_content = f"{instr}\n\n{inp}" if inp.strip() != "" else instr
        messages_tuple = (("user", user_content), ("assistant", out))

    else:
        source_format = "prompt_completion"
        recognized_keys = frozenset({"prompt", "completion"})
        if "prompt" not in raw or "completion" not in raw:
            return _structural_error(
                ref, "INVALID_RECORD", {"reason": "missing_prompt_or_completion"}
            )
        prompt_val = raw["prompt"]
        completion_val = raw["completion"]

        if _check_string_length_limit(prompt_val) or _check_string_length_limit(completion_val):
            return _structural_error(ref, "ROW_LIMIT_EXCEEDED", {"limit": "field_chars"})

        if not isinstance(prompt_val, str) or not isinstance(completion_val, str):
            return _structural_error(
                ref, "INVALID_RECORD", {"reason": "prompt_fields_must_be_string"}
            )

        if prompt_val.strip() == "":
            return _structural_error(ref, "EMPTY_CONTENT", {"field": "prompt"})
        if completion_val.strip() == "":
            return _structural_error(ref, "EMPTY_CONTENT", {"field": "completion"})

        messages_tuple = (("user", prompt_val), ("assistant", completion_val))

    extra_keys = keys - recognized_keys
    has_extra_fields = len(extra_keys) > 0
    issues: list[Issue] = []
    if has_extra_fields:
        issues.append(
            make_issue(
                code="EXTRA_FIELDS_IGNORED",
                check="schema",
                row=ref,
                detail={"extra_field_count": len(extra_keys)},
            )
        )

    full_hash = sha256_hex(canonical_messages_bytes(messages_tuple))
    prompt_hash = sha256_hex(canonical_messages_bytes(messages_tuple[:-1]))
    target_hash = sha256_hex(messages_tuple[-1][1].encode("utf-8"))

    return (
        CanonicalRecord(
            ref=ref,
            source_format=source_format,
            messages=messages_tuple,
            has_extra_fields=has_extra_fields,
            full_hash=full_hash,
            prompt_hash=prompt_hash,
            target_hash=target_hash,
        ),
        issues,
    )
