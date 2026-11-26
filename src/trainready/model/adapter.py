"""Transformers tokenizer adapter with bounded streaming preflight and native mask validation."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from trainready.config import (
    CREDIBLE_MODEL_MAX_LENGTH_UPPER,
    MAX_TEMPLATE_OUTPUT_BYTES,
    MAX_TOKENS_UNTRUNCATED,
    _looks_like_explicit_local_path,
)
from trainready.errors import ConfigError, DependencyError
from trainready.types import LossMode, MaskValidationStatus, ModelMetadata

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}(/[A-Za-z0-9][A-Za-z0-9._-]{0,95})?$")
_NONDETERMINISTIC_GLOBALS: frozenset[str] = frozenset({"strftime_now", "lipsum"})


def ensure_model_dependencies() -> tuple[Any, Any, Any, Any, Any]:
    """Import optional transformers/jinja2/tokenizers lazily with HF telemetry disabled."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("DISABLE_TELEMETRY", "1")
    try:
        import jinja2
        import jinja2.nodes as jnodes
        import tokenizers
        import transformers
        from transformers import AutoTokenizer
        from transformers.utils.chat_template_utils import _compile_jinja_template
    except ImportError as exc:
        raise DependencyError(
            "MISSING_MODEL_DEPENDENCY",
            "Model-aware checks require optional dependencies 'transformers' and 'jinja2'. "
            "Install with: pip install 'trainready[model]'",
        ) from exc
    return transformers, tokenizers, jinja2, jnodes, (AutoTokenizer, _compile_jinja_template)


@dataclass(frozen=True, slots=True)
class ParsedModelSpec:
    """Validated local or remote model specification."""

    raw_spec: str
    target: str
    is_local: bool
    sanitized_id: str
    revision: str | None


def parse_model_spec(spec: str) -> ParsedModelSpec:
    """Resolve local directory before parsing remote HF repo_id[@revision]."""
    if not isinstance(spec, str) or not spec.strip():
        raise ConfigError("INVALID_MODEL_SPEC", "Model specification must be a non-empty string.")

    candidate_path = Path(spec)
    if candidate_path.exists():
        if not candidate_path.is_dir():
            raise ConfigError("INVALID_MODEL_SPEC", "Local model path must point to a directory.")
        name = candidate_path.resolve().name or "tokenizer"
        return ParsedModelSpec(
            raw_spec=spec,
            target=str(candidate_path),
            is_local=True,
            sanitized_id=f"local:{name}",
            revision=None,
        )

    if _looks_like_explicit_local_path(spec):
        raise ConfigError(
            "MODEL_PATH_NOT_FOUND", "Specified local tokenizer directory does not exist."
        )

    # Parse remote Hugging Face repo_id[@revision] (split on last '@')
    if "@" in spec:
        repo_id, revision = spec.rsplit("@", 1)
        if not revision or any(ch.isspace() for ch in revision) or ".." in revision:
            raise ConfigError("INVALID_MODEL_ID", "Invalid model revision specification.")
    else:
        repo_id = spec
        revision = None

    if ".." in repo_id or not _HF_REPO_RE.match(repo_id):
        raise ConfigError("INVALID_MODEL_ID", "Invalid Hugging Face repository ID format.")

    return ParsedModelSpec(
        raw_spec=spec,
        target=repo_id,
        is_local=False,
        sanitized_id=repo_id,
        revision=revision,
    )


@dataclass(frozen=True, slots=True)
class RowTokenizationResult:
    """Outcome of preflight + native tokenization for one valid row on one model."""

    status: str  # ok | output_limit | preflight_unavailable | render_failed | tokenization_limit
    input_ids: list[int] | None = None
    assistant_mask: list[int] | None = None
    mask_status: MaskValidationStatus = "not_requested"


def _validate_input_ids(raw_ids: Any) -> list[int] | None:
    if not isinstance(raw_ids, list):
        return None
    out: list[int] = []
    for item in raw_ids:
        if isinstance(item, bool) or not isinstance(item, int) or item < 0:
            return None
        out.append(item)
    return out


def _validate_assistant_mask(raw_mask: Any, expected_len: int) -> list[int] | None:
    if not isinstance(raw_mask, list) or len(raw_mask) != expected_len:
        return None
    out: list[int] = []
    for item in raw_mask:
        if isinstance(item, bool):
            out.append(1 if item else 0)
        elif isinstance(item, int) and item in (0, 1):
            out.append(item)
        else:
            return None
    return out


def _inspect_template_ast(
    compiled_template: Any,
    template_str: str,
    jnodes: Any,
) -> tuple[bool | None, bool]:
    """Inspect Jinja AST for generation-block support and nondeterministic calls."""
    try:
        ast = compiled_template.environment.parse(template_str)
    except Exception:
        return None, False

    nondeterministic = False
    for call_node in ast.find_all(jnodes.Call):
        callee = getattr(call_node, "node", None)
        if isinstance(callee, jnodes.Name) and callee.name in _NONDETERMINISTIC_GLOBALS:
            nondeterministic = True
            break

    has_generation_block = False
    for cb in ast.find_all(jnodes.CallBlock):
        call = getattr(cb, "call", None)
        if isinstance(call, jnodes.Call):
            ext_attr = getattr(call, "node", None)
            if (
                isinstance(ext_attr, jnodes.ExtensionAttribute)
                and getattr(ext_attr, "name", None) == "_generation_support"
            ):
                has_generation_block = True
                break

    return has_generation_block, nondeterministic


class LoadedModelAdapter:
    """Loaded fast tokenizer adapter with precompiled chat template and preflight."""

    def __init__(
        self,
        *,
        model_key: str,
        metadata: ModelMetadata,
        tokenizer: Any | None,
        template_str: str | None,
        compiled_template: Any | None,
        sanitized_id: str | None = None,
    ) -> None:
        self.model_key = model_key
        self.metadata = metadata
        self.sanitized_id = sanitized_id or metadata.model_id or f"local:{model_key}"
        self._tokenizer = tokenizer
        self._template_str = template_str
        self._compiled_template = compiled_template

    @classmethod
    def from_spec(
        cls,
        *,
        model_key: str,
        spec: ParsedModelSpec,
        allow_download: bool,
    ) -> LoadedModelAdapter:
        transformers_mod, tokenizers_mod, jinja2_mod, jnodes, (auto_tok, compile_tpl) = (
            ensure_model_dependencies()
        )
        t_ver = getattr(transformers_mod, "__version__", None)
        tok_ver = getattr(tokenizers_mod, "__version__", None)
        j_ver = getattr(jinja2_mod, "__version__", None)

        source_kind: Literal["local", "hub"] = "local" if spec.is_local else "hub"
        public_model_id = None if spec.is_local else spec.target

        try:
            tokenizer = auto_tok.from_pretrained(
                spec.target,
                revision=spec.revision,
                local_files_only=not allow_download,
                trust_remote_code=False,
                use_fast=True,
                token=False,
            )
        except Exception:
            return cls(
                model_key=model_key,
                metadata=ModelMetadata(
                    key=model_key,
                    source_kind=source_kind,
                    model_id=public_model_id,
                    requested_revision=spec.revision,
                    transformers_version=t_ver,
                    tokenizers_version=tok_ver,
                    jinja2_version=j_ver,
                    status="unavailable",
                    failure_code="TOKENIZER_LOAD_FAILED",
                ),
                tokenizer=None,
                template_str=None,
                compiled_template=None,
                sanitized_id=spec.sanitized_id,
            )

        is_fast = bool(getattr(tokenizer, "is_fast", False)) and hasattr(
            tokenizer, "backend_tokenizer"
        )
        if not is_fast:
            return cls(
                model_key=model_key,
                metadata=ModelMetadata(
                    key=model_key,
                    source_kind=source_kind,
                    model_id=public_model_id,
                    requested_revision=spec.revision,
                    transformers_version=t_ver,
                    tokenizers_version=tok_ver,
                    jinja2_version=j_ver,
                    status="unavailable",
                    failure_code="SLOW_TOKENIZER_UNSUPPORTED",
                ),
                tokenizer=None,
                template_str=None,
                compiled_template=None,
                sanitized_id=spec.sanitized_id,
            )

        raw_max_len = getattr(tokenizer, "model_max_length", None)
        credible_max_len: int | None = None
        if (
            isinstance(raw_max_len, int)
            and not isinstance(raw_max_len, bool)
            and 1 <= raw_max_len <= CREDIBLE_MODEL_MAX_LENGTH_UPPER
        ):
            credible_max_len = raw_max_len

        init_kwargs = getattr(tokenizer, "init_kwargs", {})
        resolved_commit = (
            init_kwargs.get("_commit_hash") if isinstance(init_kwargs, dict) else None
        ) or getattr(tokenizer, "_commit_hash", None)
        if not isinstance(resolved_commit, str):
            resolved_commit = None

        template_str: str | None = None
        compiled_template: Any | None = None
        template_available = False
        nondeterministic_rejected = False
        native_gen_supported: bool | None = None
        template_hash: str | None = None

        try:
            template_str = tokenizer.get_chat_template()
            if isinstance(template_str, str) and template_str != "":
                template_hash = hashlib.sha256(template_str.encode("utf-8")).hexdigest()
                compiled_template = compile_tpl(template_str)
                native_gen_supported, nondeterministic_rejected = _inspect_template_ast(
                    compiled_template, template_str, jnodes
                )
                if not nondeterministic_rejected:
                    template_available = True
                else:
                    compiled_template = None
        except Exception:
            template_available = False
            compiled_template = None

        try:
            backend_str = tokenizer.backend_tokenizer.to_str()
            special_map = getattr(tokenizer, "special_tokens_map", {})
            fp_payload = json.dumps(
                {
                    "backend_tokenizer": backend_str,
                    "chat_template": template_str,
                    "special_tokens_map": special_map,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            fingerprint = hashlib.sha256(fp_payload).hexdigest()
        except Exception:
            fingerprint = None

        failure_code: str | None = None
        if nondeterministic_rejected:
            failure_code = "NONDETERMINISTIC_TEMPLATE"
        elif not template_available:
            failure_code = "TEMPLATE_UNAVAILABLE"

        meta = ModelMetadata(
            key=model_key,
            source_kind=source_kind,
            model_id=public_model_id,
            requested_revision=spec.revision,
            resolved_revision=resolved_commit,
            transformers_version=t_ver,
            tokenizers_version=tok_ver,
            jinja2_version=j_ver,
            tokenizer_fingerprint=fingerprint,
            template_sha256=template_hash,
            declared_max_length=credible_max_len,
            native_assistant_mask_supported=native_gen_supported,
            status="available",
            failure_code=failure_code,
        )
        return cls(
            model_key=model_key,
            metadata=meta,
            tokenizer=tokenizer,
            template_str=template_str,
            compiled_template=compiled_template,
            sanitized_id=spec.sanitized_id,
        )

    def _run_streaming_preflight(self, messages: list[dict[str, str]]) -> str:
        """Stream Jinja render chunks, aborting immediately above 2 MiB UTF-8 output."""
        if self._compiled_template is None or not hasattr(self._compiled_template, "generate"):
            return "preflight_unavailable"

        special_map = getattr(self._tokenizer, "special_tokens_map", {})
        if not isinstance(special_map, dict):
            return "preflight_unavailable"

        gen = None
        total_bytes = 0
        try:
            gen = self._compiled_template.generate(
                messages=messages,
                tools=None,
                documents=None,
                add_generation_prompt=False,
                **special_map,
            )
            for chunk in gen:
                if not isinstance(chunk, str):
                    if hasattr(gen, "close"):
                        gen.close()
                    return "preflight_unavailable"
                total_bytes += len(chunk.encode("utf-8"))
                if total_bytes > MAX_TEMPLATE_OUTPUT_BYTES:
                    if hasattr(gen, "close"):
                        gen.close()
                    return "output_limit"
        except Exception:
            if gen is not None and hasattr(gen, "close"):
                with contextlib.suppress(Exception):
                    gen.close()
            return "render_failed"
        return "ok"

    def tokenize_messages(
        self,
        messages: list[dict[str, str]],
        *,
        loss_mode: LossMode,
    ) -> RowTokenizationResult:
        """Run bounded preflight then native apply_chat_template tokenization."""
        if (
            self._tokenizer is None
            or not self.metadata.template_available
            or self._template_str is None
        ):
            return RowTokenizationResult(status="preflight_unavailable")

        preflight = self._run_streaming_preflight(messages)
        if preflight != "ok":
            return RowTokenizationResult(status=preflight)

        want_native_mask = (
            loss_mode == "assistant" and self.metadata.native_assistant_mask_supported is True
        )

        if want_native_mask:
            try:
                encoded = self._tokenizer.apply_chat_template(
                    messages,
                    chat_template=self._template_str,
                    tokenize=True,
                    add_generation_prompt=False,
                    padding=False,
                    truncation=False,
                    return_dict=True,
                    return_assistant_tokens_mask=True,
                )
                input_ids = _validate_input_ids(
                    encoded.get("input_ids") if hasattr(encoded, "get") else None
                )
                if input_ids is None:
                    return RowTokenizationResult(status="render_failed")
                if len(input_ids) > MAX_TOKENS_UNTRUNCATED:
                    return RowTokenizationResult(status="tokenization_limit")

                raw_mask = encoded.get("assistant_masks") if hasattr(encoded, "get") else None
                mask = _validate_assistant_mask(raw_mask, len(input_ids))
                if mask is None:
                    return RowTokenizationResult(
                        status="ok",
                        input_ids=input_ids,
                        assistant_mask=None,
                        mask_status="unavailable",
                    )
                return RowTokenizationResult(
                    status="ok",
                    input_ids=input_ids,
                    assistant_mask=mask,
                    mask_status="valid",
                )
            except Exception:
                # Retry tokenize-only to distinguish mask failure from render failure
                pass

        # Tokenize without native mask (all mode, unsupported template, or mask fallback)
        try:
            encoded = self._tokenizer.apply_chat_template(
                messages,
                chat_template=self._template_str,
                tokenize=True,
                add_generation_prompt=False,
                padding=False,
                truncation=False,
                return_dict=True,
                return_assistant_tokens_mask=False,
            )
            input_ids = _validate_input_ids(
                encoded.get("input_ids") if hasattr(encoded, "get") else None
            )
            if input_ids is None:
                return RowTokenizationResult(status="render_failed")
        except Exception:
            return RowTokenizationResult(status="render_failed")

        if len(input_ids) > MAX_TOKENS_UNTRUNCATED:
            return RowTokenizationResult(status="tokenization_limit")

        mask_status: MaskValidationStatus = "not_requested" if loss_mode == "all" else "unavailable"
        return RowTokenizationResult(
            status="ok",
            input_ids=input_ids,
            assistant_mask=None,
            mask_status=mask_status,
        )

    def decode_single_token(self, token_id: int) -> str:
        """Decode a single token ID for local --show-text inspection."""
        if self._tokenizer is None:
            return ""
        try:
            return str(self._tokenizer.decode([token_id], skip_special_tokens=False))
        except Exception:
            return ""
