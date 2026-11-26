"""Unit tests for model-aware preflight, native mask validation, and causal target analysis."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest
from tests.conftest import build_offline_fast_tokenizer

from trainready import AuditConfig, audit, inspect_sample
from trainready.config import MAX_TEMPLATE_OUTPUT_BYTES
from trainready.errors import ConfigError
from trainready.model.adapter import LoadedModelAdapter, parse_model_spec
from trainready.model.analysis import (
    analyze_sequence_slice,
    compute_prefix_sums,
    evaluate_slice_issues,
    nearest_rank_percentile,
)
from trainready.types import LossMode, RowRef, TruncationSide


def test_worked_reference_case_from_spec_section_7_4() -> None:
    # ids=[10,11,12,13,14,15], native mask [0,0,1,1,1,1]
    mask = [0, 0, 1, 1, 1, 1]
    prefix = compute_prefix_sums(mask)
    ref = RowRef(split="train", row=1)

    # Right length 4 -> [10,11,12,13], effective after=2, retention=0.5
    right_4 = analyze_sequence_slice(
        seq_len=6, max_length=4, truncation="right", loss_mode="assistant", mask_prefix=prefix
    )
    assert right_4.effective_targets_before == 4
    assert right_4.effective_targets_after == 2
    assert right_4.label_tokens_after == 2
    assert right_4.effective_targets_after / right_4.effective_targets_before == 0.5

    # Left length 4 -> [12,13,14,15], labels active=4, effective after=3, retention=0.75
    left_4 = analyze_sequence_slice(
        seq_len=6, max_length=4, truncation="left", loss_mode="assistant", mask_prefix=prefix
    )
    assert left_4.label_tokens_after == 4
    assert left_4.effective_targets_after == 3
    assert left_4.effective_targets_after / left_4.effective_targets_before == 0.75

    # Right length 2 -> no target, error EMPTY_TRAINING_TARGET
    right_2 = analyze_sequence_slice(
        seq_len=6, max_length=2, truncation="right", loss_mode="assistant", mask_prefix=prefix
    )
    assert right_2.effective_targets_after == 0
    iss = evaluate_slice_issues(
        ref=ref,
        model_key="m1",
        max_length=2,
        loss_mode="assistant",
        truncation="right",
        res=right_2,
    )
    assert any(i.code == "EMPTY_TRAINING_TARGET" and i.severity == "ERROR" for i in iss)


def _reference_direct_slice(
    *,
    seq_len: int,
    max_length: int,
    truncation: TruncationSide,
    loss_mode: LossMode,
    mask: list[int] | None,
) -> tuple[int, int, bool, int | None, int | None, int | None, int | None]:
    truncated = seq_len > max_length
    if truncated:
        start, end = (0, max_length) if truncation == "right" else (seq_len - max_length, seq_len)
    else:
        start, end = 0, seq_len
    retained = end - start

    if loss_mode == "all":
        return (
            seq_len,
            retained,
            truncated,
            seq_len,
            retained,
            max(0, seq_len - 1),
            max(0, retained - 1),
        )
    if mask is None:
        return (seq_len, retained, truncated, None, None, None, None)

    label_before = sum(mask)
    eff_before = sum(mask[1:]) if seq_len > 1 else 0
    sliced = mask[start:end]
    label_after = sum(sliced)
    eff_after = sum(sliced[1:]) if len(sliced) > 1 else 0
    return (seq_len, retained, truncated, label_before, label_after, eff_before, eff_after)


def test_1000_case_property_loop_prefix_sum_vs_direct_slice() -> None:
    """Compare prefix-sum analyze_sequence_slice against direct slice reference (1000 cases)."""
    rng = random.Random(42)
    for _ in range(1000):
        seq_len = rng.randint(0, 120)
        max_length = rng.randint(1, 140)
        truncation: TruncationSide = rng.choice(["right", "left"])
        loss_mode: LossMode = rng.choice(["assistant", "all"])
        use_mask = rng.choice([True, False]) if loss_mode == "assistant" else False
        mask = [rng.randint(0, 1) for _ in range(seq_len)] if use_mask else None
        prefix = compute_prefix_sums(mask) if mask is not None else None

        got = analyze_sequence_slice(
            seq_len=seq_len,
            max_length=max_length,
            truncation=truncation,
            loss_mode=loss_mode,
            mask_prefix=prefix,
        )
        exp = _reference_direct_slice(
            seq_len=seq_len,
            max_length=max_length,
            truncation=truncation,
            loss_mode=loss_mode,
            mask=mask,
        )
        assert (
            got.full_tokens,
            got.retained_tokens,
            got.truncated,
            got.label_tokens_before,
            got.label_tokens_after,
            got.effective_targets_before,
            got.effective_targets_after,
        ) == exp


def test_nearest_rank_percentile_and_single_token_sequence() -> None:
    from collections import Counter

    hist = Counter({10: 2, 20: 1, 30: 1})
    assert nearest_rank_percentile(hist, 4, 0.50) == 10
    assert nearest_rank_percentile(hist, 4, 0.95) == 30
    assert nearest_rank_percentile(Counter(), 0, 0.50) is None

    # Length 1 sequence has zero effective causal targets even in all mode
    res = analyze_sequence_slice(
        seq_len=1, max_length=16, truncation="right", loss_mode="all", mask_prefix=None
    )
    assert res.label_tokens_before == 1
    assert res.effective_targets_before == 0


def test_parse_model_spec_local_vs_remote_and_invalid(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir()
    parsed = parse_model_spec(str(tok_dir))
    assert parsed.is_local is True
    assert parsed.sanitized_id == "local:tok"

    remote = parse_model_spec("Qwen/Qwen3-0.6B@main")
    assert remote.is_local is False
    assert remote.target == "Qwen/Qwen3-0.6B"
    assert remote.revision == "main"

    with pytest.raises(ConfigError):
        parse_model_spec("./does_not_exist_dir")
    with pytest.raises(ConfigError):
        parse_model_spec("bad repo with spaces")
    with pytest.raises(ConfigError):
        parse_model_spec("org/repo@")


def test_model_audit_with_and_without_generation_block(
    tmp_path: Path, tok_with_gen_dir: Path, tok_without_gen_dir: Path
) -> None:
    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    train_p.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "hello world"},
                    {"role": "assistant", "content": "one two three four"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )
    eval_p.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "question alpha"},
                    {"role": "assistant", "content": "answer beta"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # 1. With generation block -> assistant mask valid, MODEL_CONTEXT_EXCEEDED for 1024 > 512
    rep1 = audit(
        train_p,
        eval_path=eval_p,
        config=AuditConfig(
            models=(str(tok_with_gen_dir),),
            max_lengths=(16, 1024),
            loss_mode="assistant",
        ),
    )
    assert rep1.coverage.model == "completed"
    assert rep1.coverage.targets == "completed"
    assert rep1.semantic_supervision_verified is False
    assert rep1.assistant_answer_preservation_verified is False
    assert rep1.config.packing is False and rep1.config.padding is False
    assert rep1.training_performed is False
    assert rep1.models[0].native_assistant_mask_supported is True
    assert any(
        i.code == "MODEL_CONTEXT_EXCEEDED" and i.max_length == 1024 for i in rep1.issues.examples
    )
    assert len(rep1.comparison) == 4  # 2 splits x 1 model x 2 lengths

    # 2. Without generation block -> AST detects unsupported, ASSISTANT_MASK_UNAVAILABLE, incomplete
    rep2 = audit(
        train_p,
        config=AuditConfig(
            models=(str(tok_without_gen_dir),), max_lengths=(16,), loss_mode="assistant"
        ),
    )
    assert rep2.models[0].native_assistant_mask_supported is False
    assert rep2.coverage.model == "completed"
    assert rep2.coverage.targets == "incomplete"
    assert rep2.status == "incomplete"
    assert any(i.code == "ASSISTANT_MASK_UNAVAILABLE" for i in rep2.issues.examples)
    assert rep2.comparison[0].supervision_retained_ratio is None
    assert rep2.comparison[0].original_effective_targets is None
    assert rep2.comparison[0].coverage_targets == "incomplete"
    # Sentinel 10**30 must be treated as unknown (None), so no MODEL_CONTEXT_EXCEEDED
    assert rep2.models[0].declared_max_length is None
    assert not any(i.code == "MODEL_CONTEXT_EXCEEDED" for i in rep2.issues.examples)

    # 3. Cross-model comparison in all mode
    rep3 = audit(
        train_p,
        config=AuditConfig(
            models=(str(tok_with_gen_dir), str(tok_without_gen_dir)),
            max_lengths=(16, 32),
            loss_mode="all",
        ),
    )
    assert rep3.coverage.model == "completed"
    assert rep3.coverage.targets == "completed"
    assert [c.model_key for c in rep3.comparison] == ["m1", "m1", "m2", "m2"]
    assert [c.max_length for c in rep3.comparison] == [16, 32, 16, 32]


def test_generation_block_whitespace_control_comments_and_ambiguous_dict(tmp_path: Path) -> None:
    tpl_ws = (
        "{# leading comment #}"
        "{%- for m in messages -%}"
        "{{ '<|' + m.role + '|>' }}"
        "{%- if m.role == 'assistant' -%}"
        "{%- generation -%}{{ m.content }}{%- endgeneration -%}"
        "{%- else -%}"
        "{{ m.content }}"
        "{%- endif -%}"
        "{{ ' ' }}"
        "{%- endfor -%}"
    )
    tok_ws = build_offline_fast_tokenizer(tmp_path / "tok_ws", chat_template=tpl_ws)
    train_p = tmp_path / "train.jsonl"
    train_p.write_text(
        json.dumps({"prompt": "hello world", "completion": "one two three"}) + "\n",
        encoding="utf-8",
    )

    rep = audit(train_p, config=AuditConfig(models=(str(tok_ws),), loss_mode="assistant"))
    assert rep.models[0].native_assistant_mask_supported is True
    assert rep.coverage.targets == "completed"
    assert rep.comparison[0].assistant_mask_valid_rows == 1

    # Ambiguous multi-template dict without 'default' key -> TEMPLATE_UNAVAILABLE
    amb_dir = build_offline_fast_tokenizer(tmp_path / "tok_amb", chat_template=None)
    cfg_json = amb_dir / "tokenizer_config.json"
    cfg_data = json.loads(cfg_json.read_text(encoding="utf-8"))
    cfg_data["chat_template"] = {
        "chat": "{% for m in messages %}{{ m.content }}{% endfor %}",
        "tool_use": "{% for m in messages %}{{ m.content }}{% endfor %}",
    }
    cfg_json.write_text(json.dumps(cfg_data), encoding="utf-8")

    rep_amb = audit(train_p, config=AuditConfig(models=(str(amb_dir),), loss_mode="all"))
    assert rep_amb.models[0].template_available is False
    assert rep_amb.models[0].failure_code == "TEMPLATE_UNAVAILABLE"
    assert rep_amb.coverage.model == "incomplete"
    assert rep_amb.comparison[0].full_tokens_sum is None
    assert rep_amb.comparison[0].original_effective_targets is None


def test_model_template_unavailable_nondeterministic_and_render_failed(
    tmp_path: Path, tok_no_template_dir: Path, tok_nondeterministic_dir: Path
) -> None:
    train_p = tmp_path / "train.jsonl"
    train_p.write_text(
        json.dumps({"prompt": "hello", "completion": "world"}) + "\n", encoding="utf-8"
    )

    rep_none = audit(train_p, config=AuditConfig(models=(str(tok_no_template_dir),)))
    assert rep_none.models[0].template_available is False
    assert rep_none.coverage.model == "incomplete"
    assert rep_none.status == "incomplete"
    assert any(i.code == "TEMPLATE_UNAVAILABLE" for i in rep_none.issues.examples)

    rep_nd = audit(train_p, config=AuditConfig(models=(str(tok_nondeterministic_dir),)))
    assert rep_nd.models[0].nondeterministic_template_rejected is True
    assert rep_nd.models[0].template_available is False
    assert rep_nd.coverage.model == "incomplete"

    # Explicit raise_exception template -> TEMPLATE_RENDER_FAILED
    fail_dir = build_offline_fast_tokenizer(
        tmp_path / "tok_fail",
        chat_template="{{ raise_exception('unsupported role') }}",
    )
    rep_fail = audit(train_p, config=AuditConfig(models=(str(fail_dir),)))
    assert rep_fail.status == "not_ready"
    assert any(i.code == "TEMPLATE_RENDER_FAILED" for i in rep_fail.issues.examples)


def test_streaming_preflight_exact_2mib_boundary_and_overflow_never_calls_native(
    tmp_path: Path, tok_with_gen_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Exact 2 MiB boundary across chunks -> succeeds and calls apply_chat_template
    adapter_ok = LoadedModelAdapter.from_spec(
        model_key="m1",
        spec=parse_model_spec(str(tok_with_gen_dir)),
        allow_download=False,
    )
    chunk_64k = "a" * 65_536

    class _ExactLimitTemplate:
        def generate(self, **kwargs: object) -> object:
            # 32 * 65,536 = 2,097,152 = exactly MAX_TEMPLATE_OUTPUT_BYTES
            for _ in range(MAX_TEMPLATE_OUTPUT_BYTES // 65_536):
                yield chunk_64k

    calls_ok = 0

    def fake_apply_ok(*args: object, **kwargs: object) -> dict[str, Any]:
        nonlocal calls_ok
        calls_ok += 1
        return {"input_ids": [1, 2, 3, 4], "assistant_masks": [0, 0, 1, 1]}

    monkeypatch.setattr(adapter_ok, "_compiled_template", _ExactLimitTemplate())
    monkeypatch.setattr(adapter_ok._tokenizer, "apply_chat_template", fake_apply_ok)
    res_ok = adapter_ok.tokenize_messages(
        [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}],
        loss_mode="assistant",
    )
    assert res_ok.status == "ok"
    assert calls_ok == 1

    # 2. 2 MiB + 1 byte across repeated chunks -> TEMPLATE_OUTPUT_LIMIT and NEVER calls native
    adapter_over = LoadedModelAdapter.from_spec(
        model_key="m1",
        spec=parse_model_spec(str(tok_with_gen_dir)),
        allow_download=False,
    )
    closed = False

    class _OverLimitTemplate:
        def generate(self, **kwargs: object) -> object:
            def _gen() -> Any:
                nonlocal closed
                try:
                    for _ in range(32):
                        yield chunk_64k
                    yield "x"  # 2,097,153 bytes -> triggers abort
                    yield "should_not_reach"
                finally:
                    closed = True

            return _gen()

    calls_over = 0

    def fail_if_called(*args: object, **kwargs: object) -> dict[str, Any]:
        nonlocal calls_over
        calls_over += 1
        raise AssertionError(
            "Native apply_chat_template must NEVER be called on preflight overflow"
        )

    monkeypatch.setattr(adapter_over, "_compiled_template", _OverLimitTemplate())
    monkeypatch.setattr(adapter_over._tokenizer, "apply_chat_template", fail_if_called)
    res_over = adapter_over.tokenize_messages(
        [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}],
        loss_mode="assistant",
    )
    assert res_over.status == "output_limit"
    assert calls_over == 0
    assert closed is True


def test_unavailable_preflight_and_slow_tokenizer_rejected(
    tmp_path: Path, tok_with_gen_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Unavailable preflight fails closed (never calls native tokenization)
    adapter = LoadedModelAdapter.from_spec(
        model_key="m1",
        spec=parse_model_spec(str(tok_with_gen_dir)),
        allow_download=False,
    )
    monkeypatch.setattr(adapter, "_compiled_template", object())
    monkeypatch.setattr(
        adapter._tokenizer,
        "apply_chat_template",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must fail closed")),
    )
    res = adapter.tokenize_messages(
        [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}],
        loss_mode="all",
    )
    assert res.status == "preflight_unavailable"

    # Slow tokenizer rejected
    class _SlowTok:
        is_fast = False

    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *a, **kw: _SlowTok(),
    )
    slow_adapter = LoadedModelAdapter.from_spec(
        model_key="m1",
        spec=parse_model_spec(str(tok_with_gen_dir)),
        allow_download=False,
    )
    assert slow_adapter.metadata.status == "unavailable"
    assert slow_adapter.metadata.failure_code == "SLOW_TOKENIZER_UNSUPPORTED"
    assert slow_adapter.metadata.is_fast_tokenizer is False


def test_semantic_boundary_non_semantic_masks_and_all_loss_answer_removed(tmp_path: Path) -> None:
    # 1. Template masks ONLY control token <|assistant|>, omitting assistant answer content
    ctrl_tpl = (
        "{% for m in messages %}"
        "{% if m.role == 'assistant' %}"
        "{% generation %}{{ '<|assistant|>' }}{% endgeneration %}{{ m.content }}"
        "{% else %}"
        "{{ '<|' + m.role + '|>' }}{{ m.content }}"
        "{% endif %}{{ ' ' }}"
        "{% endfor %}"
    )
    tok_ctrl = build_offline_fast_tokenizer(tmp_path / "tok_ctrl", chat_template=ctrl_tpl)

    # 2. Template omits earlier assistant turn from generation block
    omit_tpl = (
        "{% for m in messages %}"
        "{{ '<|' + m.role + '|>' }}"
        "{% if m.role == 'assistant' and loop.last %}"
        "{% generation %}{{ m.content }}{% endgeneration %}"
        "{% else %}{{ m.content }}{% endif %}{{ ' ' }}"
        "{% endfor %}"
    )
    tok_omit = build_offline_fast_tokenizer(tmp_path / "tok_omit", chat_template=omit_tpl)

    train_p = tmp_path / "train.jsonl"
    train_p.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "hello world"},
                    {"role": "assistant", "content": "one two"},
                    {"role": "user", "content": "question alpha"},
                    {"role": "assistant", "content": "answer beta gamma"},
                ]
            }
        )
        + "\n",
        encoding="utf-8",
    )

    for tok in (tok_ctrl, tok_omit):
        rep = audit(train_p, config=AuditConfig(models=(str(tok),), max_lengths=(64,)))
        assert rep.semantic_supervision_verified is False
        assert rep.assistant_answer_preservation_verified is False
        insp = inspect_sample(
            train_p,
            row=1,
            config=AuditConfig(models=(str(tok),), max_lengths=(64,)),
        )
        assert insp.semantic_supervision_verified is False
        assert insp.assistant_answer_preservation_verified is False

    # 3. All-loss mode where right truncation removes entire assistant answer
    no_gen_tpl = "{% for m in messages %}{{ '<|' + m.role + '|>' + m.content + ' ' }}{% endfor %}"
    tok_all = build_offline_fast_tokenizer(tmp_path / "tok_all", chat_template=no_gen_tpl)
    long_prompt = " ".join(["hello"] * 25)
    ans_removed_p = tmp_path / "ans_removed.jsonl"
    ans_removed_p.write_text(
        json.dumps({"prompt": long_prompt, "completion": "answer beta"}) + "\n",
        encoding="utf-8",
    )
    rep_all = audit(
        ans_removed_p,
        config=AuditConfig(
            models=(str(tok_all),), max_lengths=(16,), loss_mode="all", truncation="right"
        ),
    )
    assert rep_all.comparison[0].retained_effective_targets == 15
    assert rep_all.semantic_supervision_verified is False
    assert rep_all.assistant_answer_preservation_verified is False


def test_native_mask_failure_retries_tokenize_only_as_mask_unavailable(
    tmp_path: Path, tok_with_gen_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    adapter = LoadedModelAdapter.from_spec(
        model_key="m1",
        spec=parse_model_spec(str(tok_with_gen_dir)),
        allow_download=False,
    )
    orig_apply = adapter._tokenizer.apply_chat_template

    def flaky_apply(*args: object, **kwargs: object) -> object:
        if kwargs.get("return_assistant_tokens_mask"):
            raise RuntimeError("simulated mask extraction error")
        return orig_apply(*args, **kwargs)

    monkeypatch.setattr(adapter._tokenizer, "apply_chat_template", flaky_apply)
    res = adapter.tokenize_messages(
        [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "world"}],
        loss_mode="assistant",
    )
    assert res.status == "ok"
    assert res.input_ids is not None
    assert res.mask_status == "unavailable"
