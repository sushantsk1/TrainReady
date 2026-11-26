"""Shared pytest fixtures for offline fast tokenizers and sample datasets."""

from __future__ import annotations

from pathlib import Path

import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast


def build_offline_fast_tokenizer(
    dest_dir: Path,
    *,
    chat_template: str | None,
    model_max_length: int = 4096,
) -> Path:
    """Create and save a deterministic offline fast tokenizer directory."""
    vocab = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "<|system|>": 3,
        "<|user|>": 4,
        "<|assistant|>": 5,
        "hello": 6,
        "world": 7,
        "question": 8,
        "answer": 9,
        "one": 10,
        "two": 11,
        "three": 12,
        "four": 13,
        "five": 14,
        "six": 15,
        "alpha": 16,
        "beta": 17,
        "gamma": 18,
        " ": 19,
        "\n": 20,
    }
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.decoder = decoders.WordPiece(prefix="##")

    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        model_max_length=model_max_length,
        chat_template=chat_template,
    )
    dest_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(dest_dir))
    return dest_dir


@pytest.fixture
def tok_with_gen_dir(tmp_path: Path) -> Path:
    tpl = (
        "{% for m in messages %}"
        "{{ '<|' + m.role + '|>' }}"
        "{% if m.role == 'assistant' %}"
        "{% generation %}{{ m.content }}{% endgeneration %}"
        "{% else %}"
        "{{ m.content }}"
        "{% endif %}"
        "{{ ' ' }}"
        "{% endfor %}"
    )
    return build_offline_fast_tokenizer(
        tmp_path / "tok_with_gen", chat_template=tpl, model_max_length=512
    )


@pytest.fixture
def tok_without_gen_dir(tmp_path: Path) -> Path:
    tpl = "{% for m in messages %}{{ '<|' + m.role + '|>' + m.content + ' ' }}{% endfor %}"
    return build_offline_fast_tokenizer(
        tmp_path / "tok_without_gen", chat_template=tpl, model_max_length=10**30
    )


@pytest.fixture
def tok_no_template_dir(tmp_path: Path) -> Path:
    return build_offline_fast_tokenizer(tmp_path / "tok_no_tpl", chat_template=None)


@pytest.fixture
def tok_nondeterministic_dir(tmp_path: Path) -> Path:
    tpl = "{{ strftime_now('%Y') }}{% for m in messages %}{{ m.content }}{% endfor %}"
    return build_offline_fast_tokenizer(tmp_path / "tok_nondet", chat_template=tpl)
