"""Generate a tiny offline local fast tokenizer with native generation blocks for demos."""

from __future__ import annotations

import argparse
from pathlib import Path


def build_demo_tokenizer(out_dir: Path) -> Path:
    """Create a deterministic offline WordLevel fast tokenizer with {% generation %} blocks."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = [
        "<unk>",
        "<s>",
        "</s>",
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "Be",
        "concise.",
        "What",
        "is",
        "the",
        "capital",
        "of",
        "France?",
        "Paris.",
        "Translate",
        "to",
        "French",
        "Good",
        "morning",
        "Bonjour",
        "Explain",
        "supervised",
        "fine-tuning",
        "in",
        "one",
        "short",
        "sentence.",
        "Supervised",
        "updates",
        "a",
        "pretrained",
        "language",
        "model",
        "on",
        "curated",
        "prompt-response",
        "pairs.",
        "Name",
        "three",
        "primary",
        "colors",
        "additive",
        "RGB",
        "and",
        "explain",
        "why",
        "screens",
        "use",
        "them.",
        "Red,",
        "green,",
        "blue",
        "are",
        "because",
        "combining",
        "them",
        "varying",
        "intensities",
        "produces",
        "wide",
        "spectrum",
        "visible",
        "light",
        "electronic",
        "displays.",
        "boiling",
        "point",
        "water",
        "at",
        "1",
        "atm?",
        "100",
        "degrees",
        "Celsius.",
    ]
    vocab = {tok: idx for idx, tok in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    backend.decoder = decoders.WordPiece(prefix="##")

    chat_template = (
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

    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        model_max_length=512,
        chat_template=chat_template,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(str(out_dir))
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an offline local demo tokenizer.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("tokenizer"),
        help="Destination directory for the generated fast tokenizer.",
    )
    args = parser.parse_args()
    dest = build_demo_tokenizer(args.out_dir)
    print(f"Saved offline demo tokenizer to {dest}")


if __name__ == "__main__":
    main()
