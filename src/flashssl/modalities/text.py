"""Text modality definition."""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from flashssl.core.registry import register


@register("modality", "text")
class TextModality:
    """Text modality with character-level tokenization.

    For production, this should be replaced with a proper BPE/WordPiece tokenizer.

    Args:
        vocab_size: Vocabulary size.
        max_length: Maximum sequence length.
    """

    def __init__(self, vocab_size: int = 256, max_length: int = 64) -> None:
        self._vocab_size = vocab_size
        self._max_length = max_length

    @property
    def name(self) -> str:
        return "text"

    def get_encoder(self) -> nn.Module:
        from flashssl.methods.clip import DummyTextEncoder

        return DummyTextEncoder(vocab_size=self._vocab_size)

    def preprocess(self, raw_input: Any) -> Any:
        from flashssl.models.tokenizers.simple_text import SimpleTextTokenizer

        tokenizer = SimpleTextTokenizer(vocab_size=self._vocab_size, max_length=self._max_length)
        if isinstance(raw_input, str):
            raw_input = [raw_input]
        return tokenizer(raw_input)
