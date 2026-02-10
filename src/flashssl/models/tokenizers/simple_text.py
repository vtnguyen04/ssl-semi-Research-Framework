"""Simple text tokenizer for CLIP-style experiments."""

from __future__ import annotations

import torch
import torch.nn as nn

from flashssl.core.registry import register


@register("tokenizer", "simple_text")
class SimpleTextTokenizer(nn.Module):
    """Character-level text tokenizer for prototyping.

    Maps characters to integer indices. Not suitable for production —
    use a proper BPE/WordPiece tokenizer for real experiments.

    Args:
        vocab_size: Maximum vocabulary size.
        max_length: Maximum sequence length.
    """

    def __init__(self, vocab_size: int = 256, max_length: int = 64) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_length = max_length

    def forward(self, inputs: list[str] | torch.Tensor) -> torch.Tensor:
        """Tokenize text inputs.

        Args:
            inputs: List of text strings, or pre-tokenized tensor.

        Returns:
            Token IDs tensor of shape (B, max_length).
        """
        if isinstance(inputs, torch.Tensor):
            return inputs

        batch: list[torch.Tensor] = []
        for text in inputs:
            ids = [ord(c) % self.vocab_size for c in text[: self.max_length]]
            # Pad to max_length
            ids = ids + [0] * (self.max_length - len(ids))
            batch.append(torch.tensor(ids, dtype=torch.long))

        return torch.stack(batch)
