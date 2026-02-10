"""Lightweight text encoder for multimodal tasks.

Uses embedding lookup, average pooling, and a linear projection.
Suitable as a baseline text encoder for CLIP-style training.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TextEncoder(nn.Module):
    """Text encoder: embedding -> average pool -> linear projection.

    Args:
        vocab_size: Vocabulary size.
        embed_dim: Internal embedding dimension.
        output_dim: Final output dimension.
    """

    def __init__(
        self,
        vocab_size: int = 256,
        embed_dim: int = 128,
        output_dim: int = 128,
    ) -> None:
        super().__init__()
        self._output_dim = output_dim
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.proj = nn.Linear(embed_dim, output_dim)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Encode token IDs to fixed-size embeddings.

        Args:
            token_ids: ``(B, L)`` tensor of token IDs.

        Returns:
            Text embeddings ``(B, output_dim)``.
        """
        x = self.embedding(token_ids)  # (B, L, D)
        x = x.mean(dim=1)  # average pool
        return self.proj(x)
