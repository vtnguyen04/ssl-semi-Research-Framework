"""Loss protocol and base utilities."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class Loss(Protocol):
    """Computes scalar loss from embeddings or logits.

    Implementations should be stateless and support mixed precision.
    """

    def __call__(self, *embeddings: torch.Tensor, **kwargs: torch.Tensor) -> torch.Tensor:
        """Compute loss.

        Args:
            *embeddings: One or more embedding tensors from different views/modalities.
            **kwargs: Additional tensors (labels, masks, etc.).

        Returns:
            Scalar loss tensor.
        """
        ...
