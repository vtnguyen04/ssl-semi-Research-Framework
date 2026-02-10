"""InfoNCE (NT-Xent) loss for contrastive learning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from flashssl.core.registry import register


@register("loss", "info_nce")
class InfoNCELoss(nn.Module):
    """Normalized Temperature-scaled Cross-Entropy (NT-Xent) loss.

    Used by SimCLR. Treats the other view of the same sample as positive
    and all other samples in the batch as negatives.

    Args:
        temperature: Temperature scaling factor.
    """

    def __init__(self, temperature: float = 0.1) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """Compute InfoNCE loss between two sets of embeddings.

        Args:
            z1: Embeddings from view 1, shape (B, D).
            z2: Embeddings from view 2, shape (B, D).

        Returns:
            Scalar loss.
        """
        # L2 normalize
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        B = z1.shape[0]

        # Concatenate: [z1; z2] shape (2B, D)
        z = torch.cat([z1, z2], dim=0)

        # Cosine similarity matrix (2B, 2B)
        sim = torch.mm(z, z.t()) / self.temperature

        # Mask out self-similarity
        mask = ~torch.eye(2 * B, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill(~mask, float("-inf"))

        # Positive pairs: (i, i+B) and (i+B, i)
        labels = torch.cat(
            [
                torch.arange(B, 2 * B, device=z.device),
                torch.arange(0, B, device=z.device),
            ]
        )

        return F.cross_entropy(sim, labels)
