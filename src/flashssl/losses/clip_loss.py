"""CLIP-style contrastive loss for vision-language learning."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from flashssl.core.registry import register


@register("loss", "clip")
class CLIPContrastiveLoss(nn.Module):
    """Symmetric contrastive loss for image-text pairs.

    Computes cross-entropy in both directions (image→text and text→image)
    and averages them, following the CLIP paper.

    Args:
        temperature: Learnable or fixed temperature parameter.
        learnable_temperature: If True, temperature is a learnable parameter.
    """

    def __init__(
        self,
        temperature: float = 0.07,
        learnable_temperature: bool = True,
    ) -> None:
        super().__init__()
        if learnable_temperature:
            self.log_temperature = nn.Parameter(torch.tensor(temperature).log())
        else:
            self.register_buffer("log_temperature", torch.tensor(temperature).log())

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def forward(
        self, image_embeddings: torch.Tensor, text_embeddings: torch.Tensor
    ) -> torch.Tensor:
        """Compute CLIP contrastive loss.

        Args:
            image_embeddings: Normalized image embeddings (B, D).
            text_embeddings: Normalized text embeddings (B, D).

        Returns:
            Scalar loss (average of image→text and text→image CE).
        """
        image_embeddings = F.normalize(image_embeddings, dim=1)
        text_embeddings = F.normalize(text_embeddings, dim=1)

        # Similarity matrix (B, B)
        logits = torch.mm(image_embeddings, text_embeddings.t()) / self.temperature
        labels = torch.arange(logits.shape[0], device=logits.device)

        # Symmetric cross-entropy
        loss_i2t = F.cross_entropy(logits, labels)
        loss_t2i = F.cross_entropy(logits.t(), labels)

        return (loss_i2t + loss_t2i) / 2
