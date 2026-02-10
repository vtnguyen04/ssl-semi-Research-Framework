"""CLIP-style multimodal contrastive method."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from flashssl.core.registry import register
from flashssl.losses.clip_loss import CLIPContrastiveLoss
from flashssl.methods.base import BaseMethod


class DummyTextEncoder(nn.Module):
    """Simple text encoder for CLIP prototyping.

    Embeds token IDs and averages across the sequence.

    Args:
        vocab_size: Vocabulary size.
        embed_dim: Embedding dimension.
        output_dim: Output dimension.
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
        """Encode token IDs.

        Args:
            token_ids: (B, L) tensor of token IDs.

        Returns:
            Text embeddings (B, output_dim).
        """
        x = self.embedding(token_ids)  # (B, L, D)
        x = x.mean(dim=1)  # Average pooling
        return self.proj(x)


@register("method", "clip")
class CLIPMethod(BaseMethod):
    """CLIP-style vision-language contrastive learning.

    Pairs an image encoder with a text encoder and optimizes
    symmetric contrastive loss.

    Args:
        image_encoder: Vision backbone.
        text_encoder: Text backbone.
        image_projector: Optional projection head for images.
        text_projector: Optional projection head for text.
        loss_fn: Contrastive loss function.
    """

    def __init__(
        self,
        image_encoder: nn.Module | None = None,
        text_encoder: nn.Module | None = None,
        image_projector: nn.Module | None = None,
        text_projector: nn.Module | None = None,
        loss_fn: nn.Module | None = None,
        embed_dim: int = 128,
    ) -> None:
        super().__init__()
        # Default to minimal encoders for prototyping
        from flashssl.models.encoders.resnet import ResNet18Encoder

        self.encoder = image_encoder or ResNet18Encoder()
        self.text_encoder = text_encoder or DummyTextEncoder(output_dim=embed_dim)

        # Optional projectors to align embedding dims
        img_dim = self.encoder.output_dim  # type: ignore[union-attr]
        txt_dim = self.text_encoder.output_dim  # type: ignore[union-attr]

        self.image_projector = image_projector or (
            nn.Linear(img_dim, embed_dim) if img_dim != embed_dim else nn.Identity()
        )
        self.text_projector = text_projector or (
            nn.Linear(txt_dim, embed_dim) if txt_dim != embed_dim else nn.Identity()
        )

        self.loss_fn = loss_fn or CLIPContrastiveLoss()

    def training_step(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """CLIP training step.

        Expects batch with:
            - 'images': (B, C, H, W) image tensor
            - 'text_ids': (B, L) token ID tensor

        Returns:
            Dict with 'loss'.
        """
        images = batch["images"]
        text_ids = batch["text_ids"]

        # Encode both modalities
        img_features = self.image_projector(self.encoder(images))
        txt_features = self.text_projector(self.text_encoder(text_ids))

        loss = self.loss_fn(img_features, txt_features)
        return {"loss": loss}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Image-only forward for feature extraction."""
        return self.encoder(x)
