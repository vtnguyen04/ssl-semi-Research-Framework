"""SimCLR method implementation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from flashssl.core.registry import register
from flashssl.losses.info_nce import InfoNCELoss
from flashssl.methods.base import BaseMethod
from flashssl.models.encoders.resnet import ResNet18Encoder
from flashssl.models.projectors.mlp import MLPProjector


@register("method", "simclr")
class SimCLR(BaseMethod):
    """SimCLR: A Simple Framework for Contrastive Learning.

    Encodes two views of each image through a shared encoder and projector,
    then optimizes InfoNCE loss to pull positive pairs together.

    Args:
        encoder: Backbone encoder module.
        projector: Projection head module.
        loss_fn: Contrastive loss function.
    """

    def __init__(
        self,
        encoder: nn.Module | None = None,
        projector: nn.Module | None = None,
        loss_fn: nn.Module | None = None,
        temperature: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = encoder or ResNet18Encoder()
        encoder_dim = self.encoder.output_dim  # type: ignore[union-attr]
        self.projector = projector or MLPProjector(input_dim=encoder_dim)
        self.loss_fn = loss_fn or InfoNCELoss(temperature=temperature)

    def training_step(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """SimCLR training step.

        Args:
            batch: Batch dict with 'views' (list of 2 tensors).

        Returns:
            Dict with 'loss' scalar.
        """
        views = batch["views"]
        assert len(views) >= 2, "SimCLR requires at least 2 views"

        # Encode both views through shared encoder + projector
        z1 = self.projector(self.encoder(views[0]))
        z2 = self.projector(self.encoder(views[1]))

        loss = self.loss_fn(z1, z2)
        return {"loss": loss}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass for inference/feature extraction.

        Args:
            x: Input tensor (B, C, H, W).

        Returns:
            Encoded features (B, D).
        """
        return self.encoder(x)
