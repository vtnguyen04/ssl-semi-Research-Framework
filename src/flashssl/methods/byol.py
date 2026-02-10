"""BYOL method stub — Bootstrap Your Own Latent."""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from flashssl.core.registry import register
from flashssl.methods.base import BaseMethod
from flashssl.models.encoders.resnet import ResNet18Encoder
from flashssl.models.projectors.mlp import MLP3Projector


def _ema_update(online: nn.Module, target: nn.Module, tau: float) -> None:
    """Exponential moving average update for target network."""
    for p_online, p_target in zip(online.parameters(), target.parameters()):
        p_target.data.mul_(tau).add_(p_online.data, alpha=1.0 - tau)


@register("method", "byol")
class BYOL(BaseMethod):
    """BYOL stub with EMA target network.

    Uses online/target encoder-projector pairs with a predictor on the online side.
    No negative pairs needed — loss is a simple cosine similarity.

    Args:
        encoder: Backbone encoder.
        projector: Projection head.
        predictor: Predictor head (online only).
        ema_tau: EMA decay rate for target network.
    """

    def __init__(
        self,
        encoder: nn.Module | None = None,
        projector: nn.Module | None = None,
        predictor: nn.Module | None = None,
        ema_tau: float = 0.996,
    ) -> None:
        super().__init__()
        self.encoder = encoder or ResNet18Encoder()
        encoder_dim = self.encoder.output_dim  # type: ignore[union-attr]
        self.projector = projector or MLP3Projector(input_dim=encoder_dim)
        proj_dim = self.projector.output_dim  # type: ignore[union-attr]
        self.predictor = predictor or nn.Sequential(
            nn.Linear(proj_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )
        self.ema_tau = ema_tau

        # Target network (no gradients)
        self.target_encoder = copy.deepcopy(self.encoder)
        self.target_projector = copy.deepcopy(self.projector)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        for p in self.target_projector.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def _update_target(self) -> None:
        _ema_update(self.encoder, self.target_encoder, self.ema_tau)
        _ema_update(self.projector, self.target_projector, self.ema_tau)

    def _loss(self, p: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Negative cosine similarity loss."""
        return 2 - 2 * F.cosine_similarity(p, z.detach(), dim=-1).mean()

    def training_step(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        views = batch["views"]
        assert len(views) >= 2

        # Online
        z1_online = self.projector(self.encoder(views[0]))
        z2_online = self.projector(self.encoder(views[1]))
        p1 = self.predictor(z1_online)
        p2 = self.predictor(z2_online)

        # Target
        with torch.no_grad():
            z1_target = self.target_projector(self.target_encoder(views[0]))
            z2_target = self.target_projector(self.target_encoder(views[1]))

        loss = (self._loss(p1, z2_target) + self._loss(p2, z1_target)) / 2
        self._update_target()
        return {"loss": loss}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
