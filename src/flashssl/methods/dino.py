"""DINO — self-distillation with no labels.

Student-teacher framework with EMA teacher, multi-crop training,
and cross-entropy loss on centered/sharpened softmax outputs.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from flashssl.core.registry import register
from flashssl.losses.dino_loss import DINOLoss
from flashssl.methods.base import BaseMethod
from flashssl.models.encoders.resnet import ResNet18Encoder
from flashssl.models.projectors.mlp import MLP3Projector


def _ema_update(online: nn.Module, target: nn.Module, tau: float) -> None:
    for p_online, p_target in zip(online.parameters(), target.parameters()):
        p_target.data.mul_(tau).add_(p_online.data, alpha=1.0 - tau)


class DINOHead(nn.Module):
    """DINO projection head: MLP + L2-norm + linear prototypes.

    Args:
        input_dim: Encoder output dimension.
        hidden_dim: Hidden layer dimension.
        bottleneck_dim: Bottleneck before last layer.
        output_dim: Number of prototypes (output dimension).
    """

    def __init__(
        self,
        input_dim: int = 192,
        hidden_dim: int = 2048,
        bottleneck_dim: int = 256,
        output_dim: int = 4096,
    ) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, bottleneck_dim),
        )
        self.last_layer = nn.utils.parametrizations.weight_norm(
            nn.Linear(bottleneck_dim, output_dim, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(x)
        x = nn.functional.normalize(x, dim=-1)
        return self.last_layer(x)


@register("method", "dino")
class DINO(BaseMethod):
    """DINO self-distillation method.

    Args:
        encoder: Vision backbone (ViT recommended).
        head: DINO projection head.
        output_dim: Prototype dimension for the head and loss.
        ema_tau: Initial EMA decay for teacher. Ramps to 1.0 via cosine.
        teacher_temp: Teacher softmax temperature.
        student_temp: Student softmax temperature.
        center_momentum: EMA momentum for loss centering.
        n_global_crops: Number of global crops (teacher receives these).
    """

    def __init__(
        self,
        encoder: nn.Module | None = None,
        head: nn.Module | None = None,
        output_dim: int = 4096,
        ema_tau: float = 0.996,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
        n_global_crops: int = 2,
    ) -> None:
        super().__init__()
        self.encoder = encoder or ResNet18Encoder()
        enc_dim = self.encoder.output_dim  # type: ignore[union-attr]
        self.head = head or DINOHead(input_dim=enc_dim, output_dim=output_dim)

        # Teacher (EMA, no gradients)
        self.teacher_encoder = copy.deepcopy(self.encoder)
        self.teacher_head = copy.deepcopy(self.head)
        for p in self.teacher_encoder.parameters():
            p.requires_grad_(False)
        for p in self.teacher_head.parameters():
            p.requires_grad_(False)

        self.ema_tau = ema_tau
        self.n_global_crops = n_global_crops

        self.loss_fn = DINOLoss(
            output_dim=output_dim,
            teacher_temp=teacher_temp,
            student_temp=student_temp,
            center_momentum=center_momentum,
        )

    @torch.no_grad()
    def _update_teacher(self) -> None:
        _ema_update(self.encoder, self.teacher_encoder, self.ema_tau)
        _ema_update(self.head, self.teacher_head, self.ema_tau)

    def training_step(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        views = batch["views"]

        # Student: all crops
        student_out = [self.head(self.encoder(v)) for v in views]

        # Teacher: global crops only (no gradient)
        with torch.no_grad():
            teacher_out = [
                self.teacher_head(self.teacher_encoder(v))
                for v in views[: self.n_global_crops]
            ]

        loss = self.loss_fn(student_out, teacher_out)
        self._update_teacher()
        return {"loss": loss}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
