"""MLP projector / predictor heads."""

from __future__ import annotations

import torch
import torch.nn as nn

from flashssl.core.registry import register


@register("projector", "mlp")
class MLPProjector(nn.Module):
    """Two-layer MLP projection head for contrastive learning.

    Projects encoder output to a lower-dimensional embedding space.

    Args:
        input_dim: Input feature dimension.
        hidden_dim: Hidden layer dimension.
        output_dim: Output embedding dimension.
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 2048,
        output_dim: int = 128,
    ) -> None:
        super().__init__()
        self._output_dim = output_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project features.

        Args:
            x: Input tensor (B, input_dim).

        Returns:
            Projected tensor (B, output_dim).
        """
        return self.net(x)


@register("projector", "mlp3")
class MLP3Projector(nn.Module):
    """Three-layer MLP head (used by BYOL/DINO).

    Args:
        input_dim: Input dimension.
        hidden_dim: Hidden dimension.
        output_dim: Output dimension.
    """

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 2048,
        output_dim: int = 256,
    ) -> None:
        super().__init__()
        self._output_dim = output_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
