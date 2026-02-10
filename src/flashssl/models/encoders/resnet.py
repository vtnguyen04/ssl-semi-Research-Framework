"""ResNet encoder with configurable backbone."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torchvision.models as models

from flashssl.core.registry import register


@register("encoder", "resnet18")
class ResNet18Encoder(nn.Module):
    """ResNet-18 backbone encoder for image inputs.

    Removes the final classification head, outputting a flat feature vector.

    Args:
        pretrained: Whether to load ImageNet pretrained weights.
    """

    def __init__(self, pretrained: bool = False, **kwargs: Any) -> None:
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        resnet = models.resnet18(weights=weights)
        # Remove the final FC layer
        self._output_dim = resnet.fc.in_features
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode image tensor.

        Args:
            x: Input tensor of shape (B, C, H, W).

        Returns:
            Feature tensor of shape (B, output_dim).
        """
        return self.backbone(x).flatten(1)


@register("encoder", "resnet50")
class ResNet50Encoder(nn.Module):
    """ResNet-50 backbone encoder.

    Args:
        pretrained: Whether to load ImageNet pretrained weights.
    """

    def __init__(self, pretrained: bool = False, **kwargs: Any) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = models.resnet50(weights=weights)
        self._output_dim = resnet.fc.in_features
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).flatten(1)
