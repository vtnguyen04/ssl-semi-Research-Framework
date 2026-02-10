"""Image modality definition."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
import torchvision.transforms as T

from flashssl.core.registry import register


@register("modality", "image")
class ImageModality:
    """Image modality with standard preprocessing.

    Args:
        image_size: Target image size.
    """

    def __init__(self, image_size: int = 224) -> None:
        self._image_size = image_size
        self._preprocess = T.Compose(
            [
                T.Resize(image_size),
                T.CenterCrop(image_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @property
    def name(self) -> str:
        return "image"

    def get_encoder(self) -> nn.Module:
        from flashssl.models.encoders.resnet import ResNet18Encoder

        return ResNet18Encoder()

    def preprocess(self, raw_input: Any) -> Any:
        return self._preprocess(raw_input)
