"""Model protocols: Encoder, Projector, Tokenizer."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class Encoder(Protocol):
    """Maps raw input tensor → latent representation.

    Wraps any backbone: ResNet, ViT, text transformer, audio encoder, etc.
    """

    @property
    def output_dim(self) -> int:
        """Dimensionality of the encoder's output representation."""
        ...

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input tensor.

        Args:
            x: Input tensor of shape (B, ...).

        Returns:
            Latent tensor of shape (B, output_dim).
        """
        ...


@runtime_checkable
class Projector(Protocol):
    """Maps latent representation → embedding space.

    Used as the projection head in contrastive methods.
    """

    @property
    def output_dim(self) -> int:
        """Dimensionality of the projected embedding."""
        ...

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Project latent to embedding space.

        Args:
            x: Latent tensor of shape (B, D).

        Returns:
            Projected tensor of shape (B, output_dim).
        """
        ...


@runtime_checkable
class Tokenizer(Protocol):
    """Converts raw modality input → tensor representation.

    Used for text, audio, video preprocessing before encoding.
    """

    def __call__(self, inputs: list[str] | torch.Tensor) -> torch.Tensor:
        """Tokenize raw inputs.

        Args:
            inputs: Raw inputs (text strings, waveforms, etc.).

        Returns:
            Tokenized tensor suitable for an encoder.
        """
        ...
