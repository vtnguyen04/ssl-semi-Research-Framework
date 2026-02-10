"""Modality protocol for multimodal extensibility."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import torch.nn as nn


@runtime_checkable
class Modality(Protocol):
    """Defines a modality's preprocessing, tokenization, and encoding.

    Each modality provides its own pipeline from raw input to encoded representation.
    Adding a new modality (video, audio, etc.) only requires implementing this protocol.
    """

    @property
    def name(self) -> str:
        """Human-readable modality name (e.g., 'image', 'text', 'audio')."""
        ...

    def get_encoder(self) -> nn.Module:
        """Get the encoder module for this modality.

        Returns:
            An nn.Module that maps preprocessed input → latent representation.
        """
        ...

    def preprocess(self, raw_input: Any) -> Any:
        """Preprocess raw input before encoding.

        Args:
            raw_input: Raw data (PIL image, text string, audio waveform).

        Returns:
            Preprocessed data ready for the encoder.
        """
        ...
