"""Base method class that wires encoder + projector + loss."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import torch
import torch.nn as nn


class BaseMethod(ABC, nn.Module):
    """Abstract base for SSL/Semi-SL methods.

    A method owns its encoder, projector, and loss, and defines
    how a batch flows through them in `training_step`.

    Subclasses only need to implement `training_step`.
    """

    def __init__(self) -> None:
        super().__init__()

    @abstractmethod
    def training_step(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Execute one training step.

        Args:
            batch: Collated batch dict with 'views', 'labels', etc.

        Returns:
            Dict with at least 'loss' key (scalar tensor).
        """
        ...

    def get_encoder(self) -> nn.Module:
        """Return the backbone encoder for downstream use.

        Override if the encoder is wrapped or nested differently.
        """
        if hasattr(self, "encoder"):
            return self.encoder  # type: ignore[return-value]
        raise NotImplementedError("Subclass must implement get_encoder or have .encoder attribute")
