"""Reproducibility utilities: seeding, deterministic mode toggles."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int = 42) -> None:
    """Set random seeds for reproducibility across all libraries.

    Args:
        seed: Random seed value.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def set_deterministic(enabled: bool = True) -> None:
    """Enable/disable deterministic operations in PyTorch.

    Note: Deterministic mode may reduce training throughput.

    Args:
        enabled: Whether to enforce deterministic behavior.
    """
    torch.use_deterministic_algorithms(enabled, warn_only=True)
    if enabled:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.deterministic = enabled
    torch.backends.cudnn.benchmark = not enabled


def setup_reproducibility(seed: int = 42, deterministic: bool = False) -> None:
    """Combined setup for seed + determinism.

    Args:
        seed: Random seed.
        deterministic: Whether to enable deterministic mode.
    """
    seed_everything(seed)
    set_deterministic(deterministic)
    if not deterministic:
        # Enable cuDNN benchmark for faster training
        torch.backends.cudnn.benchmark = True
