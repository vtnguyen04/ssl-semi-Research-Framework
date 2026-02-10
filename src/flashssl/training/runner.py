"""Experiment runner: ties config → data → method → trainer."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from flashssl.core.config import ExperimentConfig, load_config, save_config
from flashssl.core.registry import get
from flashssl.data.loader import create_fast_dataloader
from flashssl.training.callbacks import SmartCheckpointCallback, TQDMProgressCallback
from flashssl.training.trainer import Trainer

logger = logging.getLogger(__name__)


def run_experiment(config: ExperimentConfig) -> dict[str, float]:
    """Run a complete training experiment from config.

    Args:
        config: Fully resolved experiment configuration.

    Returns:
        Final training metrics.
    """
    # Save config for reproducibility
    ckpt_dir = Path(config.training.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    save_config(config, ckpt_dir / "config.yaml")

    # Build augmentation
    aug_cls = get("augmentation", config.data.augmentation)
    augmentation = aug_cls(
        image_size=config.data.image_size,
        num_views=config.data.num_views,
    )

    # Build dataset
    dataset_cls = get("dataset", config.data.dataset)
    adapter = dataset_cls(data_dir=config.data.data_dir)
    train_dataset = adapter.get_dataset("train", transform=augmentation)

    # Build dataloader
    train_loader = create_fast_dataloader(
        train_dataset,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        prefetch_factor=config.data.prefetch_factor,
    )

    # Build encoder (except for CLIP which has specific logic or defaults)
    encoder_kwargs = {"image_size": config.data.image_size}
    if config.training.method == "clip":
        # CLIP uses specific encoder args or defaults.
        # For now, let's allow CLIP to use its default ResNet or pass image_encoder if needed.
        # But our CLIP config uses 'resnet18' or 'vit_tiny'.
        # Let's instantiate it and pass as image_encoder.
        encoder_cls = get("encoder", config.model.encoder)
        image_encoder = encoder_cls(**encoder_kwargs)

        method_cls = get("method", config.training.method)
        method = method_cls(image_encoder=image_encoder)
    else:
        # Standard methods (SimCLR, BYOL, DINO, iBOT) take 'encoder'
        encoder_cls = get("encoder", config.model.encoder)
        encoder = encoder_cls(**encoder_kwargs)

        method_cls = get("method", config.training.method)
        method = method_cls(encoder=encoder)

    # Build callbacks
    callbacks: list[Any] = [
        TQDMProgressCallback(total_epochs=config.training.epochs),
        SmartCheckpointCallback(
            save_dir=config.training.checkpoint_dir,
            monitor=config.training.checkpoint_monitor,
            mode=config.training.checkpoint_mode,
        ),
    ]

    # Build trainer and run
    trainer = Trainer(method=method, config=config, callbacks=callbacks)

    logger.info(f"Starting experiment '{config.name}' on device={trainer.device}")
    logger.info(f"Method: {config.training.method}, Encoder: {config.model.encoder}")
    logger.info(f"Dataset: {config.data.dataset}, Batch size: {config.data.batch_size}")

    metrics = trainer.fit(train_loader)
    logger.info(f"Experiment complete. Final metrics: {metrics}")
    return metrics


def run_from_yaml(config_path: str, overrides: dict[str, Any] | None = None) -> dict[str, float]:
    """Load config from YAML and run experiment.

    Args:
        config_path: Path to YAML config file.
        overrides: Optional config overrides.

    Returns:
        Final metrics.
    """
    config = load_config(config_path, overrides)
    return run_experiment(config)
