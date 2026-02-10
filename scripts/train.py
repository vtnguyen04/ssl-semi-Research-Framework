"""CLI entry point for training."""

from __future__ import annotations

import argparse
import logging
import sys

# Ensure all plugins are registered by importing the subpackages
import flashssl.data.adapters.cifar10  # noqa: F401
import flashssl.data.augmentations.simclr_aug  # noqa: F401
import flashssl.losses.clip_loss  # noqa: F401
import flashssl.losses.info_nce  # noqa: F401
import flashssl.methods.byol  # noqa: F401
import flashssl.methods.clip  # noqa: F401
import flashssl.methods.fixmatch  # noqa: F401
import flashssl.methods.simclr  # noqa: F401
import flashssl.modalities.image  # noqa: F401
import flashssl.modalities.text  # noqa: F401
import flashssl.models.encoders.resnet  # noqa: F401
import flashssl.models.encoders.vit  # noqa: F401
import flashssl.data.multicrop  # noqa: F401
import flashssl.methods.dino  # noqa: F401
import flashssl.methods.ibot  # noqa: F401
import flashssl.models.projectors.mlp  # noqa: F401
import flashssl.models.tokenizers.simple_text  # noqa: F401
from flashssl.training.runner import run_from_yaml


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(description="FlashSSL Training")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML config file"
    )
    parser.add_argument(
        "--epochs", type=int, default=None, help="Override number of epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Override batch size"
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Override device"
    )
    args = parser.parse_args()

    # Build overrides
    overrides: dict[str, object] = {}
    if args.epochs is not None:
        overrides.setdefault("training", {})["epochs"] = args.epochs  # type: ignore[union-attr]
    if args.batch_size is not None:
        overrides.setdefault("data", {})["batch_size"] = args.batch_size  # type: ignore[union-attr]
    if args.device is not None:
        overrides["device"] = args.device

    try:
        metrics = run_from_yaml(args.config, overrides or None)
        print(f"\n✓ Training complete. Final metrics: {metrics}")
    except Exception as e:
        logging.getLogger(__name__).error(f"Training failed: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
