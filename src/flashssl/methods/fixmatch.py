"""FixMatch semi-supervised method skeleton."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from flashssl.core.registry import register
from flashssl.methods.base import BaseMethod
from flashssl.models.encoders.resnet import ResNet18Encoder


@register("method", "fixmatch")
class FixMatch(BaseMethod):
    """FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence.

    Combines pseudo-labeling on strongly-augmented unlabeled data with
    standard supervised loss on labeled data.

    Args:
        encoder: Backbone encoder.
        num_classes: Number of classification classes.
        threshold: Confidence threshold for pseudo-labels.
        lambda_u: Weight for unsupervised loss.
    """

    def __init__(
        self,
        encoder: nn.Module | None = None,
        num_classes: int = 10,
        threshold: float = 0.95,
        lambda_u: float = 1.0,
    ) -> None:
        super().__init__()
        self.encoder = encoder or ResNet18Encoder()
        encoder_dim = self.encoder.output_dim  # type: ignore[union-attr]
        self.classifier = nn.Linear(encoder_dim, num_classes)
        self.threshold = threshold
        self.lambda_u = lambda_u

    def training_step(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        """FixMatch training step.

        Expects batch with:
            - 'views': [weak_aug, strong_aug] for unlabeled data
            - 'labels': ground truth labels (-1 for unlabeled)

        For simplicity, this skeleton treats all data as having
        both weak and strong augmentations.
        """
        views = batch["views"]
        labels = batch["labels"]

        # Weak augmentation → pseudo labels
        with torch.no_grad():
            logits_weak = self.classifier(self.encoder(views[0]))
            probs = F.softmax(logits_weak, dim=1)
            max_probs, pseudo_labels = probs.max(dim=1)
            mask = max_probs.ge(self.threshold).float()

        # Strong augmentation → supervised with pseudo labels
        logits_strong = self.classifier(self.encoder(views[1]))

        # Supervised loss on labeled data
        labeled_mask = labels >= 0
        loss_x = torch.tensor(0.0, device=logits_strong.device)
        if labeled_mask.any():
            loss_x = F.cross_entropy(logits_strong[labeled_mask], labels[labeled_mask])

        # Unsupervised loss with pseudo labels
        loss_u = (F.cross_entropy(logits_strong, pseudo_labels, reduction="none") * mask).mean()

        loss = loss_x + self.lambda_u * loss_u
        return {
            "loss": loss,
            "loss_x": loss_x,
            "loss_u": loss_u,
            "mask_ratio": mask.mean(),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))
