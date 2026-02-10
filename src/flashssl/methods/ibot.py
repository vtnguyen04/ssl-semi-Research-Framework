"""iBOT — image BERT pre-training with online tokenizer.

Extends DINO with masked image modeling (MIM) on patch tokens.
The teacher serves as the online tokenizer.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from flashssl.core.registry import register
from flashssl.losses.dino_loss import DINOLoss
from flashssl.methods.base import BaseMethod
from flashssl.methods.dino import DINOHead, _ema_update
from flashssl.models.encoders.vit import ViTTinyEncoder


class iBOTLoss(nn.Module):
    """Combined DINO CLS loss + masked patch prediction loss.

    Args:
        output_dim: Prototype/output dimension.
        teacher_temp: Teacher temperature.
        student_temp: Student temperature.
        center_momentum: Center EMA momentum.
        mim_weight: Weight for the MIM (patch) loss relative to CLS loss.
    """

    def __init__(
        self,
        output_dim: int = 4096,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
        mim_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.mim_weight = mim_weight
        self.cls_loss = DINOLoss(
            output_dim=output_dim,
            teacher_temp=teacher_temp,
            student_temp=student_temp,
            center_momentum=center_momentum,
        )
        self.teacher_temp = teacher_temp
        self.student_temp = student_temp
        self.register_buffer("patch_center", torch.zeros(1, output_dim))
        self.center_momentum = center_momentum

    def forward(
        self,
        student_cls: list[torch.Tensor],
        teacher_cls: list[torch.Tensor],
        student_patches: torch.Tensor | None = None,
        teacher_patches: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute iBOT loss = CLS loss + MIM loss.

        Args:
            student_cls: Student CLS outputs per crop.
            teacher_cls: Teacher CLS outputs (global crops).
            student_patches: Student patch tokens (B, N, D) from masked view.
            teacher_patches: Teacher patch tokens (B, N, D) from same view.
            mask: Boolean mask (B, N), True = masked patches.

        Returns:
            Combined scalar loss.
        """
        loss_cls = self.cls_loss(student_cls, teacher_cls)

        if student_patches is None or teacher_patches is None or mask is None:
            return loss_cls

        # MIM loss on masked patches only
        t_probs = F.softmax(
            (teacher_patches - self.patch_center) / self.teacher_temp, dim=-1
        )
        s_log_probs = F.log_softmax(
            student_patches / self.student_temp, dim=-1
        )

        # Only compute loss on masked positions
        mim_loss = -torch.sum(t_probs * s_log_probs, dim=-1)  # (B, N)
        mim_loss = (mim_loss * mask.float()).sum() / mask.float().sum().clamp(min=1)

        # Update patch center
        self._update_patch_center(teacher_patches)

        return loss_cls + self.mim_weight * mim_loss

    @torch.no_grad()
    def _update_patch_center(self, teacher_patches: torch.Tensor) -> None:
        batch_center = teacher_patches.mean(dim=[0, 1], keepdim=False).unsqueeze(0)
        self.patch_center = (
            self.patch_center * self.center_momentum
            + batch_center * (1 - self.center_momentum)
        )


@register("method", "ibot")
class iBOT(BaseMethod):
    """iBOT: DINO + masked image modeling on patch tokens.

    Uses ViT encoder, applies random mask to one global view,
    and trains the student to predict teacher patch tokens at masked positions.

    Args:
        encoder: ViT encoder (must support return_all_tokens).
        head: DINO-style projection head.
        patch_head: Separate head for patch-level predictions.
        output_dim: Output dimension for heads.
        ema_tau: EMA decay for teacher.
        teacher_temp: Teacher softmax temperature.
        student_temp: Student softmax temperature.
        mask_ratio: Fraction of patches to mask.
        mim_weight: Weight for MIM loss.
        n_global_crops: Number of global crops.
    """

    def __init__(
        self,
        encoder: nn.Module | None = None,
        head: nn.Module | None = None,
        patch_head: nn.Module | None = None,
        output_dim: int = 4096,
        ema_tau: float = 0.996,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
        mask_ratio: float = 0.3,
        mim_weight: float = 1.0,
        n_global_crops: int = 2,
    ) -> None:
        super().__init__()
        self.encoder = encoder or ViTTinyEncoder()
        enc_dim = self.encoder.output_dim  # type: ignore[union-attr]
        self.head = head or DINOHead(input_dim=enc_dim, output_dim=output_dim)
        self.patch_head = patch_head or DINOHead(
            input_dim=enc_dim, output_dim=output_dim
        )

        # Teacher (EMA)
        self.teacher_encoder = copy.deepcopy(self.encoder)
        self.teacher_head = copy.deepcopy(self.head)
        self.teacher_patch_head = copy.deepcopy(self.patch_head)
        for m in [self.teacher_encoder, self.teacher_head, self.teacher_patch_head]:
            for p in m.parameters():
                p.requires_grad_(False)

        self.ema_tau = ema_tau
        self.mask_ratio = mask_ratio
        self.n_global_crops = n_global_crops

        self.loss_fn = iBOTLoss(
            output_dim=output_dim,
            teacher_temp=teacher_temp,
            student_temp=student_temp,
            mim_weight=mim_weight,
        )

    def _generate_mask(self, num_patches: int, batch_size: int, device: torch.device) -> torch.Tensor:
        """Generate random binary mask for patches."""
        num_masked = max(1, int(num_patches * self.mask_ratio))
        mask = torch.zeros(batch_size, num_patches, device=device, dtype=torch.bool)
        for i in range(batch_size):
            indices = torch.randperm(num_patches, device=device)[:num_masked]
            mask[i, indices] = True
        return mask

    @torch.no_grad()
    def _update_teacher(self) -> None:
        _ema_update(self.encoder, self.teacher_encoder, self.ema_tau)
        _ema_update(self.head, self.teacher_head, self.ema_tau)
        _ema_update(self.patch_head, self.teacher_patch_head, self.ema_tau)

    def training_step(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        views = batch["views"]

        # --- CLS-level: same as DINO ---
        student_cls = []
        for v in views:
            tokens = self.encoder(v, return_all_tokens=True)
            student_cls.append(self.head(tokens[:, 0]))

        with torch.no_grad():
            teacher_cls = []
            for v in views[: self.n_global_crops]:
                tokens = self.teacher_encoder(v, return_all_tokens=True)
                teacher_cls.append(self.teacher_head(tokens[:, 0]))

        # --- Patch-level MIM on first global view ---
        masked_view = views[0]
        all_tokens_student = self.encoder(masked_view, return_all_tokens=True)
        patch_tokens_student = all_tokens_student[:, 1:]  # drop CLS
        B, N, D = patch_tokens_student.shape

        mask = self._generate_mask(N, B, patch_tokens_student.device)
        student_patch_proj = self.patch_head(patch_tokens_student)

        with torch.no_grad():
            all_tokens_teacher = self.teacher_encoder(masked_view, return_all_tokens=True)
            patch_tokens_teacher = all_tokens_teacher[:, 1:]
            teacher_patch_proj = self.teacher_patch_head(patch_tokens_teacher)

        loss = self.loss_fn(
            student_cls, teacher_cls,
            student_patch_proj, teacher_patch_proj, mask,
        )
        self._update_teacher()
        return {"loss": loss}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)
