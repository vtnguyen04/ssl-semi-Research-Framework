"""DINO self-distillation loss with centering and sharpening."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOLoss(nn.Module):
    """Cross-entropy loss between sharpened teacher and student softmax outputs.

    Implements centering on teacher outputs to prevent mode collapse.

    Args:
        output_dim: Dimension of the projection head output.
        teacher_temp: Temperature for teacher softmax (sharpening).
        student_temp: Temperature for student softmax.
        center_momentum: EMA momentum for center update.
    """

    def __init__(
        self,
        output_dim: int = 256,
        teacher_temp: float = 0.04,
        student_temp: float = 0.1,
        center_momentum: float = 0.9,
    ) -> None:
        super().__init__()
        self.teacher_temp = teacher_temp
        self.student_temp = student_temp
        self.center_momentum = center_momentum
        self.register_buffer("center", torch.zeros(1, output_dim))

    def forward(
        self,
        student_out: list[torch.Tensor],
        teacher_out: list[torch.Tensor],
    ) -> torch.Tensor:
        """Compute DINO loss.

        Args:
            student_out: List of student outputs, one per crop.
            teacher_out: List of teacher outputs (global crops only).

        Returns:
            Scalar loss.
        """
        total_loss = torch.tensor(0.0, device=student_out[0].device)
        n_loss_terms = 0

        for t_idx, t_out in enumerate(teacher_out):
            # Teacher: center + sharpen
            t_probs = F.softmax((t_out - self.center) / self.teacher_temp, dim=-1)
            for s_idx, s_out in enumerate(student_out):
                # Skip same view
                if s_idx == t_idx:
                    continue
                s_log_probs = F.log_softmax(s_out / self.student_temp, dim=-1)
                total_loss += -torch.sum(t_probs * s_log_probs, dim=-1).mean()
                n_loss_terms += 1

        total_loss /= n_loss_terms

        # Update center with EMA
        self._update_center(teacher_out)

        return total_loss

    @torch.no_grad()
    def _update_center(self, teacher_out: list[torch.Tensor]) -> None:
        batch_center = torch.cat(teacher_out, dim=0).mean(dim=0, keepdim=True)
        self.center = self.center * self.center_momentum + batch_center * (
            1 - self.center_momentum
        )
