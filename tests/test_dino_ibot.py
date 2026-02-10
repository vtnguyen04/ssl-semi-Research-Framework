"""Tests for DINO and iBOT methods."""

from __future__ import annotations

import torch
import pytest

from flashssl.methods.dino import DINO
from flashssl.methods.ibot import iBOT
from flashssl.models.encoders.vit import ViTTinyEncoder
from flashssl.losses.dino_loss import DINOLoss


@pytest.fixture
def dummy_batch_multicrop():
    """Create a dummy batch with 2 global + 2 local crops."""
    # 2 global (3x32x32), 2 local (3x16x16)
    v1 = torch.randn(4, 3, 32, 32)
    v2 = torch.randn(4, 3, 32, 32)
    l1 = torch.randn(4, 3, 16, 16)
    l2 = torch.randn(4, 3, 16, 16)
    return {"views": [v1, v2, l1, l2]}


class TestDINOMethod:
    def test_init(self):
        method = DINO(output_dim=1024)
        assert method.teacher_encoder is not None
        # Teacher should require no grad
        for p in method.teacher_encoder.parameters():
            assert not p.requires_grad

    def test_training_step(self, dummy_batch_multicrop):
        method = DINO(
            encoder=ViTTinyEncoder(image_size=32),
            output_dim=512,
            n_global_crops=2
        )
        out = method.training_step(dummy_batch_multicrop)
        assert "loss" in out
        assert out["loss"].requires_grad

    def test_forward(self):
        method = DINO(encoder=ViTTinyEncoder(image_size=32))
        x = torch.randn(2, 3, 32, 32)
        y = method(x)
        assert y.shape == (2, 192)  # ViT tiny embed dim

    def test_loss_fn(self):
        loss_fn = DINOLoss(output_dim=128)
        s_out = [torch.randn(4, 128) for _ in range(4)]
        t_out = [torch.randn(4, 128) for _ in range(2)]
        loss = loss_fn(s_out, t_out)
        assert loss.ndim == 0
        assert loss >= 0


class TestiBOTMethod:
    def test_init(self):
        method = iBOT(output_dim=1024)
        assert method.teacher_patch_head is not None

    def test_training_step(self, dummy_batch_multicrop):
        method = iBOT(
            encoder=ViTTinyEncoder(image_size=32),
            output_dim=512,
            n_global_crops=2
        )
        out = method.training_step(dummy_batch_multicrop)
        assert "loss" in out
        assert out["loss"].requires_grad

    def test_mask_generation(self):
        method = iBOT()
        mask = method._generate_mask(num_patches=64, batch_size=4, device=torch.device("cpu"))
        assert mask.shape == (4, 64)
        assert mask.dtype == torch.bool
        # Check roughly mask ratio
        assert mask.sum() > 0
