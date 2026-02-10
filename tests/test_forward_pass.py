"""Tests for model forward passes."""

from __future__ import annotations

import torch

from flashssl.losses.info_nce import InfoNCELoss
from flashssl.models.encoders.resnet import ResNet18Encoder, ResNet50Encoder
from flashssl.models.encoders.vit import ViTTinyEncoder
from flashssl.models.projectors.mlp import MLP3Projector, MLPProjector


class TestEncoders:
    """Test encoder forward passes."""

    def test_resnet18_forward(self) -> None:
        encoder = ResNet18Encoder()
        x = torch.randn(4, 3, 32, 32)
        out = encoder(x)
        assert out.shape == (4, encoder.output_dim)
        assert encoder.output_dim == 512

    def test_resnet50_forward(self) -> None:
        encoder = ResNet50Encoder()
        x = torch.randn(4, 3, 32, 32)
        out = encoder(x)
        assert out.shape == (4, encoder.output_dim)
        assert encoder.output_dim == 2048

    def test_vit_tiny_forward(self) -> None:
        encoder = ViTTinyEncoder(image_size=32, patch_size=4)
        x = torch.randn(4, 3, 32, 32)
        out = encoder(x)
        assert out.shape == (4, encoder.output_dim)
        assert encoder.output_dim == 192


class TestProjectors:
    """Test projector forward passes."""

    def test_mlp_projector(self) -> None:
        proj = MLPProjector(input_dim=512, hidden_dim=1024, output_dim=128)
        x = torch.randn(4, 512)
        out = proj(x)
        assert out.shape == (4, 128)

    def test_mlp3_projector(self) -> None:
        proj = MLP3Projector(input_dim=512, hidden_dim=1024, output_dim=256)
        x = torch.randn(4, 512)
        out = proj(x)
        assert out.shape == (4, 256)


class TestFullPipeline:
    """Test encoder → projector → loss pipeline."""

    def test_resnet_mlp_infonce(self) -> None:
        encoder = ResNet18Encoder()
        projector = MLPProjector(input_dim=encoder.output_dim, hidden_dim=512, output_dim=128)
        loss_fn = InfoNCELoss(temperature=0.1)

        x1 = torch.randn(8, 3, 32, 32)
        x2 = torch.randn(8, 3, 32, 32)

        z1 = projector(encoder(x1))
        z2 = projector(encoder(x2))

        loss = loss_fn(z1, z2)
        assert loss.shape == ()
        assert loss.item() > 0
        assert loss.requires_grad

    def test_vit_mlp_infonce(self) -> None:
        encoder = ViTTinyEncoder(image_size=32, patch_size=4)
        projector = MLPProjector(input_dim=encoder.output_dim, hidden_dim=256, output_dim=64)
        loss_fn = InfoNCELoss()

        x1 = torch.randn(4, 3, 32, 32)
        x2 = torch.randn(4, 3, 32, 32)

        z1 = projector(encoder(x1))
        z2 = projector(encoder(x2))

        loss = loss_fn(z1, z2)
        assert loss.shape == ()
        assert loss.requires_grad
