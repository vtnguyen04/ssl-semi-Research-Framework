"""Tests for the CLIP skeleton."""

from __future__ import annotations

import torch

from flashssl.losses.clip_loss import CLIPContrastiveLoss
from flashssl.methods.clip import CLIPMethod, DummyTextEncoder
from flashssl.models.tokenizers.simple_text import SimpleTextTokenizer


class TestDummyTextEncoder:
    """Test the dummy text encoder."""

    def test_forward_shape(self) -> None:
        enc = DummyTextEncoder(vocab_size=256, embed_dim=64, output_dim=128)
        token_ids = torch.randint(0, 256, (4, 32))
        out = enc(token_ids)
        assert out.shape == (4, 128)

    def test_output_dim_property(self) -> None:
        enc = DummyTextEncoder(output_dim=64)
        assert enc.output_dim == 64


class TestSimpleTextTokenizer:
    """Test the simple text tokenizer."""

    def test_tokenize_strings(self) -> None:
        tok = SimpleTextTokenizer(vocab_size=128, max_length=16)
        result = tok(["hello", "world"])
        assert result.shape == (2, 16)
        assert result.dtype == torch.long

    def test_passthrough_tensor(self) -> None:
        tok = SimpleTextTokenizer()
        t = torch.randint(0, 100, (3, 10))
        result = tok(t)
        assert torch.equal(result, t)


class TestCLIPContrastiveLoss:
    """Test CLIP contrastive loss."""

    def test_loss_is_scalar(self) -> None:
        loss_fn = CLIPContrastiveLoss(temperature=0.07)
        img = torch.randn(8, 128)
        txt = torch.randn(8, 128)
        loss = loss_fn(img, txt)
        assert loss.shape == ()
        assert loss.item() > 0

    def test_perfect_alignment(self) -> None:
        loss_fn = CLIPContrastiveLoss(temperature=0.07, learnable_temperature=False)
        # Identity alignment: same embeddings should give low loss
        z = torch.randn(4, 64)
        loss = loss_fn(z, z)
        # With perfect alignment loss should be small (near 0)
        assert loss.item() < 1.0


class TestCLIPMethod:
    """Test CLIP method forward pass."""

    def test_training_step(self) -> None:
        method = CLIPMethod(embed_dim=64)
        batch = {
            "images": torch.randn(4, 3, 32, 32),
            "text_ids": torch.randint(0, 256, (4, 16)),
        }
        outputs = method.training_step(batch)
        assert "loss" in outputs
        assert outputs["loss"].shape == ()
        assert outputs["loss"].requires_grad

    def test_image_only_forward(self) -> None:
        method = CLIPMethod(embed_dim=64)
        x = torch.randn(4, 3, 32, 32)
        features = method(x)
        assert features.shape[0] == 4
