"""Tests for training step execution."""

from __future__ import annotations

import torch

from flashssl.core.config import config_from_dict
from flashssl.methods.byol import BYOL
from flashssl.methods.simclr import SimCLR
from flashssl.training.trainer import Trainer


def _make_batch(batch_size: int = 8, image_size: int = 32) -> dict[str, object]:
    """Create a synthetic batch for testing."""
    return {
        "views": [
            torch.randn(batch_size, 3, image_size, image_size),
            torch.randn(batch_size, 3, image_size, image_size),
        ],
        "labels": torch.zeros(batch_size, dtype=torch.long),
        "indices": torch.arange(batch_size),
    }


class TestSimCLRTrainingStep:
    """Test SimCLR training step."""

    def test_single_step_produces_loss(self) -> None:
        method = SimCLR()
        batch = _make_batch()
        outputs = method.training_step(batch)

        assert "loss" in outputs
        assert outputs["loss"].shape == ()
        assert outputs["loss"].requires_grad

    def test_backward_pass(self) -> None:
        method = SimCLR()
        batch = _make_batch()
        outputs = method.training_step(batch)
        outputs["loss"].backward()

        # Check gradients exist
        has_grad = any(p.grad is not None for p in method.parameters())
        assert has_grad

    def test_loss_decreases_over_steps(self) -> None:
        method = SimCLR()
        optimizer = torch.optim.Adam(method.parameters(), lr=1e-3)

        batch = _make_batch()
        losses: list[float] = []

        for _ in range(5):
            optimizer.zero_grad()
            outputs = method.training_step(batch)
            outputs["loss"].backward()
            optimizer.step()
            losses.append(outputs["loss"].item())

        # Loss should generally decrease (not strictly, but final < initial)
        assert losses[-1] < losses[0]


class TestBYOLTrainingStep:
    """Test BYOL training step."""

    def test_single_step(self) -> None:
        method = BYOL()
        batch = _make_batch()
        outputs = method.training_step(batch)
        assert "loss" in outputs
        assert outputs["loss"].shape == ()


class TestTrainerIntegration:
    """Test Trainer with a minimal run."""

    def test_trainer_one_epoch(self) -> None:
        config = config_from_dict(
            {
                "device": "cpu",
                "training": {
                    "epochs": 1,
                    "learning_rate": 1e-3,
                    "optimizer": "adam",
                    "scheduler": "none",
                    "log_every_n_steps": 100,
                    "gradient_accumulation_steps": 1,
                },
                "perf": {"use_amp": False, "use_compile": False},
            }
        )

        method = SimCLR()
        trainer = Trainer(method=method, config=config, callbacks=[])

        # Create a tiny dataset
        dataset = torch.utils.data.TensorDataset(
            torch.randn(32, 3, 32, 32),
            torch.randn(32, 3, 32, 32),
            torch.zeros(32, dtype=torch.long),
        )

        def _collate(batch: list[tuple[torch.Tensor, ...]]) -> dict[str, object]:
            v1 = torch.stack([b[0] for b in batch])
            v2 = torch.stack([b[1] for b in batch])
            labels = torch.stack([b[2] for b in batch])
            return {"views": [v1, v2], "labels": labels}

        loader = torch.utils.data.DataLoader(dataset, batch_size=8, collate_fn=_collate)

        metrics = trainer.fit(loader)
        assert "loss" in metrics
        assert metrics["loss"] > 0
