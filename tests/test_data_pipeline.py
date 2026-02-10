"""Tests for the data pipeline."""

from __future__ import annotations

import torch

from flashssl.data.augmentations.simclr_aug import SimCLRAugmentation
from flashssl.data.collate import multi_view_collate


class TestSimCLRAugmentation:
    """Test SimCLR augmentation pipeline."""

    def test_produces_correct_number_of_views(self) -> None:
        aug = SimCLRAugmentation(image_size=32, num_views=3)
        assert aug.num_views == 3

        # Create a dummy PIL image
        from PIL import Image

        img = Image.fromarray(torch.randint(0, 255, (32, 32, 3), dtype=torch.uint8).numpy())
        views = aug(img)
        assert len(views) == 3

    def test_view_shape(self) -> None:
        aug = SimCLRAugmentation(image_size=32, num_views=2)
        from PIL import Image

        img = Image.fromarray(torch.randint(0, 255, (32, 32, 3), dtype=torch.uint8).numpy())
        views = aug(img)
        for v in views:
            assert v.shape == (3, 32, 32)
            assert v.dtype == torch.float32

    def test_views_are_different(self) -> None:
        aug = SimCLRAugmentation(image_size=32, num_views=2)
        from PIL import Image

        img = Image.fromarray(torch.randint(0, 255, (64, 64, 3), dtype=torch.uint8).numpy())
        views = aug(img)
        # Views should differ due to random augmentations
        assert not torch.allclose(views[0], views[1])


class TestMultiViewCollate:
    """Test multi-view collate function."""

    def test_collate_shapes(self) -> None:
        batch = [
            {"views": [torch.randn(3, 32, 32), torch.randn(3, 32, 32)], "label": 0, "index": 0},
            {"views": [torch.randn(3, 32, 32), torch.randn(3, 32, 32)], "label": 1, "index": 1},
            {"views": [torch.randn(3, 32, 32), torch.randn(3, 32, 32)], "label": 2, "index": 2},
        ]
        result = multi_view_collate(batch)

        assert len(result["views"]) == 2
        assert result["views"][0].shape == (3, 3, 32, 32)
        assert result["views"][1].shape == (3, 3, 32, 32)
        assert result["labels"].shape == (3,)
        assert result["indices"].shape == (3,)

    def test_collate_preserves_labels(self) -> None:
        batch = [
            {"views": [torch.zeros(3, 4, 4)], "label": 5, "index": 0},
            {"views": [torch.zeros(3, 4, 4)], "label": 3, "index": 1},
        ]
        result = multi_view_collate(batch)
        assert result["labels"].tolist() == [5, 3]
