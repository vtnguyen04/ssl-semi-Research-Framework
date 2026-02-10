"""Vision Transformer (ViT) encoder — lightweight from-scratch implementation."""

from __future__ import annotations

import torch
import torch.nn as nn

from flashssl.core.registry import register


class PatchEmbed(nn.Module):
    """Convert image to patch embeddings via convolution.

    Args:
        image_size: Input image size (assumes square).
        patch_size: Size of each patch.
        in_channels: Number of input channels.
        embed_dim: Embedding dimension.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 192,
    ) -> None:
        super().__init__()
        self.num_patches = (image_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)  # (B, N, D)


@register("encoder", "vit_tiny")
class ViTTinyEncoder(nn.Module):
    """Tiny Vision Transformer for small-image SSL.

    4-layer, 3-head, 192-dim transformer suitable for CIFAR-scale experiments.

    Args:
        image_size: Input image size.
        patch_size: Patch size.
        in_channels: Number of input channels.
        embed_dim: Transformer embedding dimension.
        depth: Number of transformer layers.
        num_heads: Number of attention heads.
    """

    def __init__(
        self,
        image_size: int = 32,
        patch_size: int = 4,
        in_channels: int = 3,
        embed_dim: int = 192,
        depth: int = 4,
        num_heads: int = 3,
    ) -> None:
        super().__init__()
        self._output_dim = embed_dim
        self.patch_embed = PatchEmbed(image_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)

        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode image through ViT.

        Args:
            x: Input tensor (B, C, H, W).

        Returns:
            CLS token representation (B, embed_dim).
        """
        B = x.shape[0]
        patches = self.patch_embed(x)  # (B, N, D)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        tokens = torch.cat([cls_tokens, patches], dim=1)
        tokens = tokens + self.pos_embed
        tokens = self.transformer(tokens)
        return self.norm(tokens[:, 0])  # CLS token
