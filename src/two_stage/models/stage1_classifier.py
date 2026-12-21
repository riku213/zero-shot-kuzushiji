from __future__ import annotations

import torch
from torch import nn

from src.two_stage.models.image_encoder import ResNet18FeatureEncoder
from src.two_stage.models.stage2_filler import VisionTransformerEncoder


class Stage1SkeletonClassifier(nn.Module):
    """Image classifier over skeletons observed in the training split."""

    def __init__(
        self,
        num_skeletons: int,
        encoder: str = "resnet18",
        pretrained: bool = True,
        encoder_feature_layer: str = "layer4",
        dropout: float = 0.2,
        image_size: int = 128,
        encoder_patch_size: int = 16,
        encoder_hidden_dim: int = 768,
        encoder_layers: int = 12,
        encoder_attention_heads: int = 12,
        encoder_feedforward_dim: int = 3072,
    ) -> None:
        super().__init__()
        if num_skeletons < 1:
            raise ValueError("Stage 1 requires at least one training skeleton class.")
        if encoder == "resnet18":
            self.encoder = ResNet18FeatureEncoder(pretrained, encoder_feature_layer)
            output_channels = self.encoder.output_channels
        elif encoder == "vit":
            if pretrained and (encoder_hidden_dim != 768 or encoder_layers != 12):
                raise ValueError(
                    "ImageNet-pretrained ViT-B/16 requires encoder_hidden_dim=768 "
                    "and encoder_layers=12."
                )
            self.encoder = VisionTransformerEncoder(
                image_size=image_size,
                patch_size=encoder_patch_size,
                d_model=encoder_hidden_dim,
                layers=encoder_layers,
                attention_heads=encoder_attention_heads,
                feedforward_dim=encoder_feedforward_dim,
                dropout=dropout,
                pretrained=pretrained,
            )
            output_channels = encoder_hidden_dim
        else:
            raise ValueError("Stage 1 encoder must be 'resnet18' or 'vit'.")
        self.encoder_type = encoder
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(output_channels, num_skeletons)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.encoder(images)
        if self.encoder_type == "vit":
            features = features.mean(dim=1)
        else:
            features = self.pool(features)
        return self.classifier(features)