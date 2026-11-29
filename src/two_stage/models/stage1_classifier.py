from __future__ import annotations

import torch
from torch import nn

from src.two_stage.models.image_encoder import ResNet18FeatureEncoder


class Stage1SkeletonClassifier(nn.Module):
    """ResNet-18 classifier over skeletons observed in the training split."""

    def __init__(
        self,
        num_skeletons: int,
        encoder: str = "resnet18",
        pretrained: bool = True,
        encoder_feature_layer: str = "layer4",
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if num_skeletons < 1:
            raise ValueError("Stage 1 requires at least one training skeleton class.")
        if encoder != "resnet18":
            raise ValueError("Stage 1 currently supports encoder='resnet18' only.")
        self.encoder = ResNet18FeatureEncoder(pretrained, encoder_feature_layer)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(self.encoder.output_channels, num_skeletons)
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.encoder(images)))