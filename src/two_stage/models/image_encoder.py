from __future__ import annotations

from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18


class ResNet18FeatureEncoder(nn.Module):
    """ResNet-18 feature map encoder shared by Stage 1 model variants."""

    def __init__(self, pretrained: bool = True, feature_layer: str = "layer4") -> None:
        super().__init__()
        if feature_layer not in {"layer3", "layer4"}:
            raise ValueError("feature_layer must be 'layer3' or 'layer4'.")
        backbone = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.feature_layer = feature_layer
        self.output_channels = 256 if feature_layer == "layer3" else 512

    def forward(self, images: Tensor) -> Tensor:
        features = self.stem(images)
        features = self.layer1(features)
        features = self.layer2(features)
        features = self.layer3(features)
        if self.feature_layer == "layer4":
            features = self.layer4(features)
        return features