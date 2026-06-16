from __future__ import annotations

from typing import List

from torch import Tensor, nn

try:
    from torchvision.models import ResNet50_Weights, resnet50
    from torchvision.models.feature_extraction import create_feature_extractor
    from torchvision.ops import FeaturePyramidNetwork
except Exception as exc:  # pragma: no cover
    ResNet50_Weights = None
    resnet50 = None
    create_feature_extractor = None
    FeaturePyramidNetwork = None
    _TORCHVISION_ERROR = exc
else:
    _TORCHVISION_ERROR = None


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class TinyBackbone(nn.Module):
    """Small backbone used by smoke tests and CPU debugging."""

    def __init__(self, out_channels: int) -> None:
        super().__init__()
        self.stem = ConvBlock(3, out_channels, stride=2)
        self.layer1 = ConvBlock(out_channels, out_channels, stride=2)
        self.layer2 = ConvBlock(out_channels, out_channels, stride=2)
        self.layer3 = ConvBlock(out_channels, out_channels, stride=2)

    def forward(self, x: Tensor) -> List[Tensor]:
        p2 = self.stem(x)
        p3 = self.layer1(p2)
        p4 = self.layer2(p3)
        p5 = self.layer3(p4)
        return [p2, p3, p4, p5]


class ResNetFPNBackbone(nn.Module):
    def __init__(self, out_channels: int, pretrained: bool = True, train_backbone: bool = True) -> None:
        super().__init__()
        if resnet50 is None or create_feature_extractor is None or FeaturePyramidNetwork is None:
            raise RuntimeError(
                "torchvision is required for ResNetFPNBackbone. "
                f"Original import error: {_TORCHVISION_ERROR}"
            )

        weights = ResNet50_Weights.DEFAULT if pretrained and ResNet50_Weights is not None else None
        body = resnet50(weights=weights)
        self.body = create_feature_extractor(
            body,
            return_nodes={"layer1": "c2", "layer2": "c3", "layer3": "c4", "layer4": "c5"},
        )
        self.fpn = FeaturePyramidNetwork([256, 512, 1024, 2048], out_channels)
        if not train_backbone:
            for p in self.body.parameters():
                p.requires_grad_(False)

    def forward(self, x: Tensor) -> List[Tensor]:
        feats = self.body(x)
        feats = self.fpn(feats)
        return [feats[k] for k in ["c2", "c3", "c4", "c5"]]


def build_backbone(name: str, out_channels: int, pretrained: bool, train_backbone: bool) -> nn.Module:
    if name == "tiny":
        return TinyBackbone(out_channels)
    if name == "resnet50_fpn":
        return ResNetFPNBackbone(out_channels, pretrained=pretrained, train_backbone=train_backbone)
    raise ValueError(f"Unknown backbone: {name}")
