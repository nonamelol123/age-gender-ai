import torch.nn as nn
from torchvision.models import resnet34, ResNet34_Weights


class AgeGenderResNet34(nn.Module):
    """Shared ResNet34 backbone with age-regression and dataset-label heads."""

    def __init__(self, pretrained: bool = True, dropout: float = 0.25):
        super().__init__()
        backbone = resnet34(weights=ResNet34_Weights.DEFAULT if pretrained else None)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.age_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(256, 1))
        self.gender_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(256, 2))

    def forward(self, x):
        features = self.backbone(x)
        return self.age_head(features).squeeze(1), self.gender_head(features)
