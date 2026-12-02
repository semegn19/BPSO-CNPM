"""SimCLR ResNet-18 (CIFAR stem) backbone and MLP projection head."""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


class SimCLRResNet18(nn.Module):
    """ResNet-18 encoder with 3x3 CIFAR stem and 2-layer l2-normalized projection head.

    Backbone representation h = f(x) has dimension 512 (used for linear probe and kNN).
    Projection embedding z = g(h) / ||g(h)||_2 has dimension proj_dim (default 128).
    """

    def __init__(self, proj_dim: int = 128, hidden_dim: int = 512) -> None:
        super().__init__()
        backbone = resnet18(weights=None)
        # Replace ImageNet 7x7 stride-2 stem and maxpool with 3x3 stride-1 CIFAR stem
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        backbone.fc = nn.Identity()

        self.backbone = backbone
        self.feature_dim = 512
        self.proj_dim = proj_dim

        self.projector = nn.Sequential(
            nn.Linear(self.feature_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, proj_dim, bias=True),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Return 512-d backbone features h = f(x) for downstream probing / kNN."""
        return self.backbone(x)

    def forward(
        self, x: torch.Tensor, return_features: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass returning l2-normalized z, or (h, z) if return_features=True."""
        h = self.backbone(x)
        z = F.normalize(self.projector(h), dim=-1)
        if return_features:
            return h, z
        return z
