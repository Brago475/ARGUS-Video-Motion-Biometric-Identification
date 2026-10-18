"""Eye embedding networks and the ArcFace training head."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class EyeEmbedder(nn.Module):
    """ResNet50 on color eye crops, producing an L2-normalized embedding."""

    def __init__(self, embedding_dim: int = 512, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
        )

    def forward(self, x):
        return F.normalize(self.head(self.features(x)), dim=1)


class ArcFaceHead(nn.Module):
    """Additive angular margin logits (Deng et al., 2019)."""

    def __init__(self, embedding_dim: int, num_classes: int, scale: float = 30.0, margin: float = 0.5):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.cos_m, self.sin_m = math.cos(margin), math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.fallback = math.sin(math.pi - margin) * margin

    def forward(self, embeddings, labels):
        cosine = F.linear(embeddings.float(), F.normalize(self.weight)).clamp(-1 + 1e-7, 1 - 1e-7)
        sine = torch.sqrt(1.0 - cosine.pow(2))
        target = cosine * self.cos_m - sine * self.sin_m
        target = torch.where(cosine > self.threshold, target, cosine - self.fallback)
        one_hot = F.one_hot(labels, cosine.size(1)).to(cosine.dtype)
        return self.scale * (one_hot * target + (1 - one_hot) * cosine)


class LegacyCasiaEmbedder(nn.Module):
    """First ARGUS embedder: grayscale ResNet50 trained on CASIA-Iris-Thousand."""

    def __init__(self, embedding_dim: int = 512):
        super().__init__()
        backbone = models.resnet50(weights=None)
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.embedding = nn.Linear(2048, embedding_dim)

    def forward(self, x):
        return F.normalize(self.embedding(self.features(x).flatten(1)), dim=1)