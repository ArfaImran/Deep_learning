"""Models: an MLP baseline and a configurable 1D CNN for single heartbeats."""

import torch
from torch import nn


class MLP(nn.Module):
    """Baseline: treats the 256 samples as an unordered feature vector."""

    def __init__(self, length=256, rr_features=3, hidden=128, dropout=0.3, use_rr=True, **_):
        super().__init__()
        self.use_rr = use_rr
        inputs = length + (rr_features if use_rr else 0)
        self.net = nn.Sequential(
            nn.Linear(inputs, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, 4),
        )

    def forward(self, x, rr):
        features = torch.cat([x, rr], dim=1) if self.use_rr else x
        return self.net(features)


class CNN1D(nn.Module):
    """Stacked Conv1d blocks learn local wave shapes (P wave, QRS, T wave); global average
    pooling makes the result tolerant to small shifts; RR features join before the classifier
    because rhythm timing, not shape, is what separates many S beats from N beats."""

    def __init__(self, channels=(16, 32, 64), kernel=7, dropout=0.3, batchnorm=True,
                 use_rr=True, rr_features=3, rr_branch=False, **_):
        super().__init__()
        self.use_rr = use_rr
        # Optional RR branch: the three timing ratios all sit near 1.0, so next to 64 pooled
        # shape features the classifier barely uses them. Normalising them and giving them
        # their own small layer lets timing carry weight (it is what separates S from N).
        self.rr_branch = (
            nn.Sequential(nn.BatchNorm1d(rr_features), nn.Linear(rr_features, 16), nn.ReLU())
            if use_rr and rr_branch
            else None
        )
        rr_width = 16 if self.rr_branch is not None else rr_features
        layers, previous = [], 1
        for width in channels:
            layers += [nn.Conv1d(previous, width, kernel, padding=kernel // 2)]
            if batchnorm:
                layers += [nn.BatchNorm1d(width)]
            layers += [nn.ReLU(), nn.MaxPool1d(2)]
            previous = width
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten())
        head_in = previous + (rr_width if use_rr else 0)
        self.head = nn.Sequential(
            nn.Linear(head_in, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 4)
        )

    def forward(self, x, rr):
        shape = self.features(x.unsqueeze(1))
        if self.use_rr:
            timing = self.rr_branch(rr) if self.rr_branch is not None else rr
            shape = torch.cat([shape, timing], dim=1)
        return self.head(shape)


def build(name, **config):
    return {"mlp": MLP, "cnn": CNN1D}[name](**config)


def parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
