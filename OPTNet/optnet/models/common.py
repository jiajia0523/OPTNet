from __future__ import annotations

import torch
from torch import Tensor, nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int) -> None:
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            out_dim = output_dim if i == num_layers - 1 else hidden_dim
            layers.append(nn.Linear(in_dim, out_dim))
            if i < num_layers - 1:
                layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


def gather_hw_tokens(feature: Tensor, indices: Tensor) -> Tensor:
    b, c, _, _ = feature.shape
    flat = feature.flatten(2).transpose(1, 2)
    idx = indices.unsqueeze(-1).expand(-1, -1, c)
    return flat.gather(1, idx)
