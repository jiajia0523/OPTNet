from __future__ import annotations

from typing import Dict, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .common import MLP, gather_hw_tokens


class MultiScaleFusion(nn.Module):
    def __init__(self, d_model: int, num_levels: int = 4) -> None:
        super().__init__()
        self.level_weights = nn.Parameter(torch.ones(num_levels))
        self.refine = nn.Sequential(
            nn.Conv2d(d_model, d_model, 3, padding=1),
            nn.GroupNorm(32 if d_model >= 32 else 1, d_model),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model, d_model, 3, padding=1),
            nn.GroupNorm(32 if d_model >= 32 else 1, d_model),
            nn.ReLU(inplace=True),
        )

    def forward(self, feats: Sequence[Tensor]) -> Tensor:
        target_size = feats[0].shape[-2:]
        weights = self.level_weights.softmax(dim=0)
        fused = 0.0
        for idx, feat in enumerate(feats):
            if feat.shape[-2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode="bilinear", align_corners=False)
            fused = fused + weights[idx] * feat
        return self.refine(fused)


class OAQI(nn.Module):
    """Orientation-Aware Query Initialization."""

    def __init__(self, d_model: int, num_queries: int) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.fusion = MultiScaleFusion(d_model)
        self.center_head = nn.Sequential(
            nn.Conv2d(d_model, d_model, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model, 1, 1),
        )
        self.orientation_head = nn.Sequential(
            nn.Conv2d(d_model, d_model, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model, 2, 1),
            nn.Tanh(),
        )
        self.query_proj = nn.Conv2d(d_model, d_model, 1)
        self.center_embed = MLP(2, d_model, d_model, 3)
        self.orientation_embed = MLP(2, d_model, d_model, 3)

    def forward(self, feats: Sequence[Tensor]) -> Dict[str, Tensor]:
        fused = self.fusion(feats)
        b, _, h, w = fused.shape
        center_logits = self.center_head(fused)
        orientation_map = self.orientation_head(fused)
        query_map = self.query_proj(fused)

        k = min(self.num_queries, h * w)
        scores = center_logits.sigmoid().flatten(2).squeeze(1)
        topk_scores, topk_idx = scores.topk(k, dim=1)
        if k < self.num_queries:
            pad = self.num_queries - k
            topk_idx = torch.cat([topk_idx, topk_idx[:, -1:].expand(b, pad)], dim=1)
            topk_scores = torch.cat([topk_scores, topk_scores[:, -1:].expand(b, pad)], dim=1)

        query_tokens = gather_hw_tokens(query_map, topk_idx)
        orientation_tokens = F.normalize(gather_hw_tokens(orientation_map, topk_idx), dim=-1)

        ys = torch.div(topk_idx, w, rounding_mode="floor").float()
        xs = (topk_idx % w).float()
        centers = torch.stack([(xs + 0.5) / w, (ys + 0.5) / h], dim=-1)
        query_tokens = query_tokens + self.center_embed(centers) + self.orientation_embed(orientation_tokens)

        return {
            "queries": query_tokens,
            "centers": centers,
            "orientation_tokens": orientation_tokens,
            "center_logits": center_logits,
            "orientation_map": orientation_map,
            "topk_scores": topk_scores,
            "fused_feature": fused,
        }
