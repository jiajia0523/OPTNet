from __future__ import annotations

import math
from typing import List, Tuple

import torch
from torch import Tensor


def build_oaqi_targets(targets: List[dict], feature_size: Tuple[int, int], min_radius: int = 1) -> tuple[Tensor, Tensor, Tensor]:
    h, w = feature_size
    batch_size = len(targets)
    center = torch.zeros(batch_size, h, w)
    ori = torch.zeros(batch_size, 2, h, w)
    pos_mask = torch.zeros(batch_size, h, w, dtype=torch.bool)

    for b, target in enumerate(targets):
        boxes = target["boxes"].detach().cpu()
        for box in boxes:
            cx, cy, bw, bh, theta = box.tolist()
            px = int(round(cx * (w - 1)))
            py = int(round(cy * (h - 1)))
            if not (0 <= px < w and 0 <= py < h):
                continue
            fw = max(bw * w, 1.0)
            fh = max(bh * h, 1.0)
            radius = max(min_radius, int(0.5 * math.sqrt(fw * fh)))
            draw_gaussian(center[b], px, py, radius)
            ori[b, :, py, px] = torch.tensor([math.sin(2.0 * theta), math.cos(2.0 * theta)])
            pos_mask[b, py, px] = True
    return center, ori, pos_mask


def draw_gaussian(heatmap: Tensor, cx: int, cy: int, radius: int) -> None:
    diameter = 2 * radius + 1
    sigma = max(diameter / 6.0, 1e-6)
    x = torch.arange(diameter, dtype=torch.float32) - radius
    y = torch.arange(diameter, dtype=torch.float32) - radius
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    gaussian = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    h, w = heatmap.shape
    left = min(cx, radius)
    right = min(w - cx - 1, radius)
    top = min(cy, radius)
    bottom = min(h - cy - 1, radius)
    patch = heatmap[cy - top : cy + bottom + 1, cx - left : cx + right + 1]
    g_patch = gaussian[radius - top : radius + bottom + 1, radius - left : radius + right + 1]
    torch.maximum(patch, g_patch, out=patch)


def binary_focal_loss_with_logits(logits: Tensor, targets: Tensor, alpha: float = 0.25, gamma: float = 2.0) -> Tensor:
    prob = logits.sigmoid()
    ce_loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1.0 - prob) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return (alpha_t * (1.0 - p_t).pow(gamma) * ce_loss).mean()
