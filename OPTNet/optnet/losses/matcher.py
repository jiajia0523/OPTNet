from __future__ import annotations

from typing import List, Tuple

import torch
from torch import Tensor

from .geometry import pairwise_axis_aligned_iou, pairwise_gwd, uncertainty_aware_gwd

try:
    from scipy.optimize import linear_sum_assignment
except Exception:  # pragma: no cover
    linear_sum_assignment = None


class HungarianMatcher:
    def __init__(
        self,
        cls_weight: float,
        l1_weight: float,
        gwd_weight: float,
        use_gwd: bool = True,
        use_uncertainty: bool = True,
        s_min: float = -4.0,
        s_max: float = 4.0,
    ) -> None:
        self.cls_weight = cls_weight
        self.l1_weight = l1_weight
        self.gwd_weight = gwd_weight
        self.use_gwd = use_gwd
        self.use_uncertainty = use_uncertainty
        self.s_min = s_min
        self.s_max = s_max

    @torch.no_grad()
    def __call__(self, outputs: dict, targets: List[dict]) -> List[Tuple[Tensor, Tensor]]:
        logits = outputs["pred_logits"]
        boxes = outputs["pred_boxes"]
        uncertainties = outputs.get("pred_uncertainty")
        results = []
        for b in range(logits.shape[0]):
            tgt_labels = targets[b]["labels"]
            tgt_boxes = targets[b]["boxes"]
            if tgt_boxes.numel() == 0:
                empty = torch.empty(0, dtype=torch.long, device=boxes.device)
                results.append((empty, empty))
                continue

            prob = logits[b].softmax(dim=-1)
            cost_cls = -prob[:, tgt_labels]
            cost_l1 = torch.cdist(boxes[b], tgt_boxes, p=1)
            if self.use_gwd:
                if self.use_uncertainty and uncertainties is not None:
                    cost_geo = uncertainty_aware_gwd(boxes[b], tgt_boxes, uncertainties[b], self.s_min, self.s_max)
                else:
                    cost_geo = pairwise_gwd(boxes[b], tgt_boxes)
            else:
                cost_geo = 1.0 - pairwise_axis_aligned_iou(boxes[b][..., :4], tgt_boxes[..., :4])

            cost = self.cls_weight * cost_cls + self.l1_weight * cost_l1 + self.gwd_weight * cost_geo
            row, col = solve_assignment(cost)
            results.append((row.to(boxes.device), col.to(boxes.device)))
        return results


def solve_assignment(cost: Tensor) -> Tuple[Tensor, Tensor]:
    if linear_sum_assignment is not None:
        row, col = linear_sum_assignment(cost.detach().cpu())
        return torch.as_tensor(row, dtype=torch.long), torch.as_tensor(col, dtype=torch.long)

    cost_cpu = cost.detach().cpu().clone()
    rows = []
    cols = []
    for _ in range(min(cost_cpu.shape)):
        flat_idx = int(cost_cpu.argmin())
        r = flat_idx // cost_cpu.shape[1]
        c = flat_idx % cost_cpu.shape[1]
        if not torch.isfinite(cost_cpu[r, c]):
            break
        rows.append(r)
        cols.append(c)
        cost_cpu[r, :] = float("inf")
        cost_cpu[:, c] = float("inf")
    return torch.as_tensor(rows, dtype=torch.long), torch.as_tensor(cols, dtype=torch.long)
