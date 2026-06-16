from __future__ import annotations

from typing import List, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from ..config import OPTNetConfig
from .geometry import pairwise_gwd, uncertainty_aware_gwd
from .matcher import HungarianMatcher
from .oaqi_targets import binary_focal_loss_with_logits, build_oaqi_targets


class SetCriterion(nn.Module):
    def __init__(self, cfg: OPTNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.matcher = HungarianMatcher(
            cls_weight=cfg.cls_loss_weight,
            l1_weight=cfg.l1_loss_weight,
            gwd_weight=cfg.gwd_loss_weight,
            use_gwd=True,
            use_uncertainty=True,
            s_min=cfg.uncertainty_min,
            s_max=cfg.uncertainty_max,
        )
        empty_weight = torch.ones(cfg.num_classes + 1)
        empty_weight[cfg.num_classes] = cfg.no_object_weight
        self.register_buffer("empty_weight", empty_weight)

    def forward(self, outputs: dict, targets: List[dict]) -> dict:
        indices = self.matcher(outputs, targets)
        losses = {}
        losses.update(self.loss_labels(outputs, targets, indices))
        losses.update(self.loss_boxes(outputs, targets, indices))
        losses.update(self.loss_oaqi(outputs["oaqi"], targets))
        losses["loss_total"] = (
            self.cfg.cls_loss_weight * losses["loss_cls"]
            + self.cfg.l1_loss_weight * losses["loss_bbox_l1"]
            + self.cfg.gwd_loss_weight * losses["loss_ugwd"]
            + self.cfg.center_loss_weight * losses["loss_oaqi_center"]
            + self.cfg.ori_loss_weight * losses["loss_oaqi_ori"]
        )
        return losses

    def loss_labels(self, outputs: dict, targets: List[dict], indices: List[Tuple[Tensor, Tensor]]) -> dict:
        logits = outputs["pred_logits"]
        b, q, _ = logits.shape
        target_classes = torch.full((b, q), self.cfg.num_classes, dtype=torch.long, device=logits.device)
        for batch_idx, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() > 0:
                target_classes[batch_idx, src_idx] = targets[batch_idx]["labels"][tgt_idx]
        loss = F.cross_entropy(logits.transpose(1, 2), target_classes, weight=self.empty_weight)
        return {"loss_cls": loss}

    def loss_boxes(self, outputs: dict, targets: List[dict], indices: List[Tuple[Tensor, Tensor]]) -> dict:
        src_boxes = []
        tgt_boxes = []
        src_unc = []
        for b, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            src_boxes.append(outputs["pred_boxes"][b, src_idx])
            tgt_boxes.append(targets[b]["boxes"][tgt_idx])
            src_unc.append(outputs["pred_uncertainty"][b, src_idx])
        if not src_boxes:
            zero = outputs["pred_boxes"].sum() * 0.0
            return {"loss_bbox_l1": zero, "loss_ugwd": zero}

        src_boxes_t = torch.cat(src_boxes, dim=0)
        tgt_boxes_t = torch.cat(tgt_boxes, dim=0)
        src_unc_t = torch.cat(src_unc, dim=0)
        norm = max(src_boxes_t.shape[0], 1)
        loss_l1 = F.l1_loss(src_boxes_t, tgt_boxes_t, reduction="sum") / norm
        loss_ugwd = uncertainty_aware_gwd(
            src_boxes_t,
            tgt_boxes_t,
            src_unc_t,
            self.cfg.uncertainty_min,
            self.cfg.uncertainty_max,
        ).diag().sum() / norm
        return {"loss_bbox_l1": loss_l1, "loss_ugwd": loss_ugwd}

    def loss_oaqi(self, oaqi: dict, targets: List[dict]) -> dict:
        center_logits = oaqi["center_logits"]
        orientation_map = oaqi["orientation_map"]
        center_target, ori_target, pos_mask = build_oaqi_targets(targets, center_logits.shape[-2:])
        center_target = center_target.to(center_logits.device)
        ori_target = ori_target.to(center_logits.device)
        pos_mask = pos_mask.to(center_logits.device)
        center_loss = binary_focal_loss_with_logits(center_logits.squeeze(1), center_target)
        if pos_mask.any():
            pred_ori = orientation_map.permute(0, 2, 3, 1)[pos_mask]
            tgt_ori = ori_target.permute(0, 2, 3, 1)[pos_mask]
            ori_loss = F.smooth_l1_loss(pred_ori, tgt_ori, reduction="mean")
        else:
            ori_loss = orientation_map.sum() * 0.0
        return {"loss_oaqi_center": center_loss, "loss_oaqi_ori": ori_loss}
