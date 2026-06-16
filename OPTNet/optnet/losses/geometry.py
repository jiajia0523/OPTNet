from __future__ import annotations

import torch
from torch import Tensor


def cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    cx, cy, w, h = boxes.unbind(dim=-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def pairwise_axis_aligned_iou(boxes1_xywh: Tensor, boxes2_xywh: Tensor) -> Tensor:
    b1 = cxcywh_to_xyxy(boxes1_xywh)
    b2 = cxcywh_to_xyxy(boxes2_xywh)
    lt = torch.maximum(b1[:, None, :2], b2[None, :, :2])
    rb = torch.minimum(b1[:, None, 2:], b2[None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = (b1[:, 2] - b1[:, 0]).clamp_min(0) * (b1[:, 3] - b1[:, 1]).clamp_min(0)
    area2 = (b2[:, 2] - b2[:, 0]).clamp_min(0) * (b2[:, 3] - b2[:, 1]).clamp_min(0)
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp_min(1e-6)


def box_to_gaussian(boxes: Tensor) -> tuple[Tensor, Tensor]:
    cx, cy, w, h, theta = boxes.unbind(dim=-1)
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    var_w = (w.clamp_min(1e-6) / 2.0) ** 2
    var_h = (h.clamp_min(1e-6) / 2.0) ** 2
    cov_xx = cos_t * cos_t * var_w + sin_t * sin_t * var_h
    cov_yy = sin_t * sin_t * var_w + cos_t * cos_t * var_h
    cov_xy = cos_t * sin_t * (var_w - var_h)
    cov = torch.stack(
        [torch.stack([cov_xx, cov_xy], dim=-1), torch.stack([cov_xy, cov_yy], dim=-1)],
        dim=-2,
    )
    mean = torch.stack([cx, cy], dim=-1)
    return mean, cov


def sqrtm_2x2_spd(mat: Tensor, eps: float = 1e-7) -> Tensor:
    a = mat[..., 0, 0]
    b = mat[..., 0, 1]
    c = mat[..., 1, 0]
    d = mat[..., 1, 1]
    det = (a * d - b * c).clamp_min(eps)
    sqrt_det = det.sqrt()
    trace = (a + d).clamp_min(eps)
    denom = (trace + 2.0 * sqrt_det).sqrt().clamp_min(eps)
    eye = torch.eye(2, dtype=mat.dtype, device=mat.device)
    return (mat + sqrt_det[..., None, None] * eye) / denom[..., None, None]


def pairwise_gwd(pred_boxes: Tensor, target_boxes: Tensor, eps: float = 1e-7) -> Tensor:
    mean_p, cov_p = box_to_gaussian(pred_boxes)
    mean_t, cov_t = box_to_gaussian(target_boxes)
    center_dist = torch.cdist(mean_p, mean_t, p=2).pow(2)
    cov_p_e = cov_p[:, None, :, :]
    cov_t_e = cov_t[None, :, :, :]
    sqrt_t = sqrtm_2x2_spd(cov_t_e, eps=eps)
    inner = sqrt_t @ cov_p_e @ sqrt_t
    sqrt_inner = sqrtm_2x2_spd(inner, eps=eps)
    trace = (
        cov_p_e[..., 0, 0]
        + cov_p_e[..., 1, 1]
        + cov_t_e[..., 0, 0]
        + cov_t_e[..., 1, 1]
        - 2.0 * (sqrt_inner[..., 0, 0] + sqrt_inner[..., 1, 1])
    )
    return (center_dist + trace.clamp_min(0.0)).clamp_min(eps).sqrt()


def uncertainty_aware_gwd(
    pred_boxes: Tensor,
    target_boxes: Tensor,
    pred_uncertainty: Tensor,
    s_min: float,
    s_max: float,
) -> Tensor:
    gwd = pairwise_gwd(pred_boxes, target_boxes)
    s = pred_uncertainty.clamp(min=s_min, max=s_max)[:, None]
    return torch.exp(-s) * gwd + s
