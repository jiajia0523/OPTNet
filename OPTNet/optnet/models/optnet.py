from __future__ import annotations

import math
from typing import Dict

import torch
from torch import Tensor, nn

from ..config import OPTNetConfig
from .backbone import build_backbone
from .common import MLP
from .oaqi import OAQI
from .transformer import MultiScaleTransformerEncoder, OCCADecoderLayer


class OPTNetDecoder(nn.Module):
    def __init__(self, cfg: OPTNetConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList(
            [
                OCCADecoderLayer(cfg.d_model, cfg.nheads, cfg.dim_feedforward, cfg.dropout)
                for _ in range(cfg.decoder_layers)
            ]
        )
        self.class_head = nn.Linear(cfg.d_model, cfg.num_classes + 1)
        self.box_head = MLP(cfg.d_model, cfg.d_model, 5, 3)
        self.uncertainty_head = MLP(cfg.d_model, cfg.d_model, 1, 3)

    def forward(self, queries: Tensor, memory: Tensor, memory_pos: Tensor, orientation_state: Tensor) -> Dict[str, Tensor]:
        tgt = queries
        current_orientation = orientation_state
        aux = []
        for layer_idx, layer in enumerate(self.layers):
            tgt = layer(tgt, memory, memory_pos, current_orientation)
            logits, boxes, uncertainty = self.predict(tgt)
            aux.append({"pred_logits": logits, "pred_boxes": boxes, "pred_uncertainty": uncertainty})
            if layer_idx < len(self.layers) - 1:
                theta = boxes[..., 4]
                current_orientation = torch.stack([torch.sin(2.0 * theta), torch.cos(2.0 * theta)], dim=-1)
        out = aux[-1]
        out["aux_outputs"] = aux[:-1]
        return out

    def predict(self, tgt: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits = self.class_head(tgt)
        raw_box = self.box_head(tgt)
        xywh = raw_box[..., :4].sigmoid()
        theta = raw_box[..., 4:5].tanh() * (math.pi / 2.0)
        boxes = torch.cat([xywh, theta], dim=-1)
        uncertainty = self.uncertainty_head(tgt).squeeze(-1)
        return logits, boxes, uncertainty


class OPTNet(nn.Module):
    def __init__(self, cfg: OPTNetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.backbone = build_backbone(
            cfg.backbone,
            out_channels=cfg.d_model,
            pretrained=cfg.pretrained_backbone,
            train_backbone=cfg.train_backbone,
        )
        self.oaqi = OAQI(cfg.d_model, cfg.topk_candidates)
        self.encoder = MultiScaleTransformerEncoder(
            d_model=cfg.d_model,
            nheads=cfg.nheads,
            dim_feedforward=cfg.dim_feedforward,
            dropout=cfg.dropout,
            num_layers=cfg.encoder_layers,
        )
        self.decoder = OPTNetDecoder(cfg)

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        feats = self.backbone(images)
        oaqi_out = self.oaqi(feats)
        memory, memory_pos, shapes = self.encoder(feats)
        out = self.decoder(
            queries=oaqi_out["queries"],
            memory=memory,
            memory_pos=memory_pos,
            orientation_state=oaqi_out["orientation_tokens"],
        )
        out["oaqi"] = oaqi_out
        out["feature_shapes"] = shapes
        return out
