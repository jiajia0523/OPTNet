from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class OPTNetConfig:
    num_classes: int = 15
    backbone: str = "resnet50_fpn"
    pretrained_backbone: bool = True
    train_backbone: bool = True
    d_model: int = 256
    nheads: int = 8
    encoder_layers: int = 6
    decoder_layers: int = 6
    dim_feedforward: int = 1024
    num_queries: int = 300
    topk_candidates: int = 300
    dropout: float = 0.1
    cls_loss_weight: float = 2.0
    l1_loss_weight: float = 5.0
    gwd_loss_weight: float = 5.0
    center_loss_weight: float = 1.0
    ori_loss_weight: float = 1.0
    no_object_weight: float = 0.1
    uncertainty_min: float = -4.0
    uncertainty_max: float = 4.0


def load_config(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model_config(raw: Dict[str, Any]) -> OPTNetConfig:
    model = raw.get("model", {})
    loss = raw.get("loss", {})
    merged = {**model, **loss}
    return OPTNetConfig(**merged)
