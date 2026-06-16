from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..config import OPTNetConfig
from ..data import RotatedCocoDataset, SyntheticRotatedDataset
from ..utils.misc import collate_fn, move_targets_to_device


def build_dataloader(raw_cfg: Dict[str, Any], model_cfg: OPTNetConfig, split: str = "train") -> DataLoader:
    data_cfg = raw_cfg.get("data", {})
    train_cfg = raw_cfg.get("train", {})
    dtype = data_cfg.get("type", "synthetic")
    if dtype == "synthetic":
        dataset = SyntheticRotatedDataset(
            num_samples=int(data_cfg.get("num_samples", 16)),
            image_size=int(train_cfg.get("image_size", 128)),
            num_classes=model_cfg.num_classes,
            min_objects=int(data_cfg.get("min_objects", 1)),
            max_objects=int(data_cfg.get("max_objects", 5)),
        )
    elif dtype == "rotated_coco":
        dataset = RotatedCocoDataset(
            json_path=data_cfg[f"{split}_json"],
            image_root=data_cfg["image_root"],
            image_size=int(train_cfg["image_size"]),
        )
    else:
        raise ValueError(f"Unknown data type: {dtype}")

    return DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 2)),
        shuffle=(split == "train"),
        num_workers=int(train_cfg.get("num_workers", 0)),
        collate_fn=collate_fn,
    )


def build_optimizer(model: torch.nn.Module, raw_cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    train_cfg = raw_cfg.get("train", {})
    return torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )


def train_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    max_steps: int = -1,
) -> Dict[str, float]:
    model.train()
    criterion.train()
    meters: Dict[str, float] = {}
    pbar = tqdm(loader, desc=f"epoch {epoch}", leave=False)
    for step, (images, targets) in enumerate(pbar):
        if max_steps >= 0 and step >= max_steps:
            break
        images = images.to(device)
        targets = move_targets_to_device(targets, device)
        outputs = model(images)
        losses = criterion(outputs, targets)
        optimizer.zero_grad(set_to_none=True)
        losses["loss_total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()

        for k, v in losses.items():
            meters[k] = meters.get(k, 0.0) + float(v.detach().cpu())
        pbar.set_postfix(loss=f"{float(losses['loss_total'].detach().cpu()):.4f}")

    num = max(1, min(len(loader), max_steps if max_steps >= 0 else len(loader)))
    return {k: v / num for k, v in meters.items()}


def save_checkpoint(path: str | Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, cfg: Dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "cfg": cfg}, path)
