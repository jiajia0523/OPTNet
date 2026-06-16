from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch

from optnet.config import build_model_config, load_config
from optnet.engine.trainer import build_dataloader, build_optimizer, save_checkpoint, train_one_epoch
from optnet.losses.criterion import SetCriterion
from optnet.models.optnet import OPTNet
from optnet.utils.misc import ensure_dir, get_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_cfg = load_config(ROOT / args.config)
    train_cfg = raw_cfg.get("train", {})
    set_seed(int(train_cfg.get("seed", 42)))
    device = get_device(train_cfg.get("device", "auto"))
    model_cfg = build_model_config(raw_cfg)
    model = OPTNet(model_cfg).to(device)
    criterion = SetCriterion(model_cfg).to(device)
    loader = build_dataloader(raw_cfg, model_cfg, split="train")
    optimizer = build_optimizer(model, raw_cfg)
    out_dir = ensure_dir(ROOT / train_cfg.get("output_dir", "runs/default"))

    epochs = int(train_cfg.get("epochs", 1))
    max_steps = int(train_cfg.get("max_steps", -1))
    for epoch in range(epochs):
        meters = train_one_epoch(model, criterion, loader, optimizer, device, epoch, max_steps=max_steps)
        print(" ".join([f"{k}={v:.4f}" for k, v in meters.items()]))
        save_checkpoint(out_dir / "checkpoint_last.pt", model, optimizer, epoch, raw_cfg)


if __name__ == "__main__":
    main()
