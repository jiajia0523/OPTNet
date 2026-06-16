from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optnet.config import build_model_config, load_config
from optnet.engine.trainer import build_dataloader, build_optimizer
from optnet.losses.criterion import SetCriterion
from optnet.models.optnet import OPTNet
from optnet.utils.misc import get_device, move_targets_to_device, set_seed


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

    model.train()
    for step, (images, targets) in enumerate(loader):
        if step >= 2:
            break
        images = images.to(device)
        targets = move_targets_to_device(targets, device)
        outputs = model(images)
        losses = criterion(outputs, targets)
        optimizer.zero_grad(set_to_none=True)
        losses["loss_total"].backward()
        optimizer.step()
        print(f"step={step:03d} loss_total={float(losses['loss_total'].detach().cpu()):.4f}")
    print("Smoke test finished.")


if __name__ == "__main__":
    main()
