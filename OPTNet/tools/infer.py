from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from torchvision import transforms

from optnet.config import build_model_config, load_config
from optnet.models.optnet import OPTNet
from optnet.utils.misc import get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/smoke.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--score-thr", type=float, default=0.05)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    raw_cfg = load_config(ROOT / args.config)
    train_cfg = raw_cfg.get("train", {})
    device = get_device(train_cfg.get("device", "auto"))
    model_cfg = build_model_config(raw_cfg)
    model = OPTNet(model_cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    image_size = int(train_cfg.get("image_size", 1024))
    image = Image.open(args.image).convert("RGB")
    tensor = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])(image)
    outputs = model(tensor.unsqueeze(0).to(device))
    probs = outputs["pred_logits"].softmax(dim=-1)[0, :, :-1]
    scores, labels = probs.max(dim=-1)
    keep = scores > args.score_thr
    boxes = outputs["pred_boxes"][0, keep].detach().cpu()
    scores = scores[keep].detach().cpu()
    labels = labels[keep].detach().cpu()
    for score, label, box in zip(scores, labels, boxes):
        cx, cy, w, h, theta = box.tolist()
        print(f"score={score:.4f} label={int(label)} box=[{cx:.4f}, {cy:.4f}, {w:.4f}, {h:.4f}, {theta:.4f}]")


if __name__ == "__main__":
    main()
