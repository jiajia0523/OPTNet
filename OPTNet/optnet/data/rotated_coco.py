from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class RotatedCocoDataset(Dataset):
    """Minimal rotated COCO-style dataset.

    Expected annotation format:
    {
      "images": [{"id": 1, "file_name": "xxx.png", "width": 1024, "height": 1024}],
      "annotations": [
        {"image_id": 1, "category_id": 0, "rbbox": [cx, cy, w, h, theta]}
      ]
    }

    Pixel boxes are normalized to [0, 1] in this dataset class.
    """

    def __init__(self, json_path: str | Path, image_root: str | Path, image_size: int | None = None) -> None:
        self.image_root = Path(image_root)
        with open(json_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        self.images = raw["images"]
        self.anns_by_image: Dict[int, List[dict]] = {}
        for ann in raw.get("annotations", []):
            self.anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)
        tfms = [transforms.ToTensor()]
        if image_size is not None:
            tfms.insert(0, transforms.Resize((image_size, image_size)))
        self.transform = transforms.Compose(tfms)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        info = self.images[idx]
        img = Image.open(self.image_root / info["file_name"]).convert("RGB")
        orig_w, orig_h = img.size
        image = self.transform(img)
        labels = []
        boxes = []
        for ann in self.anns_by_image.get(int(info["id"]), []):
            cx, cy, w, h, theta = ann["rbbox"]
            labels.append(int(ann["category_id"]))
            boxes.append([cx / orig_w, cy / orig_h, w / orig_w, h / orig_h, normalize_angle(theta)])
        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            labels_t = torch.tensor(labels, dtype=torch.long)
        else:
            boxes_t = torch.zeros(0, 5, dtype=torch.float32)
            labels_t = torch.zeros(0, dtype=torch.long)
        return image, {"labels": labels_t, "boxes": boxes_t, "image_id": torch.tensor(info["id"], dtype=torch.long)}


def normalize_angle(theta: float) -> float:
    while theta <= -math.pi / 2:
        theta += math.pi
    while theta > math.pi / 2:
        theta -= math.pi
    return theta
