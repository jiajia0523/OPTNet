from __future__ import annotations

import math
import random

import torch
from torch.utils.data import Dataset


class SyntheticRotatedDataset(Dataset):
    """Synthetic dataset used to verify the full training pipeline."""

    def __init__(
        self,
        num_samples: int,
        image_size: int,
        num_classes: int,
        min_objects: int = 1,
        max_objects: int = 5,
    ) -> None:
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_classes = num_classes
        self.min_objects = min_objects
        self.max_objects = max_objects

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        g = torch.Generator().manual_seed(idx)
        image = torch.rand(3, self.image_size, self.image_size, generator=g) * 0.25
        num_objects = random.Random(idx).randint(self.min_objects, self.max_objects)
        labels = []
        boxes = []
        for obj_id in range(num_objects):
            rng = random.Random(idx * 1000 + obj_id)
            cx = rng.uniform(0.15, 0.85)
            cy = rng.uniform(0.15, 0.85)
            w = rng.uniform(0.05, 0.20)
            h = rng.uniform(0.03, 0.16)
            theta = rng.uniform(-math.pi / 2.0, math.pi / 2.0)
            cls = rng.randrange(self.num_classes)
            labels.append(cls)
            boxes.append([cx, cy, w, h, theta])
            self._paint_object(image, cx, cy, w, h, theta, cls)
        return image.clamp(0, 1), {
            "labels": torch.tensor(labels, dtype=torch.long),
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "image_id": torch.tensor(idx, dtype=torch.long),
        }

    def _paint_object(self, image: torch.Tensor, cx: float, cy: float, w: float, h: float, theta: float, cls: int) -> None:
        size = self.image_size
        px = int(cx * size)
        py = int(cy * size)
        rx = max(2, int(w * size / 2))
        ry = max(2, int(h * size / 2))
        color = torch.tensor(
            [
                0.35 + 0.04 * (cls % 5),
                0.45 + 0.03 * (cls % 7),
                0.55 + 0.02 * (cls % 9),
            ],
            dtype=image.dtype,
        )
        cos_t = math.cos(theta)
        sin_t = math.sin(theta)
        y0 = max(0, py - 2 * rx - 2)
        y1 = min(size, py + 2 * rx + 3)
        x0 = max(0, px - 2 * rx - 2)
        x1 = min(size, px + 2 * rx + 3)
        for yy in range(y0, y1):
            for xx in range(x0, x1):
                dx = xx - px
                dy = yy - py
                local_x = cos_t * dx + sin_t * dy
                local_y = -sin_t * dx + cos_t * dy
                if abs(local_x) <= rx and abs(local_y) <= ry:
                    image[:, yy, xx] = color
