from __future__ import annotations

import csv
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def read_index(root: Path, split: str) -> list[dict]:
    with open(root / "index.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split]
    for r in rows:
        for k in ("track_id", "pid", "class_id", "frame"):
            r[k] = int(r[k])
    return rows


def album_transform():
    import albumentations as A

    return A.Compose(
        [
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.5),
            A.HueSaturationValue(10, 20, 10, p=0.3),
            A.OneOf([A.MotionBlur(blur_limit=5), A.GaussianBlur(blur_limit=(3, 5))], p=0.25),
            A.GaussNoise(std_range=(0.02, 0.06), p=0.2),
            A.ImageCompression(quality_range=(40, 90), p=0.25),
            A.ToGray(p=0.05),
        ]
    )


def tensor_transform(size: int, train: bool):
    from torchvision.transforms import v2

    ops = [v2.ToImage()]
    if train:
        ops += [
            v2.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.8, 1.25), antialias=True),
            v2.RandomHorizontalFlip(),
        ]
    else:
        ops += [v2.Resize((size, size), antialias=True)]
    ops += [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    if train:
        ops += [v2.RandomErasing(p=0.4, scale=(0.02, 0.2), value=0)]
    return v2.Compose(ops)


class CropDataset(Dataset):
    def __init__(self, root: Path, rows: list[dict], size: int, train: bool) -> None:
        self.root = root
        self.rows = rows
        self.album = album_transform() if train else None
        self.tf = tensor_transform(size, train)
        pids = sorted({r["pid"] for r in rows})
        self.label = {p: i for i, p in enumerate(pids)}

    @property
    def num_ids(self) -> int:
        return len(self.label)

    def labels(self) -> list[int]:
        return [self.label[r["pid"]] for r in self.rows]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int, int]:
        import cv2

        r = self.rows[i]
        img = cv2.imread(str(self.root / r["path"]))
        if img is None:
            raise FileNotFoundError(self.root / r["path"])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.album is not None:
            img = self.album(image=img)["image"]
        return self.tf(img), self.label[r["pid"]], r["class_id"]


class PKSampler(Sampler[int]):
    def __init__(self, labels: list[int], p: int, k: int, seed: int = 0) -> None:
        self.by_label: dict[int, list[int]] = defaultdict(list)
        for i, lab in enumerate(labels):
            self.by_label[lab].append(i)
        self.ids = [lab for lab, idx in self.by_label.items() if len(idx) >= 2]
        self.p, self.k = p, k
        self.rng = random.Random(seed)
        self.batches = len(self.ids) // p

    def __len__(self) -> int:
        return self.batches * self.p * self.k

    def __iter__(self) -> Iterator[int]:
        ids = self.ids[:]
        self.rng.shuffle(ids)
        for b in range(self.batches):
            for lab in ids[b * self.p : (b + 1) * self.p]:
                pool = self.by_label[lab]
                if len(pool) >= self.k:
                    yield from self.rng.sample(pool, self.k)
                else:
                    yield from self.rng.choices(pool, k=self.k)


def class_weights(class_ids: list[int], num_classes: int) -> torch.Tensor:
    counts = np.bincount(class_ids, minlength=num_classes).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    return torch.tensor(w / w.mean(), dtype=torch.float32)
