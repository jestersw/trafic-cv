from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PAD = 114.0


@dataclass(frozen=True, slots=True)
class LetterboxParams:
    size: int
    nh: int
    nw: int
    top: int
    left: int
    gain: float


def letterbox_params(h: int, w: int, size: int = 640) -> LetterboxParams:
    r = min(size / h, size / w)
    nw, nh = round(w * r), round(h * r)
    top, left = round((size - nh) / 2 - 0.1), round((size - nw) / 2 - 0.1)
    return LetterboxParams(size, nh, nw, top, left, r)


@cache
def load_extension(verbose: bool = False):
    from torch.utils.cpp_extension import load

    src = Path(__file__).with_name("letterbox.cu")
    return load(
        name="traffic_cv_letterbox",
        sources=[str(src)],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        verbose=verbose,
    )


def letterbox_cuda(frames: torch.Tensor, p: LetterboxParams, half: bool = False) -> torch.Tensor:
    ext = load_extension()
    return ext.letterbox(frames, p.size, p.nh, p.nw, p.top, p.left, PAD, half)


def letterbox_torch(frames: torch.Tensor, p: LetterboxParams, half: bool = False) -> torch.Tensor:
    x = frames.permute(0, 3, 1, 2).flip(1).float()
    x = F.interpolate(x, size=(p.nh, p.nw), mode="bilinear", align_corners=False)
    bottom, right = p.size - p.nh - p.top, p.size - p.nw - p.left
    x = F.pad(x, (p.left, right, p.top, bottom), value=PAD) / 255.0
    return x.half() if half else x


def unletterbox(boxes: np.ndarray, p: LetterboxParams, h: int, w: int) -> np.ndarray:
    out = boxes.copy()
    out[:, [0, 2]] = ((out[:, [0, 2]] - p.left) / p.gain).clip(0, w)
    out[:, [1, 3]] = ((out[:, [1, 3]] - p.top) / p.gain).clip(0, h)
    return out


class GpuPreprocessor:
    def __init__(
        self, size: int = 640, device: str = "cuda", half: bool = False, backend: str = "auto"
    ) -> None:
        self.size = size
        self.device = torch.device(device)
        self.half = half
        if backend == "auto":
            backend = "cuda" if self.device.type == "cuda" else "torch"
        self.fn = letterbox_cuda if backend == "cuda" else letterbox_torch
        self.backend = backend
        self._pinned: torch.Tensor | None = None

    def _upload(self, frames: list[np.ndarray]) -> torch.Tensor:
        batch = np.stack(frames)
        if self.device.type != "cuda":
            return torch.from_numpy(batch).to(self.device)
        if self._pinned is None or self._pinned.shape != batch.shape:
            self._pinned = torch.empty(batch.shape, dtype=torch.uint8, pin_memory=True)
        self._pinned.numpy()[:] = batch
        return self._pinned.to(self.device, non_blocking=True)

    def __call__(self, frames: list[np.ndarray]) -> tuple[torch.Tensor, LetterboxParams]:
        h, w = frames[0].shape[:2]
        p = letterbox_params(h, w, self.size)
        return self.fn(self._upload(frames), p, self.half), p
