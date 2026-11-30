from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from traffic_cv.reid.prepare import crop_box


def crops_batch(frame: np.ndarray, boxes: np.ndarray, size: int, pad: float) -> np.ndarray:
    out = np.empty((len(boxes), 3, size, size), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes[:, :4]):
        w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        c = crop_box(frame, (x1 + x2) / 2, (y1 + y2) / 2, w, h, size, pad)
        out[i] = c[:, :, ::-1].transpose(2, 0, 1)
    return out


class ReIDEmbedder:
    def __init__(
        self, weights: str | Path, device: str = "cpu", pad: float = 0.05, max_batch: int = 64
    ) -> None:
        self.weights = Path(weights)
        self.pad = pad
        self.max_batch = max_batch
        if self.weights.suffix == ".onnx":
            import onnxruntime as ort

            providers = ["CPUExecutionProvider"]
            if device != "cpu" and "CUDAExecutionProvider" in ort.get_available_providers():
                providers.insert(0, "CUDAExecutionProvider")
            self.session = ort.InferenceSession(str(self.weights), providers=providers)
            meta = self.session.get_modelmeta().custom_metadata_map
            self.size = int(meta.get("size", 128))
            self.classes = json.loads(meta.get("classes", "[]"))
            self.model = None
        else:
            import torch

            from traffic_cv.reid.data import MEAN, STD
            from traffic_cv.reid.export import load_checkpoint
            from traffic_cv.reid.model import ReIDExport

            net, ckpt = load_checkpoint(self.weights)
            self.size, self.classes = ckpt["size"], ckpt["classes"]
            self.torch_device = torch.device(device)
            self.model = ReIDExport(net, MEAN, STD).eval().to(self.torch_device)
            self.session = None

    def _run(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.session is not None:
            e, p = self.session.run(None, {"images": x})
            return e, p
        import torch

        with torch.inference_mode():
            e, p = self.model(torch.from_numpy(x).to(self.torch_device))
        return e.float().cpu().numpy(), p.float().cpu().numpy()

    def __call__(self, frame: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(boxes) == 0:
            return np.empty((0, 0), np.float32), np.empty((0, len(self.classes)), np.float32)
        x = crops_batch(frame, np.asarray(boxes), self.size, self.pad)
        parts = [self._run(x[i : i + self.max_batch]) for i in range(0, len(x), self.max_batch)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def with_embeddings(dets: np.ndarray, frame: np.ndarray, embedder: ReIDEmbedder) -> np.ndarray:
    emb, _ = embedder(frame, dets)
    return np.c_[dets[:, :6], emb] if len(dets) else np.empty((0, 6))
