from __future__ import annotations

import numpy as np


class Detector:
    def __init__(
        self,
        weights: str,
        conf: float = 0.1,
        iou: float = 0.7,
        imgsz: int = 640,
        device: str | None = None,
        half: bool = False,
        classes: list[str] | None = None,
        gpu_preprocess: bool = False,
    ) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights, task="detect")
        self.conf, self.iou, self.imgsz, self.device, self.half = conf, iou, imgsz, device, half
        self.class_ids = None
        if classes:
            lookup = {n: i for i, n in self.model.names.items()}
            missing = [c for c in classes if c not in lookup]
            if missing:
                raise ValueError(f"classes {missing} not in model: {sorted(lookup)}")
            self.class_ids = [lookup[c] for c in classes]
        self.pre = None
        if gpu_preprocess:
            from traffic_cv.cuda.preprocess import GpuPreprocessor

            dev = device if device not in (None, "") else "cuda"
            dev = f"cuda:{dev}" if str(dev).isdigit() else str(dev)
            self.pre = GpuPreprocessor(imgsz, dev, half=half)

    @property
    def names(self) -> dict[int, str]:
        return dict(self.model.names)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        return self.batch([frame])[0]

    def batch(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        if self.pre is not None:
            return self._batch_gpu(frames)
        results = self.model.predict(
            frames,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            half=self.half,
            classes=self.class_ids,
            verbose=False,
        )
        return [self._to_array(r) for r in results]

    def _batch_gpu(self, frames: list[np.ndarray]) -> list[np.ndarray]:
        from traffic_cv.cuda.preprocess import unletterbox

        x, p = self.pre(frames)
        results = self.model.predict(
            x,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            half=self.half,
            classes=self.class_ids,
            verbose=False,
        )
        h, w = frames[0].shape[:2]
        out = []
        for r in results:
            a = self._to_array(r)
            out.append(unletterbox(a, p, h, w) if len(a) else a)
        return out

    @staticmethod
    def _to_array(r) -> np.ndarray:
        b = r.boxes
        if b is None or len(b) == 0:
            return np.empty((0, 6))
        return np.concatenate(
            [b.xyxy.cpu().numpy(), b.conf.cpu().numpy()[:, None], b.cls.cpu().numpy()[:, None]],
            axis=1,
        ).astype(np.float64)
