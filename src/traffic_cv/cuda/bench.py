from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from traffic_cv.cuda.preprocess import (
    GpuPreprocessor,
    letterbox_cuda,
    letterbox_params,
    letterbox_torch,
)
from traffic_cv.export.export import to_tensor


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed(fn, frames, device, warmup: int = 10) -> tuple[list[float], torch.Tensor]:
    for f in frames[:warmup]:
        fn(f)
    sync(device)
    ms, out = [], None
    for f in frames:
        t0 = time.perf_counter()
        out = fn(f)
        sync(device)
        ms.append((time.perf_counter() - t0) * 1e3)
    return ms, out


def run(frames: list[np.ndarray], device: torch.device, size: int) -> dict:
    p = letterbox_params(*frames[0].shape[:2], size)

    def cpu_cv2(f):
        return torch.from_numpy(to_tensor(f, size)).to(device)

    pre_torch = GpuPreprocessor(size, str(device), backend="torch")
    methods = {"cv2 CPU + H2D float32": cpu_cv2, "torch ops on GPU": lambda f: pre_torch([f])[0]}
    if device.type == "cuda":
        pre_cuda = GpuPreprocessor(size, str(device), backend="cuda")
        methods["custom CUDA kernel"] = lambda f: pre_cuda([f])[0]
        pre_half = GpuPreprocessor(size, str(device), half=True, backend="cuda")
        methods["custom CUDA kernel FP16"] = lambda f: pre_half([f])[0]

    ref = [torch.from_numpy(to_tensor(f, size)) for f in frames[:20]]
    report = {"device": str(device), "frames": len(frames), "size": size, "methods": {}}
    for name, fn in methods.items():
        ms, _ = timed(fn, frames, device)
        diff = max(
            float((fn(f).float().cpu() - r).abs().max()) for f, r in zip(frames, ref, strict=False)
        )
        report["methods"][name] = {
            "ms_p50": round(float(np.median(ms)), 3),
            "ms_p95": round(float(np.percentile(ms, 95)), 3),
            "max_abs_diff_vs_cv2": round(diff, 5),
        }

    if device.type == "cuda":
        batch = torch.from_numpy(np.stack(frames[:16])).to(device)
        for name, fn in (("torch ops", letterbox_torch), ("CUDA kernel", letterbox_cuda)):
            ms, _ = timed(lambda _, fn=fn: fn(batch, p), list(range(50)), device)
            report["methods"][f"batch16 {name}, uint8 already on GPU"] = {
                "ms_p50": round(float(np.median(ms)), 3),
                "ms_per_frame": round(float(np.median(ms)) / 16, 3),
            }
        report["gpu"] = torch.cuda.get_device_name()
    return report


def table(report: dict) -> str:
    head = "| method | ms p50 | ms p95 | max diff vs cv2 |\n| --- | --- | --- | --- |\n"
    rows = []
    for name, r in report["methods"].items():
        diff = r.get("max_abs_diff_vs_cv2", "-")
        p95 = r.get("ms_p95", "-")
        p50 = (
            r["ms_p50"] if "ms_per_frame" not in r else f"{r['ms_p50']} ({r['ms_per_frame']}/frame)"
        )
        rows.append(f"| {name} | {p50} | {p95} | {diff} |")
    return head + "\n".join(rows) + "\n"


def main(argv: list[str] | None = None) -> None:
    import cv2

    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", default="data/raw/UA-DETRAC/DETRAC-Images/MVI_39031")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="reports/cuda")
    args = ap.parse_args(argv)

    files = sorted(Path(args.frames_dir).glob("*.jpg"))[: args.n]
    frames = [cv2.imread(str(f)) for f in files]
    report = run(frames, torch.device(args.device), args.size)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = report.get("gpu", args.device).replace(" ", "-").lower()
    (out / f"preprocess_{name}.json").write_text(json.dumps(report, indent=2))
    text = table(report)
    (out / f"preprocess_{name}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
