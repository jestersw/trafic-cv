from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

FIELDS = ["path", "split", "sequence", "track_id", "pid", "class_id", "frame"]


def crop_box(
    img: np.ndarray, cx: float, cy: float, w: float, h: float, size: int, pad: float
) -> np.ndarray:
    import cv2

    ih, iw = img.shape[:2]
    w, h = w * (1 + 2 * pad), h * (1 + 2 * pad)
    x1, y1 = int(max(cx - w / 2, 0)), int(max(cy - h / 2, 0))
    x2, y2 = int(min(cx + w / 2, iw)), int(min(cy + h / 2, ih))
    return cv2.resize(img[y1:y2, x1:x2], (size, size), interpolation=cv2.INTER_AREA)


def select_tracks(
    rows: list[dict], min_side: float, max_truncation: float, max_per_track: int
) -> dict[tuple[str, str, int], list[dict]]:
    tracks: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
    for r in rows:
        if (float(r["width"]) * float(r["height"])) ** 0.5 < min_side:
            continue
        if float(r["truncation"]) >= max_truncation:
            continue
        tracks[(r["split"], r["sequence"], int(r["track_id"]))].append(r)
    out = {}
    for key, rs in tracks.items():
        if len(rs) < 2:
            continue
        rs.sort(key=lambda r: int(r["frame"]))
        idx = np.unique(np.linspace(0, len(rs) - 1, min(len(rs), max_per_track)).round())
        out[key] = [rs[int(i)] for i in idx]
    return out


def _crop_sequence(job: tuple[Path, Path, str, str, list[dict], int, float]) -> list[dict]:
    import cv2

    images, out, split, seq, rows, size, pad = job
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_frame[int(r["frame"])].append(r)
    dst = out / split
    dst.mkdir(parents=True, exist_ok=True)
    index = []
    for frame, rs in sorted(by_frame.items()):
        img = cv2.imread(str(images / split / f"{seq}_img{frame:05d}.jpg"))
        if img is None:
            raise FileNotFoundError(f"{seq} frame {frame}")
        for r in rs:
            tid = int(r["track_id"])
            crop = crop_box(
                img,
                float(r["cx"]),
                float(r["cy"]),
                float(r["width"]),
                float(r["height"]),
                size,
                pad,
            )
            name = f"{seq}_{tid:04d}_{frame:05d}.jpg"
            cv2.imwrite(str(dst / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            index.append(
                {
                    "path": f"{split}/{name}",
                    "split": split,
                    "sequence": seq,
                    "track_id": tid,
                    "class_id": int(r["class_id"]),
                    "frame": frame,
                }
            )
    return index


def build(
    data_root: Path,
    out: Path,
    size: int,
    pad: float,
    min_side: float,
    max_truncation: float,
    max_per_track: int,
    workers: int,
) -> dict:
    with open(data_root / "boxes.csv") as f:
        rows = list(csv.DictReader(f))
    tracks = select_tracks(rows, min_side, max_truncation, max_per_track)
    by_seq: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for (split, seq, _), rs in tracks.items():
        by_seq[(split, seq)] += rs

    out.mkdir(parents=True, exist_ok=True)
    jobs = [
        (data_root / "images", out, split, seq, rs, size, pad)
        for (split, seq), rs in sorted(by_seq.items())
    ]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        index = [r for part in ex.map(_crop_sequence, jobs) for r in part]

    pids: dict[tuple[str, int], int] = {}
    for r in sorted(index, key=lambda r: (r["sequence"], r["track_id"])):
        r["pid"] = pids.setdefault((r["sequence"], r["track_id"]), len(pids))
    index.sort(key=lambda r: r["path"])
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(index)

    stats = {
        split: {
            "crops": sum(r["split"] == split for r in index),
            "identities": len({r["pid"] for r in index if r["split"] == split}),
        }
        for split in ("train", "val", "test")
    }
    meta = {
        "size": size,
        "pad": pad,
        "min_side": min_side,
        "max_truncation": max_truncation,
        "max_per_track": max_per_track,
        "splits": stats,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv: list[str] | None = None) -> None:
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/reid.yaml")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())["crops"]
    meta = build(
        Path(cfg["data_root"]),
        Path(cfg["out"]),
        cfg["size"],
        cfg["pad"],
        cfg["min_side"],
        cfg["max_truncation"],
        cfg["max_per_track"],
        args.workers,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
