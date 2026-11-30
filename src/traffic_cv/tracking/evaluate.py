from __future__ import annotations

import argparse
import configparser
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from traffic_cv.tracking import build_tracker
from traffic_cv.tracking.base import iou_matrix

METRICS = [
    "mota",
    "idf1",
    "motp",
    "precision",
    "recall",
    "num_switches",
    "num_false_positives",
    "num_misses",
    "mostly_tracked",
    "mostly_lost",
    "num_unique_objects",
    "num_frames",
]


@dataclass
class MotSequence:
    name: str
    im_dir: Path
    length: int
    gt: dict[int, np.ndarray] = field(default_factory=dict)
    ignored: np.ndarray = field(default_factory=lambda: np.empty((0, 4)))

    def frame_path(self, frame: int) -> Path:
        return self.im_dir / f"img{frame:05d}.jpg"


def load_mot_sequence(seq_dir: Path, repo_root: Path = Path(".")) -> MotSequence:
    ini = configparser.ConfigParser()
    ini.read(seq_dir / "seqinfo.ini")
    s = ini["Sequence"]
    im_dir = Path(s["imDir"])
    if not im_dir.is_absolute():
        im_dir = repo_root / im_dir
    seq = MotSequence(s["name"], im_dir, int(s["seqLength"]))

    ign = seq_dir / "ignored_regions.json"
    if ign.exists():
        seq.ignored = np.asarray(json.loads(ign.read_text()), dtype=float).reshape(-1, 4)

    gt_path = seq_dir / "gt" / "gt.txt"
    raw = (
        np.loadtxt(gt_path, delimiter=",", ndmin=2) if gt_path.stat().st_size else np.empty((0, 9))
    )
    raw = raw[np.argsort(raw[:, 0], kind="stable")]
    xyxy = np.c_[raw[:, 2:4], raw[:, 2:4] + raw[:, 4:6]]
    raw = raw[~_covered_by_ignored(xyxy, seq.ignored)]
    frames, starts = np.unique(raw[:, 0].astype(int), return_index=True)
    for frame, part in zip(frames, np.split(raw[:, 1:], starts[1:]), strict=True):
        seq.gt[int(frame)] = part
    return seq


def _covered_by_ignored(xyxy: np.ndarray, ignored: np.ndarray, thr: float = 0.5) -> np.ndarray:
    if len(xyxy) == 0 or len(ignored) == 0:
        return np.zeros(len(xyxy), bool)
    a, r = xyxy[:, None, :], ignored[None, :, :]
    iw = np.clip(np.minimum(a[..., 2], r[..., 2]) - np.maximum(a[..., 0], r[..., 0]), 0, None)
    ih = np.clip(np.minimum(a[..., 3], r[..., 3]) - np.maximum(a[..., 1], r[..., 1]), 0, None)
    area = np.maximum((a[..., 2] - a[..., 0]) * (a[..., 3] - a[..., 1]), 1e-9)
    return ((iw * ih) / area >= thr).any(axis=1)


def split_frames(flat: np.ndarray, length: int) -> list[np.ndarray]:
    flat = flat[np.argsort(flat[:, 0], kind="stable")]
    bounds = np.searchsorted(flat[:, 0], np.arange(1, length + 2))
    return [flat[bounds[i] : bounds[i + 1], 1:] for i in range(length)]


def flatten_frames(per_frame: list[np.ndarray]) -> np.ndarray:
    parts = [np.c_[np.full(len(d), i), d] for i, d in enumerate(per_frame, start=1) if len(d)]
    width = 1 + (per_frame[0].shape[1] if per_frame else 6)
    return np.concatenate(parts) if parts else np.empty((0, width))


def read_frames(paths: list[Path], workers: int = 8):
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    with ThreadPoolExecutor(workers) as ex:
        yield from ex.map(lambda p: cv2.imread(str(p)), paths)


def detect_sequence(
    detector: Callable[[np.ndarray], np.ndarray] | None,
    seq: MotSequence,
    cache: Path | None = None,
    batch: int = 16,
) -> list[np.ndarray]:
    flat_file = cache / f"{seq.name}.npy" if cache else None
    if flat_file and flat_file.exists():
        return split_frames(np.load(flat_file), seq.length)
    legacy = cache / f"{seq.name}.npz" if cache else None
    if legacy and legacy.exists():
        z = np.load(legacy)
        dets = [z[f"f{i}"].reshape(-1, 6) for i in range(1, seq.length + 1)]
        np.save(flat_file, flatten_frames(dets))
        return dets
    if detector is None:
        raise FileNotFoundError(f"no cached detections for {seq.name} in {cache}")

    from tqdm import tqdm

    paths = [seq.frame_path(f) for f in range(1, seq.length + 1)]
    call_batch = getattr(detector, "batch", None)
    dets: list[np.ndarray] = []
    buf: list[np.ndarray] = []
    bar = tqdm(total=seq.length, desc=f"detect {seq.name}", leave=False)
    for path, img in zip(paths, read_frames(paths), strict=True):
        if img is None:
            raise FileNotFoundError(path)
        buf.append(img)
        if len(buf) == batch or len(dets) + len(buf) == seq.length:
            out = call_batch(buf) if call_batch else [detector(im) for im in buf]
            dets += [np.asarray(d, dtype=np.float64).reshape(-1, 6) for d in out]
            bar.update(len(buf))
            buf = []
    bar.close()
    if flat_file:
        flat_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(flat_file, flatten_frames(dets))
    return dets


EMB_MIN_SCORE = 0.3


def embed_sequence(
    embedder, seq: MotSequence, dets: list[np.ndarray], cache: Path | None = None
) -> list[np.ndarray]:
    cache_file = cache / f"{seq.name}.npy" if cache else None
    if cache_file and cache_file.exists():
        flat = np.load(cache_file).astype(np.float32)
        if len(flat) != sum(len(d) for d in dets):
            raise ValueError(f"stale embedding cache {cache_file}, delete it")
        return np.split(flat, np.cumsum([len(d) for d in dets])[:-1])
    if embedder is None:
        raise FileNotFoundError(f"no cached embeddings for {seq.name} in {cache}")

    from tqdm import tqdm

    paths = [seq.frame_path(f) for f in range(1, seq.length + 1)]
    embs: list[np.ndarray] = []
    dim = None
    for d, img in tqdm(
        zip(dets, read_frames(paths), strict=True),
        total=seq.length,
        desc=f"embed {seq.name}",
        leave=False,
    ):
        keep = d[:, 4] >= EMB_MIN_SCORE
        e, _ = embedder(img, d[keep])
        dim = dim or (e.shape[1] if e.size else None)
        full = np.zeros((len(d), dim or 1), np.float32)
        if keep.any():
            full[keep] = e
        embs.append(full)
    dim = dim or 1
    embs = [e if e.shape[1] == dim else np.zeros((len(e), dim), np.float32) for e in embs]
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_file, np.concatenate(embs).astype(np.float16))
    return embs


def run_tracker(tracker, dets: list[np.ndarray]) -> tuple[dict[int, np.ndarray], float]:
    tracker.reset()
    out: dict[int, np.ndarray] = {}
    t0 = time.perf_counter()
    for i, d in enumerate(dets, start=1):
        out[i] = tracker.update(d)
    ms = (time.perf_counter() - t0) * 1e3 / max(len(dets), 1)
    return out, ms


def accumulate(seq: MotSequence, hyp: dict[int, np.ndarray]):
    import motmetrics as mm

    acc = mm.MOTAccumulator(auto_id=False)
    empty_g, empty_h = np.empty((0, 8)), np.empty((0, 7))
    for frame in range(1, seq.length + 1):
        g = seq.gt.get(frame, empty_g)
        h = hyp.get(frame, empty_h)
        if len(h):
            h = h[~_covered_by_ignored(h[:, :4], seq.ignored)]
        g_xyxy = np.c_[g[:, 1:3], g[:, 1:3] + g[:, 3:5]] if len(g) else np.empty((0, 4))
        dist = match_distances(g_xyxy, h[:, :4] if len(h) else np.empty((0, 4)))
        acc.update(g[:, 0].astype(int).tolist(), h[:, 4].astype(int).tolist(), dist, frameid=frame)
    return acc


def match_distances(gt_xyxy: np.ndarray, hyp_xyxy: np.ndarray, min_iou: float = 0.5) -> np.ndarray:
    dist = 1.0 - iou_matrix(gt_xyxy, hyp_xyxy)
    dist[dist > 1.0 - min_iou] = np.nan
    return dist


def write_mot(path: Path, hyp: dict[int, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for frame, rows in sorted(hyp.items()):
            for r in rows:
                f.write(
                    f"{frame},{int(r[4])},{r[0]:.2f},{r[1]:.2f},{r[2] - r[0]:.2f},"
                    f"{r[3] - r[1]:.2f},{r[5]:.3f},-1,-1,-1\n"
                )


def tracker_inputs(name: str, dets: list[np.ndarray], embs: list[np.ndarray] | None):
    from traffic_cv.tracking import TRACKERS

    if getattr(TRACKERS[name], "needs_embeddings", False):
        if embs is None:
            raise ValueError(f"{name} needs ReID embeddings, pass --reid")
        return [np.c_[d, e] for d, e in zip(dets, embs, strict=True)]
    return dets


def evaluate(
    seqs: list[MotSequence],
    dets: dict[str, list[np.ndarray]],
    trackers: list[str],
    out: Path | None = None,
    embs: dict[str, list[np.ndarray]] | None = None,
) -> dict:
    import motmetrics as mm

    mh = mm.metrics.create()
    report: dict = {}
    for name in trackers:
        accs, ms = [], []
        for seq in seqs:
            inputs = tracker_inputs(name, dets[seq.name], embs.get(seq.name) if embs else None)
            hyp, t_ms = run_tracker(build_tracker(name), inputs)
            accs.append(accumulate(seq, hyp))
            ms.append(t_ms)
            if out:
                write_mot(out / name / f"{seq.name}.txt", hyp)
        summary = mh.compute_many(
            accs, metrics=METRICS, names=[s.name for s in seqs], generate_overall=True
        )
        report[name] = {
            "overall": {k: _num(v) for k, v in summary.loc["OVERALL"].items()},
            "per_sequence": {
                s: {k: _num(v) for k, v in summary.loc[s].items()}
                for s in summary.index
                if s != "OVERALL"
            },
            "tracker_ms_per_frame": round(float(np.mean(ms)), 3),
        }
    return report


def _num(v) -> float | int:
    v = float(v)
    return int(v) if v.is_integer() else round(v, 4)


def compare_table(report: dict) -> str:
    cols = [
        ("MOTA", "mota", "{:.3f}"),
        ("IDF1", "idf1", "{:.3f}"),
        ("MOTP (1-IoU)", "motp", "{:.3f}"),
        ("ID sw.", "num_switches", "{}"),
        ("FP", "num_false_positives", "{}"),
        ("FN", "num_misses", "{}"),
        ("MT", "mostly_tracked", "{}"),
        ("ML", "mostly_lost", "{}"),
    ]
    head = ["tracker", *[c[0] for c in cols], "ms/frame"]
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for name, r in report.items():
        o = r["overall"]
        lines.append(
            "| "
            + " | ".join(
                [name, *[f.format(o[k]) for _, k, f in cols], f"{r['tracker_ms_per_frame']:.2f}"]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def load_embeddings(reid, device, seqs, dets, det_cache: Path) -> dict | None:
    if not reid:
        return None
    emb_cache = det_cache.parent / f"{det_cache.name}_emb_{Path(reid).stem}"
    embedder = None
    if not all((emb_cache / f"{s.name}.npy").exists() for s in seqs):
        from traffic_cv.reid.embedder import ReIDEmbedder

        embedder = ReIDEmbedder(reid, device=device)
    return {s.name: embed_sequence(embedder, s, dets[s.name], emb_cache) for s in seqs}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mot-root", default="data/processed/detrac/mot/test")
    ap.add_argument("--trackers", nargs="+", default=["bytetrack", "sort"])
    ap.add_argument("--conf", type=float, default=0.1)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default=None)
    ap.add_argument(
        "--dets-cache", default=None, help="default: outputs/dets/<weights-stem>/<mot-root-name>"
    )
    ap.add_argument("--max-seqs", type=int, default=None, help="quick runs on a subset")
    ap.add_argument("--reid", default=None, help="ReID weights (.onnx/.pt) for deepsort")
    ap.add_argument("--reid-device", default="cpu")
    ap.add_argument("--out", default="reports/tracking")
    args = ap.parse_args(argv)

    mot_root = Path(args.mot_root)
    seq_dirs = sorted(p for p in mot_root.iterdir() if (p / "seqinfo.ini").exists())
    if args.max_seqs:
        seq_dirs = seq_dirs[: args.max_seqs]
    if not seq_dirs:
        raise SystemExit(f"no MOT sequences under {mot_root}")
    seqs = [load_mot_sequence(d) for d in seq_dirs]

    cache = Path(args.dets_cache or Path("outputs/dets") / Path(args.weights).stem / mot_root.name)
    detector = None
    if not all(
        (cache / f"{s.name}.npy").exists() or (cache / f"{s.name}.npz").exists() for s in seqs
    ):
        from traffic_cv.detection.detector import Detector

        detector = Detector(args.weights, conf=args.conf, imgsz=args.imgsz, device=args.device)
    dets = {s.name: detect_sequence(detector, s, cache) for s in seqs}
    embs = load_embeddings(args.reid, args.reid_device, seqs, dets, cache)

    out = Path(args.out)
    report = evaluate(seqs, dets, args.trackers, out, embs)
    report["_meta"] = {
        "weights": args.weights,
        "mot_root": str(mot_root),
        "sequences": len(seqs),
        "detector_conf": args.conf,
        "reid": args.reid,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    table = compare_table({k: v for k, v in report.items() if not k.startswith("_")})
    (out / "compare.md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
