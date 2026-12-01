from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

from traffic_cv.tracking.evaluate import accumulate, load_mot_sequence
from traffic_cv.viz import _blend, _label, id_color

MOT_ROOT = Path("data/processed/detrac/mot/test")
IMAGES = Path("data/raw/UA-DETRAC/DETRAC-Images")
TRACK_DIR = Path("reports/tracking")
TRACKER_NAMES = {"bytetrack": "ByteTrack", "sort": "SORT", "deepsort": "DeepSORT + ReID"}
RED = (40, 40, 230)


def load_hyp(path: Path) -> dict[int, np.ndarray]:
    raw = np.loadtxt(path, delimiter=",", ndmin=2)
    out: dict[int, np.ndarray] = {}
    for f in np.unique(raw[:, 0]).astype(int):
        r = raw[raw[:, 0] == f]
        out[f] = np.c_[r[:, 2], r[:, 3], r[:, 2] + r[:, 4], r[:, 3] + r[:, 5], r[:, 1], r[:, 6]]
    return out


def switch_events(seq, hyp) -> list[tuple[int, int]]:
    ev = accumulate(seq, hyp).mot_events
    sw = ev[ev.Type == "SWITCH"]
    return [(int(f), int(h)) for (f, _), h in zip(sw.index, sw.HId, strict=True)]


def best_window(switches: dict[str, list[tuple[int, int]]], length: int, win: int):
    best, best_score = 1, -1e9
    for start in range(1, max(length - win, 1) + 1, 10):
        n = {k: sum(start <= f < start + win for f, _ in v) for k, v in switches.items()}
        score = n["sort"] + 0.5 * n["deepsort"] - 3 * n["bytetrack"]
        if score > best_score:
            best, best_score = start, score
    return best, best_score


def write_gif(frames_dir: Path, out: Path, fps: float, width: int, colors: int = 64) -> None:
    pattern = str(frames_dir / "%05d.png")
    palette = frames_dir / "palette.png"
    vf = f"fps={fps},scale={width}:-1:flags=lanczos"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            pattern,
            "-vf",
            f"{vf},palettegen=max_colors={colors}:stats_mode=diff",
            str(palette),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            pattern,
            "-i",
            str(palette),
            "-lavfi",
            f"{vf}[x];[x][1:v]paletteuse=dither=none:diff_mode=rectangle",
            "-loop",
            "0",
            str(out),
        ],
        check=True,
    )


def header(img: np.ndarray, text: str, sub: str, alert: bool) -> None:
    _blend(img, (0, 0, img.shape[1], 30), 0.65, (0, 0, 0))
    cv2.putText(img, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    (tw, _), _ = cv2.getTextSize(sub, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    color = RED if alert else (120, 220, 120)
    cv2.putText(
        img, sub, (img.shape[1] - tw - 8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA
    )


def trackers_gif(out: Path, seq_name: str | None, win: int, step: int, panel_w: int) -> None:
    names = list(TRACKER_NAMES)
    seq_dirs = (
        [MOT_ROOT / seq_name]
        if seq_name
        else sorted(p for p in MOT_ROOT.iterdir() if (p / "seqinfo.ini").exists())
    )
    best = None
    for d in seq_dirs:
        seq = load_mot_sequence(d)
        hyps = {n: load_hyp(TRACK_DIR / n / f"{seq.name}.txt") for n in names}
        sw = {n: switch_events(seq, hyps[n]) for n in names}
        start, score = best_window(sw, seq.length, win)
        if best is None or score > best[0]:
            best = (score, seq, hyps, sw, start)
    _, seq, hyps, sw, start = best
    print(f"{seq.name}: frames {start}..{start + win - 1}")

    tmp = Path(tempfile.mkdtemp())
    scale = panel_w / 960
    flash = 20
    for k, f in enumerate(range(start, min(start + win, seq.length + 1), step)):
        frame = cv2.imread(str(seq.frame_path(f)))
        panels = []
        for n in names:
            img = cv2.resize(
                frame, (panel_w, int(round(540 * scale))), interpolation=cv2.INTER_AREA
            )
            recent = {h for g, h in sw[n] if f - flash < g <= f}
            for r in hyps[n].get(f, np.empty((0, 6))):
                x1, y1, x2, y2 = (int(v * scale) for v in r[:4])
                tid = int(r[4])
                hit = tid in recent
                color = RED if hit else id_color(tid)
                cv2.rectangle(img, (x1, y1), (x2, y2), color, 3 if hit else 1)
                _label(img, f"{tid}" + (" ID switch" if hit else ""), (x1, y1 - 1), color, 0.4)
            total = sum(start <= g <= f for g, _ in sw[n])
            header(img, TRACKER_NAMES[n], f"ID switches: {total}", total > 0)
            panels.append(img)
        sep = np.full((panels[0].shape[0], 4, 3), 255, np.uint8)
        row = np.hstack([p if i == 0 else np.hstack([sep, p]) for i, p in enumerate(panels)])
        cv2.imwrite(str(tmp / f"{k:05d}.png"), row)
    write_gif(tmp, out, 25 / step, row.shape[1])
    shutil.rmtree(tmp)


def pick_sequences() -> list[tuple[str, str]]:
    with open("data/processed/detrac/sequences.csv") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test"]
    out = []
    for weather in ("sunny", "cloudy", "rainy", "night"):
        cand = [r for r in rows if r["weather"] == weather]
        cand.sort(key=lambda r: -int(r["num_tracks"]) / int(r["num_frames"]))
        out.append((cand[0]["sequence"], weather))
    return out


def weather_gif(
    out: Path, model: str, frames: int, step: int, device: str | None, width: int
) -> None:
    import yaml

    lines = yaml.safe_load(Path("configs/counting.yaml").read_text())["lines"]
    tmp = Path(tempfile.mkdtemp())
    videos = []
    for seq, weather in pick_sequences():
        line = ",".join(str(int(v)) for v in lines[seq])
        run_dir = tmp / seq
        cmd = [
            sys.executable,
            "run.py",
            "--video",
            str(IMAGES / seq / "img%05d.jpg"),
            "--model",
            model,
            "--line",
            line,
            "--max-frames",
            str(frames),
            "--out-dir",
            str(run_dir),
        ]
        if device:
            cmd += ["--device", device]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        videos.append((cv2.VideoCapture(str(run_dir / "video.mp4")), seq, weather))
    frames_dir = tmp / "frames"
    frames_dir.mkdir()
    k = i = 0
    while True:
        tiles = []
        for cap, seq, weather in videos:
            ok, img = cap.read()
            if not ok:
                break
            img = cv2.resize(img, (480, 270), interpolation=cv2.INTER_AREA)
            _label(img, f"{weather}  {seq}", (480 - 150, 268), (255, 255, 255), 0.45)
            tiles.append(img)
        if len(tiles) < 4:
            break
        if i % step == 0:
            grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
            cv2.imwrite(str(frames_dir / f"{k:05d}.png"), grid)
            k += 1
        i += 1
    write_gif(frames_dir, out, 25 / step, width)
    shutil.rmtree(tmp)


def reid_grid(out: Path, model: str, n_queries: int, top: int, seed: int, min_gap: int) -> None:
    import onnxruntime as ort

    root = Path("data/processed/reid")
    with open(root / "index.csv") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == "test"]
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    size = sess.get_inputs()[0].shape[2] if isinstance(sess.get_inputs()[0].shape[2], int) else 128
    rng = np.random.default_rng(seed)
    by_seq: dict[str, list[dict]] = {}
    for r in rows:
        by_seq.setdefault(r["sequence"], []).append(r)
    seqs = rng.permutation(sorted(by_seq))
    tile = 112
    pad = 6
    canvas_rows = []
    for seq in seqs:
        if len(canvas_rows) == n_queries:
            break
        items = by_seq[seq]
        imgs = [cv2.imread(str(root / r["path"])) for r in items]
        batch = (
            np.stack([cv2.cvtColor(cv2.resize(im, (size, size)), cv2.COLOR_BGR2RGB) for im in imgs])
            .transpose(0, 3, 1, 2)
            .astype(np.float32)
        )
        emb = np.concatenate(
            [
                sess.run(None, {sess.get_inputs()[0].name: batch[i : i + 256]})[0]
                for i in range(0, len(batch), 256)
            ]
        )
        firsts = {}
        for i, r in enumerate(items):
            t = r["track_id"]
            if t not in firsts or int(r["frame"]) < int(items[firsts[t]]["frame"]):
                firsts[t] = i

        def gallery(q: int, items: list[dict] = items) -> list[int]:
            qr = items[q]
            return [
                i
                for i, r in enumerate(items)
                if i != q
                and not (
                    r["track_id"] == qr["track_id"]
                    and abs(int(r["frame"]) - int(qr["frame"])) < min_gap
                )
            ]

        valid = [
            q
            for q in firsts.values()
            if any(items[i]["track_id"] == items[q]["track_id"] for i in gallery(q))
        ]
        if not valid:
            continue
        q = int(rng.choice(valid))
        qr = items[q]
        keep = gallery(q)
        sims = emb[keep] @ emb[q]
        order = [keep[j] for j in np.argsort(-sims)[:top]]
        row = [
            cv2.copyMakeBorder(
                cv2.resize(imgs[q], (tile, tile)),
                pad,
                pad,
                pad,
                pad,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
        ]
        row.append(np.full((tile + 2 * pad, 24, 3), 255, np.uint8))
        for i in order:
            same = items[i]["track_id"] == qr["track_id"]
            color = (60, 180, 60) if same else RED
            row.append(
                cv2.copyMakeBorder(
                    cv2.resize(imgs[i], (tile, tile)),
                    pad,
                    pad,
                    pad,
                    pad,
                    cv2.BORDER_CONSTANT,
                    value=color,
                )
            )
        canvas_rows.append(np.hstack(row))
    gap = np.full((8, canvas_rows[0].shape[1], 3), 255, np.uint8)
    grid = np.vstack([r if i == 0 else np.vstack([gap, r]) for i, r in enumerate(canvas_rows)])
    cv2.imwrite(str(out), grid)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trackers")
    t.add_argument("--out", default="assets/trackers.gif")
    t.add_argument("--seq", default="MVI_40892")
    t.add_argument("--window", type=int, default=180)
    t.add_argument("--step", type=int, default=3)
    t.add_argument("--panel-width", type=int, default=360)
    w = sub.add_parser("weather")
    w.add_argument("--out", default="assets/weather.gif")
    w.add_argument("--model", default="models/finetune.pt")
    w.add_argument("--frames", type=int, default=150)
    w.add_argument("--step", type=int, default=3)
    w.add_argument("--device", default=None)
    w.add_argument("--width", type=int, default=640)
    r = sub.add_parser("reid")
    r.add_argument("--out", default="assets/reid.jpg")
    r.add_argument("--model", default="models/reid.onnx")
    r.add_argument("--queries", type=int, default=5)
    r.add_argument("--top", type=int, default=6)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--min-gap", type=int, default=50)
    a = ap.parse_args(argv)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    if a.cmd == "trackers":
        trackers_gif(Path(a.out), a.seq, a.window, a.step, a.panel_width)
    elif a.cmd == "weather":
        weather_gif(Path(a.out), a.model, a.frames, a.step, a.device, a.width)
    else:
        reid_grid(Path(a.out), a.model, a.queries, a.top, a.seed, a.min_gap)


if __name__ == "__main__":
    main()
