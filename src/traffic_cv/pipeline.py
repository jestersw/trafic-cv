from __future__ import annotations

import json
import queue
import resource
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from traffic_cv.events import DwellZone, EventWriter, LineCounter
from traffic_cv.reid.embedder import with_embeddings
from traffic_cv.tracking import Tracker
from traffic_cv.viz import draw


@dataclass
class RunStats:
    frames: int = 0
    seconds: float = 0.0
    det_ms: list[float] = field(default_factory=list)
    reid_ms: list[float] = field(default_factory=list)
    trk_ms: list[float] = field(default_factory=list)
    frame_ms: list[float] = field(default_factory=list)

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds else 0.0

    def summary(self) -> dict:
        def pct(xs, q):
            return round(float(np.percentile(xs, q)), 2) if xs else None

        return {
            "frames": self.frames,
            "fps_end_to_end": round(self.fps, 2),
            "detector_ms_p50": pct(self.det_ms, 50),
            "detector_ms_p95": pct(self.det_ms, 95),
            "reid_ms_p50": pct(self.reid_ms, 50),
            "tracker_ms_p50": pct(self.trk_ms, 50),
            "frame_ms_p50": pct(self.frame_ms, 50),
            "frame_ms_p95": pct(self.frame_ms, 95),
            "peak_rss_mb": peak_rss_mb(),
        }


def peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(rss / 2**20 if sys.platform == "darwin" else rss / 1024, 2)


class FrameReader:
    def __init__(self, cap: cv2.VideoCapture, max_frames: int | None, depth: int = 8) -> None:
        self.cap = cap
        self.max_frames = max_frames
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        n = 0
        while not self.stop.is_set() and not (self.max_frames and n >= self.max_frames):
            ok, frame = self.cap.read()
            if not ok:
                break
            n += 1
            while not self.stop.is_set():
                try:
                    self.q.put(frame, timeout=0.1)
                    break
                except queue.Full:
                    continue
        self.q.put(None)

    def __iter__(self):
        while (frame := self.q.get()) is not None:
            yield frame

    def close(self) -> None:
        self.stop.set()
        while self.thread.is_alive():
            try:
                self.q.get_nowait()
            except queue.Empty:
                self.thread.join(timeout=0.05)


class AsyncWriter:
    def __init__(self, path: Path, fps: float, size: tuple[int, int], depth: int = 8) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while (frame := self.q.get()) is not None:
            self.writer.write(frame)

    def write(self, frame: np.ndarray) -> None:
        self.q.put(frame)

    def release(self) -> None:
        self.q.put(None)
        self.thread.join()
        self.writer.release()


def run_video(
    video: str | Path,
    detector: Callable[[np.ndarray], np.ndarray],
    tracker: Tracker,
    names: dict[int, str],
    lines: list[LineCounter],
    zones: list[DwellZone] | None = None,
    out_video: str | Path | None = None,
    events_path: str | Path | None = None,
    tracks_path: str | Path | None = None,
    show: bool = False,
    max_frames: int | None = None,
    embedder=None,
) -> dict:
    zones = zones or []
    needs_emb = getattr(tracker, "needs_embeddings", False)
    if needs_emb and embedder is None:
        raise ValueError("this tracker needs a ReID model, pass --reid")
    min_score = getattr(tracker, "min_score", 0.0)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {video}")
    vfps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    if max_frames:
        total = min(total or max_frames, max_frames)

    writer = AsyncWriter(Path(out_video), vfps, (w, h)) if out_video else None
    ev_writer = EventWriter(events_path) if events_path else None
    trk_file = None
    if tracks_path:
        Path(tracks_path).parent.mkdir(parents=True, exist_ok=True)
        trk_file = open(tracks_path, "w")

    stats = RunStats()
    recent: deque[float] = deque(maxlen=30)
    t_start = time.perf_counter()
    frame_idx = 0
    reader = FrameReader(cap, max_frames)
    try:
        with tqdm(total=total, unit="f") as bar:
            for frame in reader:
                frame_idx += 1
                t0 = time.perf_counter()
                dets = detector(frame)
                t1 = time.perf_counter()
                if needs_emb:
                    dets = dets[dets[:, 4] >= min_score]
                    dets = with_embeddings(dets, frame, embedder)
                    stats.reid_ms.append((time.perf_counter() - t1) * 1e3)
                t_trk = time.perf_counter()
                tracks = tracker.update(dets)
                t2 = time.perf_counter()
                stats.det_ms.append((t1 - t0) * 1e3)
                stats.trk_ms.append((t2 - t_trk) * 1e3)

                events = []
                for c in (*lines, *zones):
                    events += c.update(tracks, frame_idx, vfps)
                if ev_writer:
                    ev_writer.write(events)
                if trk_file:
                    for r in tracks:
                        trk_file.write(
                            f"{frame_idx},{int(r[4])},{r[0]:.2f},{r[1]:.2f},{r[2] - r[0]:.2f},"
                            f"{r[3] - r[1]:.2f},{r[5]:.3f},{int(r[6])},-1\n"
                        )

                recent.append(time.perf_counter() - t0)
                if writer or show:
                    draw(
                        frame,
                        tracks,
                        names,
                        lines,
                        zones,
                        fps=len(recent) / sum(recent),
                        frame_idx=frame_idx,
                        video_fps=vfps,
                    )
                if writer:
                    writer.write(frame)
                if show:
                    cv2.imshow("traffic-cv", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                stats.frame_ms.append((time.perf_counter() - t0) * 1e3)
                bar.update()
    finally:
        stats.frames = frame_idx
        stats.seconds = time.perf_counter() - t_start
        reader.close()
        cap.release()
        if writer:
            writer.release()
        if ev_writer:
            ev_writer.close()
        if trk_file:
            trk_file.close()
        if show:
            cv2.destroyAllWindows()

    return {
        "video": str(video),
        "counts": {ln.name: {k: dict(v) for k, v in ln.counts.items()} for ln in lines},
        "totals": {ln.name: {"in": ln.total_in, "out": ln.total_out} for ln in lines},
        "perf": stats.summary(),
    }


def save_summary(summary: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(summary, indent=2))
