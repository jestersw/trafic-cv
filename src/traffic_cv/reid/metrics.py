from __future__ import annotations

from collections import defaultdict

import numpy as np


def average_precision(match: np.ndarray) -> float:
    hits = np.cumsum(match)
    ranks = np.flatnonzero(match) + 1
    return float(np.mean(hits[match.astype(bool)] / ranks)) if len(ranks) else 0.0


def retrieval_metrics(emb: np.ndarray, rows: list[dict], min_gap: int = 50) -> dict:
    by_seq: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_seq[r["sequence"]].append(i)
    pid = np.array([r["pid"] for r in rows])
    frame = np.array([r["frame"] for r in rows])

    r1, r5, aps = [], [], []
    for idx in by_seq.values():
        idx = np.asarray(idx)
        first: dict[int, int] = {}
        for i in idx[np.argsort(frame[idx], kind="stable")]:
            first.setdefault(int(pid[i]), int(i))
        for q in first.values():
            keep = (pid[idx] != pid[q]) | (np.abs(frame[idx] - frame[q]) >= min_gap)
            g = idx[keep]
            match = pid[g] == pid[q]
            if not match.any():
                continue
            order = np.argsort(-(emb[g] @ emb[q]), kind="stable")
            m = match[order]
            r1.append(m[0])
            r5.append(m[:5].any())
            aps.append(average_precision(m))
    return {
        "queries": len(aps),
        "rank1": round(float(np.mean(r1)), 4) if aps else 0.0,
        "rank5": round(float(np.mean(r5)), 4) if aps else 0.0,
        "mAP": round(float(np.mean(aps)), 4) if aps else 0.0,
    }


def classification_metrics(pred: np.ndarray, target: np.ndarray, names: list[str]) -> dict:
    n = len(names)
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (target, pred), 1)
    recall = cm.diagonal() / np.maximum(cm.sum(axis=1), 1)
    precision = cm.diagonal() / np.maximum(cm.sum(axis=0), 1)
    return {
        "accuracy": round(float(cm.diagonal().sum() / max(cm.sum(), 1)), 4),
        "balanced_accuracy": round(float(recall.mean()), 4),
        "recall": {c: round(float(v), 4) for c, v in zip(names, recall, strict=True)},
        "precision": {c: round(float(v), 4) for c, v in zip(names, precision, strict=True)},
        "confusion": cm.tolist(),
    }
