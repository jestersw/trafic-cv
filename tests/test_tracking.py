from __future__ import annotations

import numpy as np
import pytest

from traffic_cv.tracking import SORT, ByteTrack, build_tracker
from traffic_cv.tracking.base import iou_matrix


def det(x, y, w=60, h=40, score=0.9, cls=0):
    return [x, y, x + w, y + h, score, cls]


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], float)
    np.testing.assert_allclose(iou_matrix(a, b), [[1.0, 50 / 150, 0.0]])


@pytest.mark.parametrize("tracker", [SORT(min_hits=1), ByteTrack()])
def test_two_objects_keep_ids(tracker):
    ids_a, ids_b = set(), set()
    for f in range(30):
        dets = np.array([det(50 + 8 * f, 100), det(600 - 8 * f, 300, cls=1)])
        out = tracker.update(dets)
        for r in out:
            (ids_a if r[6] == 0 else ids_b).add(int(r[4]))
    assert len(ids_a) == 1 and len(ids_b) == 1
    assert ids_a != ids_b


def test_bytetrack_survives_occlusion_sort_does_not():
    def run(tracker):
        ids = set()
        for f in range(40):
            missing = 15 <= f < 20
            dets = np.empty((0, 6)) if missing else np.array([det(50 + 6 * f, 200)])
            for r in tracker.update(dets):
                ids.add(int(r[4]))
        return ids

    assert len(run(ByteTrack(track_buffer=30))) == 1
    assert len(run(SORT(max_age=1, min_hits=1))) == 2


def test_bytetrack_uses_low_score_boxes():
    bt = ByteTrack()
    ids = set()
    for f in range(20):
        score = 0.2 if 8 <= f < 12 else 0.9
        out = bt.update(np.array([det(50 + 6 * f, 200, score=score)]))
        assert len(out) == 1 or f == 0
        ids |= {int(r[4]) for r in out}
    assert ids == {1}


def test_class_majority_vote():
    bt = ByteTrack()
    for f in range(10):
        cls = 2 if f == 5 else 0
        out = bt.update(np.array([det(50 + 5 * f, 200, cls=cls)]))
    assert int(out[0, 6]) == 0


def test_empty_input_and_reset():
    for name in ("sort", "bytetrack"):
        t = build_tracker(name)
        assert t.update(np.empty((0, 6))).shape == (0, 7)
        t.update(np.array([det(0, 0)]))
        t.update(np.array([det(2, 0)]))
        t.reset()
        out = t.update(np.array([det(0, 0)]))
        assert all(int(r[4]) == 1 for r in out)


def test_unknown_tracker():
    with pytest.raises(ValueError):
        build_tracker("strongsort")


def _emb_dets(rows, embs):
    return np.c_[np.array(rows, float), np.array(embs, float)]


def test_kalman_xyah_roundtrip_and_gate():
    from traffic_cv.tracking.kalman import KalmanXYAH

    b = np.array([100.0, 50.0, 160.0, 90.0])
    kf = KalmanXYAH(b)
    np.testing.assert_allclose(kf.box, b)
    for t in range(1, 15):
        kf.predict()
        kf.update(b + [5 * t, 0, 5 * t, 0])
    kf.predict()
    assert abs(kf.box[0] - (100 + 75)) < 3
    near, far = kf.box[None], (kf.box + [300, 0, 300, 0])[None]
    assert kf.gating_distance(near)[0] < 1.0 < kf.gating_distance(far)[0]


def test_deepsort_reidentifies_after_occlusion():
    from traffic_cv.tracking import DeepSORT

    tr = DeepSORT(n_init=2, max_age=30)
    ea, eb = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    ids_a, ids_b = set(), set()
    for f in range(40):
        rows, embs = [], []
        if not 15 <= f < 22:
            rows.append(det(50 + 4 * f, 100))
            embs.append(ea)
        rows.append(det(600 - 4 * f, 300, cls=1))
        embs.append(eb)
        for r in tr.update(_emb_dets(rows, embs)):
            (ids_a if r[6] == 0 else ids_b).add(int(r[4]))
    assert len(ids_a) == 1 and len(ids_b) == 1 and ids_a != ids_b


def test_deepsort_appearance_prevents_swap():
    from traffic_cv.tracking import DeepSORT

    tr = DeepSORT(n_init=1)
    ea, eb = [1.0, 0.0], [0.0, 1.0]
    tr.update(_emb_dets([det(100, 100), det(400, 100, cls=1)], [ea, eb]))
    out = tr.update(_emb_dets([det(104, 100), det(404, 100, cls=1)], [ea, eb]))
    first = {int(r[6]): int(r[4]) for r in out}
    out = tr.update(_emb_dets([det(108, 100, cls=1), det(408, 100)], [eb, ea]))
    assert len(out) == 0 or {int(r[4]) for r in out} <= set(first.values())


def test_deepsort_requires_embeddings():
    from traffic_cv.tracking import DeepSORT

    with pytest.raises(ValueError):
        DeepSORT().update(np.array([det(0, 0)]))


def test_deepsort_rust_matches_python():
    traffic_rs = pytest.importorskip("traffic_rs")
    if not hasattr(traffic_rs, "DeepSORT"):
        pytest.skip("traffic_rs built without DeepSORT")
    from traffic_cv.tracking import DeepSORT

    rng = np.random.default_rng(0)
    centers = rng.uniform([50, 50], [850, 450], size=(12, 2))
    vel = rng.normal(0, 4, size=(12, 2))
    emb = rng.normal(size=(12, 16))
    py, rs = DeepSORT(n_init=2), traffic_rs.DeepSORT(n_init=2)
    for _ in range(60):
        centers += vel
        alive = rng.random(12) > 0.15
        rows = []
        for i in np.flatnonzero(alive):
            x, y = centers[i]
            box = [x, y, x + 50, y + 35, rng.uniform(0.3, 1.0), i % 4]
            rows.append(box + list(emb[i] + rng.normal(0, 0.05, 16)))
        dets = np.array(rows).reshape(-1, 22)
        a, b = py.update(dets), rs.update(dets)
        assert a.shape == b.shape
        np.testing.assert_allclose(a, b, atol=1e-6)
