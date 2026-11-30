from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from traffic_cv.tracking.evaluate import (
    MotSequence,
    _covered_by_ignored,
    compare_table,
    detect_sequence,
    embed_sequence,
    evaluate,
    load_mot_sequence,
)


def _make_seq(tmp_path: Path, n_frames=60, occlude=range(25, 31)) -> tuple[MotSequence, list]:
    d = tmp_path / "MVI_TEST"
    (d / "gt").mkdir(parents=True)
    rows, dets = [], []
    rng = np.random.default_rng(0)
    for f in range(1, n_frames + 1):
        boxes = [(1, 50 + 6 * f, 200, 60, 40), (2, 700 - 6 * f, 350, 80, 50)]
        fd = []
        for tid, x, y, w, h in boxes:
            rows.append(f"{f},{tid},{x},{y},{w},{h},1,0,1")
            if tid == 1 and f in occlude:
                continue
            jx, jy = rng.normal(0, 1.0, 2)
            fd.append([x + jx, y + jy, x + w + jx, y + h + jy, 0.9, 0])
        dets.append(np.array(fd).reshape(-1, 6))
    (d / "gt" / "gt.txt").write_text("\n".join(rows) + "\n")
    (d / "seqinfo.ini").write_text(
        f"[Sequence]\nname=MVI_TEST\nimDir={tmp_path}/imgs\nframeRate=25\n"
        f"seqLength={n_frames}\nimWidth=960\nimHeight=540\nimExt=.jpg\n"
    )
    (d / "ignored_regions.json").write_text(json.dumps([[900, 0, 960, 50]]))
    return load_mot_sequence(d), dets


def test_load_mot_sequence(tmp_path):
    seq, _ = _make_seq(tmp_path)
    assert seq.length == 60
    assert seq.gt[1].shape == (2, 8)
    assert seq.ignored.shape == (1, 4)


def test_covered_by_ignored():
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [50, 50, 60, 60]], float)
    reg = np.array([[0, 0, 10, 10]], float)
    assert _covered_by_ignored(boxes, reg).tolist() == [True, True, False]


def test_bytetrack_beats_sort_through_occlusion(tmp_path):
    seq, dets = _make_seq(tmp_path)
    report = evaluate([seq], {seq.name: dets}, ["bytetrack", "sort"], out=tmp_path / "res")

    bt, so = report["bytetrack"]["overall"], report["sort"]["overall"]
    assert bt["mota"] > 0.85
    assert bt["idf1"] > 0.9
    assert bt["num_switches"] == 0
    assert so["idf1"] < bt["idf1"]
    assert (tmp_path / "res" / "bytetrack" / "MVI_TEST.txt").exists()

    table = compare_table(report)
    assert "| bytetrack |" in table and "| sort |" in table


def test_detect_sequence_uses_cache(tmp_path):
    seq, dets = _make_seq(tmp_path, n_frames=3)
    cache = tmp_path / "cache"
    cache.mkdir()
    np.savez_compressed(cache / "MVI_TEST.npz", **{f"f{i + 1}": d for i, d in enumerate(dets)})

    def boom(_):
        raise AssertionError("detector must not run when cache exists")

    loaded = detect_sequence(boom, seq, cache)
    assert len(loaded) == 3
    np.testing.assert_allclose(loaded[0], dets[0])


@pytest.mark.parametrize("missing_frame", [True])
def test_detect_sequence_missing_image_raises(tmp_path, missing_frame):
    seq, _ = _make_seq(tmp_path, n_frames=2)
    with pytest.raises(FileNotFoundError):
        detect_sequence(lambda img: np.empty((0, 6)), seq, None)


def test_match_distances_threshold():
    from traffic_cv.tracking.evaluate import match_distances

    gt = np.array([[0, 0, 10, 10]], float)
    hyp = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]], float)
    d = match_distances(gt, hyp)
    assert d[0, 0] == 0.0
    assert np.isnan(d[0, 1]) and np.isnan(d[0, 2])
    assert match_distances(np.empty((0, 4)), hyp).shape == (0, 3)


def test_embedding_cache_roundtrip_long_sequence(tmp_path):
    n = 2600
    rng = np.random.default_rng(0)
    dets = [rng.random((int(rng.integers(0, 4)), 6)).astype(np.float32) for _ in range(n)]
    embs = [rng.random((len(d), 8)).astype(np.float32) for d in dets]
    np.save(tmp_path / "s.npy", np.concatenate(embs).astype(np.float16))
    seq = MotSequence("s", im_dir=None, length=n)
    out = embed_sequence(None, seq, dets, tmp_path)
    assert len(out) == n
    for e, ref in zip(out, embs, strict=True):
        assert e.shape == ref.shape
        np.testing.assert_allclose(e, ref, atol=1e-3)
