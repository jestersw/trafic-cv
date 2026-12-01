import numpy as np
import pytest

torch = pytest.importorskip("torch")

from traffic_cv.reid.data import PKSampler, class_weights  # noqa: E402
from traffic_cv.reid.metrics import (  # noqa: E402
    average_precision,
    classification_metrics,
    retrieval_metrics,
)
from traffic_cv.reid.model import ReIDExport, ReIDNet  # noqa: E402
from traffic_cv.reid.prepare import select_tracks  # noqa: E402
from traffic_cv.reid.train import batch_hard_triplet  # noqa: E402


def test_model_shapes_train_and_eval():
    net = ReIDNet(num_ids=10, widths=(8, 16, 16, 32), depths=(1, 1, 1, 1), feat_dim=32, emb_dim=16)
    x = torch.randn(4, 3, 64, 64)
    out = net.train()(x)
    assert out["id_logits"].shape == (4, 10)
    assert out["triplet_feat"].shape == (4, 16)
    out = net.eval()(x)
    assert set(out) == {"embedding", "cls_logits"}
    assert torch.allclose(out["embedding"].norm(dim=1), torch.ones(4), atol=1e-5)
    e, p = ReIDExport(net, (0.5,) * 3, (0.5,) * 3)(x * 255)
    assert e.shape == (4, 16) and torch.allclose(p.sum(1), torch.ones(4), atol=1e-5)


def test_triplet_zero_for_separated_clusters():
    feat = torch.tensor([[0.0, 0.0], [0.0, 0.1], [10.0, 10.0], [10.0, 10.1]])
    labels = torch.tensor([0, 0, 1, 1])
    assert batch_hard_triplet(feat, labels, 0.3).item() == 0.0
    assert batch_hard_triplet(feat, torch.tensor([0, 1, 0, 1]), 0.3).item() > 0


def test_pk_sampler_batches():
    labels = [0] * 5 + [1] * 2 + [2] * 6 + [3] * 1 + [4] * 3
    s = PKSampler(labels, p=2, k=3, seed=0)
    idx = list(s)
    assert len(idx) == len(s) == 2 * 2 * 3
    for b in range(0, len(idx), 6):
        labs = [labels[i] for i in idx[b : b + 6]]
        assert len(set(labs)) == 2 and all(labs.count(x) == 3 for x in set(labs))
    assert 3 not in {labels[i] for i in idx}


def test_class_weights_favour_rare():
    w = class_weights([0] * 100 + [1] * 4, 2)
    assert w[1] > w[0]


def test_retrieval_perfect_and_gap():
    rows = [{"sequence": "s", "pid": p, "frame": f} for p in (0, 1) for f in (0, 10, 100, 200)]
    emb = np.array([[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 4)
    r = retrieval_metrics(emb, rows, min_gap=50)
    assert r["queries"] == 2 and r["rank1"] == 1.0 and r["mAP"] == 1.0
    assert retrieval_metrics(emb, rows, min_gap=1000)["queries"] == 0


def test_average_precision():
    assert average_precision(np.array([1, 0, 1])) == pytest.approx((1 + 2 / 3) / 2)


def test_classification_metrics():
    m = classification_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), ["a", "b"])
    assert m["accuracy"] == 0.75
    assert m["recall"]["b"] == pytest.approx(0.6667, abs=1e-4)
    assert m["confusion"] == [[1, 0], [1, 2]]


def test_select_tracks_filters_and_caps():
    def row(tid, frame, w=40.0, trunc=0.0):
        return {
            "split": "train",
            "sequence": "S",
            "track_id": str(tid),
            "frame": str(frame),
            "width": str(w),
            "height": "40",
            "truncation": str(trunc),
        }

    rows = [row(1, f) for f in range(1, 51)] + [row(2, 1), row(2, 2, w=4.0)]
    rows += [row(3, 1, trunc=0.9), row(3, 2, trunc=0.9)]
    t = select_tracks(rows, min_side=16, max_truncation=0.5, max_per_track=10)
    assert list(t) == [("train", "S", 1)]
    frames = [int(r["frame"]) for r in t[("train", "S", 1)]]
    assert len(frames) == 10 and frames[0] == 1 and frames[-1] == 50


def test_embedder_onnx_roundtrip(tmp_path):
    pytest.importorskip("onnxruntime")
    from traffic_cv.reid.embedder import ReIDEmbedder, with_embeddings
    from traffic_cv.reid.export import export_onnx

    net = ReIDNet(num_ids=5, widths=(8, 16, 16, 32), depths=(1, 1, 1, 1), feat_dim=32, emb_dim=16)
    ckpt = {
        "state_dict": net.state_dict(),
        "model": {"widths": [8, 16, 16, 32], "depths": [1, 1, 1, 1], "feat_dim": 32, "emb_dim": 16},
        "num_ids": 5,
        "classes": ["car", "bus", "van", "others"],
        "size": 64,
    }
    torch.save(ckpt, tmp_path / "r.pt")
    info = export_onnx(tmp_path / "r.pt", tmp_path / "r.onnx")
    assert info["max_abs_diff_embedding"] < 1e-4
    frame = np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8)
    dets = np.array([[10, 10, 60, 50, 0.9, 0], [100, 80, 180, 190, 0.8, 1]], float)
    a = ReIDEmbedder(tmp_path / "r.onnx")
    b = ReIDEmbedder(tmp_path / "r.pt")
    ea, pa = a(frame, dets)
    eb, _ = b(frame, dets)
    assert ea.shape == (2, 16) and pa.shape == (2, 4)
    np.testing.assert_allclose(ea, eb, atol=1e-4)
    assert with_embeddings(dets, frame, a).shape == (2, 22)


def test_quantize_int8_keeps_tail_fp32(tmp_path):
    pytest.importorskip("onnxruntime")
    import onnx

    from traffic_cv.reid.export import export_onnx
    from traffic_cv.reid.quantize import FP32_TAIL, quantize, run, session

    torch.manual_seed(0)
    net = ReIDNet(num_ids=5, widths=(8, 16, 16, 32), depths=(1, 1, 1, 1), feat_dim=32, emb_dim=16)
    ckpt = {
        "state_dict": net.state_dict(),
        "model": {"widths": [8, 16, 16, 32], "depths": [1, 1, 1, 1], "feat_dim": 32, "emb_dim": 16},
        "num_ids": 5,
        "classes": ["car", "bus", "van", "others"],
        "size": 64,
    }
    torch.save(ckpt, tmp_path / "r.pt")
    export_onnx(tmp_path / "r.pt", tmp_path / "r.onnx")
    crops = np.random.default_rng(0).integers(0, 255, (64, 3, 64, 64), dtype=np.uint8)
    quantize(tmp_path / "r.onnx", tmp_path / "q.onnx", crops, list(FP32_TAIL), batch=16)
    g = onnx.load(str(tmp_path / "q.onnx"))
    assert any(n.op_type == "QuantizeLinear" for n in g.graph.node)
    assert {p.key for p in g.metadata_props} >= {"classes", "size"}
    e32, _ = run(session(tmp_path / "r.onnx", 1), crops)
    e8, _ = run(session(tmp_path / "q.onnx", 1), crops)
    assert e8.shape == e32.shape
    assert float((e32 * e8).sum(1).mean()) > 0.9
