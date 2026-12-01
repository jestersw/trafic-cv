from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from traffic_cv.reid.data import read_index
from traffic_cv.reid.metrics import classification_metrics, retrieval_metrics

FP32_TAIL = (
    "/net/head",
    "/net/pool",
    "/net/embed",
    "/net/bnneck",
    "/net/cls_head",
    "/net/ReduceL2",
    "/net/Div",
    "/net/Clip",
)


def load_crops(root: Path, rows: list[dict], size: int) -> np.ndarray:
    out = np.empty((len(rows), 3, size, size), dtype=np.uint8)
    for i, r in enumerate(rows):
        img = cv2.imread(str(root / r["path"]))
        if img.shape[:2] != (size, size):
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)
        out[i] = img[:, :, ::-1].transpose(2, 0, 1)
    return out


class CropReader:
    def __init__(self, crops: np.ndarray, input_name: str, batch: int) -> None:
        self.batches = [crops[i : i + batch] for i in range(0, len(crops), batch)]
        self.input_name = input_name
        self.i = 0

    def get_next(self) -> dict | None:
        if self.i >= len(self.batches):
            return None
        self.i += 1
        return {self.input_name: self.batches[self.i - 1].astype(np.float32)}

    def rewind(self) -> None:
        self.i = 0


def session(path: Path, threads: int):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def quantize(
    fp32: Path,
    out: Path,
    calib: np.ndarray,
    exclude: list[str],
    method: str = "minmax",
    batch: int = 32,
) -> Path:
    import onnx
    from onnxruntime.quantization import (
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prep = out.with_name(out.stem + "_prep.onnx")
    quant_pre_process(str(fp32), str(prep), skip_symbolic_shape=True)
    input_name = onnx.load(str(prep)).graph.input[0].name
    nodes = [n.name for n in onnx.load(str(prep)).graph.node]
    skip = [n for n in nodes if any(n.startswith(p) for p in exclude)]
    quantize_static(
        str(prep),
        str(out),
        CropReader(calib, input_name, batch),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        calibrate_method={
            "minmax": CalibrationMethod.MinMax,
            "entropy": CalibrationMethod.Entropy,
            "percentile": CalibrationMethod.Percentile,
        }[method],
        extra_options={"CalibPercentile": 99.99},
        nodes_to_exclude=skip,
    )
    prep.unlink(missing_ok=True)
    m, src = onnx.load(str(out)), onnx.load(str(fp32))
    del m.metadata_props[:]
    m.metadata_props.extend(src.metadata_props)
    onnx.save(m, str(out))
    return out


def run(sess, crops: np.ndarray, batch: int = 256) -> tuple[np.ndarray, np.ndarray]:
    name = sess.get_inputs()[0].name
    embs, probs = [], []
    for i in range(0, len(crops), batch):
        e, p = sess.run(None, {name: crops[i : i + batch].astype(np.float32)})
        embs.append(e)
        probs.append(p)
    return np.concatenate(embs), np.concatenate(probs)


def latency(sess, crops: np.ndarray, batch: int, reps: int = 200) -> float:
    name = sess.get_inputs()[0].name
    x = crops[:batch].astype(np.float32)
    for _ in range(20):
        sess.run(None, {name: x})
    ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        sess.run(None, {name: x})
        ms.append((time.perf_counter() - t0) * 1e3)
    return round(float(np.median(ms)), 3)


def evaluate(path: Path, crops, rows, names, min_gap: int, threads: int) -> tuple[dict, np.ndarray]:
    sess = session(path, threads)
    emb, prob = run(sess, crops)
    target = np.array([r["class_id"] for r in rows])
    report = {
        "size_mb": round(path.stat().st_size / 2**20, 2),
        "ms_batch6": latency(sess, crops, 6),
        "ms_batch64": latency(sess, crops, 64, reps=50),
        "retrieval": retrieval_metrics(emb, rows, min_gap),
        "classification": classification_metrics(prob.argmax(1), target, names),
    }
    return report, emb


def table(report: dict) -> str:
    head = (
        "| model | MB | ms, 6 crops | ms, 64 crops | rank-1 | rank-5 | mAP | cls acc | bal. acc |\n"
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"
    )
    rows = []
    for name in ("fp32", "int8"):
        r = report[name]
        rt, cl = r["retrieval"], r["classification"]
        rows.append(
            f"| {name} | {r['size_mb']} | {r['ms_batch6']} | {r['ms_batch64']} | {rt['rank1']} "
            f"| {rt['rank5']} | {rt['mAP']} | {cl['accuracy']} | {cl['balanced_accuracy']} |"
        )
    tail = (
        f"\nembedding cosine FP32 vs INT8: mean {report['cosine_mean']}, "
        f"min {report['cosine_min']}; class agreement {report['class_agreement']}\n"
    )
    return head + "\n".join(rows) + "\n" + tail


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="models/reid.onnx")
    ap.add_argument("--out", default="models/reid_int8.onnx")
    ap.add_argument("--data", default="data/processed/reid")
    ap.add_argument("--calib", type=int, default=512)
    ap.add_argument("--exclude", nargs="*", default=list(FP32_TAIL))
    ap.add_argument("--method", default="minmax", choices=["minmax", "entropy", "percentile"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--min-gap", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reports", default="reports/reid")
    args = ap.parse_args(argv)

    import onnx

    root = Path(args.data)
    meta = {p.key: p.value for p in onnx.load(args.onnx).metadata_props}
    size, names = int(meta.get("size", 128)), json.loads(meta.get("classes", "[]"))
    train = read_index(root, "train")
    rng = np.random.default_rng(args.seed)
    calib_rows = [train[i] for i in rng.choice(len(train), args.calib, replace=False)]
    quantize(
        Path(args.onnx),
        Path(args.out),
        load_crops(root, calib_rows, size),
        args.exclude,
        args.method,
    )

    rows = read_index(root, "test")
    crops = load_crops(root, rows, size)
    fp32, e32 = evaluate(Path(args.onnx), crops, rows, names, args.min_gap, args.threads)
    int8, e8 = evaluate(Path(args.out), crops, rows, names, args.min_gap, args.threads)
    cos = (e32 * e8).sum(1) / (np.linalg.norm(e32, axis=1) * np.linalg.norm(e8, axis=1))
    p32, p8 = (
        run(session(Path(args.onnx), args.threads), crops[:4096])[1],
        run(session(Path(args.out), args.threads), crops[:4096])[1],
    )
    report = {
        "fp32": fp32,
        "int8": int8,
        "cosine_mean": round(float(cos.mean()), 4),
        "cosine_min": round(float(cos.min()), 4),
        "class_agreement": round(float((p32.argmax(1) == p8.argmax(1)).mean()), 4),
        "calib_crops": args.calib,
        "excluded": args.exclude,
        "calib_method": args.method,
    }
    out = Path(args.reports)
    out.mkdir(parents=True, exist_ok=True)
    (out / "quantize.json").write_text(json.dumps(report, indent=2))
    text = table(report)
    (out / "quantize.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
