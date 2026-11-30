from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from traffic_cv.reid.data import MEAN, STD
from traffic_cv.reid.model import ReIDExport, build_model


def load_checkpoint(path: str | Path, device: str = "cpu"):
    ckpt = torch.load(path, map_location=device)
    model = build_model(ckpt["num_ids"], {**ckpt["model"], "num_classes": len(ckpt["classes"])})
    model.load_state_dict(ckpt["state_dict"])
    return model.eval(), ckpt


def export_onnx(ckpt_path: Path, out: Path, opset: int = 17) -> dict:
    import onnxruntime as ort

    model, ckpt = load_checkpoint(ckpt_path)
    wrapped = ReIDExport(model, MEAN, STD).eval()
    size = ckpt["size"]
    x = torch.rand(4, 3, size, size) * 255.0
    torch.onnx.export(
        wrapped,
        (x,),
        str(out),
        input_names=["images"],
        output_names=["embedding", "class_prob"],
        dynamic_axes={k: {0: "batch"} for k in ("images", "embedding", "class_prob")},
        opset_version=opset,
        dynamo=False,
    )
    import onnx

    m = onnx.load(str(out))
    for k, v in {"classes": json.dumps(ckpt["classes"]), "size": str(size)}.items():
        p = m.metadata_props.add()
        p.key, p.value = k, v
    onnx.save(m, str(out))

    with torch.no_grad():
        ref_e, ref_p = wrapped(x)
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    e, p = sess.run(None, {"images": x.numpy()})
    return {
        "onnx": str(out),
        "size_mb": round(out.stat().st_size / 2**20, 2),
        "max_abs_diff_embedding": float(np.abs(e - ref_e.numpy()).max()),
        "max_abs_diff_prob": float(np.abs(p - ref_p.numpy()).max()),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="models/reid.pt")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = Path(args.out or Path(args.weights).with_suffix(".onnx"))
    print(json.dumps(export_onnx(Path(args.weights), out), indent=2))


if __name__ == "__main__":
    main()
