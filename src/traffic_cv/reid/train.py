from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from traffic_cv.reid.data import CropDataset, PKSampler, class_weights, read_index
from traffic_cv.reid.metrics import classification_metrics, retrieval_metrics
from traffic_cv.reid.model import build_model


def pick_device(name: str | None) -> torch.device:
    if name:
        return torch.device(f"cuda:{name}" if name.isdigit() else name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def batch_hard_triplet(feat: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    feat = feat.float()
    d = torch.cdist(feat, feat)
    same = labels[:, None] == labels[None, :]
    hardest_pos = (d * same).amax(dim=1)
    hardest_neg = d.masked_fill(same, float("inf")).amin(dim=1)
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def lr_lambda(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        t = (step - warmup) / max(total - warmup, 1)
        return 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * t))

    return f


@torch.no_grad()
def embed(model, loader, device, channels_last: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    embs, preds = [], []
    for x, _, _ in loader:
        x = x.to(device, non_blocking=True)
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        out = model(x)
        embs.append(out["embedding"].float().cpu())
        preds.append(out["cls_logits"].argmax(dim=1).cpu())
    return torch.cat(embs).numpy(), torch.cat(preds).numpy()


def evaluate(model, ds: CropDataset, device, workers: int, names, min_gap: int, cl: bool) -> dict:
    loader = DataLoader(ds, batch_size=256, shuffle=False, num_workers=workers, pin_memory=True)
    emb, pred = embed(model, loader, device, cl)
    target = np.array([r["class_id"] for r in ds.rows])
    return {
        "retrieval": retrieval_metrics(emb, ds.rows, min_gap),
        "classification": classification_metrics(pred, target, names),
    }


def _mlflow(cfg: dict):
    try:
        import mlflow
    except ImportError:
        return None
    ml = cfg.get("mlflow", {})
    mlflow.set_tracking_uri(
        os.environ.get("MLFLOW_TRACKING_URI") or ml.get("tracking_uri", "sqlite:///mlflow.db")
    )
    mlflow.set_experiment(ml.get("experiment", "traffic-cv-reid"))
    return mlflow


def train(
    cfg: dict,
    data_root: Path,
    out: Path,
    reports: Path,
    device_name: str | None,
    max_batches: int | None = None,
) -> dict:
    tc, mc = cfg["train"], cfg["model"]
    names = cfg["classes"]
    seed_all(tc["seed"])
    device = pick_device(device_name)
    cuda = device.type == "cuda"
    cl = cuda
    if cuda:
        torch.backends.cudnn.benchmark = True

    size = cfg["crops"]["size"]
    train_ds = CropDataset(data_root, read_index(data_root, "train"), size, train=True)
    val_ds = CropDataset(data_root, read_index(data_root, "val"), size, train=False)
    sampler = PKSampler(train_ds.labels(), tc["p"], tc["k"], tc["seed"])
    loader = DataLoader(
        train_ds,
        batch_size=tc["p"] * tc["k"],
        sampler=sampler,
        num_workers=tc["workers"],
        pin_memory=cuda,
        drop_last=True,
        persistent_workers=tc["workers"] > 0,
    )

    model = build_model(train_ds.num_ids, {**mc, "num_classes": len(names)}).to(device)
    if cl:
        model = model.to(memory_format=torch.channels_last)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim <= 1]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": tc["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=tc["lr"],
    )
    steps = len(loader) if max_batches is None else min(len(loader), max_batches)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_lambda(tc["warmup_epochs"] * steps, tc["epochs"] * steps)
    )
    use_amp = tc["amp"] and cuda
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    cls_w = class_weights([r["class_id"] for r in train_ds.rows], len(names)).to(device)

    mlflow = _mlflow(cfg)
    run = mlflow.start_run(run_name="reid") if mlflow else nullcontext()
    out.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    best, best_epoch, history = -1.0, -1, []
    ckpt_path = out / "reid.pt"
    with run:
        if mlflow:
            mlflow.log_dict(cfg, "reid_config.yaml")
            mlflow.log_params(
                {
                    "params": n_params,
                    "num_ids": train_ds.num_ids,
                    "train_crops": len(train_ds),
                    **{f"train.{k}": v for k, v in tc.items()},
                }
            )
        for epoch in range(tc["epochs"]):
            model.train()
            t0 = time.perf_counter()
            sums = {"loss": 0.0, "id": 0.0, "tri": 0.0, "cls": 0.0}
            n = 0
            for b, (x, y, c) in enumerate(loader):
                if max_batches is not None and b >= max_batches:
                    break
                x = x.to(device, non_blocking=True)
                if cl:
                    x = x.contiguous(memory_format=torch.channels_last)
                y, c = y.to(device, non_blocking=True), c.to(device, non_blocking=True)
                ctx = torch.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
                with ctx:
                    o = model(x)
                    l_id = F.cross_entropy(
                        o["id_logits"].float(), y, label_smoothing=tc["label_smoothing"]
                    )
                    l_cls = F.cross_entropy(o["cls_logits"].float(), c, weight=cls_w)
                l_tri = batch_hard_triplet(o["triplet_feat"], y, tc["margin"])
                loss = tc["w_id"] * l_id + tc["w_tri"] * l_tri + tc["w_cls"] * l_cls
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                for k, v in (("loss", loss), ("id", l_id), ("tri", l_tri), ("cls", l_cls)):
                    sums[k] += float(v.detach())
                n += 1

            ev = evaluate(model, val_ds, device, tc["workers"], names, tc["min_gap"], cl)
            row = {
                "epoch": epoch + 1,
                "seconds": round(time.perf_counter() - t0, 1),
                "lr": opt.param_groups[0]["lr"],
                **{f"train_{k}": round(v / max(n, 1), 4) for k, v in sums.items()},
                "val_rank1": ev["retrieval"]["rank1"],
                "val_mAP": ev["retrieval"]["mAP"],
                "val_cls_acc": ev["classification"]["accuracy"],
                "val_cls_bacc": ev["classification"]["balanced_accuracy"],
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            if mlflow:
                mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch + 1)
            score = row["val_mAP"] + row["val_cls_bacc"]
            if score > best:
                best, best_epoch = score, epoch + 1
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "model": mc,
                        "num_ids": train_ds.num_ids,
                        "classes": names,
                        "size": size,
                        "epoch": epoch + 1,
                    },
                    ckpt_path,
                )

        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["state_dict"])
        report = {"best_epoch": best_epoch, "params": n_params, "history": history}
        report["val"] = evaluate(model, val_ds, device, tc["workers"], names, tc["min_gap"], cl)
        test_rows = read_index(data_root, "test")
        if test_rows:
            test_ds = CropDataset(data_root, test_rows, size, train=False)
            report["test"] = evaluate(
                model, test_ds, device, tc["workers"], names, tc["min_gap"], cl
            )
        (reports / "metrics.json").write_text(json.dumps(report, indent=2))
        if mlflow:
            for split in ("val", "test"):
                if split in report:
                    r = report[split]
                    mlflow.log_metrics(
                        {
                            f"{split}/rank1": r["retrieval"]["rank1"],
                            f"{split}/mAP": r["retrieval"]["mAP"],
                            f"{split}/cls_acc": r["classification"]["accuracy"],
                            f"{split}/cls_bacc": r["classification"]["balanced_accuracy"],
                        }
                    )
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/reid.yaml")
    ap.add_argument("--data", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--out", default="models")
    ap.add_argument("--reports", default="reports/reid")
    args = ap.parse_args(argv)

    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.workers is not None:
        cfg["train"]["workers"] = args.workers
    data_root = Path(args.data or cfg["crops"]["out"])
    report = train(
        cfg, data_root, Path(args.out), Path(args.reports), args.device, args.max_batches
    )
    print(json.dumps({k: report[k] for k in ("best_epoch", "params", "val")}, indent=2))


if __name__ == "__main__":
    main()
