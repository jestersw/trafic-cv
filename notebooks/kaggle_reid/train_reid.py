import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = "https://github.com/jestersw/trafic-cv.git"
WORK = Path("/kaggle/working")
OUT = WORK / "out"
DATA = Path("/kaggle/temp/reid")


def sh(*cmd: str, check: bool = True) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=check)


os.chdir(WORK)
if not (WORK / "trafic-cv").exists():
    sh("git", "clone", "--depth", "1", REPO)
os.chdir(WORK / "trafic-cv")
sh(sys.executable, "-m", "pip", "install", "-q", "-e", ".[train,export]")
sh("nvidia-smi")

found = list(Path("/kaggle/input").glob("*/reid/index.csv")) + list(
    Path("/kaggle/input").glob("*/*/reid/index.csv")
)
if found:
    DATA = found[0].parent
elif not (DATA / "index.csv").exists():
    archive = next(Path("/kaggle/input").rglob("reid.tar"))
    DATA.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tf:
        tf.extractall(DATA.parent, filter="data")
print("crops:", DATA, sum(1 for _ in open(DATA / "index.csv")) - 1, flush=True)

OUT.mkdir(exist_ok=True)
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{OUT / 'mlflow_reid.db'}"
try:
    sh(
        sys.executable,
        "-m",
        "traffic_cv.reid.train",
        "--data",
        str(DATA),
        "--device",
        "0",
        "--workers",
        "4",
    )
    sh(sys.executable, "-m", "traffic_cv.reid.export", "--weights", "models/reid.pt")
finally:
    clip = next(Path("/kaggle/input").rglob("clip/MVI_39031"), None)
    weights = next(Path("/kaggle/input").rglob("finetune.pt"), None)
    sh(sys.executable, "-m", "pip", "install", "-q", "ninja", "pytest", check=False)
    sh(sys.executable, "-m", "pytest", "-q", "tests/test_cuda_preprocess.py", check=False)
    if clip:
        sh(
            sys.executable,
            "-m",
            "traffic_cv.cuda.bench",
            "--frames-dir",
            str(clip),
            "--out",
            str(OUT / "cuda"),
            check=False,
        )
    if clip and weights:
        for extra in ([], ["--gpu-preprocess"]):
            name = "gpu_pre" if extra else "cpu_pre"
            sh(
                sys.executable,
                "run.py",
                "--video",
                f"{clip}/img%05d.jpg",
                "--model",
                str(weights),
                "--line",
                "0,324,960,324",
                "--device",
                "0",
                "--no-video",
                "--out-dir",
                str(OUT / f"run_{name}"),
                *extra,
                check=False,
            )
    for f in (Path("models/reid.pt"), Path("models/reid.onnx"), Path("reports/reid/metrics.json")):
        if f.exists():
            shutil.copy2(f, OUT / f.name)
    os.chdir(WORK)
    shutil.rmtree(WORK / "trafic-cv", ignore_errors=True)
    print("done", sorted(p.name for p in OUT.iterdir()))
