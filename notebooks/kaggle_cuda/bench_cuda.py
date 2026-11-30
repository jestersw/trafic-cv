import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/jestersw/trafic-cv.git"
WORK = Path("/kaggle/working")
OUT = WORK / "out"


def sh(*cmd: str, check: bool = False) -> int:
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=check).returncode


os.chdir(WORK)
if not (WORK / "trafic-cv").exists():
    sh("git", "clone", "--depth", "1", REPO, check=True)
os.chdir(WORK / "trafic-cv")
sh(sys.executable, "-m", "pip", "install", "-q", "-e", ".[train]", "ninja", "pytest", check=True)
sh("nvidia-smi")
sh("nvcc", "--version")

OUT.mkdir(exist_ok=True)
clip = next(Path("/kaggle/input").rglob("clip/MVI_39031"))
weights = next(Path("/kaggle/input").rglob("finetune.pt"))
status = {
    "pytest": sh(sys.executable, "-m", "pytest", "-q", "-rs", "tests/test_cuda_preprocess.py"),
    "bench": sh(
        sys.executable,
        "-m",
        "traffic_cv.cuda.bench",
        "--frames-dir",
        str(clip),
        "--out",
        str(OUT / "cuda"),
    ),
}
for extra in ([], ["--gpu-preprocess"]):
    name = "gpu_pre" if extra else "cpu_pre"
    status[f"run_{name}"] = sh(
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
    )
(OUT / "status.json").write_text(json.dumps(status, indent=2))
os.chdir(WORK)
shutil.rmtree(WORK / "trafic-cv", ignore_errors=True)
print("status", status)
print("files", sorted(str(p.relative_to(OUT)) for p in OUT.rglob("*") if p.is_file()))
