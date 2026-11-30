import numpy as np
import pytest

torch = pytest.importorskip("torch")

from traffic_cv.cuda.preprocess import (  # noqa: E402
    GpuPreprocessor,
    letterbox_params,
    letterbox_torch,
    unletterbox,
)
from traffic_cv.export.export import to_tensor  # noqa: E402


def frame(h=540, w=960, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8)
    import cv2

    return cv2.resize(base, (w, h), interpolation=cv2.INTER_CUBIC)


@pytest.mark.parametrize("hw", [(540, 960), (480, 640), (720, 1280), (640, 640)])
def test_params_match_cv2_letterbox(hw):
    f = frame(*hw)
    ref = to_tensor(f)[0]
    p = letterbox_params(*hw)
    pad = np.isclose(ref[0], 114 / 255)
    assert pad[: p.top].all() and pad[p.top + p.nh :].all()
    assert pad[:, : p.left].all() and pad[:, p.left + p.nw :].all()


def test_torch_backend_close_to_cv2():
    f = frame()
    ref = torch.from_numpy(to_tensor(f))
    x, p = GpuPreprocessor(640, "cpu", backend="torch")([f])
    assert x.shape == (1, 3, 640, 640)
    assert float((x - ref).abs().max()) < 2.5 / 255


def test_unletterbox_inverts_mapping():
    p = letterbox_params(540, 960)
    boxes = np.array([[100.0, 50.0, 300.0, 200.0, 0.9, 0.0]])
    lb = boxes.copy()
    lb[:, [0, 2]] = lb[:, [0, 2]] * p.gain + p.left
    lb[:, [1, 3]] = lb[:, [1, 3]] * p.gain + p.top
    np.testing.assert_allclose(unletterbox(lb, p, 540, 960), boxes, atol=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_kernel_matches_torch():
    from traffic_cv.cuda.preprocess import letterbox_cuda

    f = torch.from_numpy(np.stack([frame(seed=1), frame(seed=2)])).cuda()
    p = letterbox_params(540, 960)
    a, b = letterbox_cuda(f, p), letterbox_torch(f, p)
    assert float((a - b).abs().max()) < 1e-4
