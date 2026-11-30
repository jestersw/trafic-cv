from __future__ import annotations

import numpy as np

_F = np.eye(7)
_F[0, 4] = _F[1, 5] = _F[2, 6] = 1.0
_H = np.eye(4, 7)

_R = np.eye(4)
_R[2:, 2:] *= 10.0

_Q = np.eye(7)
_Q[-1, -1] *= 0.01
_Q[4:, 4:] *= 0.01

_P0 = np.eye(7) * 10.0
_P0[4:, 4:] *= 1000.0


def xyxy_to_z(b: np.ndarray) -> np.ndarray:
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w * h, w / max(h, 1e-6)])


def x_to_xyxy(x: np.ndarray) -> np.ndarray:
    s, r = max(float(x[2]), 0.0), float(x[3])
    w = np.sqrt(s * r) if r > 0 else 0.0
    h = s / w if w > 0 else 0.0
    return np.array([x[0] - w / 2, x[1] - h / 2, x[0] + w / 2, x[1] + h / 2])


class KalmanBoxFilter:
    __slots__ = ("x", "P")

    def __init__(self, box_xyxy: np.ndarray) -> None:
        self.x = np.zeros(7)
        self.x[:4] = xyxy_to_z(box_xyxy)
        self.P = _P0.copy()

    def predict(self) -> np.ndarray:
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0.0
        self.x = _F @ self.x
        self.P = _F @ self.P @ _F.T + _Q
        return x_to_xyxy(self.x)

    def update(self, box_xyxy: np.ndarray) -> None:
        z = xyxy_to_z(box_xyxy)
        y = z - _H @ self.x
        S = _H @ self.P @ _H.T + _R
        K = self.P @ _H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(7) - K @ _H) @ self.P

    @property
    def box(self) -> np.ndarray:
        return x_to_xyxy(self.x)


CHI2_95_4DOF = 9.4877


def xyxy_to_xyah(b: np.ndarray) -> np.ndarray:
    w, h = b[2] - b[0], b[3] - b[1]
    return np.array([b[0] + w / 2, b[1] + h / 2, w / max(h, 1e-6), h])


def xyah_to_xyxy(m: np.ndarray) -> np.ndarray:
    w = m[2] * m[3]
    return np.array([m[0] - w / 2, m[1] - m[3] / 2, m[0] + w / 2, m[1] + m[3] / 2])


class KalmanXYAH:
    __slots__ = ("mean", "cov")

    F = np.eye(8)
    F[:4, 4:] = np.eye(4)
    H = np.eye(4, 8)
    WP = 1.0 / 20
    WV = 1.0 / 160

    def __init__(self, box_xyxy: np.ndarray) -> None:
        z = xyxy_to_xyah(box_xyxy)
        h = z[3]
        self.mean = np.r_[z, np.zeros(4)]
        std = np.array(
            [2 * self.WP * h, 2 * self.WP * h, 1e-2, 2 * self.WP * h]
            + [10 * self.WV * h, 10 * self.WV * h, 1e-5, 10 * self.WV * h]
        )
        self.cov = np.diag(std**2)

    def predict(self) -> np.ndarray:
        h = self.mean[3]
        q = np.array(
            [self.WP * h, self.WP * h, 1e-2, self.WP * h, self.WV * h, self.WV * h, 1e-5]
            + [self.WV * h]
        )
        self.mean = self.F @ self.mean
        self.cov = self.F @ self.cov @ self.F.T + np.diag(q**2)
        return self.box

    def project(self) -> tuple[np.ndarray, np.ndarray]:
        h = self.mean[3]
        r = np.array([self.WP * h, self.WP * h, 1e-1, self.WP * h])
        return self.mean[:4], self.cov[:4, :4] + np.diag(r**2)

    def update(self, box_xyxy: np.ndarray) -> None:
        z = xyxy_to_xyah(box_xyxy)
        m, s = self.project()
        k = np.linalg.solve(s, self.cov[:4, :]).T
        self.mean = self.mean + k @ (z - m)
        self.cov = self.cov - k @ s @ k.T

    def gating_distance(self, boxes_xyxy: np.ndarray) -> np.ndarray:
        if len(boxes_xyxy) == 0:
            return np.empty(0)
        m, s = self.project()
        b = boxes_xyxy
        w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
        z = np.c_[b[:, 0] + w / 2, b[:, 1] + h / 2, w / np.maximum(h, 1e-6), h]
        chol = np.linalg.cholesky(s)
        d = np.linalg.solve(chol, (z - m).T)
        return (d**2).sum(axis=0)

    @property
    def box(self) -> np.ndarray:
        return xyah_to_xyxy(self.mean)
