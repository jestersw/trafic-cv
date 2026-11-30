from __future__ import annotations

from collections import Counter, deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from traffic_cv.tracking.base import iou_matrix, stack
from traffic_cv.tracking.kalman import CHI2_95_4DOF, KalmanXYAH

INF_COST = 1e5


class DeepTrack:
    __slots__ = (
        "id",
        "kf",
        "score",
        "class_votes",
        "features",
        "hits",
        "time_since_update",
        "confirmed",
    )

    def __init__(self, track_id: int, det: np.ndarray, feature: np.ndarray, budget: int) -> None:
        self.id = track_id
        self.kf = KalmanXYAH(det[:4])
        self.score = float(det[4])
        self.class_votes: Counter[int] = Counter({int(det[5]): 1})
        self.features: deque[np.ndarray] = deque([feature], maxlen=budget)
        self.hits = 1
        self.time_since_update = 0
        self.confirmed = False

    def predict(self) -> None:
        self.kf.predict()
        self.time_since_update += 1

    def update(self, det: np.ndarray, feature: np.ndarray, n_init: int) -> None:
        self.kf.update(det[:4])
        self.score = float(det[4])
        self.class_votes[int(det[5])] += 1
        self.features.append(feature)
        self.hits += 1
        self.time_since_update = 0
        if self.hits >= n_init:
            self.confirmed = True

    @property
    def class_id(self) -> int:
        return self.class_votes.most_common(1)[0][0]

    def as_row(self) -> list[float]:
        return [*self.kf.box.tolist(), float(self.id), self.score, float(self.class_id)]


def _solve(cost: np.ndarray, threshold: float) -> tuple[list[tuple[int, int]], set[int], set[int]]:
    if cost.size == 0:
        return [], set(range(cost.shape[0])), set(range(cost.shape[1]))
    rows, cols = linear_sum_assignment(cost)
    matches = [(r, c) for r, c in zip(rows, cols, strict=True) if cost[r, c] <= threshold]
    mr = {r for r, _ in matches}
    mc = {c for _, c in matches}
    return (
        matches,
        set(range(cost.shape[0])) - mr,
        set(range(cost.shape[1])) - mc,
    )


class DeepSORT:
    needs_embeddings = True

    def __init__(
        self,
        max_cosine_distance: float = 0.3,
        max_iou_distance: float = 0.7,
        max_age: int = 30,
        n_init: int = 3,
        nn_budget: int = 50,
        min_score: float = 0.4,
        gating_lambda: float = 0.0,
    ) -> None:
        self.max_cosine_distance = max_cosine_distance
        self.max_iou_distance = max_iou_distance
        self.max_age = max_age
        self.n_init = n_init
        self.nn_budget = nn_budget
        self.min_score = min_score
        self.gating_lambda = gating_lambda
        self.reset()

    def reset(self) -> None:
        self.tracks: list[DeepTrack] = []
        self.frame_count = 0
        self._next_id = 1

    def _appearance_cost(self, tracks: list[DeepTrack], dets: np.ndarray) -> np.ndarray:
        feats = dets[:, 6:]
        cost = np.empty((len(tracks), len(dets)))
        for i, t in enumerate(tracks):
            gallery = np.asarray(t.features)
            cost[i] = 1.0 - (gallery @ feats.T).max(axis=0)
            gate = t.kf.gating_distance(dets[:, :4])
            if self.gating_lambda > 0:
                cost[i] = (1 - self.gating_lambda) * cost[i] + self.gating_lambda * gate
            cost[i, gate > CHI2_95_4DOF] = INF_COST
        cost[cost > self.max_cosine_distance] = INF_COST
        return cost

    def _cascade(
        self, track_idx: list[int], dets: np.ndarray, det_idx: list[int]
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        matches: list[tuple[int, int]] = []
        unmatched_d = list(det_idx)
        for age in range(1, self.max_age + 1):
            if not unmatched_d:
                break
            level = [i for i in track_idx if self.tracks[i].time_since_update == age]
            if not level:
                continue
            cost = self._appearance_cost([self.tracks[i] for i in level], dets[unmatched_d])
            m, _, um_d = _solve(cost, self.max_cosine_distance)
            matches += [(level[r], unmatched_d[c]) for r, c in m]
            unmatched_d = [unmatched_d[c] for c in sorted(um_d)]
        matched_t = {t for t, _ in matches}
        return matches, [i for i in track_idx if i not in matched_t], unmatched_d

    def update(self, dets: np.ndarray) -> np.ndarray:
        self.frame_count += 1
        dets = np.asarray(dets, dtype=np.float64)
        if dets.ndim != 2 or (len(dets) and dets.shape[1] <= 6):
            raise ValueError("DeepSORT expects dets with embedding columns: (N, 6 + D)")
        dets = dets[dets[:, 4] >= self.min_score]
        if len(dets):
            norms = np.linalg.norm(dets[:, 6:], axis=1, keepdims=True)
            dets = np.c_[dets[:, :6], dets[:, 6:] / np.maximum(norms, 1e-12)]

        for t in self.tracks:
            t.predict()

        confirmed = [i for i, t in enumerate(self.tracks) if t.confirmed]
        tentative = [i for i, t in enumerate(self.tracks) if not t.confirmed]
        m_a, um_t_a, um_d = self._cascade(confirmed, dets, list(range(len(dets))))

        iou_tracks = tentative + [i for i in um_t_a if self.tracks[i].time_since_update == 1]
        um_t_a = [i for i in um_t_a if self.tracks[i].time_since_update != 1]
        m_b: list[tuple[int, int]] = []
        um_t_b = list(iou_tracks)
        if iou_tracks and um_d:
            boxes = np.array([self.tracks[i].kf.box for i in iou_tracks])
            cost = 1.0 - iou_matrix(boxes, dets[um_d, :4])
            m, ut, ud = _solve(cost, self.max_iou_distance)
            m_b = [(iou_tracks[r], um_d[c]) for r, c in m]
            um_t_b = [iou_tracks[r] for r in sorted(ut)]
            um_d = [um_d[c] for c in sorted(ud)]

        for ti, di in m_a + m_b:
            self.tracks[ti].update(dets[di, :6], dets[di, 6:], self.n_init)
        dead = set()
        for ti in um_t_a + um_t_b:
            t = self.tracks[ti]
            if not t.confirmed or t.time_since_update > self.max_age:
                dead.add(ti)
        self.tracks = [t for i, t in enumerate(self.tracks) if i not in dead]
        for di in um_d:
            self.tracks.append(DeepTrack(self._next_id, dets[di, :6], dets[di, 6:], self.nn_budget))
            self._next_id += 1

        return stack([t.as_row() for t in self.tracks if t.confirmed and t.time_since_update == 0])
