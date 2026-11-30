use std::collections::VecDeque;

use crate::geometry::iou_matrix;
use crate::hungarian::linear_sum_assignment_flat;
use crate::kalman_xyah::{KalmanXyah, CHI2_95_4DOF};
use crate::tracker::Tracker;
use crate::{Det, TrackRow};

const INF_COST: f64 = 1e5;

#[derive(Clone, Debug)]
pub struct DeepTrack {
    pub id: u64,
    pub kf: KalmanXyah,
    pub score: f64,
    pub class_votes: Vec<(i64, u32)>,
    pub features: VecDeque<Vec<f32>>,
    pub hits: u32,
    pub time_since_update: u32,
    pub confirmed: bool,
}

impl DeepTrack {
    fn new(id: u64, det: &Det, feature: Vec<f32>) -> Self {
        Self {
            id,
            kf: KalmanXyah::new(&det[..4]),
            score: det[4],
            class_votes: vec![(det[5] as i64, 1)],
            features: VecDeque::from([feature]),
            hits: 1,
            time_since_update: 0,
            confirmed: false,
        }
    }

    fn update(&mut self, det: &Det, feature: Vec<f32>, n_init: u32, budget: usize) {
        self.kf.update(&det[..4]);
        self.score = det[4];
        let c = det[5] as i64;
        match self.class_votes.iter_mut().find(|(k, _)| *k == c) {
            Some((_, n)) => *n += 1,
            None => self.class_votes.push((c, 1)),
        }
        self.features.push_back(feature);
        while self.features.len() > budget {
            self.features.pop_front();
        }
        self.hits += 1;
        self.time_since_update = 0;
        if self.hits >= n_init {
            self.confirmed = true;
        }
    }

    fn class_id(&self) -> i64 {
        let mut best = self.class_votes[0];
        for &(c, n) in &self.class_votes[1..] {
            if n > best.1 {
                best = (c, n);
            }
        }
        best.0
    }

    fn row(&self) -> TrackRow {
        let b = self.kf.bbox();
        [
            b[0],
            b[1],
            b[2],
            b[3],
            self.id as f64,
            self.score,
            self.class_id() as f64,
        ]
    }
}

type Assignment = (Vec<(usize, usize)>, Vec<usize>, Vec<usize>);

fn solve(cost: &[f64], n: usize, m: usize, thr: f64) -> Assignment {
    let pairs: Vec<(usize, usize)> = linear_sum_assignment_flat(cost, n, m)
        .into_iter()
        .filter(|&(r, c)| cost[r * m + c] <= thr)
        .collect();
    let mut ru = vec![false; n];
    let mut cu = vec![false; m];
    for &(r, c) in &pairs {
        ru[r] = true;
        cu[c] = true;
    }
    (
        pairs,
        (0..n).filter(|&i| !ru[i]).collect(),
        (0..m).filter(|&j| !cu[j]).collect(),
    )
}

fn normalize(v: &[f32]) -> Vec<f32> {
    let n = v
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    let n = n.max(1e-12);
    v.iter().map(|x| (*x as f64 / n) as f32).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
}

#[derive(Clone, Debug)]
pub struct DeepSort {
    pub max_cosine_distance: f64,
    pub max_iou_distance: f64,
    pub max_age: u32,
    pub n_init: u32,
    pub nn_budget: usize,
    pub min_score: f64,
    pub gating_lambda: f64,
    tracks: Vec<DeepTrack>,
    next_id: u64,
}

impl Default for DeepSort {
    fn default() -> Self {
        Self {
            max_cosine_distance: 0.3,
            max_iou_distance: 0.7,
            max_age: 30,
            n_init: 3,
            nn_budget: 50,
            min_score: 0.4,
            gating_lambda: 0.0,
            tracks: Vec::new(),
            next_id: 1,
        }
    }
}

impl Tracker for DeepSort {
    fn update(&mut self, dets: &[Det]) -> Vec<TrackRow> {
        let empty = vec![Vec::new(); dets.len()];
        self.update_with_features(dets, &empty)
    }

    fn update_with_features(&mut self, dets: &[Det], feats: &[Vec<f32>]) -> Vec<TrackRow> {
        DeepSort::update_with_features(self, dets, feats)
    }

    fn needs_features(&self) -> bool {
        true
    }

    fn min_score(&self) -> f64 {
        self.min_score
    }

    fn reset(&mut self) {
        DeepSort::reset(self);
    }
}

impl DeepSort {
    pub fn reset(&mut self) {
        self.tracks.clear();
        self.next_id = 1;
    }

    fn appearance_cost(
        &self,
        level: &[usize],
        dets: &[Det],
        feats: &[Vec<f32>],
        cols: &[usize],
    ) -> Vec<f64> {
        let boxes: Vec<[f64; 4]> = cols
            .iter()
            .map(|&j| [dets[j][0], dets[j][1], dets[j][2], dets[j][3]])
            .collect();
        let m = cols.len();
        let mut cost = vec![0.0; level.len() * m];
        for (r, &ti) in level.iter().enumerate() {
            let t = &self.tracks[ti];
            let gate = t.kf.gating_distance(&boxes);
            for (c, &j) in cols.iter().enumerate() {
                let best = t
                    .features
                    .iter()
                    .map(|g| dot(g, &feats[j]))
                    .fold(f64::NEG_INFINITY, f64::max);
                let mut v = 1.0 - best;
                if self.gating_lambda > 0.0 {
                    v = (1.0 - self.gating_lambda) * v + self.gating_lambda * gate[c];
                }
                if gate[c] > CHI2_95_4DOF || v > self.max_cosine_distance {
                    v = INF_COST;
                }
                cost[r * m + c] = v;
            }
        }
        cost
    }

    pub fn update_with_features(&mut self, dets: &[Det], feats: &[Vec<f32>]) -> Vec<TrackRow> {
        let (dets, feats): (Vec<Det>, Vec<Vec<f32>>) = dets
            .iter()
            .zip(feats)
            .filter(|(d, _)| d[4] >= self.min_score)
            .map(|(d, f)| (*d, normalize(f)))
            .unzip();

        for t in self.tracks.iter_mut() {
            t.kf.predict();
            t.time_since_update += 1;
        }
        let confirmed: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| self.tracks[i].confirmed)
            .collect();
        let tentative: Vec<usize> = (0..self.tracks.len())
            .filter(|&i| !self.tracks[i].confirmed)
            .collect();

        let mut matches: Vec<(usize, usize)> = Vec::new();
        let mut um_d: Vec<usize> = (0..dets.len()).collect();
        for age in 1..=self.max_age {
            if um_d.is_empty() {
                break;
            }
            let level: Vec<usize> = confirmed
                .iter()
                .copied()
                .filter(|&i| self.tracks[i].time_since_update == age)
                .collect();
            if level.is_empty() {
                continue;
            }
            let cost = self.appearance_cost(&level, &dets, &feats, &um_d);
            let (m, _, ud) = solve(&cost, level.len(), um_d.len(), self.max_cosine_distance);
            matches.extend(m.iter().map(|&(r, c)| (level[r], um_d[c])));
            um_d = ud.into_iter().map(|c| um_d[c]).collect();
        }
        let mut matched_t = vec![false; self.tracks.len()];
        for &(t, _) in &matches {
            matched_t[t] = true;
        }
        let um_t_a: Vec<usize> = confirmed
            .iter()
            .copied()
            .filter(|&i| !matched_t[i])
            .collect();
        let mut iou_tracks = tentative.clone();
        iou_tracks.extend(
            um_t_a
                .iter()
                .copied()
                .filter(|&i| self.tracks[i].time_since_update == 1),
        );
        let um_t_a: Vec<usize> = um_t_a
            .into_iter()
            .filter(|&i| self.tracks[i].time_since_update != 1)
            .collect();
        let mut um_t_b = iou_tracks.clone();
        if !iou_tracks.is_empty() && !um_d.is_empty() {
            let tb: Vec<[f64; 4]> = iou_tracks
                .iter()
                .map(|&i| self.tracks[i].kf.bbox())
                .collect();
            let db: Vec<[f64; 4]> = um_d
                .iter()
                .map(|&j| [dets[j][0], dets[j][1], dets[j][2], dets[j][3]])
                .collect();
            let iou = iou_matrix(&tb, &db);
            let cost: Vec<f64> = iou.iter().flatten().map(|v| 1.0 - v).collect();
            let (m, ut, ud) = solve(&cost, tb.len(), db.len(), self.max_iou_distance);
            matches.extend(m.iter().map(|&(r, c)| (iou_tracks[r], um_d[c])));
            um_t_b = ut.into_iter().map(|r| iou_tracks[r]).collect();
            um_d = ud.into_iter().map(|c| um_d[c]).collect();
        }

        for &(ti, di) in &matches {
            let f = feats[di].clone();
            let (n_init, budget) = (self.n_init, self.nn_budget);
            self.tracks[ti].update(&dets[di], f, n_init, budget);
        }
        let mut dead = vec![false; self.tracks.len()];
        for &ti in um_t_a.iter().chain(um_t_b.iter()) {
            let t = &self.tracks[ti];
            if !t.confirmed || t.time_since_update > self.max_age {
                dead[ti] = true;
            }
        }
        let mut i = 0;
        self.tracks.retain(|_| {
            let keep = !dead[i];
            i += 1;
            keep
        });
        for &di in &um_d {
            self.tracks
                .push(DeepTrack::new(self.next_id, &dets[di], feats[di].clone()));
            self.next_id += 1;
        }
        self.tracks
            .iter()
            .filter(|t| t.confirmed && t.time_since_update == 0)
            .map(|t| t.row())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(x: f64, y: f64, cls: f64) -> Det {
        [x, y, x + 60.0, y + 40.0, 0.9, cls]
    }

    #[test]
    fn reidentifies_after_occlusion() {
        let mut ds = DeepSort {
            n_init: 2,
            ..Default::default()
        };
        let (ea, eb) = (vec![1.0f32, 0.0, 0.0], vec![0.0f32, 1.0, 0.0]);
        let mut ids_a = std::collections::BTreeSet::new();
        let mut ids_b = std::collections::BTreeSet::new();
        for f in 0..40 {
            let mut d = Vec::new();
            let mut e = Vec::new();
            if !(15..22).contains(&f) {
                d.push(det(50.0 + 4.0 * f as f64, 100.0, 0.0));
                e.push(ea.clone());
            }
            d.push(det(600.0 - 4.0 * f as f64, 300.0, 1.0));
            e.push(eb.clone());
            for r in ds.update_with_features(&d, &e) {
                if r[6] == 0.0 {
                    ids_a.insert(r[4] as u64);
                } else {
                    ids_b.insert(r[4] as u64);
                }
            }
        }
        assert_eq!(ids_a.len(), 1);
        assert_eq!(ids_b.len(), 1);
        assert_ne!(ids_a, ids_b);
    }
}
