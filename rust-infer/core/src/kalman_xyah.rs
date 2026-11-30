use crate::kalman::inv4;

pub const CHI2_95_4DOF: f64 = 9.4877;
const WP: f64 = 1.0 / 20.0;
const WV: f64 = 1.0 / 160.0;

type M8 = [[f64; 8]; 8];

pub fn xyxy_to_xyah(b: &[f64]) -> [f64; 4] {
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    [b[0] + w / 2.0, b[1] + h / 2.0, w / h.max(1e-6), h]
}

pub fn xyah_to_xyxy(m: &[f64]) -> [f64; 4] {
    let w = m[2] * m[3];
    [
        m[0] - w / 2.0,
        m[1] - m[3] / 2.0,
        m[0] + w / 2.0,
        m[1] + m[3] / 2.0,
    ]
}

fn diag8(v: [f64; 8]) -> M8 {
    let mut m = [[0.0; 8]; 8];
    for i in 0..8 {
        m[i][i] = v[i] * v[i];
    }
    m
}

fn cholesky4(s: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut l = [[0.0; 4]; 4];
    for i in 0..4 {
        for j in 0..=i {
            let mut sum = s[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                l[i][j] = sum.max(1e-12).sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    l
}

#[derive(Clone, Debug)]
pub struct KalmanXyah {
    pub mean: [f64; 8],
    pub cov: M8,
}

impl KalmanXyah {
    pub fn new(b: &[f64]) -> Self {
        let z = xyxy_to_xyah(b);
        let h = z[3];
        let mut mean = [0.0; 8];
        mean[..4].copy_from_slice(&z);
        let cov = diag8([
            2.0 * WP * h,
            2.0 * WP * h,
            1e-2,
            2.0 * WP * h,
            10.0 * WV * h,
            10.0 * WV * h,
            1e-5,
            10.0 * WV * h,
        ]);
        Self { mean, cov }
    }

    pub fn predict(&mut self) {
        let h = self.mean[3];
        let q = [WP * h, WP * h, 1e-2, WP * h, WV * h, WV * h, 1e-5, WV * h];
        for i in 0..4 {
            self.mean[i] += self.mean[i + 4];
        }
        let c = &mut self.cov;
        for i in 0..4 {
            for j in 0..8 {
                c[i][j] += c[i + 4][j];
            }
        }
        for row in c.iter_mut() {
            for j in 0..4 {
                row[j] += row[j + 4];
            }
        }
        for i in 0..8 {
            c[i][i] += q[i] * q[i];
        }
    }

    pub fn project(&self) -> ([f64; 4], [[f64; 4]; 4]) {
        let h = self.mean[3];
        let r = [WP * h, WP * h, 1e-1, WP * h];
        let mut s = [[0.0; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                s[i][j] = self.cov[i][j];
            }
            s[i][i] += r[i] * r[i];
        }
        ([self.mean[0], self.mean[1], self.mean[2], self.mean[3]], s)
    }

    pub fn update(&mut self, b: &[f64]) {
        let z = xyxy_to_xyah(b);
        let (m, s) = self.project();
        let si = inv4(s);
        let mut k = [[0.0; 4]; 8];
        for i in 0..8 {
            for j in 0..4 {
                k[i][j] = (0..4).map(|l| self.cov[i][l] * si[l][j]).sum();
            }
        }
        for i in 0..8 {
            self.mean[i] += (0..4).map(|j| k[i][j] * (z[j] - m[j])).sum::<f64>();
        }
        let mut ks = [[0.0; 4]; 8];
        for i in 0..8 {
            for j in 0..4 {
                ks[i][j] = (0..4).map(|l| k[i][l] * s[l][j]).sum();
            }
        }
        for i in 0..8 {
            for j in 0..8 {
                self.cov[i][j] -= (0..4).map(|l| ks[i][l] * k[j][l]).sum::<f64>();
            }
        }
    }

    pub fn gating_distance(&self, boxes: &[[f64; 4]]) -> Vec<f64> {
        let (m, s) = self.project();
        let l = cholesky4(&s);
        boxes
            .iter()
            .map(|b| {
                let z = xyxy_to_xyah(b);
                let mut y = [0.0; 4];
                for i in 0..4 {
                    let mut v = z[i] - m[i];
                    for k in 0..i {
                        v -= l[i][k] * y[k];
                    }
                    y[i] = v / l[i][i];
                }
                y.iter().map(|v| v * v).sum()
            })
            .collect()
    }

    pub fn bbox(&self) -> [f64; 4] {
        xyah_to_xyxy(&self.mean)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_linear_motion_and_gates() {
        let b = [100.0, 50.0, 160.0, 90.0];
        let mut kf = KalmanXyah::new(&b);
        for i in 0..4 {
            assert!((kf.bbox()[i] - b[i]).abs() < 1e-9);
        }
        for t in 1..15 {
            kf.predict();
            let s = 5.0 * t as f64;
            kf.update(&[b[0] + s, b[1], b[2] + s, b[3]]);
        }
        kf.predict();
        let p = kf.bbox();
        assert!((p[0] - 175.0).abs() < 3.0, "{p:?}");
        let far = [p[0] + 300.0, p[1], p[2] + 300.0, p[3]];
        let g = kf.gating_distance(&[p, far]);
        assert!(g[0] < 1.0 && g[1] > CHI2_95_4DOF);
    }
}
