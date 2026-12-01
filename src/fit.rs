//! The MaxEnt fit as elapid 1.0.4 runs it through glmnet: weighted L1 logistic regression
//! along a fixed lambda path, the lambda chosen by 3-fold stratified cross-validated AUC, then
//! MaxEnt's alpha and entropy from the background. glmnet normalises the sample weights to sum
//! to 1 and the penalty factors to sum to the number of features; both are done here too.
use crate::features::*;
use crate::grid::{COLS, D};

pub const N_LAMBDAS: usize = 100;
pub const BACKGROUND_WEIGHT: f64 = 100.0;
const N_FOLDS: usize = 3;
const TOL: f64 = 2e-6;
const BLOCK: u32 = 30;

#[derive(Clone, Debug)]
pub struct Model {
    pub feats: Features,
    pub beta: Vec<f64>,
    pub alpha: f64,
    pub entropy: f64,
}

impl Model {
    /// cloglog suitability for n rows of covariates.
    pub fn predict(&self, x: &[f64], n: usize) -> Vec<f32> {
        let mut row = Vec::with_capacity(self.feats.len());
        (0..n)
            .map(|i| {
                row.clear();
                self.feats.row(&x[i * self.feats.d..(i + 1) * self.feats.d], &mut row);
                let engma: f64 = row.iter().zip(&self.beta).map(|(a, b)| a * b).sum::<f64>() + self.alpha;
                cloglog(engma, self.entropy) as f32
            })
            .collect()
    }
}

/// elapid's compute_lambdas.
pub fn lambdas(y: &[u8], w: &[f64], reg: &[f64], n_lambdas: usize) -> Vec<f64> {
    let n_presence = y.iter().filter(|&&v| v == 1).count() as f64;
    let mean_reg = reg.iter().sum::<f64>() / reg.len() as f64;
    let total_w: f64 = w.iter().sum();
    let step = -4.0 / (n_lambdas - 1) as f64;
    (0..n_lambdas)
        .map(|i| {
            let s = if i == n_lambdas - 1 { 0.0 } else { i as f64 * step + 4.0 };
            10f64.powf(s) * mean_reg * (n_presence / total_w)
        })
        .collect()
}

/// Column-major features for fast coordinate descent.
struct Cols { n: usize, k: usize, x: Vec<f64> }

impl Cols {
    fn new(z: &[f64], n: usize, k: usize, rows: &[usize]) -> Self {
        let m = rows.len();
        let mut x = vec![0.0; m * k];
        for (r, &i) in rows.iter().enumerate() {
            for j in 0..k {
                x[j * m + r] = z[i * k + j];
            }
        }
        let _ = n;
        Cols { n: m, k, x }
    }
    fn col(&self, j: usize) -> &[f64] { &self.x[j * self.n..(j + 1) * self.n] }
}

/// Dot product with four accumulators, so the compiler can vectorise it.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let (mut s0, mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0, 0.0);
    let (ca, cb) = (a.chunks_exact(4), b.chunks_exact(4));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        s0 += x[0] * y[0]; s1 += x[1] * y[1]; s2 += x[2] * y[2]; s3 += x[3] * y[3];
    }
    let mut s = (s0 + s1) + (s2 + s3);
    for (x, y) in ra.iter().zip(rb) { s += x * y; }
    s
}

/// Coefficients (without intercept) at every lambda on the path. Each Newton step solves its
/// weighted least-squares problem by coordinate descent on the Gram matrix of the active
/// features (glmnet's covariance updates), then checks every inactive feature against the
/// lasso optimality condition and repeats if any should enter.
fn lasso_path(c: &Cols, y: &[f64], w_raw: &[f64], vp_raw: &[f64], lams: &[f64]) -> Vec<Vec<f64>> {
    let (n, k) = (c.n, c.k);
    let ws: f64 = w_raw.iter().sum();
    let w: Vec<f64> = w_raw.iter().map(|v| v / ws).collect();
    let vs: f64 = vp_raw.iter().sum();
    let vp: Vec<f64> = vp_raw.iter().map(|v| v * k as f64 / vs).collect();
    let ybar: f64 = w.iter().zip(y).map(|(a, b)| a * b).sum();
    let mut b0 = (ybar / (1.0 - ybar)).ln();
    // glmnet scales its convergence threshold by the null deviance.
    let dev0 = -2.0 * (ybar * ybar.ln() + (1.0 - ybar) * (1.0 - ybar).ln());
    let (thr_outer, thr_inner) = (TOL * dev0, 0.1 * TOL * dev0);
    let mut beta = vec![0.0; k];
    let mut eta = vec![b0; n];
    let mut v = vec![0.0; n];
    let mut r0 = vec![0.0; n];
    let mut r = vec![0.0; n];
    let mut xv = vec![0.0; k];
    let mut vx = vec![0.0; n * k];
    let mut active: Vec<usize> = Vec::new();
    let mut out = Vec::with_capacity(lams.len());
    for &lam in lams {
        for _outer in 0..100 {
            for i in 0..n {
                let p = (1.0 / (1.0 + (-eta[i]).exp())).clamp(1e-15, 1.0 - 1e-15);
                v[i] = w[i] * p * (1.0 - p);
                r0[i] = w[i] * (y[i] - p);
            }
            for j in 0..k {
                let xj = c.col(j);
                let vxj = &mut vx[j * n..(j + 1) * n];
                for i in 0..n { vxj[i] = v[i] * xj[i]; }
                xv[j] = dot(xj, vxj);
            }
            let sv: f64 = v.iter().sum();
            let beta_start = beta.clone();
            let b0_start = b0;
            loop {
                // Gram matrix of the active features plus the intercept (last row and column).
                let m = active.len();
                let mut g = vec![0.0; (m + 1) * (m + 1)];
                let mut q = vec![0.0; m + 1];
                for (a, &ja) in active.iter().enumerate() {
                    let vxa = &vx[ja * n..(ja + 1) * n];
                    for (b, &jb) in active.iter().enumerate().skip(a) {
                        let gab = dot(vxa, c.col(jb));
                        g[a * (m + 1) + b] = gab;
                        g[b * (m + 1) + a] = gab;
                    }
                    let s1: f64 = vxa.iter().sum();
                    g[a * (m + 1) + m] = s1;
                    g[m * (m + 1) + a] = s1;
                    q[a] = dot(c.col(ja), &r0);
                }
                g[m * (m + 1) + m] = sv;
                q[m] = r0.iter().sum();
                // Coordinate descent on the quadratic; grad = q - G (b - b_start).
                let mut delta = vec![0.0; m + 1];
                for (a, &ja) in active.iter().enumerate() { delta[a] = beta[ja] - beta_start[ja]; }
                delta[m] = b0 - b0_start;
                for _sweep in 0..10_000 {
                    let mut dlx: f64 = 0.0;
                    for a in 0..=m {
                        let row = &g[a * (m + 1)..(a + 1) * (m + 1)];
                        let grad = q[a] - row.iter().zip(&delta).map(|(x, y)| x * y).sum::<f64>();
                        let gaa = row[a];
                        if gaa <= 0.0 { continue; }
                        let (cur, start) = if a < m { (beta[active[a]], beta_start[active[a]]) } else { (b0, b0_start) };
                        let u = grad + gaa * cur;
                        let nb = if a == m { u / gaa } else {
                            let l = lam * vp[active[a]];
                            if u > l { (u - l) / gaa } else if u < -l { (u + l) / gaa } else { 0.0 }
                        };
                        let d = nb - cur;
                        if d != 0.0 {
                            delta[a] = nb - start;
                            if a < m { beta[active[a]] = nb } else { b0 = nb }
                            dlx = dlx.max(gaa * d * d);
                        }
                    }
                    if dlx < thr_inner { break; }
                }
                // Residual after the step, then the optimality check for inactive features.
                r.copy_from_slice(&r0);
                for (a, &ja) in active.iter().enumerate() {
                    if delta[a] != 0.0 {
                        let vxa = &vx[ja * n..(ja + 1) * n];
                        for i in 0..n { r[i] -= delta[a] * vxa[i]; }
                    }
                }
                if delta[m] != 0.0 { for i in 0..n { r[i] -= delta[m] * v[i]; } }
                let mut entered = false;
                for j in 0..k {
                    if active.contains(&j) || xv[j] <= 0.0 { continue; }
                    if dot(c.col(j), &r).abs() > lam * vp[j] { active.push(j); entered = true; }
                }
                if !entered { break; }
            }
            let mut change: f64 = sv * (b0 - b0_start).powi(2);
            for j in 0..k {
                change = change.max(xv[j] * (beta[j] - beta_start[j]).powi(2));
            }
            for i in 0..n {
                eta[i] = b0 + active.iter().filter(|&&j| beta[j] != 0.0).map(|&j| c.x[j * n + i] * beta[j]).sum::<f64>();
            }
            if change < thr_outer { break; }
        }
        out.push(beta.clone());
    }
    out
}

/// Area under the ROC curve, ties counted as half.
pub fn auc(scores_pos: &[f32], scores_neg: &[f32]) -> f64 {
    let mut all: Vec<(f32, bool)> = scores_pos.iter().map(|&s| (s, true)).chain(scores_neg.iter().map(|&s| (s, false))).collect();
    all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (mut rank_sum, mut i) = (0.0, 0);
    while i < all.len() {
        let mut j = i;
        while j < all.len() && all[j].0 == all[i].0 { j += 1; }
        let mid = (i + j + 1) as f64 / 2.0; // average 1-based rank
        rank_sum += mid * all[i..j].iter().filter(|e| e.1).count() as f64;
        i = j;
    }
    let (np, nn) = (scores_pos.len() as f64, scores_neg.len() as f64);
    (rank_sum - np * (np + 1.0) / 2.0) / (np * nn)
}

/// A small seeded generator (splitmix64) for folds and held-out blocks.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: u64) -> Self { Rng(seed) }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

/// Fits MaxEnt to n rows of d covariates, y = 1 for presence and 0 for background.
pub fn fit(x: &[f64], n: usize, d: usize, y: &[u8]) -> Model {
    let feats = Features::fit(x, n, d);
    let (z, k) = feats.transform(x, n);
    let reg = regularization(&z, n, k, y, &feats.kinds());
    let w: Vec<f64> = y.iter().map(|&v| if v == 1 { 1.0 } else { BACKGROUND_WEIGHT }).collect();
    let lams = lambdas(y, &w, &reg, N_LAMBDAS);
    let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();

    // 3-fold stratified cross-validation over the path; keep the lambda with the best mean AUC.
    let mut rng = Rng::new(0);
    let mut fold = vec![0usize; n];
    for class in [0u8, 1] {
        let mut idx: Vec<usize> = (0..n).filter(|&i| y[i] == class).collect();
        rng.shuffle(&mut idx);
        for (r, &i) in idx.iter().enumerate() { fold[i] = r % N_FOLDS; }
    }
    let mut score = vec![0.0; lams.len()];
    for f in 0..N_FOLDS {
        let train: Vec<usize> = (0..n).filter(|&i| fold[i] != f).collect();
        let test: Vec<usize> = (0..n).filter(|&i| fold[i] == f).collect();
        let c = Cols::new(&z, n, k, &train);
        let path = lasso_path(&c, &train.iter().map(|&i| yf[i]).collect::<Vec<_>>(), &train.iter().map(|&i| w[i]).collect::<Vec<_>>(), &reg, &lams);
        for (l, b) in path.iter().enumerate() {
            let s = |i: usize| (0..k).map(|j| z[i * k + j] * b[j]).sum::<f64>() as f32;
            let pos: Vec<f32> = test.iter().filter(|&&i| y[i] == 1).map(|&i| s(i)).collect();
            let neg: Vec<f32> = test.iter().filter(|&&i| y[i] == 0).map(|&i| s(i)).collect();
            score[l] += auc(&pos, &neg) / N_FOLDS as f64;
        }
    }
    let best = (0..lams.len()).fold(0, |a, l| if score[l] > score[a] { l } else { a });

    let all: Vec<usize> = (0..n).collect();
    let c = Cols::new(&z, n, k, &all);
    let beta = lasso_path(&c, &yf, &w, &reg, &lams[..=best]).pop().unwrap();
    let raw: Vec<f64> = (0..n).filter(|&i| y[i] == 0).map(|i| (0..k).map(|j| z[i * k + j] * beta[j]).sum::<f64>().exp()).collect();
    let (alpha, entropy) = alpha_entropy(&raw);
    Model { feats, beta, alpha, entropy }
}

/// The 5-degree block a grid cell falls in.
pub fn block_of(cell: u32) -> u32 {
    (cell / COLS as u32 / BLOCK) * 1000 + (cell % COLS as u32) / BLOCK
}

fn rows_of(clim: &[f64], cells: &[u32]) -> Vec<f64> {
    cells.iter().flat_map(|&c| clim[c as usize * D..c as usize * D + D].to_vec()).collect()
}

/// AUC on the held-out blocks of a model fitted to the rest.
pub fn block_auc_with(cells: &[u32], bg: &[u32], clim: &[f64], test_blocks: &[u32]) -> f64 {
    let held = |c: &u32| test_blocks.contains(&block_of(*c));
    let (pt, pk): (Vec<u32>, Vec<u32>) = cells.iter().partition(|c| held(c));
    let (bt, bk): (Vec<u32>, Vec<u32>) = bg.iter().partition(|c| held(c));
    // Too few records on either side of the split to score a model honestly.
    if pt.len() < 5 || pk.len() < 5 { return f64::NAN; }
    let mut x = rows_of(clim, &pk);
    x.extend(rows_of(clim, &bk));
    let mut y = vec![1u8; pk.len()];
    y.extend(vec![0u8; bk.len()]);
    let m = fit(&x, y.len(), D, &y);
    auc(&m.predict(&rows_of(clim, &pt), pt.len()), &m.predict(&rows_of(clim, &bt), bt.len()))
}

/// Block cross-validated AUC: a quarter of the 5-degree blocks with records or background held out.
pub fn block_cv_auc(cells: &[u32], bg: &[u32], clim: &[f64], seed: u64) -> f64 {
    let mut blocks: Vec<u32> = cells.iter().chain(bg).map(|&c| block_of(c)).collect();
    blocks.sort_unstable();
    blocks.dedup();
    let mut rng = Rng::new(seed);
    rng.shuffle(&mut blocks);
    let test = &blocks[..blocks.len() / 4];
    block_auc_with(cells, bg, clim, test)
}
