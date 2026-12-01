//! MaxEnt features as elapid 1.0.4 builds them (linear, product, hinge), its per-feature
//! regularization, and its output transforms. Each function follows elapid's numpy code
//! operation for operation, so results agree to rounding.

/// Hinge knots per covariate (elapid's n_hinge_features).
pub const N_HINGES: usize = 10;
pub const BETA_MULTIPLIER: f64 = 1.5;
const PRODUCT_TABLE: ([f64; 5], [f64; 5]) = ([0.0, 10.0, 17.0, 30.0, 100.0], [2.6, 1.6, 0.9, 0.55, 0.05]);

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FeatureKind { Linear, Product, Hinge }

#[derive(Clone, Debug)]
pub struct Features {
    pub d: usize,
    pub mins: Vec<f64>,
    pub maxs: Vec<f64>,
    pub hinge_knots: Vec<Vec<f64>>,
    pub prod_mins: Vec<f64>,
    pub prod_maxs: Vec<f64>,
}

/// sklearn MinMaxScaler's scale and offset for one column; a zero range scales by 1.
fn minmax(lo: f64, hi: f64) -> (f64, f64) {
    let range = hi - lo;
    let scale = 1.0 / if range == 0.0 { 1.0 } else { range };
    (scale, -lo * scale)
}

fn products(row: &[f64], out: &mut Vec<f64>) {
    for a in 0..row.len().saturating_sub(1) {
        for b in a + 1..row.len() {
            out.push(row[a] * row[b]);
        }
    }
}

/// numpy.linspace(lo, hi, n): i * step + lo, with the last value set to hi.
fn linspace(lo: f64, hi: f64, n: usize) -> Vec<f64> {
    let step = (hi - lo) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| i as f64 * step + lo).collect();
    v[n - 1] = hi;
    v
}

fn clip01(x: f64) -> f64 { x.max(0.0).min(1.0) }

impl Features {
    pub fn fit(x: &[f64], n: usize, d: usize) -> Self {
        let mut mins = vec![f64::INFINITY; d];
        let mut maxs = vec![f64::NEG_INFINITY; d];
        let np = d * (d - 1) / 2;
        let mut prod_mins = vec![f64::INFINITY; np];
        let mut prod_maxs = vec![f64::NEG_INFINITY; np];
        let mut p = Vec::with_capacity(np);
        for i in 0..n {
            let row = &x[i * d..i * d + d];
            for j in 0..d {
                mins[j] = mins[j].min(row[j]);
                maxs[j] = maxs[j].max(row[j]);
            }
            p.clear();
            products(row, &mut p);
            for j in 0..np {
                prod_mins[j] = prod_mins[j].min(p[j]);
                prod_maxs[j] = prod_maxs[j].max(p[j]);
            }
        }
        let hinge_knots = (0..d).map(|j| linspace(mins[j], maxs[j], N_HINGES)).collect();
        Features { d, mins, maxs, hinge_knots, prod_mins, prod_maxs }
    }

    pub fn len(&self) -> usize {
        self.d + self.prod_mins.len() + self.d * 2 * (N_HINGES - 1)
    }

    pub fn kinds(&self) -> Vec<FeatureKind> {
        let mut k = vec![FeatureKind::Linear; self.d];
        k.extend(vec![FeatureKind::Product; self.prod_mins.len()]);
        k.extend(vec![FeatureKind::Hinge; self.d * 2 * (N_HINGES - 1)]);
        k
    }

    /// One row of features, clamped to the training range as elapid does.
    pub fn row(&self, row: &[f64], out: &mut Vec<f64>) {
        let d = self.d;
        for j in 0..d {
            let (s, m) = minmax(self.mins[j], self.maxs[j]);
            out.push(clip01(row[j] * s + m));
        }
        let start = out.len();
        products(row, out);
        for j in 0..self.prod_mins.len() {
            let (s, m) = minmax(self.prod_mins[j], self.prod_maxs[j]);
            out[start + j] = clip01(out[start + j] * s + m);
        }
        for j in 0..d {
            let k = &self.hinge_knots[j];
            let x = row[j];
            for i in 0..N_HINGES - 1 {
                let rng = self.maxs[j] - k[i];
                out.push(if rng > 0.0 { clip01((x - k[i]) / rng) } else { 0.0 });
            }
            for i in 1..N_HINGES {
                let rng = k[i] - self.mins[j];
                out.push(if rng > 0.0 { clip01((x - self.mins[j]) / rng) } else { 0.0 });
            }
        }
    }

    /// Row-major features for n rows of covariates; returns (features, number of features).
    pub fn transform(&self, x: &[f64], n: usize) -> (Vec<f64>, usize) {
        let k = self.len();
        let mut out = Vec::with_capacity(n * k);
        for i in 0..n {
            self.row(&x[i * self.d..(i + 1) * self.d], &mut out);
        }
        (out, k)
    }
}

/// numpy.interp for an increasing table, clamped at the ends.
fn interp(x: f64, xs: &[f64], ys: &[f64]) -> f64 {
    if x <= xs[0] { return ys[0]; }
    if x >= xs[xs.len() - 1] { return ys[ys.len() - 1]; }
    let i = xs.iter().position(|&v| v > x).unwrap() - 1;
    let t = (x - xs[i]) / (xs[i + 1] - xs[i]);
    ys[i] + t * (ys[i + 1] - ys[i])
}

fn std_ddof1(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    (v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0)).sqrt()
}

/// elapid's compute_regularization for linear, product and hinge features.
pub fn regularization(z: &[f64], n: usize, k: usize, y: &[u8], kinds: &[FeatureKind]) -> Vec<f64> {
    let pres: Vec<usize> = (0..n).filter(|&i| y[i] == 1).collect();
    let np = pres.len() as f64;
    let lqp = interp(np, &PRODUCT_TABLE.0, &PRODUCT_TABLE.1) / np.sqrt();
    let hinge = 0.5 / np.sqrt();
    let mut out = vec![0.0; k];
    let mut col = Vec::with_capacity(pres.len());
    for j in 0..k {
        col.clear();
        col.extend(pres.iter().map(|&i| z[i * k + j]));
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..n {
            lo = lo.min(z[i * k + j]);
            hi = hi.max(z[i * k + j]);
        }
        let sd = std_ddof1(&col);
        let base = if kinds[j] == FeatureKind::Hinge { hinge } else { lqp };
        let hinge_reg = if kinds[j] == FeatureKind::Hinge { 0.5 * sd.max(1.0 / np.sqrt()) / np.sqrt() } else { 0.0 };
        let r = (0.001 * (hi - lo)).max(sd * base).max(hinge_reg).max(0.0);
        out[j] = r * BETA_MULTIPLIER;
    }
    out
}

/// MaxEnt's normalising constant and the entropy of the raw output over the background.
pub fn alpha_entropy(raw_background: &[f64]) -> (f64, f64) {
    let s: f64 = raw_background.iter().sum();
    let entropy = -raw_background.iter().map(|r| { let p = r / s; p * p.ln() }).sum::<f64>();
    (-s.ln(), entropy)
}

/// elapid's cloglog transform of the linear predictor (including alpha).
pub fn cloglog(engma: f64, entropy: f64) -> f64 {
    1.0 - (-(engma.exp() * entropy.exp())).exp()
}
