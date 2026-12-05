//! Tests against elapid 1.0.4, from fixtures written by reference/ref.py.
use crate::features::*;
use crate::grid::*;

const MANIFEST: &str = include_str!("../data/climate/manifest.json");
const NOW: &[u8] = include_bytes!("../data/climate/now.bin");
const FUT: &[u8] = include_bytes!("../data/climate/2071-2100_ssp370.bin");
const BG: &[u8] = include_bytes!("fixtures/background.u32");

pub(crate) fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}
pub(crate) fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
pub(crate) fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()
}

/// The numbers in a JSON array under `key` (a flat array of numbers or nulls).
pub(crate) fn json_array(src: &str, key: &str) -> Vec<f64> {
    let at = src.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("no key {key}"));
    let open = at + src[at..].find('[').unwrap();
    let close = open + src[open..].find(']').unwrap();
    src[open + 1..close].split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().unwrap_or(f64::NAN)).collect()
}
pub(crate) fn json_number(src: &str, key: &str) -> f64 {
    let at = src.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("no key {key}"));
    let rest = &src[at + key.len() + 2..];
    let rest = rest[rest.find(':').unwrap() + 1..].trim_start();
    let end = rest.find(|c: char| c == ',' || c == '}').unwrap();
    rest[..end].trim().parse().unwrap_or(f64::NAN)
}

/// Climate grid as cells x 6 values, NaN at sea.
pub(crate) fn climate(bytes: &[u8]) -> Vec<f64> {
    let scale = json_array(MANIFEST, "scale");
    let offset = json_array(MANIFEST, "offset");
    decode_climate(bytes, &scale, &offset)
}
pub(crate) fn now() -> Vec<f64> { climate(NOW) }
pub(crate) fn fut() -> Vec<f64> { climate(FUT) }
pub(crate) fn background() -> Vec<u32> { u32s(BG) }
pub(crate) fn land_sub(clim: &[f64]) -> Vec<u32> {
    (0..(clim.len() / D) as u32).filter(|&c| clim[c as usize * D].is_finite()).step_by(4).collect()
}
/// Rows of covariates for the given cells.
pub(crate) fn rows(clim: &[f64], cells: &[u32]) -> Vec<f64> {
    cells.iter().flat_map(|&c| clim[c as usize * D..c as usize * D + D].to_vec()).collect()
}

const IMICOLA_CELLS: &[u8] = include_bytes!("fixtures/imicola.cells.u32");
const IMICOLA_JSON: &str = include_str!("fixtures/imicola.json");

fn imicola_xy() -> (Vec<f64>, Vec<u8>, usize) {
    let clim = now();
    let cells = u32s(IMICOLA_CELLS);
    let bg = background();
    let mut x = rows(&clim, &cells);
    x.extend(rows(&clim, &bg));
    let mut y = vec![1u8; cells.len()];
    y.extend(vec![0u8; bg.len()]);
    let n = y.len();
    (x, y, n)
}

#[test]
fn features_match_elapid() {
    let (x, _, n) = imicola_xy();
    let f = Features::fit(&x, n, D);
    let keep = u32s(include_bytes!("fixtures/features_rows.u32"));
    let sub: Vec<f64> = keep.iter().flat_map(|&r| x[r as usize * D..r as usize * D + D].to_vec()).collect();
    let (z, k) = f.transform(&sub, keep.len());
    let want = f64s(include_bytes!("fixtures/features_sample.f64"));
    let labels = include_str!("fixtures/features_meta.json").matches('"').count() / 2 - 1;
    assert_eq!(k, labels, "feature count");
    assert_eq!(f.kinds().len(), k);
    assert_eq!(z.len(), want.len());
    let worst = z.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-12, "worst feature difference {worst}");
}

#[test]
fn regularization_matches_elapid() {
    let (x, y, n) = imicola_xy();
    let f = Features::fit(&x, n, D);
    let (z, k) = f.transform(&x, n);
    let reg = regularization(&z, n, k, &y, &f.kinds());
    let want = json_array(IMICOLA_JSON, "regularization");
    assert_eq!(reg.len(), want.len());
    let worst = reg.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-10, "worst regularization difference {worst}");
}

#[test]
fn transform_given_beta_matches_elapid() {
    let (x, _, n) = imicola_xy();
    let f = Features::fit(&x, n, D);
    let beta = json_array(IMICOLA_JSON, "beta");
    let alpha = json_number(IMICOLA_JSON, "alpha");
    let entropy = json_number(IMICOLA_JSON, "entropy");
    let clim = now();
    let sub = land_sub(&clim);
    let (z, k) = f.transform(&rows(&clim, &sub), sub.len());
    let want = f32s(include_bytes!("fixtures/imicola.pred_now.f32"));
    assert_eq!(want.len(), sub.len());
    let mut worst = 0f64;
    for i in 0..sub.len() {
        let engma: f64 = (0..k).map(|j| z[i * k + j] * beta[j]).sum::<f64>() + alpha;
        worst = worst.max((cloglog(engma, entropy) - want[i] as f64).abs());
    }
    assert!(worst < 1e-5, "worst prediction difference {worst}");
}

#[test]
fn clamp_on_future() {
    let (x, _, n) = imicola_xy();
    let f = Features::fit(&x, n, D);
    let mut hot = x[..D].to_vec();
    hot[0] = f.maxs[0] + 5.0;
    let mut at_max = x[..D].to_vec();
    at_max[0] = f.maxs[0];
    let (a, _) = f.transform(&hot, 1);
    let (b, _) = f.transform(&at_max, 1);
    assert_eq!(a[0], 1.0);
    assert_eq!(a[0], b[0]);
}

#[test]
fn alpha_entropy_normalise() {
    let raw = [1.0, 2.0, 3.0, 4.0];
    let (alpha, entropy) = alpha_entropy(&raw);
    assert!((alpha + 10f64.ln()).abs() < 1e-15);
    let p: Vec<f64> = raw.iter().map(|r| r / 10.0).collect();
    let h = -p.iter().map(|q| q * q.ln()).sum::<f64>();
    assert!((entropy - h).abs() < 1e-15);
    assert!((cloglog(0.0, 0.0) - (1.0 - (-1f64).exp())).abs() < 1e-15);
}

#[allow(dead_code)]
fn _uses() { let _ = fut(); }

// ---- Task 4: the fit ----
use crate::fit::*;

struct Case { name: &'static str, cells: &'static [u8], json: &'static str, now: &'static [u8], fut: &'static [u8] }
macro_rules! case {
    ($n:literal) => { Case { name: $n,
        cells: include_bytes!(concat!("fixtures/", $n, ".cells.u32")),
        json: include_str!(concat!("fixtures/", $n, ".json")),
        now: include_bytes!(concat!("fixtures/", $n, ".pred_now.f32")),
        fut: include_bytes!(concat!("fixtures/", $n, ".pred_fut.f32")) } };
}
fn cases() -> Vec<Case> {
    vec![case!("imicola"), case!("beech"), case!("oak"), case!("chestnut"), case!("holmoak"), case!("spruce"), case!("scotspine")]
}
fn xy(clim: &[f64], cells: &[u32], bg: &[u32]) -> (Vec<f64>, Vec<u8>) {
    let mut x = rows(clim, cells);
    x.extend(rows(clim, bg));
    let mut y = vec![1u8; cells.len()];
    y.extend(vec![0u8; bg.len()]);
    (x, y)
}
fn pearson(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len() as f64;
    let ma = a.iter().map(|&v| v as f64).sum::<f64>() / n;
    let mb = b.iter().map(|&v| v as f64).sum::<f64>() / n;
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    for (&p, &q) in a.iter().zip(b) {
        let (p, q) = (p as f64 - ma, q as f64 - mb);
        sab += p * q; saa += p * p; sbb += q * q;
    }
    sab / (saa * sbb).sqrt()
}

#[test]
fn lambda_path_matches_elapid() {
    let clim = now();
    let c = &cases()[0];
    let (x, y) = xy(&clim, &u32s(c.cells), &background());
    let n = y.len();
    let f = Features::fit(&x, n, D);
    let (z, k) = f.transform(&x, n);
    let reg = regularization(&z, n, k, &y, &f.kinds());
    let w: Vec<f64> = y.iter().map(|&v| if v == 1 { 1.0 } else { 100.0 }).collect();
    let got = lambdas(&y, &w, &reg, 100);
    let want = json_array(c.json, "lambdas");
    let worst = got.iter().zip(&want).map(|(a, b)| ((a - b) / b).abs()).fold(0.0, f64::max);
    assert!(worst < 1e-10, "worst relative lambda difference {worst}");
}

#[test]
fn fit_matches_elapid_maps() {
    let (clim, futc, bg) = (now(), fut(), background());
    let sub = land_sub(&clim);
    let xn = rows(&clim, &sub);
    let xf = rows(&futc, &sub);
    let mut report = String::new();
    for c in cases() {
        let (x, y) = xy(&clim, &u32s(c.cells), &bg);
        let m = fit(&x, y.len(), D, &y);
        let rn = pearson(&m.predict(&xn, sub.len()), &f32s(c.now));
        let rf = pearson(&m.predict(&xf, sub.len()), &f32s(c.fut));
        report += &format!("{} r_now {:.4} r_fut {:.4}\n", c.name, rn, rf);
        assert!(rn >= 0.98 && rf >= 0.98, "{report}");
    }
    eprintln!("{report}");
}

#[test]
fn block_auc_close_to_elapid() {
    let (clim, bg) = (now(), background());
    for c in cases() {
        let want = json_number(c.json, "block_auc");
        let test: Vec<u32> = json_array(c.json, "test_blocks").iter().map(|&v| v as u32).collect();
        let got = block_auc_with(&u32s(c.cells), &bg, &clim, &test);
        assert!((got - want).abs() <= 0.02, "{}: block AUC {got:.4} vs elapid {want:.4}", c.name);
    }
}

/// A fixed amount of arithmetic of the kind the fit does (dot products and exp over arrays the size
/// of a training set), for timing the fit against this machine rather than against a clock.
fn calibration_work() -> f64 {
    let n = 50_000;
    let a: Vec<f64> = (0..n).map(|i| ((i * 7919) % 1000) as f64 / 1000.0).collect();
    let mut b: Vec<f64> = (0..n).map(|i| ((i * 104_729) % 1000) as f64 / 1000.0 - 0.5).collect();
    let mut s = 0.0;
    for _ in 0..1600 {
        let b = std::hint::black_box(&mut b);
        for v in b.iter_mut() { *v = 1.0 / (1.0 + (-*v).exp()) - 0.5; }
        s += a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f64>();
    }
    s
}

/// The oak fit should stay a few seconds natively. A fixed wall-clock budget fails on slow or busy
/// machines (CI runners, tests run in parallel), so the fit is timed against a calibration workload
/// in the same process, best of three rounds each, which cancels out the machine's speed and most
/// of any load on it. Where the budget was set, the fit took about 8 times the calibration on a
/// quiet machine and 11 on a heavily loaded one; 25 leaves room for runners that are slower at one
/// kind of work than the other, and still fails a fit that has become more than about three times
/// slower.
#[test]
fn fit_is_fast() {
    let (clim, bg) = (now(), background());
    let c = &cases()[2];
    assert_eq!(c.name, "oak");
    let (x, y) = xy(&clim, &u32s(c.cells), &bg);
    let (mut fit_s, mut cal_s) = (f64::INFINITY, f64::INFINITY);
    for _ in 0..3 {
        let t = std::time::Instant::now();
        std::hint::black_box(calibration_work());
        cal_s = cal_s.min(t.elapsed().as_secs_f64());
        let t = std::time::Instant::now();
        std::hint::black_box(fit(&x, y.len(), D, &y));
        fit_s = fit_s.min(t.elapsed().as_secs_f64());
    }
    let ratio = fit_s / cal_s;
    eprintln!("oak fit {fit_s:.2} s, calibration {cal_s:.3} s, ratio {ratio:.1}");
    assert!(ratio < RATIO_BUDGET, "oak fit took {fit_s:.2} s, {ratio:.1} times the calibration (budget {RATIO_BUDGET})");
}
const RATIO_BUDGET: f64 = 25.0;

#[test]
fn auc_counts_ties_as_half() {
    assert_eq!(auc(&[0.9, 0.5], &[0.5, 0.1]), 0.875);
}


// ---- Task 5: the exported interface ----
#[test]
fn exports_round_trip() {
    let clim = now();
    let mut s = crate::State::default();
    s.set_climate(0, clim.clone());
    s.set_background(0);
    let cells = u32s(IMICOLA_CELLS);
    s.set_presence(&cells.iter().map(|&c| c as f64).collect::<Vec<_>>());
    s.fit();
    let (x, y) = xy(&clim, &s.cells, &s.bg);
    let direct = fit(&x, y.len(), D, &y);
    let pred = s.predict(0).to_vec();
    let land: Vec<u32> = (0..crate::grid::CELLS as u32).filter(|&c| clim[c as usize * D].is_finite()).collect();
    let want = direct.predict(&rows(&clim, &land), land.len());
    for (i, &c) in land.iter().enumerate() {
        assert_eq!(pred[c as usize], want[i]);
    }
    let biscay = ((72.0 - 45.5) * 6.0) as usize * crate::grid::COLS + ((-5.0 + 25.0) * 6.0) as usize;
    assert!(pred[biscay].is_nan(), "a Bay of Biscay cell should be sea (NaN)");
    assert_eq!(s.bg.len(), 10_000);
    let auc = s.block_auc();
    assert!(auc > 0.8 && auc <= 1.0, "block AUC {auc}");
}

#[test]
fn novel_marks_cells_outside_training_range() {
    let clim = now();
    let mut s = crate::State::default();
    s.set_climate(0, clim.clone());
    let mut hot = clim.clone();
    for c in 0..crate::grid::CELLS { if hot[c * D].is_finite() { hot[c * D] += 100.0; } }
    s.set_climate(1, hot);
    s.set_background(0);
    s.set_presence(&u32s(IMICOLA_CELLS).iter().map(|&c| c as f64).collect::<Vec<_>>());
    s.fit();
    let nov0 = s.novel(0).iter().filter(|&&v| v == 1).count();
    let nov1 = s.novel(1).iter().filter(|&&v| v == 1).count();
    let land = (0..crate::grid::CELLS).filter(|&c| clim[c * D].is_finite()).count();
    assert!(nov0 < land / 2, "today, most land is inside the training range ({nov0} of {land})");
    assert_eq!(nov1, land, "100 degrees hotter, every land cell is novel");
}

#[test]
fn response_curves_span_training_range() {
    let clim = now();
    let mut s = crate::State::default();
    s.set_climate(0, clim);
    s.set_background(0);
    s.set_presence(&u32s(IMICOLA_CELLS).iter().map(|&c| c as f64).collect::<Vec<_>>());
    s.fit();
    for v in 0..D {
        let r = s.response(v);
        assert_eq!(r.len(), 100);
        assert!(r.iter().all(|p| (0.0..=1.0).contains(p)));
        let (lo, hi) = s.response_range(v);
        assert_eq!((lo, hi), (s.model.as_ref().unwrap().feats.mins[v], s.model.as_ref().unwrap().feats.maxs[v]));
    }
}

#[test]
fn block_auc_is_nan_without_training_records() {
    // 40 presence squares inside one 5-degree block: if that block is held out, nothing is left to train on.
    let clim = now();
    let base = (ROWS / 2 / 30 * 30) * COLS + 300;
    let cells: Vec<u32> = (0..40u32).map(|i| (base + (i as usize / 8) * COLS + (i as usize % 8)) as u32)
        .filter(|&c| clim[c as usize * D].is_finite()).collect();
    assert!(cells.len() >= 20, "test squares should be on land");
    let block = block_of(cells[0]);
    assert!(cells.iter().all(|&c| block_of(c) == block));
    let auc = block_auc_with(&cells, &background(), &clim, &[block]);
    assert!(auc.is_nan(), "AUC with no training records should be NaN, got {auc}");
}
