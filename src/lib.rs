//! range: MaxEnt species distribution models, following elapid 1.0.4.
//!
//! The page talks to one static `State` through the exported functions below. Climate grids
//! go in by slot (0 = today), presence cells by index (row * 510 + col), and maps come out as
//! f32 per grid cell, NaN at sea.
pub mod features;
pub mod fit;
pub mod grid;

#[cfg(test)]
mod tests;

use fit::{block_cv_auc, Model, Rng};
use grid::{CELLS, D};

pub const N_BACKGROUND: usize = 10_000;
pub const SLOTS: usize = 5;
pub const RESPONSE_POINTS: usize = 100;

#[derive(Default)]
pub struct State {
    pub input: Vec<f64>,
    pub clim: Vec<Vec<f64>>,
    pub bg: Vec<u32>,
    pub cells: Vec<u32>,
    pub model: Option<Model>,
    pub pred: Vec<f32>,
    pub nov: Vec<u8>,
    pub resp: Vec<f32>,
}

impl State {
    pub fn set_climate(&mut self, slot: usize, values: Vec<f64>) {
        assert_eq!(values.len(), CELLS * D);
        if self.clim.len() < SLOTS { self.clim.resize(SLOTS, Vec::new()); }
        self.clim[slot] = values;
    }

    fn is_land(&self, c: usize) -> bool { self.clim[0][c * D].is_finite() }

    /// 10,000 land cells drawn without replacement, sorted.
    pub fn set_background(&mut self, seed: u64) {
        let mut land: Vec<u32> = (0..CELLS).filter(|&c| self.is_land(c)).map(|c| c as u32).collect();
        let mut rng = Rng::new(seed);
        let m = N_BACKGROUND.min(land.len());
        for i in 0..m {
            let j = i + (rng.next() % (land.len() - i) as u64) as usize;
            land.swap(i, j);
        }
        land.truncate(m);
        land.sort_unstable();
        self.bg = land;
    }

    /// Presence cells, deduplicated, land only.
    pub fn set_presence(&mut self, cells: &[f64]) {
        let mut v: Vec<u32> = cells.iter().map(|&c| c as u32).filter(|&c| (c as usize) < CELLS && self.is_land(c as usize)).collect();
        v.sort_unstable();
        v.dedup();
        self.cells = v;
    }

    fn rows(&self, slot: usize, cells: &[u32]) -> Vec<f64> {
        cells.iter().flat_map(|&c| self.clim[slot][c as usize * D..c as usize * D + D].to_vec()).collect()
    }

    pub fn fit(&mut self) {
        let mut x = self.rows(0, &self.cells);
        x.extend(self.rows(0, &self.bg));
        let mut y = vec![1u8; self.cells.len()];
        y.extend(vec![0u8; self.bg.len()]);
        self.model = Some(fit::fit(&x, y.len(), D, &y));
    }

    pub fn block_auc(&self) -> f64 { block_cv_auc(&self.cells, &self.bg, &self.clim[0], 1) }

    /// Suitability for every grid cell under a climate slot; NaN at sea.
    pub fn predict(&mut self, slot: usize) -> &[f32] {
        let m = self.model.as_ref().expect("fit first");
        let land: Vec<u32> = (0..CELLS as u32).filter(|&c| self.is_land(c as usize)).collect();
        let p = m.predict(&self.rows(slot, &land), land.len());
        self.pred = vec![f32::NAN; CELLS];
        for (i, &c) in land.iter().enumerate() { self.pred[c as usize] = p[i]; }
        &self.pred
    }

    /// 1 where any variable lies outside the range the model was trained on.
    pub fn novel(&mut self, slot: usize) -> &[u8] {
        let f = &self.model.as_ref().expect("fit first").feats;
        let clim = &self.clim[slot];
        self.nov = (0..CELLS)
            .map(|c| {
                let v = &clim[c * D..c * D + D];
                (v[0].is_finite() && (0..D).any(|j| v[j] < f.mins[j] || v[j] > f.maxs[j])) as u8
            })
            .collect();
        &self.nov
    }

    /// Suitability across the training range of one variable, the others at their median
    /// over the presence cells.
    pub fn response(&mut self, var: usize) -> &[f32] {
        let m = self.model.as_ref().expect("fit first");
        let mut med = vec![0.0; D];
        for j in 0..D {
            let mut v: Vec<f64> = self.cells.iter().map(|&c| self.clim[0][c as usize * D + j]).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            med[j] = v[v.len() / 2];
        }
        let (lo, hi) = (m.feats.mins[var], m.feats.maxs[var]);
        let mut x = Vec::with_capacity(RESPONSE_POINTS * D);
        for i in 0..RESPONSE_POINTS {
            let mut row = med.clone();
            row[var] = lo + (hi - lo) * i as f64 / (RESPONSE_POINTS - 1) as f64;
            x.extend(row);
        }
        self.resp = m.predict(&x, RESPONSE_POINTS);
        &self.resp
    }

    pub fn response_range(&self, var: usize) -> (f64, f64) {
        let f = &self.model.as_ref().expect("fit first").feats;
        (f.mins[var], f.maxs[var])
    }
}

// ---- WebAssembly exports: a single static State, used from one worker thread. ----

static mut STATE: Option<State> = None;
static mut RANGE: [f64; 2] = [0.0; 2];

#[allow(static_mut_refs)]
fn st() -> &'static mut State {
    unsafe { STATE.get_or_insert_with(State::default) }
}

#[no_mangle]
pub extern "C" fn input_buffer(len: u32) -> *mut f64 {
    let s = st();
    s.input = vec![0.0; len as usize];
    s.input.as_mut_ptr()
}

/// Copies CELLS * 6 climate values (cell-major, NaN at sea) from the input buffer into a slot.
#[no_mangle]
pub extern "C" fn set_climate(slot: u32) {
    let s = st();
    let v = std::mem::take(&mut s.input);
    s.set_climate(slot as usize, v);
}

#[no_mangle]
pub extern "C" fn set_background(seed: u32) { st().set_background(seed as u64) }

/// Takes n cell indices from the input buffer; returns how many are on land.
#[no_mangle]
pub extern "C" fn set_presence(n: u32) -> u32 {
    let s = st();
    let v = s.input[..n as usize].to_vec();
    s.set_presence(&v);
    s.cells.len() as u32
}

#[no_mangle]
pub extern "C" fn fit() { st().fit() }

#[no_mangle]
pub extern "C" fn block_auc() -> f64 { st().block_auc() }

#[no_mangle]
pub extern "C" fn predict(slot: u32) -> *const f32 { st().predict(slot as usize).as_ptr() }

#[no_mangle]
pub extern "C" fn predict_len() -> u32 { CELLS as u32 }

#[no_mangle]
pub extern "C" fn novel(slot: u32) -> *const u8 { st().novel(slot as usize).as_ptr() }

#[no_mangle]
pub extern "C" fn response(var: u32) -> *const f32 { st().response(var as usize).as_ptr() }

#[no_mangle]
#[allow(static_mut_refs)]
pub extern "C" fn response_range(var: u32) -> *const f64 {
    let (lo, hi) = st().response_range(var as usize);
    unsafe {
        RANGE = [lo, hi];
        RANGE.as_ptr()
    }
}
