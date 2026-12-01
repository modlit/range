//! The climate grid: 510 x 312 cells of 10 arc-minutes from (-25 E, 72 N), six variables.

pub const COLS: usize = 510;
pub const ROWS: usize = 312;
pub const CELLS: usize = COLS * ROWS;
/// Climate variables per cell: bio1, bio5, bio6, bio12, bio15, bio17.
pub const D: usize = 6;
pub const MISSING: i16 = -32768;

/// Decodes a scenario file (little-endian int16, variable-major) into cells x D values,
/// NaN at sea.
pub fn decode_climate(bytes: &[u8], scale: &[f64], offset: &[f64]) -> Vec<f64> {
    assert_eq!(bytes.len(), D * CELLS * 2, "climate file size");
    let mut out = vec![f64::NAN; CELLS * D];
    for v in 0..D {
        for c in 0..CELLS {
            let i = (v * CELLS + c) * 2;
            let q = i16::from_le_bytes([bytes[i], bytes[i + 1]]);
            if q != MISSING {
                out[c * D + v] = q as f64 * scale[v] + offset[v];
            }
        }
    }
    // A cell is land only if every variable is present.
    for c in 0..CELLS {
        if out[c * D..c * D + D].iter().any(|x| x.is_nan()) {
            out[c * D..c * D + D].fill(f64::NAN);
        }
    }
    out
}
