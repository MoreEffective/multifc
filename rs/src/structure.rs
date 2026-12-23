//! Structural helpers: the automatic cutoff radius.

/// `ifcorder.structure.calc_frange` in Rust.  Returns `(frange, warned)`.
pub fn calc_frange(natoms: usize, ntot: usize, dmin: &[f64], n: usize) -> (f64, bool) {
    let mut tonth: Vec<f64> = Vec::with_capacity(natoms);
    let mut warned = false;
    for i in 0..natoms {
        let mut ds: Vec<f64> = dmin[i * ntot..(i + 1) * ntot].to_vec();
        ds.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mut u: Vec<f64> = Vec::new();
        for &j in &ds {
            let mut found = false;
            for &k in &u {
                // np.allclose(k, j) with default rtol=1e-5, atol=1e-8
                if (k - j).abs() <= 1e-8 + 1e-5 * j.abs() {
                    found = true;
                    break;
                }
            }
            if !found {
                u.push(j);
            }
        }
        if n + 1 < u.len() {
            tonth.push(0.5 * (u[n] + u[n + 1]));
        } else {
            warned = true;
            let mx = u.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            tonth.push(1.1 * mx);
        }
    }
    let mx = tonth.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    (mx, warned)
}
