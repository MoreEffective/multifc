//! Symmetry-related numeric kernels.
//!
//! Only `map_supercell` lives here: the spglib call itself stays in Python
//! (it is a single cheap call), and the rotations/translations it produced
//! are handed over as buffers.

/// A 3x3 lattice matrix stored row-major, as NumPy holds it
/// (`lattvec[i, j]` is component `i` of lattice vector `j`).
pub type Mat3 = [[f64; 3]; 3];

pub fn mat3_from_flat(v: &[f64]) -> Mat3 {
    [
        [v[0], v[1], v[2]],
        [v[3], v[4], v[5]],
        [v[6], v[7], v[8]],
    ]
}

/// Solve a 3x3 linear system by Gaussian elimination with partial pivoting.
///
/// Only used to convert Cartesian coordinates back to fractional ones
/// before rounding to an integer cell index; those indices are validated
/// against a 1e-4 tolerance, so round-off differences of one ulp are
/// irrelevant.
fn solve3(a: Mat3, b: [f64; 3]) -> [f64; 3] {
    let mut lu = a;
    let mut x = b;
    for k in 0..3 {
        let mut p = k;
        let mut maxv = lu[k][k].abs();
        for i in (k + 1)..3 {
            let v = lu[i][k].abs();
            if v > maxv {
                maxv = v;
                p = i;
            }
        }
        if p != k {
            lu.swap(k, p);
            x.swap(k, p);
        }
        let pivot = lu[k][k];
        for i in (k + 1)..3 {
            let f = lu[i][k] / pivot;
            lu[i][k] = f;
            for j in (k + 1)..3 {
                lu[i][j] -= f * lu[k][j];
            }
            x[i] -= f * x[k];
        }
    }
    let mut out = [0.0f64; 3];
    for k in (0..3).rev() {
        let mut s = x[k];
        for j in (k + 1)..3 {
            s -= lu[k][j] * out[j];
        }
        out[k] = s / lu[k][k];
    }
    out
}

#[inline]
fn cround(x: f64) -> f64 {
    if x >= 0.0 {
        (x + 0.5).floor()
    } else {
        (x - 0.5).ceil()
    }
}

/// Python `int(x)` after `_cround`: the rounded value is integral, so the
/// conversion to i32 is exact.
#[inline]
fn cround_i32(x: f64) -> i32 {
    cround(x) as i32
}

/// `SymmetryOperations.map_supercell` in Rust.
///
/// * `unit_latt`: 3x3 lattice matrix of the unit cell (columns = vectors)
/// * `unit_pos`: fractional positions of the unit cell, `n_unit * 3`
/// * `sp_latt`, `sp_pos`: same for the supercell, `n_sp * 3` positions
/// * `ngrid`: supercell repetitions `[na, nb, nc]`
/// * `rot`, `trans`: fractional rotations `(nsyms, 3, 3)` and translations
///   `(nsyms, 3)`
/// * `crot`, `ctrans`: Cartesian counterparts
///
/// Returns the atom permutation `(nsyms, n_sp)` in C order.
pub fn map_supercell(
    unit_latt: &Mat3,
    unit_pos: &[[f64; 3]],
    sp_latt: &Mat3,
    sp_pos: &[[f64; 3]],
    ngrid: [i32; 3],
    nsyms: usize,
    crot: &[f64],
    ctrans: &[f64],
) -> Vec<i32> {
    let natoms = unit_pos.len();
    let ntot = sp_pos.len();
    let _ = ngrid;
    // motif[ii][i]: Cartesian coordinates of species ii of the unit cell.
    // Computed with the same expression (and summation order) as the
    // Python implementation.
    let mut motif = vec![[0.0f64; 3]; natoms];
    for i in 0..natoms {
        let p = unit_pos[i];
        for ii in 0..3 {
            motif[i][ii] = p[0] * unit_latt[ii][0]
                + p[1] * unit_latt[ii][1]
                + p[2] * unit_latt[ii][2];
        }
    }

    // Cartesian coordinates of the supercell atoms.
    let mut car = vec![[0.0f64; 3]; ntot];
    for i in 0..ntot {
        let p = sp_pos[i];
        for ii in 0..3 {
            car[i][ii] = p[0] * sp_latt[ii][0]
                + p[1] * sp_latt[ii][1]
                + p[2] * sp_latt[ii][2];
        }
    }

    let mut nruter = vec![0i32; nsyms * ntot];
    for i in 0..ntot {
        // apply_all: Cartesian image of atom i under every symmetry.
        let mut car_sym = vec![[0.0f64; 3]; nsyms];
        for isym in 0..nsyms {
            let r = &crot[isym * 9..isym * 9 + 9];
            let t = &ctrans[isym * 3..isym * 3 + 3];
            for jj in 0..3 {
                let mut acc = 0.0f64;
                acc += r[jj * 3] * car[i][0];
                acc += r[jj * 3 + 1] * car[i][1];
                acc += r[jj * 3 + 2] * car[i][2];
                acc += t[jj];
                car_sym[isym][jj] = acc;
            }
        }
        for isym in 0..nsyms {
            let mut found = false;
            for ii in 0..natoms {
                let tmp = [
                    car_sym[isym][0] - motif[ii][0],
                    car_sym[isym][1] - motif[ii][1],
                    car_sym[isym][2] - motif[ii][2],
                ];
                let sol = solve3(*unit_latt, tmp);
                let mut vec = [
                    cround_i32(sol[0]),
                    cround_i32(sol[1]),
                    cround_i32(sol[2]),
                ];
                let diff = (vec[0] as f64 - sol[0]).abs()
                    + (vec[1] as f64 - sol[1]).abs()
                    + (vec[2] as f64 - sol[2]).abs();
                for ll in 0..3 {
                    vec[ll] = vec[ll].rem_euclid(ngrid[ll]);
                }
                if diff < 1e-4 {
                    // ind2id with nspecies = natoms
                    nruter[isym * ntot + i] = (vec[0]
                        + (vec[1] + vec[2] * ngrid[1]) * ngrid[0])
                        * natoms as i32
                        + ii as i32;
                    found = true;
                    break;
                }
            }
            if !found {
                panic!(
                    "Error: equivalent atom not found for isym={0}, atom={1}",
                    isym, i
                );
            }
        }
    }
    nruter
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solve3_case() {
        let a = mat3_from_flat(&[
            0.0,
            0.2733838804875751,
            0.2733838804875751,
            0.2733838804875751,
            0.0,
            0.2733838804875751,
            0.2733838804875751,
            0.2733838804875751,
            0.0,
        ]);
        let b = [0.0, 0.2733838804875751, 0.2733838804875751];
        let x = solve3(a, b);
        println!("solve3 -> {:?}", x);
        assert!((x[0] - 1.0).abs() < 1e-12);
    }
}
