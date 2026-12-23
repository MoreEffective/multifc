//! Numeric helpers: the specialized Gaussian elimination used by the
//! wedge reduction, plus index arithmetic on the supercell.
//!
//! The elimination reproduces `ifcorder.numeric.gaussian` operation by
//! operation (same pivoting, same loops, IEEE f64 without contraction), so
//! the returned basis and transformation matrices are bit-for-bit equal to
//! the pure Python implementation.

use crate::tables::EPS;

/// `ifcorder.numeric.ind2id`: merge cell + species indices into a
/// supercell index.
#[inline]
pub fn ind2id(icell: [i32; 3], ispecies: i32, ngrid: [i32; 3], nspecies: i32) -> i32 {
    (icell[0] + (icell[1] + icell[2] * ngrid[1]) * ngrid[0]) * nspecies + ispecies
}

/// Specialized Gaussian elimination on an `row x col` row-major matrix.
///
/// Returns `(b, independent)` where `b` is the `col x col` relation matrix
/// (row-major) and `independent` the list of independent component indices.
pub fn gaussian(a: &mut [f64], row: usize, col: usize) -> (Vec<f64>, Vec<i32>) {
    let mut dependent = vec![0i32; col];
    let mut independent = vec![0i32; col];
    let mut b = vec![0.0f64; col * col];

    let mut irow: usize = 0;
    let mut ndependent: usize = 0;
    let mut nindependent: usize = 0;
    let kmax = row.min(col);
    for k in 0..kmax {
        for i in 0..row {
            if a[i * col + k].abs() < EPS {
                a[i * col + k] = 0.0;
            }
        }
        // range(irow + 1, row)
        let mut i = irow + 1;
        while i < row {
            if a[i * col + k].abs() - a[irow * col + k].abs() > EPS {
                for j in k..col {
                    let tmp = a[irow * col + j];
                    a[irow * col + j] = a[i * col + j];
                    a[i * col + j] = tmp;
                }
            }
            i += 1;
        }
        if a[irow * col + k].abs() > EPS {
            dependent[ndependent] = k as i32;
            ndependent += 1;
            let pivot = a[irow * col + k];
            // for j in range(col - 1, k, -1)
            let mut j = col;
            while j > k + 1 {
                j -= 1;
                a[irow * col + j] /= pivot;
            }
            a[irow * col + k] = 1.0;
            for i in 0..row {
                if i == irow {
                    continue;
                }
                let aik = a[i * col + k];
                let mut j = col;
                while j > k + 1 {
                    j -= 1;
                    a[i * col + j] -= aik * a[irow * col + j] / a[irow * col + k];
                }
                a[i * col + k] = 0.0;
            }
            if irow < row - 1 {
                irow += 1;
            }
        } else {
            independent[nindependent] = k as i32;
            nindependent += 1;
        }
    }

    for j in 0..nindependent {
        let indj = independent[j] as usize;
        for i in 0..ndependent {
            let d = dependent[i] as usize;
            b[d * col + j] = -a[i * col + indj];
        }
        b[indj * col + j] = 1.0;
    }
    independent.truncate(nindependent);
    (b, independent)
}

/// `ifcorder.numeric.id2ind`: map each supercell index to (cell, species).
/// Returns `(icell, ispecies)` with `icell` stored as `[i0, i1, i2]` per
/// atom, i.e. the transpose of the Python `(3, ntot)` array.
pub fn id2ind(ngrid: [i32; 3], nspecies: i32) -> (Vec<[i32; 3]>, Vec<i32>) {
    let ntot = (ngrid[0] * ngrid[1] * ngrid[2] * nspecies) as usize;
    let mut icell = vec![[0i32; 3]; ntot];
    let mut ispecies = vec![0i32; ntot];
    for ii in 0..ntot {
        let v = ii as i32;
        let tmp = v / nspecies;
        ispecies[ii] = v % nspecies;
        let q = tmp;
        icell[ii][0] = q % ngrid[0];
        let q2 = q / ngrid[0];
        icell[ii][1] = q2 % ngrid[1];
        icell[ii][2] = q2 / ngrid[1];
    }
    (icell, ispecies)
}
