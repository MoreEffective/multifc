//! Reconstruction of the full IFC set: assembly of the linear system
//! `aa` and the independent-component vector `aphilist`.
//!
//! The assembly is a scalar-arithmetic loop in the Python implementation
//! (`aa[ss, colindex] += trans[...]`), so it is reproduced here in the
//! same order.  The numerical solver (scipy's LSQR) and the final
//! matrix-vector products stay on the Python side for the exact paths, so
//! the resulting force constants are bit-for-bit equal.
//!
//! For the huge grouping=3 system the coefficient matrix has 30 million
//! columns while only a small fraction of them is nonzero.  LSQR started
//! from zero never leaves the range of A^T, so all vectors live on the
//! support of the columns; `solve_g3` therefore builds a compressed CSC
//! of the row-scaled matrix and runs a Rust port of scipy's LSQR on it.
//! That path is numerically equivalent to scipy (accepted for
//! grouping=3), not bit-identical.

use std::collections::HashMap;

use crate::tables::{decode_components, ncomp};

pub type Key = [i32; 4];

#[derive(PartialEq, Eq, PartialOrd, Ord, Clone, Copy)]
struct Entry {
    rest: [i32; 4],
    ix: i32,
    jimage: i32,
}

pub struct AssembleInput<'a> {
    pub n: usize,
    pub natoms: usize,
    pub ntot: usize,
    pub grouping: usize,
    pub nlist: usize,
    pub nirred: usize,
    pub ntotalindependent: usize,
    pub phipart: &'a [f64],
    pub irlist: &'a [i32],
    pub llist: &'a [i32],
    pub nind: &'a [i32],
    pub independentbasis: &'a [i32],
    /// Compact transformation slices: class ix occupies
    /// `trans[trans_off[ix] .. trans_off[ix+1]]` with shape
    /// `(nc, nind[ix], nequi[ix])` in C order.
    pub trans: &'a [f64],
    pub trans_off: &'a [i64],
    pub nequi: &'a [i32],
    pub keys: &'a [i32],
    pub vals: &'a [i32],
}

pub enum MatrixData {
    Dense(Vec<f64>),
    Sparse {
        rowidx: Vec<i32>,
        colidx: Vec<i32>,
        values: Vec<f64>,
    },
}

pub struct AssembleOut {
    pub aa: MatrixData,
    pub aphilist: Vec<f64>,
    pub nrows: usize,
    pub ncols: usize,
}

pub const MAXDENSE: usize = 33554432;

fn scatter_aphilist(inp: &AssembleInput) -> Vec<f64> {
    let n = inp.n;
    let nc = ncomp(n);
    let ntot = inp.ntot;
    let nlist = inp.nlist;

    // ---- scatter the finite-difference values into tuple blocks ----
    let mut scattered: HashMap<Key, Vec<f64>> = HashMap::new();
    let entry_len = 2 * (n - 1);
    for ii in 0..inp.nirred {
        let e = &inp.irlist[ii * entry_len..(ii + 1) * entry_len];
        let mut head_atoms: Key = [0; 4];
        let mut head_code: usize = 0;
        for t in 0..n - 1 {
            head_atoms[t] = e[t];
            head_code = head_code * 3 + (e[(n - 1) + t] as usize);
        }
        let base_o = head_code * 3;
        for last in 0..ntot {
            let mut key = head_atoms;
            key[n - 1] = last as i32;
            let block = scattered.entry(key).or_insert_with(|| vec![0.0f64; nc]);
            for o in 0..3 {
                block[base_o + o] = inp.phipart[(o * inp.nirred + ii) * ntot + last];
            }
        }
    }

    // ---- extract the values of the independent components ----
    let mut aphilist = Vec::with_capacity(inp.ntotalindependent);
    for ix in 0..nlist {
        let mut key: Key = [0; 4];
        for a in 0..n {
            key[a] = inp.llist[a * nlist + ix];
        }
        let block = scattered.get(&key);
        for jb in 0..inp.nind[ix] as usize {
            let code = inp.independentbasis[jb * nlist + ix] as usize;
            let comps = decode_components(n, code);
            let mut idx = 0usize;
            for c in &comps {
                idx = idx * 3 + (*c as usize);
            }
            let val = match block {
                Some(b) => b[idx],
                None => 0.0,
            };
            aphilist.push(val);
        }
    }
    aphilist
}

fn build_prefix_map(inp: &AssembleInput) -> (HashMap<Key, Vec<Entry>>, Vec<i32>) {
    let n = inp.n;
    let grouping = inp.grouping;
    let nlist = inp.nlist;
    let nkeys = inp.keys.len() / n;
    let mut by_prefix: HashMap<Key, Vec<Entry>> = HashMap::new();
    let rest_len = n - grouping;
    for k in 0..nkeys {
        let mut prefix: Key = [0; 4];
        for a in 0..grouping {
            prefix[a] = inp.keys[a * nkeys + k];
        }
        let mut rest: [i32; 4] = [0; 4];
        for a in 0..rest_len {
            rest[a] = inp.keys[(grouping + a) * nkeys + k];
        }
        by_prefix.entry(prefix).or_default().push(Entry {
            rest,
            ix: inp.vals[k],
            jimage: inp.vals[nkeys + k],
        });
    }
    for v in by_prefix.values_mut() {
        v.sort();
    }
    let naccum: Vec<i32> = {
        let mut v = Vec::with_capacity(nlist + 1);
        v.push(0);
        let mut s = 0i32;
        for ix in 0..nlist {
            s += inp.nind[ix];
            v.push(s);
        }
        v
    };
    (by_prefix, naccum)
}

/// Iterate the leading-atom groups in the order of
/// `for i0 in range(natoms) for tail in product(range(ntot), repeat=grouping-1)`.
fn leading_prefixes(
    natoms: usize,
    ntot: usize,
    grouping: usize,
    mut f: impl FnMut(&Key),
) {
    let ntail_total = ntot.pow((grouping - 1) as u32);
    for i0 in 0..natoms {
        for tail_idx in 0..ntail_total {
            let mut prefix: Key = [0; 4];
            prefix[0] = i0 as i32;
            let mut v = tail_idx;
            for a in (1..grouping).rev() {
                prefix[a] = (v % ntot) as i32;
                v /= ntot;
            }
            f(&prefix);
        }
    }
}

pub fn assemble(inp: &AssembleInput) -> AssembleOut {
    let n = inp.n;
    let nc = ncomp(n);
    let ntot = inp.ntot;
    let natoms = inp.natoms;
    let grouping = inp.grouping;
    let nrows = inp.ntotalindependent;
    let ncols = natoms * ntot.pow((grouping - 1) as u32) * nc;
    let dense = nrows * ncols <= MAXDENSE;

    let aphilist = scatter_aphilist(inp);
    let (by_prefix, naccum) = build_prefix_map(inp);

    let mut dense_aa: Vec<f64> = if dense {
        vec![0.0f64; nrows * ncols]
    } else {
        Vec::new()
    };
    let mut rowidx: Vec<i32> = Vec::new();
    let mut colidx: Vec<i32> = Vec::new();
    let mut values: Vec<f64> = Vec::new();

    let mut colindex: usize = 0;
    leading_prefixes(natoms, ntot, grouping, |prefix| {
        if let Some(entries) = by_prefix.get(prefix) {
            for tribasisindex in 0..nc {
                for e in entries.iter() {
                    let ix = e.ix as usize;
                    let first = naccum[ix] as usize;
                    let last = naccum[ix + 1] as usize;
                    let nind_ix = inp.nind[ix] as usize;
                    let neq_ix = inp.nequi[ix] as usize;
                    let base_t = inp.trans_off[ix] as usize;
                    for ss in first..last {
                        let tt = ss - first;
                        let tidx = base_t
                            + (tribasisindex * nind_ix + tt) * neq_ix
                            + e.jimage as usize;
                        let val = inp.trans[tidx];
                        if dense {
                            dense_aa[ss * ncols + colindex] += val;
                        } else {
                            rowidx.push(ss as i32);
                            colidx.push(colindex as i32);
                            values.push(val);
                        }
                    }
                }
                colindex += 1;
            }
        } else {
            colindex += nc;
        }
    });
    let aa = if dense {
        MatrixData::Dense(dense_aa)
    } else {
        MatrixData::Sparse {
            rowidx,
            colidx,
            values,
        }
    };
    AssembleOut {
        aa,
        aphilist,
        nrows,
        ncols,
    }
}

// ---------------------------------------------------------------------
// grouping=3 path: compressed CSC + LSQR
// ---------------------------------------------------------------------

struct Csc {
    m: usize,
    n: usize,
    col_ptr: Vec<i64>,
    row_idx: Vec<i32>,
    vals: Vec<f64>,
    row_scale: Vec<f64>,
}

impl Csc {
    fn matvec(&self, v: &[f64], out: &mut [f64]) {
        out[..self.m].fill(0.0);
        for j in 0..self.n {
            let vj = v[j];
            if vj != 0.0 {
                let (a, b) = (self.col_ptr[j] as usize, self.col_ptr[j + 1] as usize);
                for k in a..b {
                    out[self.row_idx[k] as usize] += self.vals[k] * vj;
                }
            }
        }
    }
    fn rmatvec(&self, u: &[f64], out: &mut [f64]) {
        for j in 0..self.n {
            let (a, b) = (self.col_ptr[j] as usize, self.col_ptr[j + 1] as usize);
            let mut acc = 0.0f64;
            for k in a..b {
                acc += self.vals[k] * u[self.row_idx[k] as usize];
            }
            out[j] = acc;
        }
    }
}

/// LAPACK dnrm2-style norm (scaled accumulation).
fn norm2(v: &[f64]) -> f64 {
    let mut scale = 0.0f64;
    let mut ssq = 1.0f64;
    for &x in v {
        if x != 0.0 {
            let ax = x.abs();
            if scale < ax {
                let r = scale / ax;
                ssq = 1.0 + ssq * r * r;
                scale = ax;
            } else {
                let r = ax / scale;
                ssq += r * r;
            }
        }
    }
    scale * ssq.sqrt()
}

fn sym_ortho(a: f64, b: f64) -> (f64, f64, f64) {
    let sign = |x: f64| -> f64 {
        if x > 0.0 {
            1.0
        } else if x < 0.0 {
            -1.0
        } else {
            0.0
        }
    };
    if b == 0.0 {
        (sign(a), 0.0, a.abs())
    } else if a == 0.0 {
        (0.0, sign(b), b.abs())
    } else if b.abs() > a.abs() {
        let tau = a / b;
        let s = sign(b) / (1.0 + tau * tau).sqrt();
        let c = s * tau;
        let r = b / s;
        (c, s, r)
    } else {
        let tau = b / a;
        let c = sign(a) / (1.0 + tau * tau).sqrt();
        let s = c * tau;
        let r = a / c;
        (c, s, r)
    }
}

struct LsqrResult {
    x: Vec<f64>,
    istop: i32,
    itn: usize,
}

/// LSQR (Paige & Saunders) with scipy's default stopping rules,
/// damp = 0, x0 = None, calc_var = False.
#[allow(unused_assignments)]
fn lsqr(csc: &Csc, atol: f64, btol: f64, conlim: f64, iter_lim: usize) -> LsqrResult {
    let m = csc.m;
    let n = csc.n;
    let mut u = vec![1.0f64; m];
    let bnorm = (m as f64).sqrt();
    let mut x = vec![0.0f64; n];
    let mut beta = bnorm;
    let mut v = vec![0.0f64; n];
    let mut alfa;
    if beta > 0.0 {
        let inv = 1.0 / beta;
        for ui in u.iter_mut() {
            *ui = inv * *ui;
        }
        csc.rmatvec(&u, &mut v);
        alfa = norm2(&v);
    } else {
        v = x.clone();
        alfa = 0.0;
    }
    if alfa > 0.0 {
        let inv = 1.0 / alfa;
        for vj in v.iter_mut() {
            *vj = inv * *vj;
        }
    }
    let mut w = v.clone();
    let mut rhobar = alfa;
    let mut phibar = beta;
    let mut rnorm = beta;
    let mut arnorm = alfa * beta;
    let mut itn = 0usize;
    let mut istop = 0i32;
    if arnorm == 0.0 {
        return LsqrResult { x, istop, itn };
    }
    let ctol = if conlim > 0.0 { 1.0 / conlim } else { 0.0 };
    let mut anorm = 0.0f64;
    let mut acond = 0.0f64;
    let mut ddnorm = 0.0f64;
    let mut xxnorm = 0.0f64;
    let mut z = 0.0f64;
    let mut cs2 = -1.0f64;
    let mut sn2 = 0.0f64;
    let mut y = vec![0.0f64; m];
    let mut rvec = vec![0.0f64; n];
    let eps = f64::EPSILON;

    while itn < iter_lim {
        itn += 1;
        csc.matvec(&v, &mut y);
        for i in 0..m {
            u[i] = y[i] - alfa * u[i];
        }
        beta = norm2(&u);
        if beta > 0.0 {
            let inv = 1.0 / beta;
            for ui in u.iter_mut() {
                *ui = inv * *ui;
            }
            anorm = (anorm * anorm + alfa * alfa + beta * beta).sqrt();
            csc.rmatvec(&u, &mut rvec);
            for j in 0..n {
                v[j] = rvec[j] - beta * v[j];
            }
            alfa = norm2(&v);
            if alfa > 0.0 {
                let inv = 1.0 / alfa;
                for vj in v.iter_mut() {
                    *vj = inv * *vj;
                }
            }
        }
        let rhobar1 = rhobar;
        let (cs, sn, rho) = sym_ortho(rhobar1, beta);
        let theta = sn * alfa;
        rhobar = -cs * alfa;
        let phi = cs * phibar;
        phibar = sn * phibar;
        let tau = sn * phi;
        let t1 = phi / rho;
        let t2 = -theta / rho;
        // ddnorm += ||(1/rho) * w||^2
        let inv_rho = 1.0 / rho;
        let mut scale = 0.0f64;
        let mut ssq = 1.0f64;
        for j in 0..n {
            let val = inv_rho * w[j];
            if val != 0.0 {
                let ax = val.abs();
                if scale < ax {
                    let r = scale / ax;
                    ssq = 1.0 + ssq * r * r;
                    scale = ax;
                } else {
                    let r = ax / scale;
                    ssq += r * r;
                }
            }
        }
        let dk_norm = scale * ssq.sqrt();
        ddnorm += dk_norm * dk_norm;
        // x = x + t1*w ; w = v + t2*w
        for j in 0..n {
            let wj = w[j];
            x[j] = x[j] + t1 * wj;
            w[j] = v[j] + t2 * wj;
        }
        let delta = sn2 * rho;
        let gambar = -cs2 * rho;
        let rhs = phi - delta * z;
        let zbar = rhs / gambar;
        let xnorm = (xxnorm + zbar * zbar).sqrt();
        let gamma = (gambar * gambar + theta * theta).sqrt();
        cs2 = gambar / gamma;
        sn2 = theta / gamma;
        z = rhs / gamma;
        xxnorm += z * z;

        acond = anorm * ddnorm.sqrt();
        let res1 = phibar * phibar;
        rnorm = res1.sqrt();
        arnorm = alfa * tau.abs();

        let test1 = rnorm / bnorm;
        let test2 = arnorm / (anorm * rnorm + eps);
        let test3 = 1.0 / (acond + eps);
        let t1t = test1 / (1.0 + anorm * xnorm / bnorm);
        let rtol = btol + atol * anorm * xnorm / bnorm;
        if itn >= iter_lim {
            istop = 7;
        }
        if 1.0 + test3 <= 1.0 {
            istop = 6;
        }
        if 1.0 + test2 <= 1.0 {
            istop = 5;
        }
        if 1.0 + t1t <= 1.0 {
            istop = 4;
        }
        if test3 <= ctol {
            istop = 3;
        }
        if test2 <= atol {
            istop = 2;
        }
        if test1 <= rtol {
            istop = 1;
        }
        if istop != 0 {
            break;
        }
    }
    let _ = arnorm;
    LsqrResult { x, istop, itn }
}

pub struct G3Out {
    pub aphilist: Vec<f64>,
    pub istop: i32,
    pub itn: usize,
    pub nrows: usize,
    pub ncols: usize,
    pub nnz: usize,
    pub nactive: usize,
}

/// grouping=3 fast path: assemble aphilist, compress the row-scaled
/// coefficient matrix to the nonzero columns, run LSQR and apply the
/// compensation.  Only used when the system is huge (ncols >= 1e6).
pub fn solve_g3(inp: &AssembleInput, atol: f64, btol: f64, conlim: f64) -> G3Out {
    let n = inp.n;
    let nc = ncomp(n);
    let ntot = inp.ntot;
    let natoms = inp.natoms;
    let grouping = inp.grouping;
    let nrows = inp.ntotalindependent;
    let ncols_total = natoms * ntot.pow((grouping - 1) as u32) * nc;

    let mut aphilist = scatter_aphilist(inp);
    let (by_prefix, naccum) = build_prefix_map(inp);
    let row_scale = aphilist.clone();

    let mut col_ptr: Vec<i64> = vec![0];
    let mut row_idx: Vec<i32> = Vec::new();
    let mut vals: Vec<f64> = Vec::new();
    let mut colbuf = vec![0.0f64; nrows];
    leading_prefixes(natoms, ntot, grouping, |prefix| {
        if let Some(entries) = by_prefix.get(prefix) {
            for tribasisindex in 0..nc {
                colbuf.fill(0.0);
                for e in entries.iter() {
                    let ix = e.ix as usize;
                    let first = naccum[ix] as usize;
                    let last = naccum[ix + 1] as usize;
                    let nind_ix = inp.nind[ix] as usize;
                    let neq_ix = inp.nequi[ix] as usize;
                    let base_t = inp.trans_off[ix] as usize;
                    for ss in first..last {
                        let tt = ss - first;
                        let tidx = base_t
                            + (tribasisindex * nind_ix + tt) * neq_ix
                            + e.jimage as usize;
                        colbuf[ss] += inp.trans[tidx];
                    }
                }
                let start = vals.len();
                for r in 0..nrows {
                    let v = colbuf[r];
                    if v != 0.0 {
                        row_idx.push(r as i32);
                        vals.push(row_scale[r] * v);
                    }
                }
                if vals.len() > start {
                    col_ptr.push(vals.len() as i64);
                }
            }
        }
    });
    let nactive = col_ptr.len() - 1;
    let nnz = vals.len();
    let csc = Csc {
        m: nrows,
        n: nactive,
        col_ptr,
        row_idx,
        vals,
        row_scale,
    };
    let iter_lim = if nactive == 0 { 0 } else { 2 * nactive };
    let res = lsqr(&csc, atol, btol, conlim, iter_lim);

    // multiplier = -x ; compensation = diag * (bbs @ multiplier)
    let mut mult = res.x;
    for x in mult.iter_mut() {
        *x = -*x;
    }
    let mut y = vec![0.0f64; nrows];
    csc.matvec(&mult, &mut y);
    for i in 0..nrows {
        let comp = csc.row_scale[i] * y[i];
        aphilist[i] += comp;
    }
    G3Out {
        aphilist,
        istop: res.istop,
        itn: res.itn,
        nrows,
        ncols: ncols_total,
        nnz,
        nactive,
    }
}
