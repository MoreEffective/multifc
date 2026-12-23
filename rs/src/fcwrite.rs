//! Formatting and writing of the force constant files.
//!
//! Reproduces `ifcorder.write_ifcs` byte for byte: the block geometry
//! (candidate tuples, the choice of periodic images, the relative
//! vectors), the ordering of the blocks and the exact number formatting
//! of Python (`{:>20.10e}`, `{:>20.10f}`, `{:>15.10e}`, `{:>22.15f}`).

use std::collections::HashMap;
use std::fmt::Write as FmtWrite;

use crate::tables::ncomp;

type Key = [i32; 4];

const SHIFTS27: [[i32; 3]; 27] = {
    let mut out = [[0i32; 3]; 27];
    let mut idx = 0;
    let mut a = -1;
    while a < 2 {
        let mut b = -1;
        while b < 2 {
            let mut c = -1;
            while c < 2 {
                out[idx] = [a, b, c];
                idx += 1;
                c += 1;
            }
            b += 1;
        }
        a += 1;
    }
    out
};

/// Append a float formatted like Python's `"{:>width$.prec e}"`.
fn push_exp(out: &mut String, scratch: &mut String, v: f64, prec: usize, width: usize) {
    scratch.clear();
    let _ = write!(scratch, "{:.*e}", prec, v);
    let (mant, exp) = scratch.split_once('e').unwrap();
    let e: i32 = exp.parse().unwrap();
    let sign = if e < 0 { '-' } else { '+' };
    let abs_e = e.abs();
    let exp_digits = if abs_e < 100 { 2 } else if abs_e < 1000 { 3 } else { 4 };
    let total = mant.len() + 2 + exp_digits;
    if total < width {
        out.push_str(&" ".repeat(width - total));
    }
    out.push_str(mant);
    out.push('e');
    out.push(sign);
    if abs_e < 10 {
        out.push('0');
    }
    let _ = write!(out, "{}", abs_e);
}

/// Append a float formatted like Python's `"{:>width$.prec f}"`.
fn push_fixed(out: &mut String, scratch: &mut String, v: f64, prec: usize, width: usize) {
    scratch.clear();
    let _ = write!(scratch, "{:.*}", prec, v);
    if scratch.len() < width {
        out.push_str(&" ".repeat(width - scratch.len()));
    }
    out.push_str(scratch);
}

/// Format a float like Python's `"{:>width$.prec f}"` (allocating).
pub fn fmt_fixed(v: f64, prec: usize, width: usize) -> String {
    let mut out = String::new();
    let mut scratch = String::new();
    push_fixed(&mut out, &mut scratch, v, prec, width);
    out
}

fn fmt_int(v: i64, width: usize) -> String {
    let s = v.to_string();
    if s.len() >= width {
        s
    } else {
        format!("{}{}", " ".repeat(width - s.len()), s)
    }
}

#[inline]
fn d2cart(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy) + dz * dz
}

/// mat3 (row-major, columns = lattice vectors) times a length-3 vector.
#[inline]
fn matvec3(l: &[f64; 9], v: &[f64; 3]) -> [f64; 3] {
    let mut out = [0.0f64; 3];
    for r in 0..3 {
        out[r] = l[r * 3] * v[0] + l[r * 3 + 1] * v[1] + l[r * 3 + 2] * v[2];
    }
    out
}

pub struct WriteFcInput<'a> {
    pub order: usize,
    pub natoms: usize,
    pub ntot: usize,
    pub na: usize,
    pub nb: usize,
    pub nc: usize,
    pub lattvec: &'a [f64],   // 9
    pub positions: &'a [[f64; 3]], // ntot
    pub dmin: &'a [f64],      // ntot*ntot
    pub nequi: &'a [i32],     // ntot*ntot
    pub shifts: &'a [i32],    // ntot*ntot*maxequi_in
    pub maxequi_in: usize,
    pub frange: f64,
    pub keys: &'a [i32],      // n * nkeys
    pub vals: &'a [f64],      // nkeys * nc
    pub filename: &'a str,
}

struct Phi {
    map: HashMap<Key, usize>,
    vals: Vec<f64>,
}

impl Phi {
    fn new(n: usize, keys: &[i32], vals: &[f64]) -> Self {
        let nkeys = keys.len() / n;
        let mut map = HashMap::with_capacity(nkeys * 2);
        for k in 0..nkeys {
            let mut key: Key = [0; 4];
            for a in 0..n {
                key[a] = keys[a * nkeys + k];
            }
            map.insert(key, k);
        }
        Phi {
            map,
            vals: vals.to_vec(),
        }
    }

    fn row(&self, key: &Key) -> Option<usize> {
        self.map.get(key).copied()
    }
}

pub fn write_ifcs(inp: &WriteFcInput) -> std::io::Result<usize> {
    if inp.order == 2 {
        return write_ifcs_phonopy(inp);
    }
    write_ifcs_blocks(inp)
}

fn write_ifcs_blocks(inp: &WriteFcInput) -> std::io::Result<usize> {
    let n = inp.order;
    let nc = ncomp(n);
    let ntot = inp.ntot;
    let natoms = inp.natoms;
    let phi = Phi::new(n, inp.keys, inp.vals);
    let mut l = [0.0f64; 9];
    l.copy_from_slice(inp.lattvec);
    let frange2 = inp.frange * inp.frange;

    // pair_combinations(n): (p, q) 1-based among the atoms other than
    // the first one.
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for p in 1..n {
        for q in (p + 1)..n {
            pairs.push((p, q));
        }
    }

    // Component label strings, in itertools.product order.
    let mut comp_lines: Vec<String> = Vec::with_capacity(nc);
    let comp_digits: Vec<Vec<usize>> = (0..nc)
        .map(|mut idx| {
            let mut d = vec![0usize; n];
            for r in (0..n).rev() {
                d[r] = idx % 3;
                idx /= 3;
            }
            d
        })
        .collect();
    for d in &comp_digits {
        let mut s = String::new();
        for (k, c) in d.iter().enumerate() {
            if k > 0 {
                s.push(' ');
            }
            s.push_str(&fmt_int((*c + 1) as i64, 2));
        }
        comp_lines.push(s);
    }

    let mut out = String::new();
    let mut body = String::new();
    let mut scratch = String::new();
    let mut nblocks: usize = 0;
    let npairs = pairs.len();
    let mut pairs_arr = [(0usize, 0usize); 3];
    for (i, p) in pairs.iter().enumerate() {
        pairs_arr[i] = *p;
    }
    let _ = npairs;

    for i0 in 0..natoms {
        let cand: Vec<usize> = (0..ntot)
            .filter(|&k| inp.dmin[i0 * ntot + k] < inp.frange)
            .collect();
        let m = cand.len();
        let total = m.pow((n - 1) as u32);
        for combo_idx in 0..total {
            let mut tuple_: Key = [0; 4];
            tuple_[0] = i0 as i32;
            let mut v = combo_idx;
            for r in (1..n).rev() {
                tuple_[r] = cand[v % m] as i32;
                v /= m;
            }
            // Shiftsets for the atoms after the first, on the stack.
            let mut shiftbuf = [[[0i32; 3]; 27]; 3];
            let mut counts = [0usize; 3];
            for atom in 1..n {
                let a = tuple_[atom] as usize;
                let mm = inp.nequi[i0 * ntot + a] as usize;
                counts[atom - 1] = mm;
                for j in 0..mm {
                    let s = inp.shifts[(i0 * ntot + a) * inp.maxequi_in + j] as usize;
                    shiftbuf[atom - 1][j] = SHIFTS27[s];
                }
            }
            let mut total_sh = 1usize;
            for r in 0..n - 1 {
                total_sh *= counts[r];
            }
            let mut d2min = f64::INFINITY;
            let mut best = [[0i32; 3]; 3];
            for sh_idx in 0..total_sh {
                let mut v = sh_idx;
                let mut cars = [[0.0f64; 3]; 3];
                for r in (0..n - 1).rev() {
                    let c = shiftbuf[r][v % counts[r]];
                    v /= counts[r];
                    let atom = tuple_[r + 1] as usize;
                    let p = inp.positions[atom];
                    let sv = [
                        c[0] as f64 + p[0],
                        c[1] as f64 + p[1],
                        c[2] as f64 + p[2],
                    ];
                    cars[r] = matvec3(&l, &sv);
                }
                let mut d2 = 0.0f64;
                for k in 0..npairs {
                    let (pp, qq) = pairs_arr[k];
                    let d = d2cart(&cars[pp - 1], &cars[qq - 1]);
                    if d > d2 {
                        d2 = d;
                    }
                }
                if d2 < d2min {
                    d2min = d2;
                    // remember the shifts of this combination
                    let mut v2 = sh_idx;
                    // decode again in the same order (last coordinate fastest)
                    let mut tmp = [[0i32; 3]; 3];
                    for r in (0..n - 1).rev() {
                        tmp[r] = shiftbuf[r][v2 % counts[r]];
                        v2 /= counts[r];
                    }
                    best = tmp;
                    let _ = &mut v;
                }
            }
            if d2min >= frange2 {
                continue;
            }
            nblocks += 1;
            let mut atom_indices: [i64; 4] = [0; 4];
            atom_indices[0] = i0 as i64;
            for atom in 1..n {
                atom_indices[atom] = (tuple_[atom] as usize % natoms) as i64;
            }
            body.push('\n');
            body.push_str(&fmt_int(nblocks as i64, 5));
            body.push('\n');
            for mm in 0..n - 1 {
                let atom = tuple_[mm + 1] as usize;
                let origin = inp.positions[atom_indices[mm + 1] as usize];
                let p = inp.positions[atom];
                let sv = [
                    best[mm][0] as f64 + p[0] - origin[0],
                    best[mm][1] as f64 + p[1] - origin[1],
                    best[mm][2] as f64 + p[2] - origin[2],
                ];
                let rv = matvec3(&l, &sv);
                push_exp(&mut body, &mut scratch, 10.0 * rv[0], 10, 15);
                body.push(' ');
                push_exp(&mut body, &mut scratch, 10.0 * rv[1], 10, 15);
                body.push(' ');
                push_exp(&mut body, &mut scratch, 10.0 * rv[2], 10, 15);
                body.push('\n');
            }
            {
                let mut first = true;
                for k in 0..n {
                    if !first {
                        body.push(' ');
                    }
                    first = false;
                    body.push_str(&fmt_int(atom_indices[k] + 1, 6));
                }
                body.push('\n');
            }
            let row = phi.row(&tuple_);
            for c in 0..nc {
                body.push_str(&comp_lines[c]);
                body.push(' ');
                let value = match row {
                    Some(r) => phi.vals[r * nc + c],
                    None => 0.0,
                };
                if n == 3 {
                    push_exp(&mut body, &mut scratch, value, 10, 20);
                } else {
                    push_fixed(&mut body, &mut scratch, value, 10, 20);
                }
                body.push('\n');
            }
        }
    }
    out.push_str(&fmt_int(nblocks as i64, 5));
    out.push('\n');
    out.push_str(&body);
    std::fs::write(inp.filename, out.as_bytes())?;
    Ok(out.len())
}

fn write_ifcs_phonopy(inp: &WriteFcInput) -> std::io::Result<usize> {
    let ntot = inp.ntot;
    let na = inp.na;
    let nb = inp.nb;
    let nc_grid = inp.nc;
    let natoms = ntot / (na * nb * nc_grid);
    let phi = Phi::new(2, inp.keys, inp.vals);

    // normalization_permutation(sposcar): and rollaxis(indices, 3, 0).flatten()
    // indices are the internal atom indices reshaped (nc, nb, na, natoms);
    // the normalized order lists atoms as (iat, k, j, i).
    let mut order2internal: Vec<usize> = Vec::with_capacity(ntot);
    for iat in 0..natoms {
        for k in 0..nc_grid {
            for j in 0..nb {
                for i in 0..na {
                    order2internal.push((((k * nb + j) * na + i) * natoms) + iat);
                }
            }
        }
    }

    let cell_and_basis = |index: usize| -> (usize, usize, usize, usize) {
        let basis = index % natoms;
        let rest = index / natoms;
        let i = rest % na;
        let rest = rest / na;
        let j = rest % nb;
        let k = rest / nb;
        (basis, i, j, k % nc_grid)
    };
    let translate = |index: usize, di: i64, dj: i64, dk: i64| -> usize {
        let (basis, i, j, k) = cell_and_basis(index);
        let ii = ((i as i64 + di).rem_euclid(na as i64)) as usize;
        let jj = ((j as i64 + dj).rem_euclid(nb as i64)) as usize;
        let kk = ((k as i64 + dk).rem_euclid(nc_grid as i64)) as usize;
        (((kk * nb + jj) * na + ii) * natoms) + basis
    };

    let zero_row = {
        let z = fmt_fixed(0.0, 15, 22);
        format!("{}{}{}", z, z, z)
    };
    let mut lines: Vec<String> = Vec::with_capacity(2 + ntot * ntot * 4);
    lines.push(format!(
        "{} {}",
        fmt_int(ntot as i64, 4),
        fmt_int(ntot as i64, 4)
    ));
    for i in 0..ntot {
        let first = order2internal[i];
        let (basis, ci, cj, ck) = cell_and_basis(first);
        for j in 0..ntot {
            lines.push(format!("{} {}", i + 1, j + 1));
            let second = order2internal[j];
            let t = translate(second, -(ci as i64), -(cj as i64), -(ck as i64));
            let key: Key = [basis as i32, t as i32, 0, 0];
            match phi.row(&key) {
                None => {
                    lines.push(zero_row.clone());
                    lines.push(zero_row.clone());
                    lines.push(zero_row.clone());
                }
                Some(r) => {
                    for a in 0..3 {
                        let mut s = String::new();
                        for b in 0..3 {
                            s.push_str(&fmt_fixed(phi.vals[r * 9 + a * 3 + b] + 0.0, 15, 22));
                        }
                        lines.push(s);
                    }
                }
            }
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    std::fs::write(inp.filename, out.as_bytes())?;
    Ok(out.len())
}
