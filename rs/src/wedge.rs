//! Reduction of atom tuples to the irreducible set ("wedge").
//!
//! This is a faithful port of `ifcorder.wedge.Wedge._reduce` and
//! `build_list`: the enumeration order, the orbit construction, the order-4
//! range criterion (including its historical quirk) and the Gaussian
//! elimination are identical to the Python implementation, so every
//! integer table and the independent bases match bit for bit.
//!
//! The final transformation matrices involve a numpy/BLAS matrix product
//! in Python; that step is kept on the Python side (the Python method
//! performs the `np.dot` calls on the `H` matrices returned here) because
//! the rounding of BLAS is what fixes the last digits of the force
//! constants.

use std::collections::{HashMap, HashSet};

use crate::numeric::{gaussian, id2ind, ind2id};
use crate::symmetry::{map_supercell, Mat3};
use crate::tables::{decode_components, ncomp, permutations, zero_threshold};

pub type Key = [i32; 4];

#[inline]
fn key_eq(a: &Key, b: &Key, n: usize) -> bool {
    a[..n] == b[..n]
}

#[inline]
fn key_slice(k: &Key, n: usize) -> &[i32] {
    &k[..n]
}

pub struct WedgeInput<'a> {
    pub order: usize,
    pub natoms: usize,
    pub ntot: usize,
    pub ngrid: [i32; 3],
    pub unit_latt: Mat3,
    pub unit_pos: &'a [[f64; 3]],
    pub sp_latt: Mat3,
    pub sp_pos: &'a [[f64; 3]],
    pub nsyms: usize,
    pub crot: &'a [f64],
    pub ctrans: &'a [f64],
    pub dmin: &'a [f64],
    pub nequi: &'a [i32],
    pub shifts: &'a [i32],
    pub maxequi_in: usize,
    pub frange: f64,
}

pub struct WedgeOut {
    pub nlist: usize,
    pub maxnequi: usize,
    pub maxindep: usize,
    pub nc: usize,
    pub llist: Vec<i32>,
    pub allequilist: Vec<i32>,
    pub nequi: Vec<i32>,
    pub nindependentbasis: Vec<i32>,
    pub independentbasis: Vec<i32>,
    pub keys: Vec<i32>,
    pub vals: Vec<i32>,
    pub aux: Vec<f64>,
    pub aux_off: Vec<i64>,
    pub h: Vec<f64>,
    pub h_off: Vec<i64>,
    pub irlist: Vec<i32>,
    pub nirred: usize,
}

#[inline]
fn d2cart(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy) + dz * dz
}

/// Python `itertools.product(range(-1, 2), repeat=3)` in the same order.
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

struct Engine<'a> {
    inp: &'a WedgeInput<'a>,
    n: usize,
    nc: usize,
    nperm: usize,
    nsyms: usize,
    rot: Vec<f64>,    // [iperm][isym][idx][idxp]
    nonzero: Vec<u8>, // [iperm][isym][idx]
    id_equi: Vec<i32>, // [isym][atom]
    icell: Vec<[i32; 3]>,
    ispecies: Vec<i32>,
    perms: &'static [&'static [i32]],
}

impl<'a> Engine<'a> {
    fn new(inp: &'a WedgeInput<'a>) -> Self {
        let n = inp.order;
        let nc = ncomp(n);
        let perms = permutations(n);
        let nperm = perms.len();
        let nsyms = inp.nsyms;

        // orth[i, j, isym] <- crotations[isym, i, j]
        let mut orth = vec![0.0f64; nsyms * 9];
        for isym in 0..nsyms {
            for i in 0..3 {
                for j in 0..3 {
                    orth[isym * 9 + i * 3 + j] = inp.crot[isym * 9 + i * 3 + j];
                }
            }
        }

        // Base-3 digits for each component index, most significant first.
        let mut digit = vec![[0i32; 4]; nc];
        for idx in 0..nc {
            let mut v = idx;
            for r in (0..n).rev() {
                digit[idx][r] = (v % 3) as i32;
                v /= 3;
            }
        }

        // Rotation matrices for the N-th derivatives.
        let mut rot = vec![0.0f64; nperm * nsyms * nc * nc];
        for iperm in 0..nperm {
            let perm = perms[iperm];
            for isym in 0..nsyms {
                let o = &orth[isym * 9..isym * 9 + 9];
                let base = (iperm * nsyms + isym) * nc * nc;
                for index in 0..nc {
                    let di = &digit[index];
                    for indexp in 0..nc {
                        let dp = &digit[indexp];
                        let mut acc = 1.0f64;
                        for r in 0..n {
                            acc *= o[(di[r] * 3 + dp[perm[r] as usize]) as usize];
                        }
                        rot[base + index * nc + indexp] = acc;
                    }
                }
            }
        }

        // nonzero[iperm, isym, index] after rot2 = rot with identity
        // subtracted on the diagonal and small entries zeroed.
        let mut nonzero = vec![0u8; nperm * nsyms * nc];
        for iperm in 0..nperm {
            for isym in 0..nsyms {
                let base = (iperm * nsyms + isym) * nc * nc;
                for index in 0..nc {
                    let mut any = 0u8;
                    for j in 0..nc {
                        let mut v = rot[base + index * nc + j];
                        if j == index {
                            v -= 1.0;
                        }
                        if v.abs() > 1e-12 {
                            any = 1;
                        }
                    }
                    nonzero[(iperm * nsyms + isym) * nc + index] = any;
                }
            }
        }

        // Supercell atom permutations of every symmetry operation.
        let id_equi = map_supercell(
            &inp.unit_latt,
            inp.unit_pos,
            &inp.sp_latt,
            inp.sp_pos,
            inp.ngrid,
            nsyms,
            inp.crot,
            inp.ctrans,
        );
        let (icell, ispecies) = id2ind(inp.ngrid, inp.natoms as i32);

        Engine {
            inp,
            n,
            nc,
            nperm,
            nsyms,
            rot,
            nonzero,
            id_equi,
            icell,
            ispecies,
            perms,
        }
    }

    /// rot2 value at (iperm, isym, index, j) computed on the fly.
    #[inline]
    fn rot2_val(&self, iperm: usize, isym: usize, index: usize, j: usize) -> f64 {
        let base = (iperm * self.nsyms + isym) * self.nc * self.nc;
        let mut v = self.rot[base + index * self.nc + j];
        if j == index {
            v -= 1.0;
        }
        if v.abs() > 1e-12 {
            v
        } else {
            0.0
        }
    }

    fn image_positions(&self, cache: &mut HashMap<usize, Vec<[f64; 3]>>, i0: usize, atom: usize) -> Vec<[f64; 3]> {
        if let Some(v) = cache.get(&atom) {
            return v.clone();
        }
        let inp = self.inp;
        let n = inp.nequi[i0 * inp.ntot + atom] as usize;
        let pos = inp.sp_pos[atom];
        let mut base = [0.0f64; 3];
        for r in 0..3 {
            base[r] = inp.sp_latt[r][0] * pos[0] + inp.sp_latt[r][1] * pos[1] + inp.sp_latt[r][2] * pos[2];
        }
        let mut values = Vec::with_capacity(n);
        for s in 0..n {
            let sel = SHIFTS27[inp.shifts[(i0 * inp.ntot + atom) * inp.maxequi_in + s] as usize];
            let mut v = [0.0f64; 3];
            for r in 0..3 {
                let d = (sel[0] as f64) * inp.sp_latt[r][0]
                    + (sel[1] as f64) * inp.sp_latt[r][1]
                    + (sel[2] as f64) * inp.sp_latt[r][2];
                v[r] = base[r] + d;
            }
            values.push(v);
        }
        cache.insert(atom, values.clone());
        values
    }

    fn within_range(&self, tup: &Key, cache: &mut HashMap<usize, Vec<[f64; 3]>>) -> bool {
        let n = self.n;
        let i0 = tup[0] as usize;
        let frange2 = self.inp.frange * self.inp.frange;
        match n {
            2 => true,
            3 => {
                let car2 = self.image_positions(cache, i0, tup[1] as usize);
                let car3 = self.image_positions(cache, i0, tup[2] as usize);
                let mut d2min = f64::INFINITY;
                for a in &car2 {
                    for b in &car3 {
                        let d = d2cart(a, b);
                        if d < d2min {
                            d2min = d;
                        }
                    }
                }
                d2min < frange2
            }
            4 => {
                let car2 = self.image_positions(cache, i0, tup[1] as usize);
                let car3 = self.image_positions(cache, i0, tup[2] as usize);
                let car4 = self.image_positions(cache, i0, tup[3] as usize);
                let mut d2_min1 = f64::INFINITY;
                let mut d2_min2 = f64::INFINITY;
                let mut d2_min3 = f64::INFINITY;
                let p4 = car4[car4.len() - 1];
                let p3 = car3[car3.len() - 1];
                for p2 in &car2 {
                    for p3i in &car3 {
                        let d = d2cart(&p4, p3i);
                        if d < d2_min3 {
                            d2_min3 = d;
                        }
                    }
                    if d2_min3 > frange2 {
                        continue;
                    }
                    let d = d2cart(&p4, p2);
                    if d < d2_min2 {
                        d2_min2 = d;
                    }
                    let d = d2cart(&p3, p2);
                    if d < d2_min1 {
                        d2_min1 = d;
                    }
                }
                if d2_min1 >= frange2 {
                    return false;
                }
                if d2_min2 >= frange2 {
                    return false;
                }
                true
            }
            _ => panic!("unsupported order"),
        }
    }
}

/// Build the irreducible wedge.  Mirrors `Wedge._reduce` exactly.
/// `want_trans` controls whether the `aux`/`H` buffers for the Python
/// matrix products are packed; the irreducible list is always built.
pub fn build_wedge(inp: &WedgeInput, want_trans: bool) -> WedgeOut {
    let eng = Engine::new(inp);
    let n = eng.n;
    let nc = eng.nc;
    let ntot = inp.ntot;
    let natoms = inp.natoms;
    let ngrid = inp.ngrid;

    let mut llist: Vec<Key> = Vec::new();
    let mut equi: Vec<Vec<Key>> = Vec::new();
    let mut h_class: Vec<Vec<(u16, u16)>> = Vec::new(); // rot refs per class
    let mut nindependentbasis: Vec<i32> = Vec::new();
    let mut independentbasis: Vec<Vec<i32>> = Vec::new();
    let mut aux_class: Vec<Vec<f64>> = Vec::new();
    let mut aux_off: Vec<i64> = vec![0];
    let mut keys_order: Vec<Key> = Vec::new();
    let mut tuple_to_class: HashMap<Key, (i32, i32)> = HashMap::new();
    let mut allseen: HashSet<Key> = HashSet::new();
    let mut h_off: Vec<i64> = vec![0];

    for i0 in 0..natoms {
        let cand: Vec<i32> = (0..ntot)
            .filter(|&k| inp.dmin[i0 * ntot + k] < inp.frange)
            .map(|k| k as i32)
            .collect();
        let mut cache: HashMap<usize, Vec<[f64; 3]>> = HashMap::new();

        // itertools.product(cand, repeat = n - 1), first coordinate
        // varying slowest.
        let m = cand.len();
        let total = m.pow((n - 1) as u32);
        for combo_idx in 0..total {
            let mut tup: Key = [0; 4];
            tup[0] = i0 as i32;
            let mut v = combo_idx;
            for r in (1..n).rev() {
                tup[r] = cand[v % m];
                v /= m;
            }
            if !eng.within_range(&tup, &mut cache) {
                continue;
            }
            if allseen.contains(&tup) {
                continue;
            }
            // New equivalence class.
            let ix = llist.len();
            llist.push(tup);
            let mut equilist: Vec<Key> = Vec::new();
            let mut equilist_set: HashSet<Key> = HashSet::new();
            let mut h_list: Vec<(u16, u16)> = Vec::new();
            let mut rows: Vec<Vec<f64>> = Vec::new();
            let mut held: Vec<(usize, usize, Key)> = Vec::new(); // (iperm, isym, tuple_sym) matching tuple_

            for iperm in 0..eng.nperm {
                let perm = eng.perms[iperm];
                let mut tuple_perm: Key = [0; 4];
                for mm in 0..n {
                    tuple_perm[mm] = tup[perm[mm] as usize];
                }
                for isym in 0..eng.nsyms {
                    let mut images: Key = [0; 4];
                    for mm in 0..n {
                        images[mm] =
                            eng.id_equi[isym * ntot + tuple_perm[mm] as usize];
                    }
                    let mut tuple_sym = images;
                    let v0 = eng.icell[images[0] as usize];
                    if !(v0[0] == 0 && v0[1] == 0 && v0[2] == 0) {
                        let sp0 = eng.ispecies[images[0] as usize];
                        tuple_sym[0] = ind2id([0, 0, 0], sp0, ngrid, natoms as i32);
                        for mm in 1..n {
                            let im = images[mm] as usize;
                            let vc = eng.icell[im];
                            let rest = [
                                (vc[0] - v0[0]).rem_euclid(ngrid[0]),
                                (vc[1] - v0[1]).rem_euclid(ngrid[1]),
                                (vc[2] - v0[2]).rem_euclid(ngrid[2]),
                            ];
                            let sp = eng.ispecies[im];
                            tuple_sym[mm] = ind2id(rest, sp, ngrid, natoms as i32);
                        }
                    }
                    let is_unit = iperm == 0 && isym == 0;
                    let same_as_tuple = key_eq(&tuple_sym, &tup, n);
                    if is_unit
                        || !(same_as_tuple || equilist_set.contains(&tuple_sym))
                    {
                        equilist.push(tuple_sym);
                        equilist_set.insert(tuple_sym);
                        allseen.insert(tuple_sym);
                        let pos = (equilist.len() - 1) as i32;
                        tuple_to_class.insert(tuple_sym, (ix as i32, pos));
                        keys_order.push(tuple_sym);
                        h_list.push((iperm as u16, isym as u16));
                    }
                    if same_as_tuple {
                        held.push((iperm, isym, tuple_sym));
                    }
                }
            }

            // Rows of the linear system: one per nonzero Cartesian
            // component of each symmetry block fixing the tuple.
            for (iperm, isym, _ts) in &held {
                for index in 0..nc {
                    if eng.nonzero[(*iperm * eng.nsyms + *isym) * nc + index] != 0 {
                        let mut row = Vec::with_capacity(nc);
                        for j in 0..nc {
                            row.push(eng.rot2_val(*iperm, *isym, index, j));
                        }
                        rows.push(row);
                    }
                }
            }
            let nnonzero = rows.len();
            let nrows = nnonzero.max(nc);
            let mut coeffi = vec![0.0f64; nrows * nc];
            for (r, row) in rows.iter().enumerate() {
                coeffi[r * nc..(r + 1) * nc].copy_from_slice(row);
            }
            let (b, independent) = gaussian(&mut coeffi, nrows, nc);
            let nind = independent.len();
            nindependentbasis.push(nind as i32);
            independentbasis.push(independent);
            // aux = b[:, :len(independent)]
            let mut aux = Vec::with_capacity(nc * nind);
            for i in 0..nc {
                for j in 0..nind {
                    aux.push(b[i * nc + j]);
                }
            }
            aux_class.push(aux);
            aux_off.push(aux_off.last().unwrap() + (nc * nind) as i64);
            h_class.push(h_list);
            h_off.push(h_off.last().unwrap() + equi_last_len(&h_class) as i64);
            equi.push(equilist);
        }
    }

    // ---- pack output arrays in the layouts used by the Python class ----
    let nlist = llist.len();
    let maxnequi = equi.iter().map(|e| e.len()).max().unwrap_or(0);
    let maxindep = nindependentbasis.iter().copied().max().unwrap_or(0) as usize;

    let mut out = WedgeOut {
        nlist,
        maxnequi,
        maxindep,
        nc,
        llist: vec![-1; n * nlist],
        allequilist: vec![-1; n * maxnequi * nlist],
        nequi: vec![0; nlist],
        nindependentbasis: vec![0; nlist],
        independentbasis: vec![0; maxindep * nlist],
        keys: vec![0; n * keys_order.len()],
        vals: vec![0; 2 * keys_order.len()],
        aux: Vec::new(),
        aux_off,
        h: Vec::new(),
        h_off,
        irlist: Vec::new(),
        nirred: 0,
    };
    for ix in 0..nlist {
        for a in 0..n {
            out.llist[a * nlist + ix] = llist[ix][a];
        }
        out.nequi[ix] = equi[ix].len() as i32;
        for (j, t) in equi[ix].iter().enumerate() {
            for a in 0..n {
                out.allequilist[(a * maxnequi + j) * nlist + ix] = t[a];
            }
        }
        out.nindependentbasis[ix] = nindependentbasis[ix];
        for (jb, v) in independentbasis[ix].iter().enumerate() {
            out.independentbasis[jb * nlist + ix] = *v;
        }
    }
    for (k, key) in keys_order.iter().enumerate() {
        for a in 0..n {
            out.keys[a * keys_order.len() + k] = key[a];
        }
        let (ix, jpos) = tuple_to_class[key];
        out.vals[k] = ix;
        out.vals[keys_order.len() + k] = jpos;
    }
    // aux and H matrices (needed only by the Python matrix products)
    if want_trans {
        for aux in &aux_class {
            out.aux.extend_from_slice(aux);
        }
        let total_h: usize = h_class.iter().map(|v| v.len()).sum();
        out.h.reserve(total_h * nc * nc);
        for h_list in &h_class {
            for &(iperm, isym) in h_list {
                let ip = iperm as usize;
                let isy = isym as usize;
                let base = (ip * inp.nsyms + isy) * nc * nc;
                out.h.extend_from_slice(&eng.rot[base..base + nc * nc]);
            }
        }
    }

    // build_list(): (atoms[:n-1] + independent components[:n-1]),
    // deduplicated while preserving insertion order.
    let mut seen: HashSet<Vec<i32>> = HashSet::new();
    let mut irlist: Vec<i32> = Vec::new();
    let mut nirred = 0usize;
    for ix in 0..nlist {
        for jb in 0..nindependentbasis[ix] as usize {
            let code = independentbasis[ix][jb] as usize;
            let comps = decode_components(inp.order, code);
            let mut entry: Vec<i32> = Vec::with_capacity(2 * (n - 1));
            for a in 0..n - 1 {
                entry.push(llist[ix][a]);
            }
            for a in 0..n - 1 {
                entry.push(comps[a]);
            }
            if seen.insert(entry.clone()) {
                irlist.extend_from_slice(&entry);
                nirred += 1;
            }
        }
    }
    out.irlist = irlist;
    out.nirred = nirred;
    let _ = zero_threshold(inp.order);
    let _ = key_slice(&[0; 4], 0);
    out
}

fn equi_last_len(h_class: &[Vec<(u16, u16)>]) -> usize {
    h_class.last().map(|v| v.len()).unwrap_or(0)
}
