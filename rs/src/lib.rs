//! Compiled acceleration kernels for ifcorder.
//!
//! The Python package keeps the command line interface, file formats and
//! the numpy/scipy arithmetic whose exact rounding must be preserved; the
//! functions here replace the object-level Python loops.  Everything that
//! produces numbers feeding the final force constants reproduces the
//! Python operation order, so the outputs stay byte-identical.

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

mod bytes;
mod fcwrite;
mod numeric;
mod recon;
mod sow;
mod structure;
mod symmetry;
mod tables;
mod wedge;
mod xml;

use bytes::{as_bytes_f64, as_bytes_i32, f64s, i32s, i64s};
use symmetry::{map_supercell as map_supercell_rs, mat3_from_flat};

/// Specialized Gaussian elimination (`ifcorder.numeric.gaussian`).
///
/// `a` is the row-major `rows x cols` f64 buffer of the input matrix.
/// Returns `(b_bytes, independent_bytes, n_independent)` where `b` is the
/// `cols x cols` relation matrix in row-major f64 and `independent` the
/// independent component indices as i32.
#[pyfunction]
fn gaussian<'py>(
    py: Python<'py>,
    a: &[u8],
    rows: usize,
    cols: usize,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyBytes>, usize)> {
    let mut mat = f64s(a);
    if mat.len() != rows * cols {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "gaussian: buffer does not match rows * cols",
        ));
    }
    let (b, independent) = numeric::gaussian(&mut mat, rows, cols);
    let nind = independent.len();
    Ok((
        PyBytes::new(py, as_bytes_f64(&b)),
        PyBytes::new(py, as_bytes_i32(&independent)),
        nind,
    ))
}

/// `SymmetryOperations.map_supercell` on raw buffers.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn map_supercell<'py>(
    py: Python<'py>,
    unit_latt: &[u8],
    unit_pos: &[u8],
    sp_latt: &[u8],
    sp_pos: &[u8],
    ngrid: &[u8],
    nsyms: usize,
    crot: &[u8],
    ctrans: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let ul = mat3_from_flat(&f64s(unit_latt));
    let sl = mat3_from_flat(&f64s(sp_latt));
    let up: Vec<[f64; 3]> = f64s(unit_pos)
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let sp: Vec<[f64; 3]> = f64s(sp_pos)
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let ng = i32s(ngrid);
    let out = map_supercell_rs(
        &ul,
        &up,
        &sl,
        &sp,
        [ng[0], ng[1], ng[2]],
        nsyms,
        &f64s(crot),
        &f64s(ctrans),
    );
    Ok(PyBytes::new(py, as_bytes_i32(&out)))
}

/// Build the irreducible wedge and return its tables.
///
/// The returned dictionary holds byte buffers laid out exactly like the
/// NumPy arrays of the Python `Wedge` class, plus the `H` rotation
/// matrices and `aux` bases per class from which the Python side computes
/// the transformation slices with the original `np.dot` calls.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn build_wedge<'py>(
    py: Python<'py>,
    order: usize,
    natoms: usize,
    ntot: usize,
    na: i32,
    nb: i32,
    nc: i32,
    unit_latt: &[u8],
    unit_pos: &[u8],
    sp_latt: &[u8],
    sp_pos: &[u8],
    nsyms: usize,
    crot: &[u8],
    ctrans: &[u8],
    dmin: &[u8],
    nequi: &[u8],
    shifts: &[u8],
    maxequi_in: usize,
    frange: f64,
    full: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let ul = mat3_from_flat(&f64s(unit_latt));
    let sl = mat3_from_flat(&f64s(sp_latt));
    let up: Vec<[f64; 3]> = f64s(unit_pos)
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let sp: Vec<[f64; 3]> = f64s(sp_pos)
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let crot_v = f64s(crot);
    let ctrans_v = f64s(ctrans);
    let dmin_v = f64s(dmin);
    let nequi_v = i32s(nequi);
    let shifts_v = i32s(shifts);
    let inp = wedge::WedgeInput {
        order,
        natoms,
        ntot,
        ngrid: [na, nb, nc],
        unit_latt: ul,
        unit_pos: &up,
        sp_latt: sl,
        sp_pos: &sp,
        nsyms,
        crot: &crot_v,
        ctrans: &ctrans_v,
        dmin: &dmin_v,
        nequi: &nequi_v,
        shifts: &shifts_v,
        maxequi_in,
        frange,
    };
    let out = py.detach(|| wedge::build_wedge(&inp, full));
    let d = PyDict::new(py);
    d.set_item("nlist", out.nlist)?;
    d.set_item("maxnequi", out.maxnequi)?;
    d.set_item("maxindep", out.maxindep)?;
    d.set_item("nc", out.nc)?;
    d.set_item("llist", PyBytes::new(py, as_bytes_i32(&out.llist)))?;
    d.set_item("allequilist", PyBytes::new(py, as_bytes_i32(&out.allequilist)))?;
    d.set_item("nequi", PyBytes::new(py, as_bytes_i32(&out.nequi)))?;
    d.set_item(
        "nindependentbasis",
        PyBytes::new(py, as_bytes_i32(&out.nindependentbasis)),
    )?;
    d.set_item(
        "independentbasis",
        PyBytes::new(py, as_bytes_i32(&out.independentbasis)),
    )?;
    d.set_item("keys", PyBytes::new(py, as_bytes_i32(&out.keys)))?;
    d.set_item("vals", PyBytes::new(py, as_bytes_i32(&out.vals)))?;
    d.set_item("aux", PyBytes::new(py, as_bytes_f64(&out.aux)))?;
    d.set_item("aux_off", PyBytes::new(py, bytes::as_bytes_i64(&out.aux_off)))?;
    d.set_item("h", PyBytes::new(py, as_bytes_f64(&out.h)))?;
    d.set_item("h_off", PyBytes::new(py, bytes::as_bytes_i64(&out.h_off)))?;
    d.set_item("irlist", PyBytes::new(py, as_bytes_i32(&out.irlist)))?;
    d.set_item("nirred", out.nirred)?;
    Ok(d)
}

/// Write the SPOSCAR and all displaced POSCAR files of `sow`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn sow_write_files(
    py: Python<'_>,
    prefix: &str,
    width: usize,
    nruns: usize,
    nslots: usize,
    lattvec: &[u8],
    base_positions: &[u8],
    elements: Vec<String>,
    numbers: &[u8],
    deltas: &[u8],
    pair_rows: &[u8],
    pair_didx: &[u8],
) -> PyResult<usize> {
    let lv = f64s(lattvec);
    let mut larr = [0.0f64; 9];
    larr.copy_from_slice(&lv[..9]);
    let pos: Vec<[f64; 3]> = f64s(base_positions)
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let nums = i32s(numbers);
    let dels: Vec<[f64; 3]> = f64s(deltas)
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let prows = i32s(pair_rows);
    let pdidx = i32s(pair_didx);
    let inp = sow::SowInput {
        prefix,
        width,
        nruns,
        nslots,
        lattvec: &larr,
        base_positions: &pos,
        elements: &elements,
        numbers: &nums,
        deltas: &dels,
        pair_rows: &prows,
        pair_didx: &pdidx,
    };
    py.detach(|| sow::write_sow_files(&inp))
        .map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
}

/// Assemble the reconstruction linear system and the independent
/// component vector (the scalar loops of `reconstruct_ifcs`).
///
/// The matrix is returned either as a dense row-major buffer or as COO
/// triplets in the exact order the Python loops append them, so the
/// scipy conversion produces the same sparse matrix and the same LSQR
/// iterates.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn reconstruct_assemble<'py>(
    py: Python<'py>,
    n: usize,
    natoms: usize,
    ntot: usize,
    grouping: usize,
    ntotalindependent: usize,
    nirred: usize,
    _maxnequi: usize,
    nlist: usize,
    phipart: &[u8],
    irlist: &[u8],
    llist: &[u8],
    nind: &[u8],
    independentbasis: &[u8],
    trans: &[u8],
    trans_off: &[u8],
    nequi: &[u8],
    keys: &[u8],
    vals: &[u8],
) -> PyResult<Bound<'py, PyDict>> {
    let phipart_v = f64s(phipart);
    let irlist_v = i32s(irlist);
    let llist_v = i32s(llist);
    let nind_v = i32s(nind);
    let indep_v = i32s(independentbasis);
    let trans_v = f64s(trans);
    let off_v = i64s(trans_off);
    let nequi_v = i32s(nequi);
    let keys_v = i32s(keys);
    let vals_v = i32s(vals);
    let inp = recon::AssembleInput {
        n,
        natoms,
        ntot,
        grouping,
        nlist,
        nirred,
        ntotalindependent,
        phipart: &phipart_v,
        irlist: &irlist_v,
        llist: &llist_v,
        nind: &nind_v,
        independentbasis: &indep_v,
        trans: &trans_v,
        trans_off: &off_v,
        nequi: &nequi_v,
        keys: &keys_v,
        vals: &vals_v,
    };
    let out = py.detach(|| recon::assemble(&inp));
    let d = PyDict::new(py);
    d.set_item("aphilist", PyBytes::new(py, as_bytes_f64(&out.aphilist)))?;
    d.set_item("nrows", out.nrows)?;
    d.set_item("ncols", out.ncols)?;
    match &out.aa {
        recon::MatrixData::Dense(aa) => {
            d.set_item("dense", true)?;
            d.set_item("aa", PyBytes::new(py, as_bytes_f64(aa)))?;
        }
        recon::MatrixData::Sparse {
            rowidx,
            colidx,
            values,
        } => {
            d.set_item("dense", false)?;
            d.set_item("rowidx", PyBytes::new(py, as_bytes_i32(rowidx)))?;
            d.set_item("colidx", PyBytes::new(py, as_bytes_i32(colidx)))?;
            d.set_item("values", PyBytes::new(py, as_bytes_f64(values)))?;
        }
    }
    Ok(d)
}

/// Format and write the force constant file (`ifcorder.write_ifcs`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn write_ifcs_file(
    py: Python<'_>,
    order: usize,
    natoms: usize,
    ntot: usize,
    na: usize,
    nb: usize,
    nc: usize,
    lattvec: &[u8],
    positions: &[u8],
    dmin: &[u8],
    nequi: &[u8],
    shifts: &[u8],
    maxequi_in: usize,
    frange: f64,
    keys: &[u8],
    vals: &[u8],
    filename: &str,
) -> PyResult<usize> {
    let lv = f64s(lattvec);
    let pos: Vec<[f64; 3]> = f64s(positions)
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    let dmin_v = f64s(dmin);
    let nequi_v = i32s(nequi);
    let shifts_v = i32s(shifts);
    let keys_v = i32s(keys);
    let vals_v = f64s(vals);
    let mut larr = [0.0f64; 9];
    larr.copy_from_slice(&lv[..9]);
    let inp = fcwrite::WriteFcInput {
        order,
        natoms,
        ntot,
        na,
        nb,
        nc,
        lattvec: &larr,
        positions: &pos,
        dmin: &dmin_v,
        nequi: &nequi_v,
        shifts: &shifts_v,
        maxequi_in,
        frange,
        keys: &keys_v,
        vals: &vals_v,
        filename,
    };
    let res = py.detach(|| fcwrite::write_ifcs(&inp));
    res.map_err(|e| pyo3::exceptions::PyIOError::new_err(e.to_string()))
}

/// grouping=3 fast path: compressed CSC + Rust LSQR (numerically
/// equivalent to scipy's lsqr, not bit-identical).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn reconstruct_solve_g3<'py>(
    py: Python<'py>,
    n: usize,
    natoms: usize,
    ntot: usize,
    grouping: usize,
    ntotalindependent: usize,
    nirred: usize,
    _maxnequi: usize,
    nlist: usize,
    atol: f64,
    btol: f64,
    conlim: f64,
    phipart: &[u8],
    irlist: &[u8],
    llist: &[u8],
    nind: &[u8],
    independentbasis: &[u8],
    trans: &[u8],
    trans_off: &[u8],
    nequi: &[u8],
    keys: &[u8],
    vals: &[u8],
) -> PyResult<Bound<'py, PyDict>> {
    let phipart_v = f64s(phipart);
    let irlist_v = i32s(irlist);
    let llist_v = i32s(llist);
    let nind_v = i32s(nind);
    let indep_v = i32s(independentbasis);
    let trans_v = f64s(trans);
    let off_v = i64s(trans_off);
    let nequi_v = i32s(nequi);
    let keys_v = i32s(keys);
    let vals_v = i32s(vals);
    let inp = recon::AssembleInput {
        n,
        natoms,
        ntot,
        grouping,
        nlist,
        nirred,
        ntotalindependent,
        phipart: &phipart_v,
        irlist: &irlist_v,
        llist: &llist_v,
        nind: &nind_v,
        independentbasis: &indep_v,
        trans: &trans_v,
        trans_off: &off_v,
        nequi: &nequi_v,
        keys: &keys_v,
        vals: &vals_v,
    };
    let out = py.detach(|| recon::solve_g3(&inp, atol, btol, conlim));
    let d = PyDict::new(py);
    d.set_item("aphilist", PyBytes::new(py, as_bytes_f64(&out.aphilist)))?;
    d.set_item("istop", out.istop)?;
    d.set_item("itn", out.itn)?;
    d.set_item("nrows", out.nrows)?;
    d.set_item("ncols", out.ncols)?;
    d.set_item("nnz", out.nnz)?;
    d.set_item("nactive", out.nactive)?;
    Ok(d)
}

/// Read the forces of many vasprun.xml files in parallel and apply the
/// atom permutation.  Returns a flat `nfiles * ntot * 3` f64 buffer.
#[pyfunction]
fn read_forces_batch<'py>(
    py: Python<'py>,
    files: Vec<String>,
    perm: &[u8],
    ntot: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let p = i32s(perm);
    let out = py
        .detach(|| xml::read_forces_batch(&files, &p, ntot))
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, as_bytes_f64(&out)))
}

/// `structure.calc_frange`: automatic cutoff from the n-th neighbor shell.
#[pyfunction]
fn calc_frange_fast(
    py: Python<'_>,
    natoms: usize,
    ntot: usize,
    dmin: &[u8],
    n: usize,
) -> PyResult<(f64, bool)> {
    let d = f64s(dmin);
    Ok(py.detach(|| structure::calc_frange(natoms, ntot, &d, n)))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gaussian, m)?)?;
    m.add_function(wrap_pyfunction!(map_supercell, m)?)?;
    m.add_function(wrap_pyfunction!(build_wedge, m)?)?;
    m.add_function(wrap_pyfunction!(reconstruct_assemble, m)?)?;
    m.add_function(wrap_pyfunction!(write_ifcs_file, m)?)?;
    m.add_function(wrap_pyfunction!(reconstruct_solve_g3, m)?)?;
    m.add_function(wrap_pyfunction!(read_forces_batch, m)?)?;
    m.add_function(wrap_pyfunction!(sow_write_files, m)?)?;
    m.add_function(wrap_pyfunction!(calc_frange_fast, m)?)?;
    Ok(())
}
