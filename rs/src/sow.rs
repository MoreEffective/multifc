//! Writing the displaced POSCAR files of `sow`.
//!
//! The fractional displacements are computed by scipy in Python (so the
//! rounding of `scipy.linalg.solve` matches the reference byte for byte);
//! this module only applies the additions, formats the text exactly like
//! `io_vasp.write_POSCAR`, prepends the SHA1 header and writes the files
//! in parallel.

use std::fmt::Write as FmtWrite;

use sha1::{Digest, Sha1};

use crate::fcwrite::fmt_fixed;

fn header_body(inp: &SowInput<'_>, pos: &[[f64; 3]]) -> String {
    let mut body = String::with_capacity(64 + pos.len() * 68);
    body.push_str("1.0\n");
    for i in 0..3 {
        // lattice vector i is column i of the matrix, scaled by 10
        let x = fmt_fixed(inp.lattvec[i] * 10.0, 15, 20);
        let y = fmt_fixed(inp.lattvec[3 + i] * 10.0, 15, 20);
        let z = fmt_fixed(inp.lattvec[6 + i] * 10.0, 15, 20);
        let _ = writeln!(body, "{} {} {}", x, y, z);
    }
    body.push_str(&inp.elements.join(" "));
    body.push('\n');
    let nums: Vec<String> = inp.numbers.iter().map(|n| n.to_string()).collect();
    body.push_str(&nums.join(" "));
    body.push('\n');
    body.push_str("Direct\n");
    for p in pos {
        let x = fmt_fixed(p[0], 15, 20);
        let y = fmt_fixed(p[1], 15, 20);
        let z = fmt_fixed(p[2], 15, 20);
        let _ = writeln!(body, "{} {} {}", x, y, z);
    }
    body
}

fn sha1_hex(data: &[u8]) -> String {
    let digest = Sha1::digest(data);
    let mut s = String::with_capacity(40);
    for b in digest.iter() {
        let _ = write!(s, "{:02x}", b);
    }
    s
}

fn write_one(path: &str, body: &str) -> std::io::Result<()> {
    let header = sha1_hex(body.as_bytes());
    let mut out = String::with_capacity(body.len() + 41);
    out.push_str(&header);
    out.push('\n');
    out.push_str(body);
    std::fs::write(path, out.as_bytes())
}

pub struct SowInput<'a> {
    pub prefix: &'a str,
    pub width: usize,
    pub nruns: usize,
    pub nslots: usize,
    pub lattvec: &'a [f64; 9],
    pub base_positions: &'a [[f64; 3]],
    pub elements: &'a [String],
    pub numbers: &'a [i32],
    pub deltas: &'a [[f64; 3]],
    pub pair_rows: &'a [i32],
    pub pair_didx: &'a [i32],
}

pub fn write_sow_files(inp: &SowInput) -> std::io::Result<usize> {
    // Undisplaced supercell.
    let body = header_body(inp, inp.base_positions);
    write_one(&format!("{}.SPOSCAR", inp.prefix), &body)?;

    use rayon::prelude::*;
    let res: std::io::Result<Vec<()>> = (0..inp.nruns)
        .into_par_iter()
        .map(|f| {
            let mut pos = inp.base_positions.to_vec();
            let base = f * inp.nslots;
            for t in 0..inp.nslots {
                let row = inp.pair_rows[base + t] as usize;
                let didx = inp.pair_didx[base + t] as usize;
                let d = inp.deltas[didx];
                pos[row][0] += d[0];
                pos[row][1] += d[1];
                pos[row][2] += d[2];
            }
            let body = header_body(inp, &pos);
            let path = format!(
                "{}.POSCAR.{:0width$}",
                inp.prefix,
                f + 1,
                width = inp.width
            );
            write_one(&path, &body)
        })
        .collect();
    res?;
    Ok(inp.nruns)
}
