//! Reading forces from vasprun.xml files, matching the semantics of
//! `ifcorder.io_vasp.read_forces` (lxml):
//!
//! * take the first direct child `<calculation>` of the root element;
//! * inside it, the first direct child `<varray>` whose `name` attribute
//!   is `forces`;
//! * every child element of that varray contributes one row of floats
//!   parsed from its text.
//!
//! The parser streams the document and only touches the relevant parts,
//! which matters for real VASP files of tens or hundreds of megabytes.

use quick_xml::events::Event;
use quick_xml::Reader;

#[derive(Debug)]
pub enum XmlErr {
    Io(String),
    Format(String),
}

impl std::fmt::Display for XmlErr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            XmlErr::Io(s) => write!(f, "{}", s),
            XmlErr::Format(s) => write!(f, "{}", s),
        }
    }
}

pub fn read_forces(path: &str) -> Result<Vec<f64>, XmlErr> {
    let data = std::fs::read(path).map_err(|e| XmlErr::Io(format!("{}: {}", path, e)))?;
    let mut reader = Reader::from_reader(&data[..]);
    reader.config_mut().trim_text(false);
    let mut buf: Vec<u8> = Vec::new();

    // depth 1 = root element, 2 = its children, ...
    let mut depth: i32 = 0;
    let mut calc_depth: i32 = -1; // depth at which the first <calculation> lives
    let mut started_calc = false;
    let mut varray_depth: i32 = -1; // depth of the chosen <varray name="forces">
    let mut child_depth: i32 = -1; // depth of the row element being read
    let mut text_buf = String::new();
    let mut out: Vec<f64> = Vec::new();
    let mut found_varray = false;
    let mut found_calc = false;

    loop {
        let ev = reader
            .read_event_into(&mut buf)
            .map_err(|e| XmlErr::Format(format!("{}: {}", path, e)))?;
        match ev {
            Event::Start(ref e) => {
                depth += 1;
                let name = e.local_name();
                let lname = name.as_ref();
                if !found_calc && depth == 2 && lname == b"calculation" {
                    found_calc = true;
                    started_calc = true;
                    calc_depth = 2;
                } else if started_calc && depth == calc_depth + 1 && lname == b"varray" {
                    let mut is_forces = false;
                    for attr in e.attributes().flatten() {
                        if attr.key.local_name().as_ref() == b"name" {
                            if let Ok(v) = attr.unescape_value() {
                                if v == "forces" {
                                    is_forces = true;
                                }
                            }
                        }
                    }
                    if is_forces && !found_varray && varray_depth < 0 {
                        found_varray = true;
                        varray_depth = depth;
                    }
                } else if varray_depth > 0 && depth == varray_depth + 1 {
                    child_depth = depth;
                    text_buf.clear();
                }
            }
            Event::Empty(ref e) => {
                // A self-closing row element contributes an empty text:
                // Python would fail on None.split(); treat as an error.
                if varray_depth > 0 {
                    let name = e.local_name();
                    if depth + 1 == varray_depth + 1 && name.as_ref() != b"varray" {
                        return Err(XmlErr::Format(format!(
                            "{}: empty force row",
                            path
                        )));
                    }
                }
            }
            Event::Text(ref t) => {
                if child_depth > 0 && depth == child_depth {
                    let s = t
                        .unescape()
                        .map_err(|e| XmlErr::Format(format!("{}: {}", path, e)))?;
                    text_buf.push_str(&s);
                }
            }
            Event::CData(ref t) => {
                if child_depth > 0 && depth == child_depth {
                    let s = String::from_utf8_lossy(t.as_ref());
                    text_buf.push_str(&s);
                }
            }
            Event::End(ref e) => {
                if varray_depth > 0 {
                    let name = e.local_name();
                    let lname = name.as_ref();
                    if depth == varray_depth + 1 && child_depth > 0 {
                        // row element finished
                        for tok in text_buf.split_whitespace() {
                            let v: f64 = tok.parse().map_err(|_| {
                                XmlErr::Format(format!(
                                    "{}: invalid number '{}' in forces",
                                    path, tok
                                ))
                            })?;
                            out.push(v);
                        }
                        child_depth = -1;
                    } else if depth == varray_depth && lname == b"varray" {
                        // finished the forces varray
                        break;
                    }
                }
                depth -= 1;
            }
            Event::Eof => break,
            _ => {}
        }
        buf.clear();
    }
    if !found_calc {
        return Err(XmlErr::Format(format!(
            "{}: no <calculation> element",
            path
        )));
    }
    if !found_varray {
        return Err(XmlErr::Format(format!(
            "{}: no <varray name=\"forces\"> element",
            path
        )));
    }
    Ok(out)
}

/// Read the forces of all files (in parallel) and apply the atom
/// permutation, returning a flat `nfiles * ntot * 3` buffer.
pub fn read_forces_batch(
    files: &[String],
    perm: &[i32],
    ntot: usize,
) -> Result<Vec<f64>, XmlErr> {
    use rayon::prelude::*;
    let results: Result<Vec<Vec<f64>>, XmlErr> =
        files.par_iter().map(|f| read_forces(f)).collect();
    let raw = results?;
    let mut out = vec![0.0f64; files.len() * ntot * 3];
    for (fi, forces) in raw.iter().enumerate() {
        if forces.len() != ntot * 3 {
            return Err(XmlErr::Format(format!(
                "{}: expected {} force components, got {}",
                files[fi],
                ntot * 3,
                forces.len()
            )));
        }
        let base = fi * ntot * 3;
        for p in 0..ntot {
            let src = perm[p] as usize * 3;
            out[base + p * 3..base + p * 3 + 3]
                .copy_from_slice(&forces[src..src + 3]);
        }
    }
    Ok(out)
}
