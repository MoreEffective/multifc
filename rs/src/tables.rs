//! Order-dependent tables, copied verbatim from `ifcorder/order.py`.
//!
//! Their orderings are part of the definition of the file numbering and of
//! the block ordering of the output files and must never be "tidied up".

pub const EPS: f64 = 1e-10;

pub fn permutations(order: usize) -> &'static [&'static [i32]] {
    match order {
        2 => &[&[0, 1], &[1, 0]],
        3 => &[
            &[0, 1, 2],
            &[1, 0, 2],
            &[2, 1, 0],
            &[0, 2, 1],
            &[1, 2, 0],
            &[2, 0, 1],
        ],
        4 => &[
            &[0, 1, 2, 3],
            &[0, 2, 1, 3],
            &[0, 1, 3, 2],
            &[0, 3, 1, 2],
            &[0, 3, 2, 1],
            &[0, 2, 3, 1],
            &[1, 0, 2, 3],
            &[1, 0, 3, 2],
            &[1, 2, 0, 3],
            &[1, 2, 3, 0],
            &[1, 3, 0, 2],
            &[1, 3, 2, 0],
            &[2, 0, 1, 3],
            &[2, 0, 3, 1],
            &[2, 1, 0, 3],
            &[2, 1, 3, 0],
            &[2, 3, 0, 1],
            &[2, 3, 1, 0],
            &[3, 0, 1, 2],
            &[3, 0, 2, 1],
            &[3, 1, 0, 2],
            &[3, 1, 2, 0],
            &[3, 2, 0, 1],
            &[3, 2, 1, 0],
        ],
        _ => panic!("unsupported order: {}", order),
    }
}

pub fn zero_threshold(order: usize) -> f64 {
    match order {
        2 | 3 => 1e-12,
        4 => 1e-15,
        _ => panic!("unsupported order: {}", order),
    }
}

pub fn ncomp(order: usize) -> usize {
    3usize.pow(order as u32)
}

/// Split a base-3 encoded component index into its N digits.
pub fn decode_components(order: usize, index: usize) -> Vec<i32> {
    (0..order)
        .map(|m| ((index / 3usize.pow((order - 1 - m) as u32)) % 3) as i32)
        .collect()
}
