//! Byte-buffer helpers shared with the Python side.
//!
//! NumPy arrays cross the extension boundary as raw native-endian buffers
//! (`array.tobytes()` on the way in, `np.frombuffer(...)` on the way out),
//! which avoids a dependency on the `numpy` crate and keeps the ABI stable
//! across Python versions.

/// Decode a buffer of little-endian / native f64 values.
pub fn f64s(b: &[u8]) -> Vec<f64> {
    assert!(b.len() % 8 == 0, "f64 buffer length must be a multiple of 8");
    b.chunks_exact(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

/// Decode a buffer of native i32 values.
pub fn i32s(b: &[u8]) -> Vec<i32> {
    assert!(b.len() % 4 == 0, "i32 buffer length must be a multiple of 4");
    b.chunks_exact(4)
        .map(|c| i32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

/// View a slice of f64 as bytes (no copy).
pub fn as_bytes_f64(v: &[f64]) -> &[u8] {
    // SAFETY: f64 has no padding and every bit pattern is valid for u8;
    // alignment requirement of u8 is 1.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) }
}

/// View a slice of i32 as bytes (no copy).
pub fn as_bytes_i32(v: &[i32]) -> &[u8] {
    // SAFETY: see as_bytes_f64.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

/// View a slice of i64 as bytes (no copy).
pub fn as_bytes_i64(v: &[i64]) -> &[u8] {
    // SAFETY: see as_bytes_f64.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 8) }
}

/// Decode a buffer of native i64 values.
pub fn i64s(b: &[u8]) -> Vec<i64> {
    assert!(b.len() % 8 == 0, "i64 buffer length must be a multiple of 8");
    b.chunks_exact(8)
        .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}
