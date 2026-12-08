//! Thread-time spent in each part of a tile opening, summed over all threads of
//! the process. Issuers report it so a profile needs no external tool.
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub const ROUNDING_CHECK: usize = 0;
pub const CLAIMS_HASH: usize = 1;
pub const ACTIVATION_FOLD: usize = 2;
pub const ROW_FOLD: usize = 3;
pub const WEIGHT_GEMV: usize = 4;
pub const LIGERITO: usize = 5;
pub const CLAIMS_ENCODE: usize = 6;
/// The three parts of a contraction: digit lanes, the device call, the copy out.
pub const DIGIT_LANES: usize = 7;
pub const DEVICE_SUMS: usize = 8;
pub const SUMS_COPY: usize = 9;
const NAMES: [&str; 10] = [
    "rounding_check",
    "claims_hash",
    "activation_fold",
    "row_fold",
    "weight_gemv",
    "ligerito",
    "claims_encode",
    "digit_lanes",
    "device_sums",
    "sums_copy",
];
static NANOS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

pub fn add(part: usize, since: Instant) {
    NANOS[part].fetch_add(since.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// Microseconds per part, in a fixed order.
pub fn snapshot_us() -> [(&'static str, u64); 10] {
    std::array::from_fn(|i| (NAMES[i], NANOS[i].load(Ordering::Relaxed) / 1000))
}
