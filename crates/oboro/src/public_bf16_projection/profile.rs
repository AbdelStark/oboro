//! Time spent in each part of a tile opening, summed over all threads of the
//! process: wall time, and the time the thread ran on a CPU. Under more threads
//! than CPUs the two differ by the time a thread waited to run. Issuers report
//! both so a profile needs no external tool.
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub const ROUNDING_CHECK: usize = 0;
pub const CLAIMS_HASH: usize = 1;
pub const ACTIVATION_FOLD: usize = 2;
/// For indexed openings the wall clock includes the worker joins. The
/// CPU counter measures the coordinating thread, excluding helper threads.
pub const ROW_FOLD: usize = 3;
pub const WEIGHT_GEMV: usize = 4;
pub const LIGERITO: usize = 5;
pub const CLAIMS_ENCODE: usize = 6;
/// The three parts of a contraction: digit lanes, the device call, the copy out.
pub const DIGIT_LANES: usize = 7;
pub const DEVICE_SUMS: usize = 8;
pub const SUMS_COPY: usize = 9;
/// An issuer's tile planes, its source tree, and its appends to the archives.
pub const PLANES: usize = 10;
pub const SOURCE_TREE: usize = 11;
pub const APPEND: usize = 12;
/// Windowed proof phases, excluding the weight factors charged to WEIGHT_GEMV.
pub const WITNESS_COMMIT: usize = 13;
/// Indexed openings include table construction, upload and checked release.
pub const ROUNDING_PROOF: usize = 14;
pub const WITNESS_OPEN: usize = 15;
pub const WEIGHT_OPEN: usize = 16;
const PARTS: usize = 17;
const NAMES: [&str; PARTS] = [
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
    "planes",
    "source_tree",
    "append",
    "witness_commit",
    "rounding_proof",
    "witness_open",
    "weight_open",
];
static WALL: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
static CPU: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];

/// The start of a timed part on this thread.
pub struct Started {
    wall: Instant,
    cpu: u64,
}

/// Nanoseconds this thread has run on a CPU: the first field of Linux's
/// schedstat. Zero where the file does not exist.
fn on_cpu_ns() -> u64 {
    std::fs::read_to_string("/proc/thread-self/schedstat")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}

pub fn start() -> Started {
    Started {
        cpu: on_cpu_ns(),
        wall: Instant::now(),
    }
}

pub fn add(part: usize, since: Started) {
    WALL[part].fetch_add(since.wall.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let cpu = on_cpu_ns().saturating_sub(since.cpu);
    CPU[part].fetch_add(cpu, Ordering::Relaxed);
}

/// Wall microseconds per part, in a fixed order.
pub fn snapshot_us() -> [(&'static str, u64); PARTS] {
    std::array::from_fn(|i| (NAMES[i], WALL[i].load(Ordering::Relaxed) / 1000))
}

/// On-CPU microseconds per part, in the same order.
pub fn snapshot_cpu_us() -> [(&'static str, u64); PARTS] {
    std::array::from_fn(|i| (NAMES[i], CPU[i].load(Ordering::Relaxed) / 1000))
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_part_counts_its_wall_and_no_more_cpu_than_wall() {
        let started = super::start();
        // Spin for 5 ms: a fixed loop takes under a microsecond in release builds.
        let mut x = 0u64;
        while started.wall.elapsed() < std::time::Duration::from_millis(5) {
            x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(1));
        }
        super::add(super::APPEND, started);
        let wall = super::snapshot_us()[super::APPEND].1;
        let cpu = super::snapshot_cpu_us()[super::APPEND].1;
        assert!(wall > 0 && cpu <= wall + 1000);
        if cfg!(target_os = "linux") {
            assert!(cpu > 0);
        }
    }
}
