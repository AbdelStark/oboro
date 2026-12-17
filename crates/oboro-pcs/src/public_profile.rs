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
pub const BOUNDS: usize = 17;
pub const PACK_CALL: usize = 18;
pub const UNPACK: usize = 19;
pub const BIND_DRAWS: usize = 20;
pub const RANK_FOLD: usize = 21;
pub const MERGE_RANKS: usize = 22;
pub const EXPAND: usize = 23;
pub const ROUNDS: usize = 24;
pub const TERMINAL_READ: usize = 25;
pub const TERMINAL_SHAPE: usize = 26;
pub const DOT: usize = 27;
pub const COMMIT_SUCCESSOR: usize = 28;
pub const DRAW_COLUMNS: usize = 29;
pub const OPEN_PREDECESSOR: usize = 30;
pub const FETCH_BASE: usize = 31;
pub const SYMBOLS: usize = 32;
pub const REDUCE: usize = 33;
pub const BATCHED_WEIGHTS: usize = 34;
pub const ROW_POLY: usize = 35;
pub const FOLD_ROWS: usize = 36;
pub const LAST: usize = 37;
pub const ENCODE_PROOF: usize = 38;
pub const SALTS: usize = 39;
pub const TILE: usize = 40;
const PARTS: usize = 41;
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
    "bounds",
    "pack_call",
    "unpack",
    "bind_draws",
    "rank_fold",
    "merge_ranks",
    "expand",
    "rounds",
    "terminal_read",
    "terminal_shape",
    "dot",
    "commit_successor",
    "draw_columns",
    "open_predecessor",
    "fetch_base",
    "symbols",
    "reduce",
    "batched_weights",
    "row_poly",
    "fold_rows",
    "last",
    "encode_proof",
    "salts",
    "tile",
];
static PROCESS: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
static WALL: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];
static CPU: [AtomicU64; PARTS] = [const { AtomicU64::new(0) }; PARTS];

/// The start of a timed part on this thread.
pub struct Started {
    wall: Instant,
    cpu: u64,
    ticks: u64,
}

/// Nanoseconds this thread has run on a CPU: the first field of Linux's
/// schedstat. Zero where the file does not exist.
fn on_cpu_ns() -> u64 {
    std::fs::read_to_string("/proc/thread-self/schedstat")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}

// Whole-process user and system ticks, including overlapping helpers.
fn process_ticks() -> u64 {
    std::fs::read_to_string("/proc/self/stat")
        .ok()
        .and_then(|s| ticks(&s))
        .unwrap_or(0)
}

fn ticks(stat: &str) -> Option<u64> {
    let mut fields = stat.rsplit_once(") ")?.1.split_whitespace();
    let user = fields.nth(11)?.parse::<u64>().ok()?;
    user.checked_add(fields.next()?.parse().ok()?)
}

#[test]
fn process_time_excludes_children_and_handles_spaces() {
    let sample = "32 (a) b) R 4 5 6 7 8 9 10 11 12 13 140 50 16 17";
    assert_eq!(ticks(sample), Some(190));
    assert_eq!(ticks(&sample[..sample.find(" 50").unwrap()]), None);
}

pub fn snapshot_ticks() -> [(&'static str, u64); PARTS] {
    std::array::from_fn(|i| (NAMES[i], PROCESS[i].load(Ordering::Relaxed)))
}

pub fn timed<T>(part: usize, work: impl FnOnce() -> T) -> T {
    let a = start();
    let v = work();
    add(part, a);
    v
}

pub fn start() -> Started {
    Started {
        ticks: process_ticks(),
        cpu: on_cpu_ns(),
        wall: Instant::now(),
    }
}

pub fn add(part: usize, since: Started) {
    WALL[part].fetch_add(since.wall.elapsed().as_nanos() as u64, Ordering::Relaxed);
    let cpu = on_cpu_ns().saturating_sub(since.cpu);
    CPU[part].fetch_add(cpu, Ordering::Relaxed);
    PROCESS[part].fetch_add(
        process_ticks().saturating_sub(since.ticks),
        Ordering::Relaxed,
    );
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
