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
pub const DIGEST: usize = 27;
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
pub const COPY_EMIT: usize = 41;
const PARTS: usize = 42;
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
    "digest",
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
    "copy_emit",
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

// A tile takes its coordinator's counters and merges only the workers it joins.
type Trace = [[u64; PARTS]; 2];

thread_local! {
    static LOCAL: std::cell::RefCell<Trace> = const { std::cell::RefCell::new([[0; PARTS]; 2]) };
}

pub fn take() -> Trace {
    LOCAL.replace([[0; PARTS]; 2])
}

pub fn merge(child: Trace) {
    LOCAL.with_borrow_mut(|own| {
        for (sum, n) in own.iter_mut().flatten().zip(child.into_iter().flatten()) {
            *sum += n;
        }
    });
}

pub fn names() -> &'static [&'static str] {
    &NAMES
}

pub fn timed<T>(part: usize, work: impl FnOnce() -> T) -> T {
    let a = start();
    let v = work();
    add(part, a);
    v
}

pub fn start() -> Started {
    Started {
        cpu: on_cpu_ns(),
        wall: Instant::now(),
    }
}

pub fn add(part: usize, since: Started) {
    let wall = since.wall.elapsed().as_nanos() as u64;
    let cpu = on_cpu_ns().saturating_sub(since.cpu);
    WALL[part].fetch_add(wall, Ordering::Relaxed);
    CPU[part].fetch_add(cpu, Ordering::Relaxed);
    LOCAL.with_borrow_mut(|own| {
        own[0][part] += wall;
        own[1][part] += cpu;
    });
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
    fn tile_observes_only_its_own_workers() {
        use super::*;
        take();
        let both_ready = std::sync::Barrier::new(2);
        let (own, child) = std::thread::scope(|s| {
            let other = s.spawn(|| {
                timed(UNPACK, || both_ready.wait());
                both_ready.wait();
                take()
            });
            timed(TILE, || both_ready.wait());
            both_ready.wait();
            (take(), other.join().unwrap())
        });
        assert_eq!(own[0][UNPACK], 0);
        assert_eq!(child[0][TILE], 0);
        assert!(own[0][TILE] > 0 && child[0][UNPACK] > 0);
        merge(own);
        merge(child);
        let both = take();
        assert_eq!(both[0][UNPACK], child[0][UNPACK]);
        assert_eq!(both[0][TILE], own[0][TILE]);
        assert_eq!(take(), [[0; PARTS]; 2]);
    }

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
