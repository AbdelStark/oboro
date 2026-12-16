//! Isolate resident OBIC packing on the 5 × 1,023 public layer-zero inputs.
//! Copy into crates/oboro/examples in a disposable export. Build with cuda.
//! Arguments are BF16 little-endian inputs, Key weights and Query weights.
//! The last shape repeats Query rows. This is a kernel diagnostic only.
//! A final 144 or 192 checks that many bytes per cell through the terminal.
use oboro_core::{sha512, Ext16M31 as F, M31};
use oboro_cuda::{CudaKernelBackend, GpuKernelBackend};
use oboro_ir::native_fp::{
    input_slices::{GroupedInput, PlaneNorm},
    Bf16DigitGrid,
};
use std::time::Instant;

const K: usize = 4096;
const T: usize = 5 * 1023;
const BODIES: [usize; 5] = [32, 64, 128, 256, 512];

fn hex(data: &[u8]) -> String {
    sha512(data).iter().map(|b| format!("{b:02x}")).collect()
}

fn words(path: &str, rows: usize) -> Vec<u16> {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len(), rows * K * 2);
    println!("words rows={rows} sha512={}", hex(&bytes));
    bytes
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect()
}

fn alpha(i: usize) -> F {
    let a = sha512(&(i as u64).to_le_bytes());
    F::from_m31_limbs(std::array::from_fn(|j| {
        M31::from_u64(u32::from_le_bytes(a[4 * j..4 * j + 4].try_into().unwrap()).into())
    }))
}

#[derive(PartialEq)]
struct Sample {
    frames: Vec<u8>,
    layout: Vec<[u32; 9]>,
    folds: Vec<F>,
    messages: Vec<F>,
}

fn descent<'a>(
    session: oboro_cuda::IndexedSession<'a>,
    rows: usize,
    scales: &[[F; 8]],
    powers: &[F],
) -> Vec<F> {
    let mut gpu = session.expand(powers, scales).unwrap();
    let mut previous = None;
    let mut out = Vec::new();
    for i in 0..(rows * T).next_power_of_two().ilog2() {
        let terms = gpu.round(previous).unwrap();
        assert_eq!(terms.len(), 1);
        out.extend(terms[0]);
        previous = Some(alpha(100_000 + i as usize));
    }
    let final_value = gpu.terminals(previous.unwrap()).unwrap();
    assert_eq!(final_value.len(), 1);
    out.extend(final_value);
    out
}

fn run(gpu: &CudaKernelBackend, weights: &[u16], inputs: &[GroupedInput<'_>], lanes: &[u8]) {
    let rows = weights.len() / K;
    let grid = Bf16DigitGrid::from_words(weights).unwrap();
    let norms = PlaneNorm::from_tile(grid, weights, K).unwrap();
    let mut packed = vec![0i8; grid.len() * weights.len()];
    for (i, &word) in weights.iter().enumerate() {
        for (j, d) in grid.nonzero_digits(word).unwrap() {
            packed[j * weights.len() + i] = d;
        }
    }
    let digits: Vec<_> = inputs.iter().map(|x| x.grid().len()).collect();
    let plans: Vec<_> = inputs
        .iter()
        .map(|x| x.plan(grid, &norms).unwrap())
        .collect();
    let bounds: Vec<_> = plans.iter().map(|b| b.encoding_bounds()).collect();
    let a: Vec<_> = (0..rows).map(alpha).collect();
    let bytes = std::env::args().nth(4).map(|s| s.parse::<u64>().unwrap());
    assert!(matches!(bytes, None | Some(144 | 192)));
    let z = alpha(50_000);
    let mut powers = vec![F::ONE];
    for j in 1..15 {
        powers.push(powers[j - 1] * z);
    }
    let scales: Vec<[F; 8]> = (0..T)
        .map(|p| std::array::from_fn(|r| alpha(10000 + p * 8 + r)))
        .collect();
    let mut reference: Option<Sample> = None;
    let mut usage = None;
    let idle = gpu.hbm_arena().usage().live_bytes;
    for trial in 0..=if bytes.is_some() { 5 } else { 50 } {
        // Warm up at the existing size. Use every ordinal once per five rounds.
        let (round, index) = if trial == 0 {
            (0, 0)
        } else {
            (1 + (trial - 1) / 5, (trial - 1) % 5)
        };
        let n = BODIES[if bytes.is_some() {
            0
        } else if round <= 5 {
            (index + round) % 5
        } else {
            (15 - index - round) % 5
        }];
        let mut layout = vec![[0u32; 9]; T];
        let mut frames = Vec::with_capacity(rows * T * 12);
        let mut calls = 0;
        let begin = Instant::now();
        let mut session = gpu
            .resident_indexed(&packed, grid.len(), rows, lanes, K, &digits)
            .unwrap()
            .expect("resident contract");
        let delta = gpu.hbm_arena().usage().live_bytes - idle;
        assert_eq!(*usage.get_or_insert(delta), delta);
        let contract = begin.elapsed();
        let start = Instant::now();
        for r in 0..5 {
            let lo = r * 1023;
            let hi = lo + 1023;
            for (p, l) in bounds[lo..hi].chunks(n).zip(layout[lo..hi].chunks_mut(n)) {
                let mut out = session.pack(rows, p, l).unwrap().expect("unexpected retry");
                calls += 1;
                for cohort in l.chunks(32) {
                    let size: usize = cohort.iter().map(|v| v[0] as usize).sum();
                    let (frame, rest) = out.split_at(size);
                    frames.extend_from_slice(b"OBIC\x01\0\0\0");
                    frames.extend_from_slice(&(size as u64).to_le_bytes());
                    frames.extend_from_slice(frame);
                    out = rest;
                }
                assert!(out.is_empty());
            }
        }
        let pack = start.elapsed();
        let start = Instant::now();
        let folds = session.fold(&a, K).unwrap();
        let fold = start.elapsed();
        let start = Instant::now();
        let messages = if let Some(size) = bytes {
            assert_eq!(delta, 192 + size * (rows * T) as u64);
            descent(session, rows, &scales, &powers)
        } else {
            session.close().unwrap();
            Vec::new()
        };
        let finish = start.elapsed();
        let total = begin.elapsed();
        let end = gpu.hbm_arena().usage();
        assert_eq!((end.live_bytes, end.unconfirmed_bytes), (idle, 0));
        assert_eq!(calls, 5 * 1023usize.div_ceil(n));
        assert!(layout.iter().all(|l| l[0] > 0 && l[1] > 0));
        let sample = Sample {
            frames,
            layout,
            folds,
            messages,
        };
        if let Some(first) = &reference {
            assert!(
                sample == *first,
                "resident panel mismatch at {rows} rows and {n} positions"
            );
        } else {
            let hash = hex(&sample.frames);
            if rows == 1024 {
                assert_eq!(hash,"18a6160df68e1dc025f15f9089426a73683bb7b1682b8ff7de605ee05b61070c18ece274fc45907130ce62dcb96026e5f374538f55e00e3304a5762fbe21ee82");
            }
            println!("reference rows={rows} positions={T} frames=160 bytes={} frame_sha512={hash} layout_sha512={} folds={} fold_sha512={} hbm={delta} width={}",
                     sample.frames.len(), hex(&sample.layout.iter().flatten().flat_map(|x|x.to_le_bytes()).collect::<Vec<_>>()),
                     sample.folds.len(),hex(&sample.folds.iter().flat_map(|x|x.to_le_bytes()).collect::<Vec<_>>()),bounds.iter().map(|b|b.0.len()).max().unwrap());
            if let Some(size) = bytes {
                println!(
                    "descent rows={rows} size={size} fields={} sha512={}",
                    sample.messages.len(),
                    hex(&sample
                        .messages
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<_>>())
                );
            }
            reference = Some(sample);
        }
        if let Some(size) = bytes {
            println!("storage rows={rows} size={size} trial={trial} contract_us={} pack_us={} fold_us={} descent_us={} total_us={}",
                 contract.as_micros(),pack.as_micros(),fold.as_micros(),finish.as_micros(),total.as_micros());
            continue;
        }
        println!("sample rows={rows} trial={trial} round={round} positions={n} calls={calls} contract_us={} pack_us={} fold_us={} wipe_us={} total_us={}",
                 contract.as_micros(),pack.as_micros(),fold.as_micros(),finish.as_micros(),total.as_micros());
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let x = words(&args[0], T);
    let key = words(&args[1], 1024);
    let query = words(&args[2], 4096);
    let (inputs, lanes) = GroupedInput::pack(&x.chunks_exact(K).collect::<Vec<_>>()).unwrap();
    let gpu = CudaKernelBackend::open(0).unwrap();
    run(&gpu, &key, &inputs, &lanes);
    run(&gpu, &query, &inputs, &lanes);
    run(&gpu, &query.repeat(2), &inputs, &lanes);
}
