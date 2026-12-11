//! Repeatable, deterministic CPU surrogate benchmark for Oboro's public BF16
//! projection prover, verifier, and core cryptographic/arithmetic kernels.
//!
//! This binary measures local CPU-host performance and exact receipt byte sizes
//! on a fixed Llama 3.1 8B layer-0-shaped BF16 projection fixture (`k = 4096`,
//! `rows = 128`, `32` cohort positions, 4-level recursive Circle-Ligerito
//! `log_cols = 18 -> 14 -> 10 -> 6`, Policy 3 unconditional unique decoding).
//!
//! Deterministic benchmark salts are used solely for repeatability of this
//! benchmark fixture; production provers must supply fresh CSPRNG salts.
//! Analytical scaling fields are tagged `DerivedRoofline` with
//! `measured_hardware_claims_permitted: false` per `AGENTS.md` section 6.

#[cfg(not(feature = "simd-sha512"))]
use oboro::core::sha512::ScalarSha512;
use oboro::core::{
    sha512::{sha512, sha512_four_with, Sha512, Sha512Compress},
    Ext16M31, WireLimits, M31, M31_PRIME,
};
use oboro::cuda::CpuReferenceGpuBackend;
use oboro::ir::native_fp::{Bf16DigitGrid, Bf16ProjectionContractions};
use oboro::pcs::{CircleFftPlan, LigeritoLevelSpec};
use oboro::prover::native_projection::Bf16DigitSource;
use oboro::public_bf16_projection::{
    profile, Bf16ProjectionAnchor, PublicProjectionContext, ReplyClaims,
};
use std::collections::BTreeMap;
use std::error::Error;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

#[cfg(feature = "simd-sha512")]
type BenchSha512 = oboro_sha512_simd::RuntimeSha512;
#[cfg(not(feature = "simd-sha512"))]
type BenchSha512 = ScalarSha512;

const ROWS: usize = 128;
const K: usize = 4096;
const POSITIONS: usize = 32;
// Exact Llama 3.1 8B full-session geometry constants (AGENTS.md section 6 / layout.rs):
// 32 layers * (4096 + 1024 + 1024 + 4096 + 14336 + 14336 + 4096) + 128256 = 1,504,512 outputs/step.
const LLAMA31_8B_OUTPUTS_PER_STEP: u64 = 1_504_512;
const LLAMA31_8B_POSITIONS_PER_REPLY: u64 = 1_023;
const LLAMA31_8B_SESSION_REPLIES: u64 = 5;
const LLAMA31_8B_REGISTERED_TILES: u64 = 336;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Approximate normal(0, sigma) via sum of 6 uniforms (Irwin-Hall, std = sqrt(6/12) = sqrt(0.5)).
    fn next_normal(&mut self, sigma: f64) -> f64 {
        let mut sum = 0.0f64;
        for _ in 0..6 {
            let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
            sum += u;
        }
        (sum - 3.0) * core::f64::consts::SQRT_2 * sigma
    }
}

fn f32_to_finite_bf16(value: f32) -> u16 {
    let clamped = value.clamp(-3.3e38_f32, 3.3e38_f32);
    let bits = clamped.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    let word = (rounded >> 16) as u16;
    if (word & 0x7f80) == 0x7f80 {
        (word & 0x8000) | 0x7f7f
    } else {
        word
    }
}

fn deterministic_salt(tag: u32, index: usize) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-CPU-SURROGATE-BENCH-SALT-v1");
    h.update(&tag.to_le_bytes());
    h.update(&(index as u64).to_le_bytes());
    h.finalize()
}

fn read_bf16_file(path: &PathBuf) -> Result<Vec<u16>, Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() != K * 2 {
        return Err(format!(
            "activation fixture {} has {} bytes, expected {}",
            path.display(),
            bytes.len(),
            K * 2
        )
        .into());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect())
}

struct ActivationSet {
    rows: Vec<Vec<u16>>,
    source_label: String,
}

fn build_activations(
    fixture_path: Option<&PathBuf>,
    fixture_label: Option<&str>,
) -> Result<ActivationSet, Box<dyn Error>> {
    let (base, source_label) = match fixture_path {
        Some(path) => (
            read_bf16_file(path)?,
            fixture_label
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| path.display().to_string()),
        ),
        None => {
            let mut rng = SplitMix64::new(0x0b07_0a17_2026_0001);
            let row = (0..K)
                .map(|_| f32_to_finite_bf16(rng.next_normal(0.35) as f32))
                .collect();
            (row, "synthetic_llama31_like_normal_sigma_0.35".to_string())
        }
    };
    let mut rng = SplitMix64::new(0x0b07_0a17_2026_0002);
    let mut rows = Vec::with_capacity(POSITIONS);
    rows.push(base.clone());
    for pos in 1..POSITIONS {
        // Rotate and flip signs deterministically so every position preserves
        // the exact real BF16 exponent/mantissa distribution while remaining distinct.
        let shift = (pos * 131) % K;
        let mut row = Vec::with_capacity(K);
        for i in 0..K {
            let mut w = base[(i + shift) % K];
            if (rng.next_u64() & 1) == 1 && (w & 0x7fff) != 0 {
                w ^= 0x8000;
            }
            row.push(w);
        }
        rows.push(row);
    }
    Ok(ActivationSet { rows, source_label })
}

fn build_weights() -> Vec<u16> {
    let mut rng = SplitMix64::new(0x0b07_0a17_2026_0003);
    // Llama 3.1 8B q_proj scale (~0.02 std) yields realistic 4-digit BF16 weight grids.
    (0..ROWS * K)
        .map(|_| f32_to_finite_bf16(rng.next_normal(0.02) as f32))
        .collect()
}

fn build_anchor(
    weights: &[u16],
    weight_grid: Bf16DigitGrid,
    root: [u8; 64],
) -> Bf16ProjectionAnchor {
    let k_bits = K.next_power_of_two().ilog2();
    let row_bits = ROWS.next_power_of_two().ilog2();
    let digit_bits = weight_grid.len().next_power_of_two().ilog2();
    let col_bits = 18.min(k_bits + row_bits);
    let low_output_bits = col_bits - k_bits;
    let make_level = |level: u8, log_rows: u32, log_cols: u32| LigeritoLevelSpec {
        level,
        log_rows,
        log_cols,
        q_queries: if level == 0 { 1500 } else { 1000 },
        blowup_bits: if level == 0 { 1 } else { 2 },
        cap_depth: 6.min(log_cols + 1),
    };
    let mut levels = vec![make_level(
        0,
        digit_bits + row_bits - low_output_bits,
        col_bits,
    )];
    let mut c = col_bits;
    while c > 8 {
        let r = 4.min(c - 6);
        c -= r;
        levels.push(make_level(levels.len() as u8, r, c));
    }
    let first_id = 16u32;
    let source_ids = (first_id..first_id + levels.len() as u32).collect();
    let raw_bytes: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
    Bf16ProjectionAnchor {
        root,
        raw_sha512: sha512(&raw_bytes),
        weight_grid,
        rows: ROWS,
        k: K,
        low_output_bits,
        levels,
        source_ids,
    }
}

fn sha512_backend_name() -> &'static str {
    #[cfg(feature = "simd-sha512")]
    {
        oboro_sha512_simd::RuntimeSha512::backend().as_str()
    }
    #[cfg(not(feature = "simd-sha512"))]
    {
        "scalar"
    }
}

fn process_cpu_ns() -> u64 {
    std::fs::read_to_string("/proc/thread-self/schedstat")
        .ok()
        .and_then(|s| s.split_whitespace().next()?.parse().ok())
        .unwrap_or(0)
}

fn profile_delta(
    before: &[(&'static str, u64)],
    after: &[(&'static str, u64)],
) -> BTreeMap<&'static str, u64> {
    before
        .iter()
        .zip(after.iter())
        .map(|((name, b), (_, a))| (*name, a.saturating_sub(*b)))
        .collect()
}

/// Standalone `fold_rows` surrogate matching `public_bf16_projection::joint::fold_rows`
/// on a full Llama 3.1 8B `q_proj`-height tile (`4096` rows x `width` diagonals x `32` positions).
fn bench_fold_rows_kernel(
    rows: usize,
    width: usize,
    positions: usize,
    iters: usize,
) -> (f64, f64, u64) {
    let mut rng = SplitMix64::new(0x0b07_0a17_2026_0004);
    let weights: Vec<[u32; 16]> = (0..rows)
        .map(|_| std::array::from_fn(|_| (rng.next_u64() as u32) % M31_PRIME))
        .collect();
    let sums: Vec<i32> = (0..rows * width)
        .map(|_| ((rng.next_u64() & 0x3ffff) as i32) - 0x20000)
        .collect();
    let largest = sums.iter().map(|n| n.unsigned_abs()).max().unwrap_or(1);
    let product_bound = u64::from(M31_PRIME - 1) * u64::from(largest);
    let chunk = ((i64::MAX as u64 / product_bound).min(weights.len() as u64)) as usize;

    let run_once = || -> Ext16M31 {
        let mut sink = Ext16M31::ZERO;
        for _ in 0..positions {
            let mut out = vec![Ext16M31::ZERO; width];
            let mut accumulators = vec![[0i64; 16]; width];
            for (row_chunk, weight_chunk) in sums.chunks(width * chunk).zip(weights.chunks(chunk)) {
                for (row, weight) in row_chunk.chunks_exact(width).zip(weight_chunk) {
                    for (acc, &n) in accumulators.iter_mut().zip(row) {
                        for (limb, &w) in acc.iter_mut().zip(weight) {
                            *limb += i64::from(w as i32) * i64::from(n);
                        }
                    }
                }
                for (sum, acc) in out.iter_mut().zip(&mut accumulators) {
                    *sum += Ext16M31::from_m31_limbs(acc.map(M31::from_i64));
                    *acc = [0; 16];
                }
            }
            sink += out[0];
        }
        sink
    };

    // Warmup
    black_box(run_once());
    let started = Instant::now();
    let mut sink = Ext16M31::ZERO;
    for _ in 0..iters {
        sink += black_box(run_once());
    }
    black_box(sink);
    let total_s = started.elapsed().as_secs_f64();
    let total_diags = (rows * width * positions) as u64;
    let per_iter_ms = (total_s / iters as f64) * 1e3;
    let m_diags_per_s = ((total_diags * iters as u64) as f64) / total_s / 1e6;
    (per_iter_ms, m_diags_per_s, total_diags)
}

fn bench_circle_fft_m31(log_domain: u32, iters: usize) -> Result<(f64, f64), Box<dyn Error>> {
    let plan = CircleFftPlan::new(log_domain)?;
    let n = plan.domain_size();
    let half = n / 2;
    let mut rng = SplitMix64::new(0x0b07_0a17_2026_0005);
    let coeffs: Vec<M31> = (0..half).map(|_| M31::from_u64(rng.next_u64())).collect();
    let mut evals = vec![M31::ZERO; n];
    // Warmup
    plan.forward_eval_m31(&coeffs, &mut evals)?;
    let started = Instant::now();
    for _ in 0..iters {
        plan.forward_eval_m31(black_box(&coeffs), black_box(&mut evals))?;
    }
    black_box(evals[0]);
    let total_s = started.elapsed().as_secs_f64();
    let per_iter_ms = (total_s / iters as f64) * 1e3;
    let m_elems_s = ((n * iters) as f64) / total_s / 1e6;
    Ok((per_iter_ms, m_elems_s))
}

fn bench_circle_fft_ext16(log_domain: u32, iters: usize) -> Result<(f64, f64), Box<dyn Error>> {
    let plan = CircleFftPlan::new(log_domain)?;
    let n = plan.domain_size();
    let half = n / 2;
    let mut rng = SplitMix64::new(0x0b07_0a17_2026_0006);
    let coeffs: Vec<Ext16M31> = (0..half)
        .map(|_| Ext16M31::from_m31_limbs(std::array::from_fn(|_| M31::from_u64(rng.next_u64()))))
        .collect();
    let mut evals = vec![Ext16M31::ZERO; n];
    // Warmup
    plan.forward_eval_ext(&coeffs, &mut evals)?;
    let started = Instant::now();
    for _ in 0..iters {
        plan.forward_eval_ext(black_box(&coeffs), black_box(&mut evals))?;
    }
    black_box(evals[0]);
    let total_s = started.elapsed().as_secs_f64();
    let per_iter_ms = (total_s / iters as f64) * 1e3;
    let m_elems_s = ((n * iters) as f64) / total_s / 1e6;
    Ok((per_iter_ms, m_elems_s))
}

fn bench_sha512() -> (f64, f64, f64, f64) {
    // 1-way stream: 16 MiB
    let total_bytes: usize = 16 * 1024 * 1024;
    let buf: Vec<u8> = (0..total_bytes)
        .map(|i| (i.wrapping_mul(31) ^ (i >> 8)) as u8)
        .collect();
    let started = Instant::now();
    let mut h = Sha512::new();
    h.update_with::<BenchSha512>(black_box(&buf));
    black_box(h.finalize());
    let s1 = started.elapsed().as_secs_f64();
    let mb_s_1way = (total_bytes as f64 / (1024.0 * 1024.0)) / s1;

    // 4-way parallel (exact OBORO-OBPC-frame-v3 4-run hashing pattern): 4 x 4 MiB = 16 MiB
    let quarter = total_bytes / 4;
    let (a, rest) = buf.split_at(quarter);
    let (b, rest) = rest.split_at(quarter);
    let (c, d) = rest.split_at(quarter);
    let started = Instant::now();
    let digests = sha512_four_with::<BenchSha512>(black_box([a, b, c, d]));
    black_box(digests);
    let s4 = started.elapsed().as_secs_f64();
    let mb_s_4way = (total_bytes as f64 / (1024.0 * 1024.0)) / s4;

    // Merkle pairs: 65,536 internal nodes (129 bytes hashed per node)
    let pair_count: usize = 65_536;
    let pairs: Vec<([u8; 64], [u8; 64])> = (0..pair_count)
        .map(|i| {
            let b = (i & 0xff) as u8;
            ([b; 64], [b.wrapping_add(1); 64])
        })
        .collect();
    let mut parents = vec![[0u8; 64]; pair_count];
    let started = Instant::now();
    BenchSha512::compress_merkle_pairs(black_box(&pairs), black_box(&mut parents));
    black_box(parents[0]);
    let sm = started.elapsed().as_secs_f64();
    let mpairs_s = (pair_count as f64) / sm / 1e6;
    let mb_s_merkle = ((pair_count * 129) as f64 / (1024.0 * 1024.0)) / sm;

    (mb_s_1way, mb_s_4way, mpairs_s, mb_s_merkle)
}

fn json_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut activation_fixture: Option<PathBuf> = None;
    let mut fixture_label: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--activation-fixture" => {
                let p = args
                    .next()
                    .ok_or("--activation-fixture requires a file path")?;
                activation_fixture = Some(PathBuf::from(p));
            }
            "--activation-label" => {
                let label = args
                    .next()
                    .ok_or("--activation-label requires a label string")?;
                fixture_label = Some(label);
            }
            "-h" | "--help" => {
                eprintln!("Usage: cpu_surrogate_bench [--activation-fixture <path-to-4096-bf16>] [--activation-label <label>]");
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    // 1. Construct fixed Llama 3.1 8B layer-0-shaped BF16 projection fixture.
    let ActivationSet {
        rows: activations,
        source_label: activation_source,
    } = build_activations(activation_fixture.as_ref(), fixture_label.as_deref())?;
    let weights = build_weights();
    let weight_grid = Bf16DigitGrid::from_words(&weights)?;
    let act_grid = Bf16DigitGrid::from_words(&activations[0])?;
    let diag_width = weight_grid.len() + act_grid.len() - 1;

    let template = build_anchor(&weights, weight_grid, [0; 64]);
    let base_leaves = 1usize << (template.levels[0].log_cols + template.levels[0].blowup_bits);
    let base_salts: Vec<[u8; 64]> = (0..base_leaves)
        .map(|i| deterministic_salt(template.source_ids[0], i))
        .collect();

    let backend = CpuReferenceGpuBackend;
    let source_start = Instant::now();
    let source = Bf16DigitSource::build(
        &backend,
        &weights,
        K,
        weight_grid,
        &template.levels[0],
        template.source_ids[0],
        base_salts,
    )?;
    let source_build_wall_ms = source_start.elapsed().as_secs_f64() * 1e3;
    let anchor = Bf16ProjectionAnchor {
        root: source.tree.root(),
        ..template
    };

    // Precompute exact ground-truth BF16 contractions and diagonals for all 32 positions.
    let prep_start = Instant::now();
    let mut expected_outputs = Vec::with_capacity(POSITIONS);
    let mut diagonals = Vec::with_capacity(POSITIONS);
    for x in &activations {
        let contraction = Bf16ProjectionContractions::from_operands(&weights, x)?;
        expected_outputs.push(contraction.output_bits.clone());
        diagonals.push(contraction.diagonals()?);
    }
    let contractions_prep_wall_ms = prep_start.elapsed().as_secs_f64() * 1e3;

    let successor_salts: Vec<Vec<[u8; 64]>> = anchor.levels[1..]
        .iter()
        .zip(&anchor.source_ids[1..])
        .map(|(level, &source_id)| {
            let leaves = 1usize << (level.log_cols + level.blowup_bits);
            (0..leaves)
                .map(|i| deterministic_salt(source_id, i))
                .collect()
        })
        .collect();

    let context = PublicProjectionContext {
        registry_sha512: sha512(b"OBORO-CPU-SURROGATE-BENCH-REGISTRY-v1"),
        request_sha512: sha512(b"OBORO-CPU-SURROGATE-BENCH-REQUEST-v1"),
        source_slot: 0,
        output_row_offset: 0,
    };
    let limits = WireLimits::default();
    let cohort = [ReplyClaims {
        context,
        activations: &activations,
        diagonals: &diagonals,
    }];

    // 2. Measure tile prove (claims frame packing + hashing + recursive Circle-Ligerito opening).
    let prof_wall_before = profile::snapshot_us();
    let prof_cpu_before = profile::snapshot_cpu_us();
    let cpu_before = process_cpu_ns();
    let prove_start = Instant::now();
    let mut encode_start = prove_start;
    let (frames, opening) = anchor.prove_session_opening(
        &cohort,
        1,
        &backend,
        &source.packed,
        &source.tree,
        &source.columns.as_slice(),
        successor_salts,
        &limits,
        || encode_start = Instant::now(),
    )?;
    let prove_wall_ms = prove_start.elapsed().as_secs_f64() * 1e3;
    let opening_encode_wall_ms = encode_start.elapsed().as_secs_f64() * 1e3;
    let prove_cpu_ms = process_cpu_ns().saturating_sub(cpu_before) as f64 / 1e6;
    let prove_prof_wall = profile_delta(&prof_wall_before, &profile::snapshot_us());
    let prove_prof_cpu = profile_delta(&prof_cpu_before, &profile::snapshot_cpu_us());

    let claims_frame = &frames[0];
    let claims_frame_bytes = claims_frame.len();
    let obpc_version = claims_frame[4];
    let opening_bytes = opening.len();
    let total_receipt_bytes = claims_frame_bytes + opening_bytes;
    let raw_claims_bytes = 16 + POSITIONS * ROWS * diag_width * 4;
    let claims_compression_ratio = raw_claims_bytes as f64 / claims_frame_bytes as f64;
    let claims_bytes_per_output = claims_frame_bytes as f64 / (POSITIONS * ROWS) as f64;

    // 3. Measure verifier replay (OBPC decode + opening verification + single-rounding derivation).
    let v_prof_wall_before = profile::snapshot_us();
    let v_prof_cpu_before = profile::snapshot_cpu_us();
    let v_cpu_before = process_cpu_ns();
    let verify_start = Instant::now();
    let decoded_diagonals = anchor.read_cohort_claims(&activations, claims_frame, &limits)?;
    let claims_decode_wall_ms = verify_start.elapsed().as_secs_f64() * 1e3;
    let verify_cohort = [ReplyClaims {
        context,
        activations: &activations,
        diagonals: &decoded_diagonals,
    }];
    let verified_outputs = anchor.verify_session_opening(&verify_cohort, 1, &opening, &limits)?;
    let verify_wall_ms = verify_start.elapsed().as_secs_f64() * 1e3;
    let verify_cpu_ms = process_cpu_ns().saturating_sub(v_cpu_before) as f64 / 1e6;
    let verify_prof_wall = profile_delta(&v_prof_wall_before, &profile::snapshot_us());
    let verify_prof_cpu = profile_delta(&v_prof_cpu_before, &profile::snapshot_cpu_us());

    let verified_outputs_match =
        verified_outputs.len() == 1 && verified_outputs[0] == expected_outputs;
    if !verified_outputs_match {
        return Err("verifier derived outputs disagree with ground-truth contractions".into());
    }

    // 4. Micro-kernels: repeated claims frame encode/hash/decode, Circle FFT, fold_rows, SHA-512.
    let claims_iters = 64usize;
    let claims_prof_before = profile::snapshot_us();
    let claims_enc_start = Instant::now();
    for _ in 0..claims_iters {
        let (f, d) = anchor.claims_frame(&activations, &diagonals, &limits)?;
        black_box((f.len(), d[0]));
    }
    let claims_frame_total_per_cohort_ms =
        claims_enc_start.elapsed().as_secs_f64() * 1e3 / claims_iters as f64;
    let claims_prof_delta = profile_delta(&claims_prof_before, &profile::snapshot_us());
    let claims_encode_avg_ms =
        claims_prof_delta["claims_encode"] as f64 / 1e3 / claims_iters as f64;
    let claims_hash_avg_ms = claims_prof_delta["claims_hash"] as f64 / 1e3 / claims_iters as f64;
    let claims_dec_start = Instant::now();
    for _ in 0..claims_iters {
        let d = anchor.read_cohort_claims(&activations, claims_frame, &limits)?;
        black_box(d.len());
    }
    let claims_decode_avg_ms = claims_dec_start.elapsed().as_secs_f64() * 1e3 / claims_iters as f64;

    let (fft_m31_19_ms, fft_m31_19_melems_s) = bench_circle_fft_m31(19, 8)?;
    let (fft_ext16_16_ms, fft_ext16_16_melems_s) = bench_circle_fft_ext16(16, 4)?;
    let (fft_ext16_19_ms, fft_ext16_19_melems_s) = bench_circle_fft_ext16(19, 2)?;
    let (fold_rows_ms, fold_rows_mdiags_s, fold_rows_diags) =
        bench_fold_rows_kernel(4096, diag_width, POSITIONS, 8);
    let (sha512_1way_mb_s, sha512_4way_mb_s, sha512_merkle_mpairs_s, sha512_merkle_mb_s) =
        bench_sha512();

    // 5. Analytical scaling to Llama 3.1 8B 5-reply session (DerivedRoofline ONLY).
    let session_outputs =
        LLAMA31_8B_OUTPUTS_PER_STEP * LLAMA31_8B_POSITIONS_PER_REPLY * LLAMA31_8B_SESSION_REPLIES;
    let derived_session_claims_bytes = (claims_bytes_per_output * session_outputs as f64) as u64;
    let derived_session_openings_bytes_lower_bound =
        opening_bytes as u64 * LLAMA31_8B_REGISTERED_TILES;
    // Surrogate CPU-s scaling:
    // - Per-output claims encode+hash scales with total session outputs / surrogate outputs
    //   using the 64-iteration averaged claims_frame timing for low jitter.
    // - Per-tile opening scales with 336 tiles / 5 replies (lower bound since surrogate has 128 vs 4096 rows).
    let surrogate_outputs = (POSITIONS * ROWS) as f64;
    let outputs_per_reply = (LLAMA31_8B_OUTPUTS_PER_STEP * LLAMA31_8B_POSITIONS_PER_REPLY) as f64;
    let single_claims_work_ms =
        (prove_prof_wall["claims_encode"] + prove_prof_wall["claims_hash"]) as f64 / 1e3;
    let opening_work_ms = (prove_wall_ms - single_claims_work_ms).max(0.0);
    let derived_issuer_cpu_s_per_reply_claims = ((claims_encode_avg_ms + claims_hash_avg_ms) / 1e3)
        * (outputs_per_reply / surrogate_outputs);
    let derived_issuer_cpu_s_per_reply_openings_lb = (opening_work_ms / 1e3)
        * (LLAMA31_8B_REGISTERED_TILES as f64 / LLAMA31_8B_SESSION_REPLIES as f64);
    let derived_issuer_cpu_s_per_reply_surrogate =
        derived_issuer_cpu_s_per_reply_claims + derived_issuer_cpu_s_per_reply_openings_lb;

    let levels_json: String = anchor
        .levels
        .iter()
        .map(|l| {
            format!(
                r#"{{"level":{},"log_rows":{},"log_cols":{},"blowup_bits":{},"q_queries":{},"cap_depth":{}}}"#,
                l.level, l.log_rows, l.log_cols, l.blowup_bits, l.q_queries, l.cap_depth
            )
        })
        .collect::<Vec<_>>()
        .join(",");

    println!(
        concat!(
            "{{",
            "\"schema_version\":1,",
            "\"kind\":\"oboro_cpu_surrogate_bench\",",
            "\"evidence_class\":\"cpu_host_surrogate\",",
            "\"sha512_backend\":\"{}\",",
            "\"fixture\":{{",
            "\"name\":\"llama31_8b_layer0_q_shaped_tile\",",
            "\"rows\":{},\"k\":{},\"positions\":{},",
            "\"weight_digits\":{},\"activation_digits\":{},\"diagonal_width\":{},",
            "\"activation_source\":\"{}\",",
            "\"levels\":[{}]",
            "}},",
            "\"receipt_bytes\":{{",
            "\"obpc_version\":{},",
            "\"raw_claims_bytes\":{},",
            "\"claims_frame_bytes\":{},",
            "\"claims_compression_ratio\":{:.4},",
            "\"claims_bytes_per_output\":{:.4},",
            "\"opening_bytes\":{},",
            "\"total_bytes\":{}",
            "}},",
            "\"prover\":{{",
            "\"tile_prove_wall_ms\":{:.3},",
            "\"tile_prove_cpu_ms\":{:.3},",
            "\"opening_encode_wall_ms\":{:.3},",
            "\"source_build_wall_ms\":{:.3},",
            "\"contractions_prep_wall_ms\":{:.3},",
            "\"profile_wall_ms\":{{",
            "\"claims_encode\":{:.3},\"claims_hash\":{:.3},\"activation_fold\":{:.3},",
            "\"weight_gemv\":{:.3},\"ligerito\":{:.3}",
            "}},",
            "\"profile_cpu_ms\":{{",
            "\"claims_encode\":{:.3},\"claims_hash\":{:.3},\"activation_fold\":{:.3},",
            "\"weight_gemv\":{:.3},\"ligerito\":{:.3}",
            "}}",
            "}},",
            "\"verifier\":{{",
            "\"replay_wall_ms\":{:.3},",
            "\"replay_cpu_ms\":{:.3},",
            "\"claims_decode_wall_ms\":{:.3},",
            "\"verified_outputs_match\":{},",
            "\"profile_wall_ms\":{{",
            "\"claims_encode\":{:.3},\"claims_hash\":{:.3},\"activation_fold\":{:.3},",
            "\"row_fold\":{:.3},\"rounding_check\":{:.3}",
            "}},",
            "\"profile_cpu_ms\":{{",
            "\"claims_encode\":{:.3},\"claims_hash\":{:.3},\"activation_fold\":{:.3},",
            "\"row_fold\":{:.3},\"rounding_check\":{:.3}",
            "}}",
            "}},",
            "\"micro_kernels\":{{",
            "\"claims_frame_avg_64x\":{{\"total_ms\":{:.4},\"encode_ms\":{:.4},\"hash_ms\":{:.4},\"decode_ms\":{:.4},\"encode_mb_s\":{:.2},\"decode_mb_s\":{:.2}}},",
            "\"circle_fft_m31_log19\":{{\"domain_size\":524288,\"wall_ms\":{:.3},\"m_elements_per_s\":{:.3}}},",
            "\"circle_fft_ext16_log16\":{{\"domain_size\":65536,\"wall_ms\":{:.3},\"m_elements_per_s\":{:.3}}},",
            "\"circle_fft_ext16_log19\":{{\"domain_size\":524288,\"wall_ms\":{:.3},\"m_elements_per_s\":{:.3}}},",
            "\"fold_rows\":{{\"rows\":4096,\"diagonal_width\":{},\"positions\":{},\"total_diagonals\":{},\"wall_ms\":{:.3},\"m_diagonals_per_s\":{:.3}}},",
            "\"sha512\":{{",
            "\"backend\":\"{}\",",
            "\"stream_1way_mb_s\":{:.2},",
            "\"parallel_4way_mb_s\":{:.2},",
            "\"merkle_pairs_mpairs_s\":{:.3},",
            "\"merkle_pairs_mb_s\":{:.2}",
            "}}",
            "}},",
            "\"derived_roofline\":{{",
            "\"evidence_class\":\"DerivedRoofline\",",
            "\"measured_hardware_claims_permitted\":false,",
            "\"note\":\"Analytical scaling from CPU-host surrogate fixture to Llama 3.1 8B 5-reply session (1,504,512 outputs/step x 1,023 positions x 5 replies; 336 tiles). Not a measured GPU wall-clock result.\",",
            "\"estimated_session_claims_bytes\":{},",
            "\"estimated_session_openings_bytes_lower_bound\":{},",
            "\"estimated_issuer_cpu_s_per_reply_claims\":{:.2},",
            "\"estimated_issuer_cpu_s_per_reply_openings_lb\":{:.2},",
            "\"estimated_issuer_cpu_s_per_reply_surrogate\":{:.2}",
            "}}",
            "}}"
        ),
        sha512_backend_name(),
        ROWS,
        K,
        POSITIONS,
        weight_grid.len(),
        act_grid.len(),
        diag_width,
        json_escape(&activation_source),
        levels_json,
        obpc_version,
        raw_claims_bytes,
        claims_frame_bytes,
        claims_compression_ratio,
        claims_bytes_per_output,
        opening_bytes,
        total_receipt_bytes,
        prove_wall_ms,
        prove_cpu_ms,
        opening_encode_wall_ms,
        source_build_wall_ms,
        contractions_prep_wall_ms,
        prove_prof_wall["claims_encode"] as f64 / 1e3,
        prove_prof_wall["claims_hash"] as f64 / 1e3,
        prove_prof_wall["activation_fold"] as f64 / 1e3,
        prove_prof_wall["weight_gemv"] as f64 / 1e3,
        prove_prof_wall["ligerito"] as f64 / 1e3,
        prove_prof_cpu["claims_encode"] as f64 / 1e3,
        prove_prof_cpu["claims_hash"] as f64 / 1e3,
        prove_prof_cpu["activation_fold"] as f64 / 1e3,
        prove_prof_cpu["weight_gemv"] as f64 / 1e3,
        prove_prof_cpu["ligerito"] as f64 / 1e3,
        verify_wall_ms,
        verify_cpu_ms,
        claims_decode_wall_ms,
        verified_outputs_match,
        verify_prof_wall["claims_encode"] as f64 / 1e3,
        verify_prof_wall["claims_hash"] as f64 / 1e3,
        verify_prof_wall["activation_fold"] as f64 / 1e3,
        verify_prof_wall["row_fold"] as f64 / 1e3,
        verify_prof_wall["rounding_check"] as f64 / 1e3,
        verify_prof_cpu["claims_encode"] as f64 / 1e3,
        verify_prof_cpu["claims_hash"] as f64 / 1e3,
        verify_prof_cpu["activation_fold"] as f64 / 1e3,
        verify_prof_cpu["row_fold"] as f64 / 1e3,
        verify_prof_cpu["rounding_check"] as f64 / 1e3,
        claims_frame_total_per_cohort_ms,
        claims_encode_avg_ms,
        claims_hash_avg_ms,
        claims_decode_avg_ms,
        (claims_frame_bytes as f64 / (1024.0 * 1024.0)) / (claims_encode_avg_ms / 1e3).max(1e-9),
        (claims_frame_bytes as f64 / (1024.0 * 1024.0)) / (claims_decode_avg_ms / 1e3).max(1e-9),
        fft_m31_19_ms,
        fft_m31_19_melems_s,
        fft_ext16_16_ms,
        fft_ext16_16_melems_s,
        fft_ext16_19_ms,
        fft_ext16_19_melems_s,
        diag_width,
        POSITIONS,
        fold_rows_diags,
        fold_rows_ms,
        fold_rows_mdiags_s,
        sha512_backend_name(),
        sha512_1way_mb_s,
        sha512_4way_mb_s,
        sha512_merkle_mpairs_s,
        sha512_merkle_mb_s,
        derived_session_claims_bytes,
        derived_session_openings_bytes_lower_bound,
        derived_issuer_cpu_s_per_reply_claims,
        derived_issuer_cpu_s_per_reply_openings_lb,
        derived_issuer_cpu_s_per_reply_surrogate,
    );
    Ok(())
}
