//! Wave 4 empirical entropy and canonical codec benchmark for `OBRY` v2 served BF16 frames.
//!
//! Zero external crates. Measures empirical bitplane Shannon entropies (`H(sign)`, `H(exp)`,
//! `H(mant)`, `H(word)`), exact `OBRY` v1 vs `OBRY` v2 byte sizes, block-mode distribution, and
//! single-core release CPU throughput (encode, decode, and 4-run parallel SHA-512 frame hashing)
//! on real Llama 3.1 8B layer-0 BF16 fixtures (`docs/measurements/llama31-8b-layer0-q/`) plus
//! realistic multi-position synthetic distributions covering all Llama 3.1 8B projection roles,
//! sparse outputs, heavy-tailed outputs, and incompressible worst-case finite BF16.
//!
//! Run with:
//! `CARGO_TARGET_DIR=/tmp/oboro-target-receipt-diet cargo run --release --locked --offline -p oboro --features proving,simd-sha512 --example obry_entropy_bench`
//! Pass `--json` to emit a machine-readable CPU-host measurement report.

use oboro::public_bf16_projection::obry_packed::{
    decode_obry_v2_into, encode_obry_v2_into, obry_v2_frame_digest, BLOCK_WORDS,
    OBRY_PACKED_VERSION,
};
use oboro::public_bf16_projection::succinct::{decode_obry_v1, encode_obry_v1, obry_frame_digest};
use std::fs;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn uniform01(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 + 0.5;
        u * (1.0 / ((1u64 << 53) as f64))
    }

    fn normal(&mut self) -> f64 {
        let u1 = self.uniform01();
        let u2 = self.uniform01();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    /// Student-t with `df = 3` (heavy tails mimicking post-LayerNorm/Down-proj outlier spikes).
    fn student_t3(&mut self) -> f64 {
        let z = self.normal();
        let chi2 = self.normal().powi(2) + self.normal().powi(2) + self.normal().powi(2);
        z / (chi2 / 3.0).sqrt()
    }
}

fn f64_to_bf16(x: f64) -> u16 {
    let f = x as f32;
    if !f.is_finite() {
        return 0;
    }
    let bits = f.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    let bf = (rounded >> 16) as u16;
    if (bf & 0x7f80) == 0x7f80 {
        (bf & 0x8000) | 0x7f7f
    } else {
        bf
    }
}

fn load_bf16_file(path: &Path) -> Vec<u16> {
    let raw = fs::read(path).unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    assert_eq!(raw.len() % 2, 0);
    raw.chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect()
}

struct Dataset {
    name: String,
    category: &'static str,
    llama8b_role_weight: f64,
    positions: usize,
    rows: usize,
    data: Vec<Vec<u16>>,
}

struct EntropyStats {
    h_word: f64,
    h_sign: f64,
    h_exp: f64,
    h_mant: f64,
    h_sm_plus_exp: f64,
    top5_exp_cov: f64,
    zero_frac: f64,
}

fn shannon(counts: &[u64], total: usize) -> f64 {
    let n = total as f64;
    let mut h = 0.0;
    for &c in counts {
        if c > 0 {
            let p = (c as f64) / n;
            h -= p * p.log2();
        }
    }
    h
}

fn compute_entropy(data: &[Vec<u16>]) -> EntropyStats {
    let mut word_hist = vec![0u64; 65_536];
    let mut sign_hist = [0u64; 2];
    let mut exp_hist = [0u64; 256];
    let mut mant_hist = [0u64; 128];
    let mut sm_hist = [0u64; 256];
    let mut total = 0usize;
    let mut zeros = 0usize;

    for row in data {
        for &w in row {
            total += 1;
            if w == 0 {
                zeros += 1;
            }
            word_hist[usize::from(w)] += 1;
            sign_hist[usize::from(w >> 15)] += 1;
            let exp = usize::from((w >> 7) & 0xff);
            let mant = usize::from(w & 0x7f);
            let sm = usize::from(((w >> 8) & 0x80) | (w & 0x7f));
            exp_hist[exp] += 1;
            mant_hist[mant] += 1;
            sm_hist[sm] += 1;
        }
    }
    let mut sorted_exp = exp_hist;
    sorted_exp.sort_unstable_by(|a, b| b.cmp(a));
    let top5: u64 = sorted_exp.iter().take(5).sum();

    let h_exp = shannon(&exp_hist, total);
    let h_sm = shannon(&sm_hist, total);
    EntropyStats {
        h_word: shannon(&word_hist, total),
        h_sign: shannon(&sign_hist, total),
        h_exp,
        h_mant: shannon(&mant_hist, total),
        h_sm_plus_exp: h_sm + h_exp,
        top5_exp_cov: (top5 as f64) / (total as f64),
        zero_frac: (zeros as f64) / (total as f64),
    }
}

fn build_datasets() -> Vec<Dataset> {
    let root =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/measurements/llama31-8b-layer0-q");

    let mut datasets = Vec::new();
    let real_fixtures = [
        ("RealL0-Q-served-default", "served-default.bf16", 0.0),
        (
            "RealL0-Q-served-after-rmsnorm",
            "served-after-rmsnorm.bf16",
            0.0,
        ),
        ("RealL0-Q-served-fp32", "served-fp32-q.bf16", 0.0),
        ("RealL0-RMSNorm-out", "served-rmsnorm.bf16", 0.0),
        ("RealL0-Input", "input.bf16", 0.0),
    ];
    for (name, file, weight) in real_fixtures {
        let words = load_bf16_file(&root.join(file));
        let rows = words.len();
        // Tile 32 positions of the real fixture (131,072 words = 256 KB) for crisp release timing
        // while keeping exact per-block statistics identical (rows = 4096 is a multiple of 256).
        let data = vec![words; 32];
        datasets.push(Dataset {
            name: name.to_string(),
            category: "real_llama31_8b_layer0",
            llama8b_role_weight: weight,
            positions: 32,
            rows,
            data,
        });
    }

    // Realistic Llama 3.1 8B per-role multi-position served outputs (total weights across the 224
    // layer projections sum to 1.0: Q=9.52%, KV=4.76%, O=9.52%, Gate=33.33%, Up=33.33%, Down=9.52%).
    // Exact denominators: 32 * (4096 + 1024 + 1024 + 4096 + 14336 + 14336 + 4096) = 1,376,256.
    let total_layer_rows = 1_376_256.0_f64;
    let mut rng = Rng::new(0x0b47_2026_8b11_cafe);

    // 1. Q projection (Gaussian sigma=0.75 + 0.5% channel outliers, matching served-default.bf16)
    datasets.push(make_role_dataset(
        "Synth-Llama8B-Q",
        "llama8b_role_surrogate",
        (32.0 * 4096.0) / total_layer_rows,
        32,
        4096,
        &mut rng,
        |r, _row| {
            let mut v = r.normal() * 0.75;
            if (r.next_u64() & 0xff) == 0 {
                v *= 4.0;
            }
            f64_to_bf16(v)
        },
    ));

    // 2. K/V projections (1024 rows each)
    datasets.push(make_role_dataset(
        "Synth-Llama8B-KV",
        "llama8b_role_surrogate",
        (32.0 * 2048.0) / total_layer_rows,
        64,
        1024,
        &mut rng,
        |r, _row| {
            let mut v = r.normal() * 0.65;
            if (r.next_u64() & 0x1ff) == 0 {
                v *= 3.5;
            }
            f64_to_bf16(v)
        },
    ));

    // 3. O projection (4096 rows, tighter sigma ~ 0.18)
    datasets.push(make_role_dataset(
        "Synth-Llama8B-O",
        "llama8b_role_surrogate",
        (32.0 * 4096.0) / total_layer_rows,
        32,
        4096,
        &mut rng,
        |r, _row| f64_to_bf16(r.normal() * 0.18),
    ));

    // 4. Gate projection (14,336 rows, 33.3% of all outputs)
    datasets.push(make_role_dataset(
        "Synth-Llama8B-Gate",
        "llama8b_role_surrogate",
        (32.0 * 14336.0) / total_layer_rows,
        16,
        14336,
        &mut rng,
        |r, _row| f64_to_bf16(r.normal() * 0.55),
    ));

    // 5. Up projection (14,336 rows, 33.3% of all outputs)
    datasets.push(make_role_dataset(
        "Synth-Llama8B-Up",
        "llama8b_role_surrogate",
        (32.0 * 14336.0) / total_layer_rows,
        16,
        14336,
        &mut rng,
        |r, _row| f64_to_bf16(r.normal() * 0.45),
    ));

    // 6. Down projection (4096 rows, heavy-tailed Student-t3 mimicking Llama residual spikes)
    datasets.push(make_role_dataset(
        "Synth-Llama8B-Down-HeavyTail",
        "llama8b_role_surrogate",
        (32.0 * 4096.0) / total_layer_rows,
        32,
        4096,
        &mut rng,
        |r, row| {
            let scale = if row % 256 == 13 { 4.5 } else { 0.25 };
            f64_to_bf16(r.student_t3() * scale)
        },
    ));

    // 7. LM-Head logits (wide dynamic range sigma=3.0)
    datasets.push(make_role_dataset(
        "Synth-Llama8B-LmHead-Logits",
        "stress_regime",
        0.0,
        16,
        8192,
        &mut rng,
        |r, _row| f64_to_bf16(r.normal() * 3.0),
    ));

    // 8. 50%-zero sparse outputs (ReLU / pruned / MoE inactive channels; exercises SparsePlusZero)
    datasets.push(make_role_dataset(
        "Synth-Sparse50-PlusZero",
        "stress_regime",
        0.0,
        32,
        4096,
        &mut rng,
        |r, _row| {
            if (r.next_u64() & 1) == 0 {
                0x0000
            } else {
                f64_to_bf16(r.normal() * 0.5)
            }
        },
    ));

    // 9. Constant-exponent band (exercises ConstExp)
    datasets.push(make_role_dataset(
        "Synth-ConstExp-Band",
        "stress_regime",
        0.0,
        32,
        4096,
        &mut rng,
        |r, _row| {
            let sm = (r.next_u64() & 0xff) as u8;
            (((sm & 0x80) as u16) << 8) | (127u16 << 7) | ((sm & 0x7f) as u16)
        },
    ));

    // 10. Adversarial uniform finite BF16 (incompressible -> exercises OBRY v1 fallback!)
    datasets.push(make_role_dataset(
        "Stress-UniformFinite-FallbackV1",
        "stress_regime",
        0.0,
        32,
        4096,
        &mut rng,
        |r, _row| {
            let raw = r.next_u64();
            let exp = ((raw >> 8) % 255) as u16;
            let sign = ((raw >> 7) & 1) as u16;
            let mant = (raw & 0x7f) as u16;
            (sign << 15) | (exp << 7) | mant
        },
    ));

    datasets
}

fn make_role_dataset(
    name: &str,
    category: &'static str,
    weight: f64,
    positions: usize,
    rows: usize,
    rng: &mut Rng,
    mut gen: impl FnMut(&mut Rng, usize) -> u16,
) -> Dataset {
    let mut data = Vec::with_capacity(positions);
    for _ in 0..positions {
        let mut row = Vec::with_capacity(rows);
        for r in 0..rows {
            row.push(gen(rng, r));
        }
        data.push(row);
    }
    Dataset {
        name: name.to_string(),
        category,
        llama8b_role_weight: weight,
        positions,
        rows,
        data,
    }
}

struct BenchResult {
    name: String,
    category: &'static str,
    llama8b_role_weight: f64,
    words: usize,
    v1_bytes: usize,
    v2_bytes: usize,
    v2_version: u8,
    reduction_pct: f64,
    v2_bits_per_word: f64,
    entropy: EntropyStats,
    enc_v1_ms: f64,
    enc_v2_ms: f64,
    dec_v1_ms: f64,
    dec_v2_ms: f64,
    hash_v1_ms: f64,
    hash_v2_ms: f64,
    tag_counts: [usize; 17],
}

fn best_time_ms(iters: usize, mut f: impl FnMut()) -> f64 {
    // 3 warmup runs
    for _ in 0..3 {
        f();
    }
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        let ms = t0.elapsed().as_secs_f64() * 1_000.0;
        if ms < best {
            best = ms;
        }
    }
    best
}

fn count_v2_tags(frame: &[u8], total_words: usize) -> [usize; 17] {
    let mut counts = [0usize; 17];
    if frame.get(4) != Some(&OBRY_PACKED_VERSION) {
        return counts;
    }
    // Re-parse block headers lightly via byte offsets matching obry_packed wire format.
    // To stay 100% DRY and never duplicate decoding logic, parse tags directly using a tiny
    // cursor mirror for reporting only (correctness is already checked by decode_obry_v2_into).
    let mut at = 16usize;
    let mut rem_words = total_words;
    while rem_words > 0 {
        let n = rem_words.min(BLOCK_WORDS);
        rem_words -= n;
        let tag = frame[at];
        at += 1;
        counts[usize::from(tag)] += 1;
        if tag == 0 {
            continue;
        }
        let (inner, m) = if tag < 9 {
            (tag - 1, n)
        } else {
            let bmp_len = n.div_ceil(8);
            let nz: usize = frame[at..at + bmp_len]
                .iter()
                .map(|b| b.count_ones() as usize)
                .sum();
            at += bmp_len;
            (tag - 9, nz)
        };
        match inner {
            0 => at += 2 * m,
            1 => at += 1 + m,
            2..=4 => {
                let low = usize::from(inner);
                let span = (1u8 << inner) - 1;
                at += 1 + m;
                let code_bytes = (m * low).div_ceil(8);
                let codes = &frame[at..at + code_bytes];
                at += code_bytes;
                let mut n_esc = 0usize;
                let mask = (1u64 << low) - 1;
                let (mut buf, mut avail, mut idx) = (0u64, 0u32, 0usize);
                for _ in 0..m {
                    while avail < low as u32 {
                        buf |= u64::from(codes[idx]) << avail;
                        idx += 1;
                        avail += 8;
                    }
                    if (buf & mask) as u8 == span {
                        n_esc += 1;
                    }
                    buf >>= low;
                    avail -= low as u32;
                }
                at += n_esc;
            }
            5..=7 => {
                let k = usize::from(inner - 5);
                at += 1 + m + (m * k).div_ceil(8);
                let (mut buf, mut avail, mut idx) = (0u64, 0u32, at);
                let (mut bits, mut n_esc) = (0usize, 0usize);
                for _ in 0..m {
                    while avail < 8 && idx < frame.len() {
                        buf |= u64::from(frame[idx]) << avail;
                        idx += 1;
                        avail += 8;
                    }
                    let tz = buf.trailing_zeros();
                    if tz >= 8 {
                        buf >>= 8;
                        avail -= 8;
                        bits += 8;
                        n_esc += 1;
                    } else {
                        buf >>= tz + 1;
                        avail -= tz + 1;
                        bits += (tz + 1) as usize;
                    }
                }
                at += bits.div_ceil(8) + n_esc;
            }
            _ => unreachable!(),
        }
    }
    assert_eq!(at, frame.len());
    counts
}

fn bench_dataset(ds: &Dataset, iters: usize) -> BenchResult {
    let cap = 64 << 20;
    let words = ds.positions * ds.rows;
    let entropy = compute_entropy(&ds.data);

    let v1_frame = encode_obry_v1(&ds.data, ds.rows, cap).expect("encode_obry_v1");
    let mut v2_frame = Vec::new();
    encode_obry_v2_into(&ds.data, ds.rows, cap, &mut v2_frame).expect("encode_obry_v2");

    // Verify exact roundtrip and strict bijection.
    let mut decoded_flat = Vec::with_capacity(words);
    decode_obry_v2_into(&v2_frame, ds.positions, ds.rows, cap, &mut decoded_flat)
        .expect("decode_obry_v2");
    let expected_flat: Vec<u16> = ds.data.iter().flatten().copied().collect();
    assert_eq!(
        decoded_flat, expected_flat,
        "roundtrip mismatch on {}",
        ds.name
    );
    let v1_dec = decode_obry_v1(&v1_frame, ds.positions, ds.rows, cap).expect("decode_obry_v1");
    assert_eq!(v1_dec, ds.data);

    let tag_counts = count_v2_tags(&v2_frame, words);

    let enc_v1_ms = best_time_ms(iters, || {
        let f = encode_obry_v1(black_box(&ds.data), ds.rows, cap).unwrap();
        black_box(f);
    });
    let mut reusable_v2 = Vec::with_capacity(v1_frame.len());
    let enc_v2_ms = best_time_ms(iters, || {
        encode_obry_v2_into(black_box(&ds.data), ds.rows, cap, &mut reusable_v2).unwrap();
        black_box(reusable_v2.len());
    });
    let dec_v1_ms = best_time_ms(iters, || {
        let out = decode_obry_v1(black_box(&v1_frame), ds.positions, ds.rows, cap).unwrap();
        black_box(out);
    });
    let mut reusable_flat = Vec::with_capacity(words);
    let dec_v2_ms = best_time_ms(iters, || {
        decode_obry_v2_into(
            black_box(&v2_frame),
            ds.positions,
            ds.rows,
            cap,
            &mut reusable_flat,
        )
        .unwrap();
        black_box(reusable_flat.len());
    });
    let hash_v1_ms = best_time_ms(iters, || {
        black_box(obry_frame_digest(black_box(&v1_frame)));
    });
    let hash_v2_ms = best_time_ms(iters, || {
        black_box(obry_v2_frame_digest(black_box(&v2_frame)));
    });

    let v1_bytes = v1_frame.len();
    let v2_bytes = v2_frame.len();
    let reduction_pct = (1.0 - (v2_bytes as f64) / (v1_bytes as f64)) * 100.0;
    let v2_bits_per_word = ((v2_bytes - 16) as f64 * 8.0) / (words as f64);

    BenchResult {
        name: ds.name.clone(),
        category: ds.category,
        llama8b_role_weight: ds.llama8b_role_weight,
        words,
        v1_bytes,
        v2_bytes,
        v2_version: v2_frame[4],
        reduction_pct,
        v2_bits_per_word,
        entropy,
        enc_v1_ms,
        enc_v2_ms,
        dec_v1_ms,
        dec_v2_ms,
        hash_v1_ms,
        hash_v2_ms,
        tag_counts,
    }
}

fn mb_s(bytes: usize, ms: f64) -> f64 {
    (bytes as f64 / 1_000_000.0) / (ms / 1_000.0)
}

fn main() {
    let emit_json = std::env::args().any(|a| a == "--json");
    let iters = 21;
    let datasets = build_datasets();
    let results: Vec<BenchResult> = datasets.iter().map(|d| bench_dataset(d, iters)).collect();

    // Weighted summary across the 6 Llama 3.1 8B layer projection roles.
    let role_rows: Vec<&BenchResult> = results
        .iter()
        .filter(|r| r.llama8b_role_weight > 0.0)
        .collect();
    let w_sum: f64 = role_rows.iter().map(|r| r.llama8b_role_weight).sum();
    let weighted_reduction_pct: f64 = role_rows
        .iter()
        .map(|r| r.llama8b_role_weight * r.reduction_pct)
        .sum::<f64>()
        / w_sum;
    let weighted_v2_bpw: f64 = role_rows
        .iter()
        .map(|r| r.llama8b_role_weight * r.v2_bits_per_word)
        .sum::<f64>()
        / w_sum;
    let weighted_h_sm_exp: f64 = role_rows
        .iter()
        .map(|r| r.llama8b_role_weight * r.entropy.h_sm_plus_exp)
        .sum::<f64>()
        / w_sum;

    let role_raw_bytes: usize = role_rows.iter().map(|r| r.v1_bytes).sum();
    let role_enc_v1_ms: f64 = role_rows.iter().map(|r| r.enc_v1_ms).sum();
    let role_enc_v2_ms: f64 = role_rows.iter().map(|r| r.enc_v2_ms).sum();
    let role_dec_v1_ms: f64 = role_rows.iter().map(|r| r.dec_v1_ms).sum();
    let role_dec_v2_ms: f64 = role_rows.iter().map(|r| r.dec_v2_ms).sum();
    let role_hash_v1_ms: f64 = role_rows.iter().map(|r| r.hash_v1_ms).sum();
    let role_hash_v2_ms: f64 = role_rows.iter().map(|r| r.hash_v2_ms).sum();

    let enc_v2_raw_mb_s = mb_s(role_raw_bytes, role_enc_v2_ms);
    let dec_v2_raw_mb_s = mb_s(role_raw_bytes, role_dec_v2_ms);
    let hash_v1_raw_mb_s = mb_s(role_raw_bytes, role_hash_v1_ms);
    let hash_v2_raw_mb_s = mb_s(role_raw_bytes, role_hash_v2_ms);

    // Real Llama 3.1 8B layer-0 served Q baseline (`RealL0-Q-served-default`).
    let real_q = &results[0];

    // DerivedRoofline projection onto RFC-0015 Stage A 5-reply Llama 3.1 8B session (15.391 GB).
    let stage_a_obry_v1_gb = 15.391_f64;
    let stage_a_obry_v2_gb_real_q = stage_a_obry_v1_gb * (1.0 - real_q.reduction_pct / 100.0);
    let stage_a_obry_v2_gb_role_weighted =
        stage_a_obry_v1_gb * (1.0 - weighted_reduction_pct / 100.0);
    let stage_a_obry_saved_gb = stage_a_obry_v1_gb - stage_a_obry_v2_gb_role_weighted;
    // Per-reply (1/5 of 15.391 GB = 3.0782 GB) single-core CPU encode/decode/hash estimates.
    let per_reply_raw_mb = (stage_a_obry_v1_gb * 1_000.0) / 5.0;
    let per_reply_enc_v2_s_1core = per_reply_raw_mb / enc_v2_raw_mb_s;
    let per_reply_dec_v2_s_1core = per_reply_raw_mb / dec_v2_raw_mb_s;
    let per_reply_hash_delta_s_1core =
        per_reply_raw_mb / hash_v2_raw_mb_s - per_reply_raw_mb / hash_v1_raw_mb_s;

    let mut total_tags = [0usize; 17];
    for r in &role_rows {
        for (dst, &src) in total_tags.iter_mut().zip(&r.tag_counts) {
            *dst += src;
        }
    }

    if emit_json {
        println!("{{");
        println!("  \"schema_version\": 1,");
        println!("  \"kind\": \"obry_bf16_entropy_and_v2_codec_cpu_surrogate_bench\",");
        println!("  \"evidence_class\": \"cpu_host_surrogate\",");
        println!("  \"measured_hardware_claims_permitted\": false,");
        println!("  \"host\": \"agent-dev-01 (16-core AMD EPYC-Milan, AVX2+SHA-NI, single-core release timing)\",");
        println!("  \"method\": \"Exact lossless bijection verified on real Llama 3.1 8B layer-0 BF16 fixtures (docs/measurements/llama31-8b-layer0-q/) plus 6-role Llama 3.1 8B synthetic corpus and stress regimes; best of {iters} release iterations with proving,simd-sha512.\",");
        println!("  \"real_llama31_8b_layer0_q_served_default\": {{");
        println!("    \"h_word_bits\": {:.4},", real_q.entropy.h_word);
        println!("    \"h_sign_bits\": {:.4},", real_q.entropy.h_sign);
        println!("    \"h_exp_bits\": {:.4},", real_q.entropy.h_exp);
        println!("    \"h_mant_bits\": {:.4},", real_q.entropy.h_mant);
        println!(
            "    \"h_sm_plus_exp_bits\": {:.4},",
            real_q.entropy.h_sm_plus_exp
        );
        println!(
            "    \"top5_exp_coverage\": {:.4},",
            real_q.entropy.top5_exp_cov
        );
        println!(
            "    \"obry_v2_bits_per_word\": {:.4},",
            real_q.v2_bits_per_word
        );
        println!("    \"reduction_pct_vs_v1\": {:.3},", real_q.reduction_pct);
        println!(
            "    \"encode_v2_raw_mb_s\": {:.1},",
            mb_s(real_q.v1_bytes, real_q.enc_v2_ms)
        );
        println!(
            "    \"decode_v2_raw_mb_s\": {:.1},",
            mb_s(real_q.v1_bytes, real_q.dec_v2_ms)
        );
        println!(
            "    \"hash_v1_raw_mb_s\": {:.1},",
            mb_s(real_q.v1_bytes, real_q.hash_v1_ms)
        );
        println!(
            "    \"hash_v2_raw_mb_s\": {:.1}",
            mb_s(real_q.v1_bytes, real_q.hash_v2_ms)
        );
        println!("  }},");
        println!("  \"llama8b_role_weighted_summary\": {{");
        println!(
            "    \"weighted_h_sm_plus_exp_bits\": {:.4},",
            weighted_h_sm_exp
        );
        println!("    \"weighted_v2_bits_per_word\": {:.4},", weighted_v2_bpw);
        println!(
            "    \"weighted_gap_to_bitplane_entropy_bits\": {:.4},",
            weighted_v2_bpw - weighted_h_sm_exp
        );
        println!(
            "    \"weighted_reduction_pct_vs_v1\": {:.3},",
            weighted_reduction_pct
        );
        println!(
            "    \"encode_v1_raw_mb_s\": {:.1},",
            mb_s(role_raw_bytes, role_enc_v1_ms)
        );
        println!("    \"encode_v2_raw_mb_s\": {:.1},", enc_v2_raw_mb_s);
        println!(
            "    \"decode_v1_raw_mb_s\": {:.1},",
            mb_s(role_raw_bytes, role_dec_v1_ms)
        );
        println!("    \"decode_v2_raw_mb_s\": {:.1},", dec_v2_raw_mb_s);
        println!("    \"hash_v1_raw_mb_s\": {:.1},", hash_v1_raw_mb_s);
        println!("    \"hash_v2_raw_mb_s\": {:.1},", hash_v2_raw_mb_s);
        println!(
            "    \"hash_speedup_x\": {:.3},",
            role_hash_v1_ms / role_hash_v2_ms
        );
        println!("    \"role_block_tag_counts\": {:?}", total_tags);
        println!("  }},");
        println!("  \"derived_roofline_stage_a_5reply\": {{");
        println!("    \"evidence_class\": \"DerivedRoofline\",");
        println!("    \"measured_hardware_claims_permitted\": false,");
        println!("    \"rfc0015_obry_v1_gb\": {:.3},", stage_a_obry_v1_gb);
        println!(
            "    \"projected_obry_v2_gb_real_q_rate\": {:.3},",
            stage_a_obry_v2_gb_real_q
        );
        println!(
            "    \"projected_obry_v2_gb_role_weighted\": {:.3},",
            stage_a_obry_v2_gb_role_weighted
        );
        println!(
            "    \"projected_obry_saved_gb_role_weighted\": {:.3},",
            stage_a_obry_saved_gb
        );
        println!(
            "    \"projected_single_core_encode_s_per_reply\": {:.3},",
            per_reply_enc_v2_s_1core
        );
        println!(
            "    \"projected_single_core_decode_s_per_reply\": {:.3},",
            per_reply_dec_v2_s_1core
        );
        println!(
            "    \"projected_single_core_hash_delta_s_per_reply\": {:.3},",
            per_reply_hash_delta_s_1core
        );
        println!(
            "    \"projected_stage_a_c22_plus_obpo_v4v5_plus_obry_v2_gb\": {:.3}",
            stage_a_obry_v2_gb_role_weighted + 2.18 + 0.51 + 0.11
        );
        println!("  }},");
        println!("  \"datasets\": [");
        for (idx, r) in results.iter().enumerate() {
            let comma = if idx + 1 < results.len() { "," } else { "" };
            println!(
                "    {{\"name\": \"{}\", \"category\": \"{}\", \"llama8b_role_weight\": {:.4}, \"words\": {}, \"v1_bytes\": {}, \"v2_bytes\": {}, \"v2_version\": {}, \"reduction_pct\": {:.3}, \"v2_bits_per_word\": {:.4}, \"h_word\": {:.4}, \"h_exp\": {:.4}, \"h_sm_plus_exp\": {:.4}, \"top5_exp_cov\": {:.4}, \"zero_frac\": {:.4}, \"enc_v2_raw_mb_s\": {:.1}, \"dec_v2_raw_mb_s\": {:.1}, \"hash_v1_raw_mb_s\": {:.1}, \"hash_v2_raw_mb_s\": {:.1}}}{}",
                r.name,
                r.category,
                r.llama8b_role_weight,
                r.words,
                r.v1_bytes,
                r.v2_bytes,
                r.v2_version,
                r.reduction_pct,
                r.v2_bits_per_word,
                r.entropy.h_word,
                r.entropy.h_exp,
                r.entropy.h_sm_plus_exp,
                r.entropy.top5_exp_cov,
                r.entropy.zero_frac,
                mb_s(r.v1_bytes, r.enc_v2_ms),
                mb_s(r.v1_bytes, r.dec_v2_ms),
                mb_s(r.v1_bytes, r.hash_v1_ms),
                mb_s(r.v1_bytes, r.hash_v2_ms),
                comma
            );
        }
        println!("  ]");
        println!("}}");
        return;
    }

    println!("=== OBRY v2 Empirical BF16 Entropy & Codec CPU-Host Benchmark (agent-dev-01) ===");
    println!("EvidenceClass: cpu_host_surrogate (measured_hardware_claims_permitted: false)");
    println!(
        "{:<32} {:>6} {:>6} {:>7} {:>7} {:>7} {:>8} {:>8} {:>7}",
        "Dataset", "H(exp)", "H(bp)", "v2 b/w", "Save%", "Ver", "EncMB/s", "DecMB/s", "HashX"
    );
    for r in &results {
        println!(
            "{:<32} {:>6.3} {:>6.3} {:>7.3} {:>6.2}% {:>7} {:>8.1} {:>8.1} {:>6.2}x",
            r.name,
            r.entropy.h_exp,
            r.entropy.h_sm_plus_exp,
            r.v2_bits_per_word,
            r.reduction_pct,
            format!("v{}", r.v2_version),
            mb_s(r.v1_bytes, r.enc_v2_ms),
            mb_s(r.v1_bytes, r.dec_v2_ms),
            r.hash_v1_ms / r.hash_v2_ms,
        );
    }
    println!("\n--- Llama 3.1 8B 6-Role Weighted Summary ---");
    println!(
        "Bitplane entropy floor H(sm)+H(exp): {:.4} b/w | OBRY v2: {:.4} b/w (gap: +{:.4} b/w) | Saved: {:.3}%",
        weighted_h_sm_exp,
        weighted_v2_bpw,
        weighted_v2_bpw - weighted_h_sm_exp,
        weighted_reduction_pct
    );
    println!(
        "Throughput (raw MB/s, 1-core release): Enc v2 {:.1} (v1 {:.1}) | Dec v2 {:.1} (v1 {:.1}) | Hash v2 {:.1} vs v1 {:.1} ({:.2}x)",
        enc_v2_raw_mb_s,
        mb_s(role_raw_bytes, role_enc_v1_ms),
        dec_v2_raw_mb_s,
        mb_s(role_raw_bytes, role_dec_v1_ms),
        hash_v2_raw_mb_s,
        hash_v1_raw_mb_s,
        role_hash_v1_ms / role_hash_v2_ms,
    );
    println!("Role block tag counts [0..=16]: {:?}", total_tags);
    println!("\n--- DerivedRoofline Stage A 5-Reply Projection (measured_hardware_claims_permitted: false) ---");
    println!(
        "RFC-0015 OBRY v1: {:.3} GB -> OBRY v2: {:.3} GB (role-weighted, -{:.3} GB / -{:.2}%) | {:.3} GB (real L0-Q rate)",
        stage_a_obry_v1_gb,
        stage_a_obry_v2_gb_role_weighted,
        stage_a_obry_saved_gb,
        weighted_reduction_pct,
        stage_a_obry_v2_gb_real_q,
    );
    println!(
        "Per-reply (3.078 GB raw) 1-core CPU: Enc {:.2} s | Dec {:.2} s | SHA-512 delta {:+.2} s",
        per_reply_enc_v2_s_1core, per_reply_dec_v2_s_1core, per_reply_hash_delta_s_1core
    );
    println!(
        "Combined Stage A (OBRY v2 + OBPO v4/v5 compact + OBRS c22): ~{:.2} GB (vs 18.68 GB raw Stage A, 119.44 GB main)",
        stage_a_obry_v2_gb_role_weighted + 2.18 + 0.51 + 0.11
    );
}
