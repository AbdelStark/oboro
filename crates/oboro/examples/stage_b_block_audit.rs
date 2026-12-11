//! Live CPU-host surrogate byte audit for RFC-0015 / RFC-0016 Stage B MLP blocks and
//! `OBRP` v1 vs `OBRP` v2 (`BatchedL0RecursiveClaim(L0CodewordMode::Uncertified)`), plus
//! an honest `DerivedRoofline { measured_hardware_claims_permitted: false }` 32-layer
//! Llama 3.1 8B session byte budget combining PR 1 (`OBPB` v1), PR 2 (`OBRB`/`OBRC` v3),
//! and PR 3 (`OBRP` v2).
//!
//! All local byte counts and wall-clock timings are measured on the local CPU host
//! (`evidence_class: "cpu_host_surrogate"`). Full 32-layer Llama 3.1 8B projections are
//! strictly tagged `DerivedRoofline { measured_hardware_claims_permitted: false }`.

use oboro::core::{sha512, Sha512, WireLimits, M31};
use oboro::cuda::CpuReferenceGpuBackend;
use oboro::ir::native_fp::carry_collapse::build_carry_collapse_witness;
use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid, Bf16Unary};
use oboro::pcs::udr::{L0CodewordMode, LigeritoLevelSpec};
use oboro::pcs::{CircleFftPlan, SaltedMerkleTree512};
use oboro::public_bf16_projection::batched_obpo::{
    optimal_batched_weight_tail, policy3_weight_anchor_levels, prove_batched_obpo,
    verify_batched_obpo, BatchedObpoTileProver, BatchedObpoTileVerifier,
};
use oboro::public_bf16_projection::stage_b::{decode_obrb_v3, StageBVerifiedCommitment};
use oboro::public_bf16_projection::stage_b_chain::{
    prove_stage_b_chained_layer, verify_stage_b_chained_layer, StageBCommittedLayerState,
};
use oboro::public_bf16_projection::stage_b_swiglu::{
    aligned_uncertified_witness_pcs_schedule, bf16_mul_exact, decode_obrp_v1, decode_obrp_v2,
    optimal_swiglu_v2_l0_params, prove_stage_b_swiglu_product, prove_stage_b_swiglu_product_v2,
    stage_b_swiglu_v2_interactive_error, verify_stage_b_swiglu_product,
    verify_stage_b_swiglu_product_v2, OBRP_NUM_COLS,
};
use oboro::public_bf16_projection::stage_b_unary::{
    prove_stage_b_unary_link, verify_stage_b_unary_link,
};
use oboro::public_bf16_projection::succinct::{default_witness_pcs_schedule, WitnessCommitment};
use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_normal(&mut self, sigma: f64) -> f64 {
        let mut sum = 0.0f64;
        for _ in 0..6 {
            sum += (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        }
        (sum - 3.0) * core::f64::consts::SQRT_2 * sigma
    }
}

fn f32_to_finite_bf16(value: f32) -> u16 {
    let bits = value.clamp(-3.3e38_f32, 3.3e38_f32).to_bits();
    let word = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
    if (word & 0x7f80) == 0x7f80 {
        (word & 0x8000) | 0x7f7f
    } else {
        word
    }
}

fn canonical_silu(x: u16) -> u16 {
    let (lo, _hi) = Bf16Unary::Silu.accepted_magnitudes(x).unwrap().unwrap();
    if lo == 0 {
        0x0000
    } else if (x >> 15) != 0 {
        lo | 0x8000
    } else {
        lo
    }
}

fn deterministic_salt(tag: u32, index: usize) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-STAGEB-BLOCK-AUDIT-SALT-v1");
    h.update(&tag.to_le_bytes());
    h.update(&(index as u64).to_le_bytes());
    h.finalize()
}

fn make_level_salts(levels: &[LigeritoLevelSpec], ids: &[u32]) -> Vec<Vec<[u8; 64]>> {
    levels
        .iter()
        .zip(ids)
        .map(|(l, &id)| {
            (0..(1usize << (l.log_cols + l.blowup_bits)))
                .map(|i| deterministic_salt(id, i))
                .collect()
        })
        .collect()
}

fn load_llama_activation_words(path: Option<&PathBuf>) -> Result<Vec<u16>, Box<dyn Error>> {
    match path {
        Some(p) => {
            let bytes = std::fs::read(p)?;
            if bytes.len() < 2 || bytes.len() % 2 != 0 {
                return Err(format!("invalid bf16 activation file {}", p.display()).into());
            }
            Ok(bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect())
        }
        None => {
            let mut rng = SplitMix64(0x11a3_a318_0000_0001);
            Ok((0..4096)
                .map(|_| f32_to_finite_bf16(rng.next_normal(0.5) as f32))
                .collect())
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn commit_surrogate_state(
    words: &[u16],
    num_cols: usize,
    live_rows: usize,
    rows: usize,
    positions: usize,
    wit_levels: Vec<LigeritoLevelSpec>,
    wit_source_ids: Vec<u32>,
    salt_tag: u32,
) -> Result<StageBCommittedLayerState, Box<dyn Error>> {
    let padded_rows = live_rows.next_power_of_two();
    let y_col_index = num_cols - 1;
    let n = padded_rows.ilog2() as usize;
    let low_bits = wit_levels[0].log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    let col_bits = num_cols.next_power_of_two().ilog2() as usize;
    let h_len = 1usize << high_bits;
    let phys_rows = 1usize << (col_bits + high_bits);
    let phys_cols = 1usize << low_bits;
    let mut coeff_rows = vec![vec![M31::ZERO; phys_cols]; phys_rows];
    for c in 0..y_col_index {
        for h in 0..h_len {
            let base = h << low_bits;
            let take = padded_rows.saturating_sub(base).min(phys_cols);
            for (j, cell) in coeff_rows[c * h_len + h].iter_mut().enumerate().take(take) {
                *cell = M31::new(((c * 97 + base + j) % 65_521) as u32);
            }
        }
    }
    for h in 0..h_len {
        let base = h << low_bits;
        let take = padded_rows.saturating_sub(base).min(phys_cols);
        for j in 0..take {
            coeff_rows[y_col_index * h_len + h][j] = M31::new(u32::from(words[base + j]));
        }
    }
    let depth = wit_levels[0].log_cols + wit_levels[0].blowup_bits;
    let domain = 1usize << depth;
    let fft = CircleFftPlan::new(depth)?;
    let mut encoded_columns = vec![vec![M31::ZERO; phys_rows]; domain];
    let mut evals = vec![M31::ZERO; domain];
    for (r, row) in coeff_rows.iter().enumerate() {
        fft.forward_eval_m31(row, &mut evals)?;
        for (col, &ev) in encoded_columns.iter_mut().zip(&evals) {
            col[r] = ev;
        }
    }
    let base_salts: Vec<[u8; 64]> = (0..domain)
        .map(|i| deterministic_salt(salt_tag, i))
        .collect();
    let tree = SaltedMerkleTree512::build(wit_source_ids[0], &encoded_columns, base_salts)?;
    let wit_root = tree.root();
    Ok(StageBCommittedLayerState {
        commitment: StageBVerifiedCommitment {
            wit_root,
            pushforward_root: [0x5Au8; 64],
            y_col_index,
            live_rows,
            padded_rows,
        },
        wit_commit: WitnessCommitment {
            coeff_rows,
            tree,
            encoded_columns,
        },
        y_words: words.iter().map(|&w| M31::new(u32::from(w))).collect(),
        rows,
        positions,
        wit_levels,
        wit_source_ids,
    })
}

struct AuditLayer {
    anchor: Bf16ProjectionAnchor,
    w_words: Vec<u16>,
    packed_weights: Vec<i8>,
    weight_tree: SaltedMerkleTree512,
    columns: Vec<Vec<M31>>,
    w_succ_salts: Vec<Vec<[u8; 64]>>,
    context: PublicProjectionContext,
}

#[allow(clippy::too_many_arguments)]
fn build_audit_layer(
    rows: usize,
    k: usize,
    low_output_bits: u32,
    seed: u64,
    source_id: u32,
    slot: u32,
    l0_blowup_bits: u32,
    l0_mode: L0CodewordMode,
) -> Result<AuditLayer, Box<dyn Error>> {
    let mut rng = SplitMix64(seed);
    let w_words: Vec<u16> = (0..rows * k)
        .map(|_| f32_to_finite_bf16(rng.next_normal(0.04) as f32))
        .collect();
    let weight_grid = Bf16DigitGrid::from_words(&w_words)?;
    let dw = weight_grid.len();
    let row_bits = rows.next_power_of_two().ilog2();
    let k_pow2 = k.next_power_of_two();
    let hi_len = 1usize << (row_bits - low_output_bits);
    let lo_len = 1usize << low_output_bits;
    let phys_rows = dw.next_power_of_two() * hi_len;
    let phys_cols = lo_len * k_pow2;
    let log_rows = phys_rows.ilog2();
    let log_cols = phys_cols.ilog2();
    let mut packed_weights = vec![0i8; phys_rows * phys_cols];
    let mut wd = vec![0i8; dw];
    for o in 0..rows {
        let o_lo = o & (lo_len - 1);
        let o_hi = o >> low_output_bits;
        for j in 0..k {
            weight_grid.digits(w_words[o * k + j], &mut wd)?;
            for (w_idx, &dig) in wd.iter().enumerate() {
                packed_weights[(w_idx * hi_len + o_hi) * phys_cols + o_lo * k_pow2 + j] = dig;
            }
        }
    }
    let levels =
        policy3_weight_anchor_levels(log_rows, log_cols, l0_blowup_bits, 3, 372, 372, l0_mode)?;
    let source_ids: Vec<u32> = (0..levels.len())
        .map(|i| source_id.wrapping_add(i as u32))
        .collect();
    let depth = log_cols + l0_blowup_bits;
    let domain = 1usize << depth;
    let fft = CircleFftPlan::new(depth)?;
    let mut columns = vec![vec![M31::ZERO; phys_rows]; domain];
    let mut evals = vec![M31::ZERO; domain];
    for r in 0..phys_rows {
        let row_m31: Vec<M31> = packed_weights[r * phys_cols..(r + 1) * phys_cols]
            .iter()
            .map(|&v| M31::from_i64(i64::from(v)))
            .collect();
        fft.forward_eval_m31(&row_m31, &mut evals)?;
        for (col, &ev) in columns.iter_mut().zip(&evals) {
            col[r] = ev;
        }
    }
    let base_salts: Vec<[u8; 64]> = (0..domain)
        .map(|i| deterministic_salt(source_id, i))
        .collect();
    let weight_tree = SaltedMerkleTree512::build(source_id, &columns, base_salts)?;
    let w_succ_salts = make_level_salts(&levels[1..], &source_ids[1..]);
    let raw_bytes: Vec<u8> = w_words.iter().flat_map(|x| x.to_le_bytes()).collect();
    Ok(AuditLayer {
        anchor: Bf16ProjectionAnchor {
            root: weight_tree.root(),
            raw_sha512: sha512(&raw_bytes),
            weight_grid,
            rows,
            k,
            low_output_bits,
            levels,
            source_ids,
        },
        w_words,
        packed_weights,
        weight_tree,
        columns,
        w_succ_salts,
        context: PublicProjectionContext {
            registry_sha512: [0xA1; 64],
            request_sha512: [0xA2; 64],
            source_slot: slot,
            output_row_offset: 0,
        },
    })
}

#[allow(clippy::type_complexity)]
fn forward_diags(
    layer: &AuditLayer,
    xs: &[Vec<u16>],
) -> Result<(Vec<Vec<u16>>, Vec<Vec<i32>>, usize, usize), Box<dyn Error>> {
    let rows = layer.anchor.rows;
    let k = layer.anchor.k;
    let r_pow2 = rows.next_power_of_two();
    let wg = layer.anchor.weight_grid;
    let dw = wg.len();
    let mut wd = vec![0i8; dw];
    let mut served = Vec::with_capacity(xs.len());
    let mut diags = Vec::with_capacity(xs.len());
    let mut flat_w = Vec::new();
    let mut flat_d = Vec::new();
    let mut flat_e0 = Vec::new();
    for x in xs {
        let xg = Bf16DigitGrid::from_words(x)?;
        let dx = xg.len();
        let width = dw + dx - 1;
        let e0 = wg.exponent() + xg.exponent();
        let mut y = Vec::with_capacity(rows);
        let mut pos_d = vec![0i32; rows * width];
        let mut xd = vec![0i8; dx];
        for o in 0..rows {
            y.push(bf16_dot(&layer.w_words[o * k..(o + 1) * k], x)?.bits);
            for j in 0..k {
                wg.digits(layer.w_words[o * k + j], &mut wd)?;
                xg.digits(x[j], &mut xd)?;
                for a in 0..dw {
                    for b in 0..dx {
                        pos_d[o * width + a + b] += i32::from(wd[a]) * i32::from(xd[b]);
                    }
                }
            }
            flat_d.push(pos_d[o * width..(o + 1) * width].to_vec());
            flat_e0.push(e0);
        }
        for _ in rows..r_pow2 {
            flat_d.push(vec![0i32; width]);
            flat_e0.push(e0);
        }
        flat_w.extend_from_slice(&y);
        flat_w.resize(flat_w.len() + (r_pow2 - rows), 0x0000);
        served.push(y);
        diags.push(pos_d);
    }
    let probe = build_carry_collapse_witness(&flat_d, &flat_e0, k, &flat_w, false)?;
    Ok((
        served,
        diags,
        probe.committed_column_count(),
        probe.padded_rows,
    ))
}

fn bench_obrp_ab(
    label: &str,
    live_rows: usize,
    base_words: &[u16],
    limits: &WireLimits,
) -> Result<(usize, usize), Box<dyn Error>> {
    let padded_rows = live_rows.next_power_of_two();
    let mut a_words = vec![0u16; padded_rows];
    let mut b_words = vec![0u16; padded_rows];
    let mut rng = SplitMix64(0x55AA_1234 ^ (live_rows as u64));
    for i in 0..live_rows {
        let src = base_words[i % base_words.len()];
        a_words[i] = canonical_silu(src);
        let scale = f32_to_finite_bf16((rng.next_normal(0.35) as f32).clamp(-4.0, 4.0));
        b_words[i] = scale;
    }

    // Optimal aligned OBRP v2 schedule (strictly L0CodewordMode::Uncertified).
    let (c0, b0, opt_tail) = optimal_swiglu_v2_l0_params(padded_rows, 1, 17, 16, 3, 372)?;
    let (a_lvls, a_ids) =
        aligned_uncertified_witness_pcs_schedule(1, padded_rows, c0, b0, 372, 2000)?;
    let (b_lvls, b_ids) =
        aligned_uncertified_witness_pcs_schedule(17, padded_rows, c0, b0, 372, 2100)?;
    let (z_lvls, z_ids) =
        aligned_uncertified_witness_pcs_schedule(OBRP_NUM_COLS, padded_rows, c0, b0, 372, 2200)?;
    let err = stage_b_swiglu_v2_interactive_error(
        live_rows, &z_lvls[0], &a_lvls[0], &b_lvls[0], &opt_tail,
    )?;
    let bits = -err.log2();

    // Commit a (1 col, OBRU) and b (17 cols, OBRB v3).
    let a_state = commit_surrogate_state(
        &a_words,
        1,
        live_rows,
        live_rows,
        1,
        a_lvls.clone(),
        a_ids.clone(),
        3001,
    )?;
    let b_state = commit_surrogate_state(
        &b_words,
        17,
        live_rows,
        live_rows,
        1,
        b_lvls.clone(),
        b_ids.clone(),
        3002,
    )?;

    // 1. OBRP v1 baseline on the exact same aligned schedules (3 independent L1..Lk tails).
    let a_succ = make_level_salts(&a_lvls[1..], &a_ids[1..]);
    let b_succ = make_level_salts(&b_lvls[1..], &b_ids[1..]);
    let mut z_all = make_level_salts(&z_lvls, &z_ids);
    let z_base_v1 = z_all.remove(0);
    let z_succ_v1 = z_all;
    let t0 = Instant::now();
    let (rcpt_v1, _) = prove_stage_b_swiglu_product(
        &a_state, &b_state, a_succ, b_succ, &z_lvls, &z_ids, z_base_v1, z_succ_v1, limits,
    )?;
    let prove_v1_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    verify_stage_b_swiglu_product(
        &a_state.commitment,
        &a_lvls,
        &a_ids,
        &b_state.commitment,
        &b_lvls,
        &b_ids,
        &rcpt_v1,
        &z_lvls,
        &z_ids,
        limits,
    )?;
    let verify_v1_ms = t1.elapsed().as_secs_f64() * 1e3;
    let dec1 = decode_obrp_v1(&rcpt_v1.obrp, limits)?;
    let v1_pcs = dec1.z_pcs_body.len() + dec1.a_pcs_body.len() + dec1.b_pcs_body.len();
    let v1_alg = rcpt_v1.obrp.len() - v1_pcs;

    // 2. OBRP v2 (ONE shared uncertified L1..Lk tail across [z, a, b] on ONE Transcript512).
    let tail_ids: Vec<u32> = (0..opt_tail.len()).map(|i| 2500 + i as u32).collect();
    let z_base_v2: Vec<[u8; 64]> = (0..(1usize << (z_lvls[0].log_cols + z_lvls[0].blowup_bits)))
        .map(|i| deterministic_salt(2400, i))
        .collect();
    let tail_salts = make_level_salts(&opt_tail, &tail_ids);
    let t2 = Instant::now();
    let (rcpt_v2, _) = prove_stage_b_swiglu_product_v2(
        &a_state, &b_state, &z_lvls, &z_ids, z_base_v2, &opt_tail, &tail_ids, tail_salts, limits,
    )?;
    let prove_v2_ms = t2.elapsed().as_secs_f64() * 1e3;
    let t3 = Instant::now();
    verify_stage_b_swiglu_product_v2(
        &a_state.commitment,
        &a_lvls,
        &a_ids,
        &b_state.commitment,
        &b_lvls,
        &b_ids,
        &rcpt_v2,
        &z_lvls,
        &z_ids,
        limits,
    )?;
    let verify_v2_ms = t3.elapsed().as_secs_f64() * 1e3;
    let dec2 = decode_obrp_v2(&rcpt_v2.obrp, limits)?;
    let v2_pcs = dec2.batched_pcs_body.len();
    let v2_alg = rcpt_v2.obrp.len() - v2_pcs;

    println!(
        "  [{label}] live={live_rows} (P={padded_rows}, c0={c0}, b0={b0}, q0={}, Policy3={bits:.1}b >= 360b):",
        z_lvls[0].q_queries
    );
    println!(
        "    OBRP v1 (3 tails): {:8.2} KB (PCS {:7.2} KB + alg/GKR/mu {:6.2} KB) | prove {:7.1} ms | verify {:6.1} ms",
        rcpt_v1.obrp.len() as f64 / 1024.0,
        v1_pcs as f64 / 1024.0,
        v1_alg as f64 / 1024.0,
        prove_v1_ms,
        verify_v1_ms,
    );
    println!(
        "    OBRP v2 (1 tail):  {:8.2} KB (PCS {:7.2} KB + alg/GKR/mu {:6.2} KB) | prove {:7.1} ms | verify {:6.1} ms | {:.2}x smaller, {:.2}x faster prove, {:.2}x faster verify",
        rcpt_v2.obrp.len() as f64 / 1024.0,
        v2_pcs as f64 / 1024.0,
        v2_alg as f64 / 1024.0,
        prove_v2_ms,
        verify_v2_ms,
        rcpt_v1.obrp.len() as f64 / rcpt_v2.obrp.len() as f64,
        prove_v1_ms / prove_v2_ms,
        verify_v1_ms / verify_v2_ms,
    );
    Ok((rcpt_v1.obrp.len(), rcpt_v2.obrp.len()))
}

fn main() -> Result<(), Box<dyn Error>> {
    let input_path = std::env::args().nth(1).map(PathBuf::from).or_else(|| {
        let p = PathBuf::from("docs/measurements/llama31-8b-layer0-q/input.bf16");
        p.exists().then_some(p)
    });
    let base_words = load_llama_activation_words(input_path.as_ref())?;
    let limits = WireLimits::default();
    let gpu = CpuReferenceGpuBackend;

    println!("=== Oboro RFC-0015 / RFC-0016 Stage B MLP Block & OBRP v2 Byte Audit ===");
    println!("evidence_class: \"cpu_host_surrogate\" (local CPU host measurements)");
    println!(
        "activation_source: {}",
        input_path
            .as_ref()
            .map_or_else(|| "synthetic_bf16".to_string(), |p| p.display().to_string())
    );
    println!();

    // -----------------------------------------------------------------------
    // Part 1: Live cpu_host_surrogate A/B of OBRP v1 vs OBRP v2 at Llama widths
    // -----------------------------------------------------------------------
    println!("--- Part 1: Live cpu_host_surrogate OBRP v1 vs OBRP v2 (Uncertified Policy 3) ---");
    let (v1_1tok, v2_1tok) = bench_obrp_ab("1-tok Llama 3.1 8B MLP", 14_336, &base_words, &limits)?;
    let (v1_4tok, v2_4tok) = bench_obrp_ab("4-tok Llama 3.1 8B MLP", 57_344, &base_words, &limits)?;
    println!();

    // -----------------------------------------------------------------------
    // Part 2: Complete End-to-End Stage B MLP Block (Gate+Up+SiLU+SwiGLU+Down)
    // -----------------------------------------------------------------------
    println!("--- Part 2: Live cpu_host_surrogate End-to-End MLP Block (0 B hidden OBRY) ---");
    let d_in = 64usize;
    let d_mid = 64usize;
    let d_out = 64usize;
    let positions = 32usize; // live_rows = 2,048
    let gate_layer = build_audit_layer(
        d_mid,
        d_in,
        3,
        0x1001,
        4000,
        0,
        3,
        L0CodewordMode::Uncertified,
    )?;
    let up_layer = build_audit_layer(
        d_mid,
        d_in,
        3,
        0x2002,
        4100,
        1,
        3,
        L0CodewordMode::Uncertified,
    )?;
    let down_layer = build_audit_layer(
        d_out,
        d_mid,
        3,
        0x3003,
        4200,
        2,
        3,
        L0CodewordMode::Uncertified,
    )?;
    let mut x_pos = Vec::with_capacity(positions);
    for p in 0..positions {
        let mut row = Vec::with_capacity(d_in);
        for j in 0..d_in {
            row.push(base_words[(p * d_in + j) % base_words.len()]);
        }
        x_pos.push(row);
    }
    let (gate_y, gate_d, gate_inner_cols, padded_rows) = forward_diags(&gate_layer, &x_pos)?;
    let (up_y, up_d, up_inner_cols, _) = forward_diags(&up_layer, &x_pos)?;

    let (blk_c0, blk_b0, blk_tail) =
        optimal_swiglu_v2_l0_params(padded_rows, 1, up_inner_cols + 2, 16, 3, 372)?;
    let (gate_lvls, gate_ids) = aligned_uncertified_witness_pcs_schedule(
        gate_inner_cols + 2,
        padded_rows,
        blk_c0,
        blk_b0,
        372,
        5000,
    )?;
    let (up_lvls, up_ids) = aligned_uncertified_witness_pcs_schedule(
        up_inner_cols + 2,
        padded_rows,
        blk_c0,
        blk_b0,
        372,
        5100,
    )?;
    let (silu_lvls, silu_ids) =
        aligned_uncertified_witness_pcs_schedule(1, padded_rows, blk_c0, blk_b0, 372, 5200)?;
    let (mul_lvls, mul_ids) = aligned_uncertified_witness_pcs_schedule(
        OBRP_NUM_COLS,
        padded_rows,
        blk_c0,
        blk_b0,
        372,
        5300,
    )?;

    // Gate [OBRB v3]
    let mut g_salts = make_level_salts(&gate_lvls, &gate_ids);
    let g_base = g_salts.remove(0);
    let t = Instant::now();
    let (gate_rcpt, gate_state) = gate_layer
        .anchor
        .prove_stage_b_committed_projection_v3_with_state(
            &gate_layer.context,
            &x_pos,
            &gate_y,
            &gate_d,
            &gate_layer.packed_weights,
            &gate_layer.weight_tree,
            &gate_layer.columns.as_slice(),
            gate_layer.w_succ_salts.clone(),
            &gate_lvls,
            &gate_ids,
            g_base,
            g_salts,
            &gpu,
            false,
            &limits,
        )?;
    let gate_p_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let gate_commit = gate_layer.anchor.verify_stage_b_committed_projection_v3(
        &gate_layer.context,
        &x_pos,
        &gate_rcpt,
        &gate_lvls,
        &gate_ids,
        &limits,
    )?;
    let gate_v_ms = t.elapsed().as_secs_f64() * 1e3;

    // Up [OBRB v3]
    let mut u_salts = make_level_salts(&up_lvls, &up_ids);
    let u_base = u_salts.remove(0);
    let t = Instant::now();
    let (up_rcpt, up_state) = up_layer
        .anchor
        .prove_stage_b_committed_projection_v3_with_state(
            &up_layer.context,
            &x_pos,
            &up_y,
            &up_d,
            &up_layer.packed_weights,
            &up_layer.weight_tree,
            &up_layer.columns.as_slice(),
            up_layer.w_succ_salts.clone(),
            &up_lvls,
            &up_ids,
            u_base,
            u_salts,
            &gpu,
            false,
            &limits,
        )?;
    let up_p_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let up_commit = up_layer.anchor.verify_stage_b_committed_projection_v3(
        &up_layer.context,
        &x_pos,
        &up_rcpt,
        &up_lvls,
        &up_ids,
        &limits,
    )?;
    let up_v_ms = t.elapsed().as_secs_f64() * 1e3;

    // Cross-tile batched weight opening (OBPB v1) over Gate + Up weights (demonstrating tail sharing)
    let (_, gate_vw, gate_sb, _) = decode_obrb_v3(&gate_rcpt.obrb, &limits)?;
    let (_, up_vw, up_sb, _) = decode_obrb_v3(&up_rcpt.obrb, &limits)?;
    let (w_tail, w_tail_ids) =
        optimal_batched_weight_tail(gate_layer.anchor.levels[0].log_cols, 5900, 3, 372)?;
    let w_tail_salts = make_level_salts(&w_tail, &w_tail_ids);
    let (gate_r_idx, gate_z) = (
        vec![oboro::core::Ext16M31::ONE; (d_mid.ilog2() + positions.ilog2()) as usize],
        oboro::core::Ext16M31::ONE,
    );
    let (obpb_gu, obpb_vws) = prove_batched_obpo(
        &[
            BatchedObpoTileProver {
                anchor: &gate_layer.anchor,
                context: gate_layer.context,
                activations: &x_pos,
                r_idx: &gate_r_idx,
                z: gate_z,
                binding_digest: gate_sb.wit_root,
                packed_weights: &gate_layer.packed_weights,
                weight_tree: &gate_layer.weight_tree,
                weight_source: &gate_layer.columns.as_slice(),
                precomputed_folded: None,
                claimed_v_w: None,
            },
            BatchedObpoTileProver {
                anchor: &up_layer.anchor,
                context: up_layer.context,
                activations: &x_pos,
                r_idx: &gate_r_idx,
                z: gate_z,
                binding_digest: up_sb.wit_root,
                packed_weights: &up_layer.packed_weights,
                weight_tree: &up_layer.weight_tree,
                weight_source: &up_layer.columns.as_slice(),
                precomputed_folded: None,
                claimed_v_w: None,
            },
        ],
        L0CodewordMode::Uncertified,
        &w_tail,
        &w_tail_ids,
        w_tail_salts,
        &gpu,
        &limits,
    )?;
    let _ = (gate_vw, up_vw);
    verify_batched_obpo(
        &[
            BatchedObpoTileVerifier {
                anchor: &gate_layer.anchor,
                context: gate_layer.context,
                activations: &x_pos,
                r_idx: &gate_r_idx,
                z: gate_z,
                binding_digest: gate_sb.wit_root,
                claimed_v_w: obpb_vws[0],
            },
            BatchedObpoTileVerifier {
                anchor: &up_layer.anchor,
                context: up_layer.context,
                activations: &x_pos,
                r_idx: &gate_r_idx,
                z: gate_z,
                binding_digest: up_sb.wit_root,
                claimed_v_w: obpb_vws[1],
            },
        ],
        L0CodewordMode::Uncertified,
        &obpb_gu,
        &limits,
    )?;

    // SiLU(Gate) [OBRU v2]
    let silu_y: Vec<Vec<u16>> = gate_y
        .iter()
        .map(|row| row.iter().map(|&w| canonical_silu(w)).collect())
        .collect();
    let g_open_succ = make_level_salts(&gate_lvls[1..], &gate_ids[1..]);
    let mut s_salts = make_level_salts(&silu_lvls, &silu_ids);
    let s_base = s_salts.remove(0);
    let t = Instant::now();
    let (silu_rcpt, silu_state) = prove_stage_b_unary_link(
        Bf16Unary::Silu,
        &gate_state,
        &silu_y,
        g_open_succ,
        &silu_lvls,
        &silu_ids,
        s_base,
        s_salts,
        &limits,
    )?;
    let silu_p_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let silu_commit = verify_stage_b_unary_link(
        Bf16Unary::Silu,
        &gate_commit,
        &gate_lvls,
        &gate_ids,
        &silu_rcpt,
        &silu_lvls,
        &silu_ids,
        &limits,
    )?;
    let silu_v_ms = t.elapsed().as_secs_f64() * 1e3;

    // SwiGLU [OBRP v2]
    let m_tail_ids: Vec<u32> = (0..blk_tail.len()).map(|i| 5400 + i as u32).collect();
    let m_base: Vec<[u8; 64]> = (0..(1usize << (mul_lvls[0].log_cols + mul_lvls[0].blowup_bits)))
        .map(|i| deterministic_salt(5350, i))
        .collect();
    let m_tail_salts = make_level_salts(&blk_tail, &m_tail_ids);
    let t = Instant::now();
    let (mul_rcpt, mul_state) = prove_stage_b_swiglu_product_v2(
        &silu_state,
        &up_state,
        &mul_lvls,
        &mul_ids,
        m_base,
        &blk_tail,
        &m_tail_ids,
        m_tail_salts,
        &limits,
    )?;
    let mul_p_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let mul_commit = verify_stage_b_swiglu_product_v2(
        &silu_commit,
        &silu_lvls,
        &silu_ids,
        &up_commit,
        &up_lvls,
        &up_ids,
        &mul_rcpt,
        &mul_lvls,
        &mul_ids,
        &limits,
    )?;
    let mul_v_ms = t.elapsed().as_secs_f64() * 1e3;

    // Down [OBRL v2]
    let mul_pos: Vec<Vec<u16>> = silu_y
        .iter()
        .zip(&up_y)
        .map(|(ar, br)| {
            ar.iter()
                .zip(br)
                .map(|(&a, &b)| bf16_mul_exact(a, b).unwrap())
                .collect()
        })
        .collect();
    let (down_y, down_d, down_inner_cols, down_pad) = forward_diags(&down_layer, &mul_pos)?;
    let (down_lvls, down_ids) = default_witness_pcs_schedule(down_inner_cols + 1, down_pad, 5600);
    let mut d_salts = make_level_salts(&down_lvls, &down_ids);
    let d_base = d_salts.remove(0);
    let m_open_succ = make_level_salts(&mul_lvls[1..], &mul_ids[1..]);
    let t = Instant::now();
    let (down_rcpt, _down_state) = prove_stage_b_chained_layer(
        &down_layer.anchor,
        &down_layer.context,
        &mul_state,
        &mul_pos,
        &down_y,
        &down_d,
        &gpu,
        &down_layer.packed_weights,
        &down_layer.weight_tree,
        &down_layer.columns.as_slice(),
        down_layer.w_succ_salts.clone(),
        m_open_succ,
        &down_lvls,
        &down_ids,
        d_base,
        d_salts,
        false,
        &limits,
    )?;
    let down_p_ms = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let _down_commit = verify_stage_b_chained_layer(
        &down_layer.anchor,
        &down_layer.context,
        &mul_commit,
        &mul_lvls,
        &mul_ids,
        &down_rcpt,
        &down_lvls,
        &down_ids,
        &limits,
    )?;
    let down_v_ms = t.elapsed().as_secs_f64() * 1e3;

    let total_block_bytes = gate_rcpt.obrb.len()
        + up_rcpt.obrb.len()
        + obpb_gu.len()
        + silu_rcpt.obru.len()
        + mul_rcpt.obrp.len()
        + down_rcpt.obrl.len()
        + down_rcpt.obpo.len();
    println!(
        "  MLP block (d={d_in}->{d_mid}->{d_out}, P={positions}, live_rows={}):",
        d_mid * positions
    );
    println!(
        "    Gate [OBRB v3]:     {:7.2} KB (+ OBPO v3 {:6.2} KB) | prove {:6.1} ms | verify {:5.1} ms",
        gate_rcpt.obrb.len() as f64 / 1024.0,
        gate_rcpt.obpo.len() as f64 / 1024.0,
        gate_p_ms,
        gate_v_ms
    );
    println!(
        "    Up   [OBRB v3]:     {:7.2} KB (+ OBPO v3 {:6.2} KB) | prove {:6.1} ms | verify {:5.1} ms",
        up_rcpt.obrb.len() as f64 / 1024.0,
        up_rcpt.obpo.len() as f64 / 1024.0,
        up_p_ms,
        up_v_ms
    );
    println!(
        "    Gate+Up [OBPB v1]:  {:7.2} KB (vs 2x OBPO v3 {:6.2} KB, {:.2}x)",
        obpb_gu.len() as f64 / 1024.0,
        (gate_rcpt.obpo.len() + up_rcpt.obpo.len()) as f64 / 1024.0,
        (gate_rcpt.obpo.len() + up_rcpt.obpo.len()) as f64 / obpb_gu.len() as f64
    );
    println!(
        "    SiLU [OBRU v2]:     {:7.2} KB | prove {:6.1} ms | verify {:5.1} ms",
        silu_rcpt.obru.len() as f64 / 1024.0,
        silu_p_ms,
        silu_v_ms
    );
    println!(
        "    SwiGLU [OBRP v2]:   {:7.2} KB | prove {:6.1} ms | verify {:5.1} ms",
        mul_rcpt.obrp.len() as f64 / 1024.0,
        mul_p_ms,
        mul_v_ms
    );
    println!(
        "    Down [OBRL v2]:     {:7.2} KB (+ OBPO v3 {:6.2} KB) | prove {:6.1} ms | verify {:5.1} ms",
        down_rcpt.obrl.len() as f64 / 1024.0,
        down_rcpt.obpo.len() as f64 / 1024.0,
        down_p_ms,
        down_v_ms
    );
    println!(
        "    Total (0 B OBRY):   {:7.2} KB (using OBPB v1 for Gate+Up weights)",
        total_block_bytes as f64 / 1024.0
    );
    println!();

    // -----------------------------------------------------------------------
    // Part 3: DerivedRoofline { measured_hardware_claims_permitted: false }
    // Full 32-Layer Llama 3.1 8B Session Audit (336 weight tiles, P = 256)
    // -----------------------------------------------------------------------
    println!("--- Part 3: Full 32-Layer Llama 3.1 8B Session Projection (336 tiles, P = 256) ---");
    println!("evidence_class: DerivedRoofline {{ measured_hardware_claims_permitted: false }}");
    println!("  (Synthesized from live cpu_host_surrogate measurements of PR #280, PR #284, and Part 1 above.)");

    // Measured cpu_host_surrogate per-tile/chunk anchors (128x4096 Llama 3.1 8B tiles, P=256):
    // - PR #280 (batched_obpo_bench):
    //   OBPO v3 baseline: 3,476.71 KB/tile -> 336 tiles = 1,140.80 MB (or 2,204 MB at 6.56 MB dual-half / legacy)
    //   OBPB v1 (b0=3, q=295, RegisteredExactCodeword L0 + Uncertified tail, T=32): 306.34 KB/tile -> 336 tiles = 100.52 MB!
    //   OBPB v1 (b0=2, q=372, RegisteredExactCodeword L0 + Uncertified tail, T=32): 337.20 KB/tile -> 336 tiles = 110.64 MB!
    // - PR #284 (stage_b_v3_bench):
    //   OBRC v2 (4-tile chunk): 3,543.57 KB/chunk -> 84 chunks (336 tiles) = 290.68 MB
    //   OBRC v3 (4-tile chunk): 2,144.11 KB/chunk -> 84 chunks (336 tiles) = 175.88 MB
    //   OBRC v3 (16-tile chunk): 3,263.96 KB/chunk (815.99 KB / 4-tile eq) -> 21 chunks (336 tiles) = 66.94 MB!
    // - Part 1 (stage_b_block_audit):
    //   OBRP v1 vs OBRP v2 across 32 MLP layers (scaled from live 4-tok 57,344-row measurement):
    let obpo_v3_336_mb = 336.0 * 3476.71 / 1024.0;
    let obpb_v1_b3_336_mb = 336.0 * 306.34 / 1024.0;
    let obrc_v2_84_mb = 84.0 * 3543.57 / 1024.0;
    let obrc_v3_21_mb = 21.0 * 3263.96 / 1024.0;
    let obrp_v1_32_1tok_mb = 32.0 * (v1_1tok as f64) / (1024.0 * 1024.0);
    let obrp_v2_32_1tok_mb = 32.0 * (v2_1tok as f64) / (1024.0 * 1024.0);
    let obrp_v1_32_4tok_mb = 32.0 * (v1_4tok as f64) / (1024.0 * 1024.0);
    let obrp_v2_32_4tok_mb = 32.0 * (v2_4tok as f64) / (1024.0 * 1024.0);

    let baseline_lin_mb = obpo_v3_336_mb + obrc_v2_84_mb;
    let shrunk_lin_mb = obpb_v1_b3_336_mb + obrc_v3_21_mb;
    // Full-height Llama 3.1 8B m_0=18 (log_rows=8..9) weight model from RFC-0016 / batched_obpo_bench:
    // 2,204.0 MB baseline OBPO v3 -> 286.0 MB (T=336) / 305.0 MB (T=32) OBPB v1 b0=3 q=295.
    let full_m18_obpo_v3_mb = 2204.0_f64;
    let full_m18_obpb_v1_t32_mb = 305.0_f64;
    let full_m18_obpb_v1_t336_mb = 286.0_f64;
    let full_m18_base_lin_mb = full_m18_obpo_v3_mb + obrc_v2_84_mb;
    let full_m18_shrunk_lin_t32_mb = full_m18_obpb_v1_t32_mb + obrc_v3_21_mb;
    let full_m18_shrunk_lin_t336_mb = full_m18_obpb_v1_t336_mb + obrc_v3_21_mb;
    println!("  336-tile Linear Projections — 128x4096 Surrogate Geometry (P = 256):");
    println!(
        "    Baseline (84x OBRC v2 + 336x OBPO v3): {:7.2} MB ({:6.2} MB OBRC v2 + {:7.2} MB OBPO v3)",
        baseline_lin_mb, obrc_v2_84_mb, obpo_v3_336_mb
    );
    println!(
        "    Shrunk   (21x OBRC v3 + 11x OBPB v1):  {:7.2} MB ({:6.2} MB OBRC v3 + {:7.2} MB OBPB v1 b0=3) => {:.2}x smaller!",
        shrunk_lin_mb,
        obrc_v3_21_mb,
        obpb_v1_b3_336_mb,
        baseline_lin_mb / shrunk_lin_mb
    );
    println!("  336-tile Linear Projections — Full-Height Llama 3.1 8B m_0=18 (log_rows=8..9, RFC-0016):");
    println!(
        "    Baseline (84x OBRC v2 + 336x OBPO v3): {:7.2} MB ({:6.2} MB OBRC v2 + {:7.2} MB OBPO v3)",
        full_m18_base_lin_mb, obrc_v2_84_mb, full_m18_obpo_v3_mb
    );
    println!(
        "    Shrunk T=32  (21x OBRC v3 + OBPB v1):  {:7.2} MB ({:6.2} MB OBRC v3 + {:7.2} MB OBPB v1 b0=3) => {:.2}x smaller!",
        full_m18_shrunk_lin_t32_mb,
        obrc_v3_21_mb,
        full_m18_obpb_v1_t32_mb,
        full_m18_base_lin_mb / full_m18_shrunk_lin_t32_mb
    );
    println!(
        "    Shrunk T=336 (21x OBRC v3 + OBPB v1):  {:7.2} MB ({:6.2} MB OBRC v3 + {:7.2} MB OBPB v1 b0=3) => {:.2}x smaller!",
        full_m18_shrunk_lin_t336_mb,
        obrc_v3_21_mb,
        full_m18_obpb_v1_t336_mb,
        full_m18_base_lin_mb / full_m18_shrunk_lin_t336_mb
    );
    println!("  32-layer SwiGLU Elementwise Products (32x OBRP):");
    println!(
        "    1-tok (14,336/layer): OBRP v1 {:6.2} MB -> OBRP v2 {:6.2} MB ({:.2}x smaller)",
        obrp_v1_32_1tok_mb,
        obrp_v2_32_1tok_mb,
        obrp_v1_32_1tok_mb / obrp_v2_32_1tok_mb
    );
    println!(
        "    4-tok (57,344/layer): OBRP v1 {:6.2} MB -> OBRP v2 {:6.2} MB ({:.2}x smaller)",
        obrp_v1_32_4tok_mb,
        obrp_v2_32_4tok_mb,
        obrp_v1_32_4tok_mb / obrp_v2_32_4tok_mb
    );
    println!("  Combined 336-tile Full-Height Linear + 32-layer SwiGLU (vs legacy OBPC v2 = 119,440 MB):");
    let combined_base = full_m18_base_lin_mb + obrp_v1_32_4tok_mb;
    let combined_shrunk = full_m18_shrunk_lin_t336_mb + obrp_v2_32_4tok_mb;
    println!(
        "    Stage B v2 baseline: {:7.2} MB -> Shrunk Stack (PR1+PR2+PR3): {:7.2} MB ({:.2}x vs Stage B v2, {:.0}x vs legacy OBPC v2!)",
        combined_base,
        combined_shrunk,
        combined_base / combined_shrunk,
        119_440.0 / combined_shrunk
    );
    Ok(())
}
