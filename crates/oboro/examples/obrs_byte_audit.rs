//! Wave 5 live end-to-end empirical audit and A/B benchmark of lossless `OBRS` compaction
//! primitives (`obrs_packed.rs`) across `P = 32, 256, 1024` positions on the real Llama 3.1 8B
//! layer-0 fixture (`docs/measurements/llama31-8b-layer0-q/input.bf16`).
//!
//! Compares live `prove_session_succinct_tile` / `verify_session_succinct_tile` under:
//! - Baseline Stage A (`OBRY v1 + OBRS v1 + default_witness_pcs_schedule + OBPO v3`), vs
//! - Compact Stage A (`OBRY v2 + compact mu + compact 31-bit g(1)-omitted algebraic +
//!   Policy-3 DP optimal_witness_pcs_schedule (<= 2^-372/tile) + OBPO v3`).
//!
//! Run with:
//! `RUSTFLAGS="-C target-cpu=native" CARGO_TARGET_DIR=/tmp/oboro-target-receipt-diet cargo run --release --locked --offline -p oboro --features proving,simd-sha512 --example obrs_byte_audit`
//! Pass `--json` for machine-readable output.

use oboro::core::{sha512, Ext16M31 as F, ExtensionField, Sha512, WireCursor, WireLimits};
use oboro::cuda::CpuReferenceGpuBackend;
use oboro::ir::native_fp::carry_collapse::{
    build_carry_collapse_witness, MAX_LOOKUP_PARTITION_SIZE, RANGE14_TABLE_LEN, RANGE16_TABLE_LEN,
};
use oboro::ir::native_fp::{Bf16DigitGrid, Bf16ProjectionContractions};
use oboro::pcs::LigeritoLevelSpec;
use oboro::prover::native_projection::Bf16DigitSource;
use oboro::public_bf16_projection::obrs_packed::{
    decode_mu_sparse_compact, encode_mu_sparse_compact, optimal_witness_pcs_schedule,
    read_ext16_packed31, write_ext16_packed31, CompactCubicRound, CompactQuadRound,
    CompactRangeLookupGkrProof,
};
use oboro::public_bf16_projection::obry_packed::{encode_obry_v2, obry_v2_frame_digest};
use oboro::public_bf16_projection::succinct::{
    decode_obrs_v2, encode_obry_v1, succinct_projection_interactive_error, SuccinctSessionCohort,
    SuccinctVerifyCohort,
};
use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

const ROWS: usize = 128;
const K: usize = 4096;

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

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.clamp(-3.3e38_f32, 3.3e38_f32).to_bits();
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    let w = (rounded >> 16) as u16;
    if (w & 0x7f80) == 0x7f80 {
        (w & 0x8000) | 0x7f7f
    } else {
        w
    }
}

fn det_salt(tag: u32, idx: usize) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-SUCCINCT-BENCH-SALT-v1");
    h.update(&tag.to_le_bytes());
    h.update(&(idx as u64).to_le_bytes());
    h.finalize()
}

fn make_salts(levels: &[LigeritoLevelSpec], ids: &[u32]) -> Vec<Vec<[u8; 64]>> {
    levels[1..]
        .iter()
        .zip(&ids[1..])
        .map(|(l, &id)| {
            (0..(1usize << (l.log_cols + l.blowup_bits)))
                .map(|i| det_salt(id, i))
                .collect()
        })
        .collect()
}

struct AuditRow {
    positions: usize,
    outputs: usize,
    obry_v1_bytes: usize,
    obry_v2_bytes: usize,
    obrs_v1_bytes: usize,
    obrs_compact_bytes: usize,
    mu_raw_bytes: usize,
    mu_compact_bytes: usize,
    mu_enc_us: f64,
    mu_dec_us: f64,
    alg_f_raw_bytes: usize,
    alg_f_compact_bytes: usize,
    wit_pcs_default_bytes: usize,
    wit_pcs_dp_bytes: usize,
    default_levels: usize,
    dp_levels: usize,
    default_prove_ms: f64,
    dp_prove_ms: f64,
    default_verify_ms: f64,
    dp_verify_ms: f64,
    dp_security_bits: f64,
    obpo_v3_bytes: usize,
}

fn legacy_witness_pcs_schedule(
    num_cols: usize,
    padded_rows: usize,
    base_source_id: u32,
) -> (Vec<LigeritoLevelSpec>, Vec<u32>) {
    let n = padded_rows.max(1).next_power_of_two().ilog2();
    let col_bits = num_cols.max(1).next_power_of_two().ilog2();
    let extra_hi = 7u32.saturating_sub(col_bits).min(n.saturating_sub(6));
    let low_bits = n.saturating_sub(extra_hi).clamp(3, 20);
    let high_bits = n.saturating_sub(low_bits);
    let mut levels = vec![LigeritoLevelSpec {
        level: 0,
        log_rows: col_bits + high_bits,
        log_cols: low_bits,
        blowup_bits: 2,
        cap_depth: 6.min(low_bits + 1),
        q_queries: 900,
    }];
    let mut cur_cols = low_bits;
    let mut lvl = 1u8;
    while cur_cols > 6 || lvl == 1 {
        let next_rows = if cur_cols <= 6 {
            cur_cols - 2
        } else {
            (cur_cols - 6).min(3)
        };
        let next_cols = cur_cols - next_rows;
        levels.push(LigeritoLevelSpec {
            level: lvl,
            log_rows: next_rows,
            log_cols: next_cols,
            blowup_bits: 2,
            cap_depth: 6.min(next_cols + 1),
            q_queries: 900,
        });
        cur_cols = next_cols;
        lvl += 1;
        if cur_cols <= 6 {
            break;
        }
    }
    let source_ids = (0..levels.len())
        .map(|i| base_source_id.wrapping_add(i as u32))
        .collect();
    (levels, source_ids)
}

fn audit_positions(
    positions: usize,
    base_act: &[u16],
    weights: &[u16],
) -> Result<AuditRow, Box<dyn Error>> {
    let mut rng = SplitMix64(0x0b07_0a17_2026_0002);
    let mut activations = Vec::with_capacity(positions);
    activations.push(base_act.to_vec());
    for pos in 1..positions {
        let shift = (pos * 131) % K;
        let mut row = Vec::with_capacity(K);
        for i in 0..K {
            let mut w = base_act[(i + shift) % K];
            if (rng.next_u64() & 1) == 1 && (w & 0x7fff) != 0 {
                w ^= 0x8000;
            }
            row.push(w);
        }
        activations.push(row);
    }

    let weight_grid = Bf16DigitGrid::from_words(weights)?;
    let k_bits = K.next_power_of_two().ilog2();
    let row_bits = ROWS.next_power_of_two().ilog2();
    let digit_bits = weight_grid.len().next_power_of_two().ilog2();
    let col_bits = 18.min(k_bits + row_bits);
    let low_output_bits = col_bits - k_bits;
    let make_lvl = |level: u8, log_rows: u32, log_cols: u32| LigeritoLevelSpec {
        level,
        log_rows,
        log_cols,
        q_queries: if level == 0 { 1500 } else { 1000 },
        blowup_bits: if level == 0 { 1 } else { 2 },
        cap_depth: 6.min(log_cols + 1),
    };
    let mut levels = vec![make_lvl(
        0,
        digit_bits + row_bits - low_output_bits,
        col_bits,
    )];
    let mut c = col_bits;
    while c > 8 {
        let r = 4.min(c - 6);
        c -= r;
        levels.push(make_lvl(levels.len() as u8, r, c));
    }
    let source_ids: Vec<u32> = (16..16 + levels.len() as u32).collect();
    let raw_bytes: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
    let base_salts: Vec<[u8; 64]> = (0..(1usize << (levels[0].log_cols + levels[0].blowup_bits)))
        .map(|i| det_salt(source_ids[0], i))
        .collect();
    let backend = CpuReferenceGpuBackend;
    let source = Bf16DigitSource::build(
        &backend,
        weights,
        K,
        weight_grid,
        &levels[0],
        source_ids[0],
        base_salts,
    )?;
    let anchor = Bf16ProjectionAnchor {
        root: source.tree.root(),
        raw_sha512: sha512(&raw_bytes),
        weight_grid,
        rows: ROWS,
        k: K,
        low_output_bits,
        levels,
        source_ids,
    };

    let mut expected_outputs = Vec::with_capacity(positions);
    let mut diagonals = Vec::with_capacity(positions);
    for x in &activations {
        let c = Bf16ProjectionContractions::from_operands(weights, x)?;
        expected_outputs.push(c.output_bits.clone());
        diagonals.push(c.diagonals()?);
    }

    let grids: Vec<Bf16DigitGrid> = activations
        .iter()
        .map(|x| Bf16DigitGrid::from_words(x))
        .collect::<Result<_, _>>()?;
    let mut flat_diags = Vec::with_capacity(positions * ROWS);
    let mut flat_words = Vec::with_capacity(positions * ROWS);
    let mut e0s = Vec::with_capacity(positions * ROWS);
    for ((d, y), &g) in diagonals.iter().zip(&expected_outputs).zip(&grids) {
        let width = weight_grid.len() + g.len() - 1;
        let e0 = weight_grid.exponent() + g.exponent();
        for row in d.chunks_exact(width) {
            flat_diags.push(row.to_vec());
        }
        flat_words.extend_from_slice(y);
        e0s.resize(e0s.len() + ROWS, e0);
    }
    let preview = build_carry_collapse_witness(&flat_diags, &e0s, K, &flat_words, false)?;
    let context = PublicProjectionContext {
        registry_sha512: sha512(b"OBORO-SUCCINCT-BENCH-REGISTRY-v1"),
        request_sha512: sha512(b"OBORO-SUCCINCT-BENCH-REQUEST-v1"),
        source_slot: 0,
        output_row_offset: 0,
    };
    let limits = WireLimits::default();
    let cohort_chunks: Vec<_> = activations
        .chunks(32)
        .zip(expected_outputs.chunks(32))
        .zip(diagonals.chunks(32))
        .map(|((a, y), d)| (a.to_vec(), y.to_vec(), d.to_vec()))
        .collect();
    let replies = cohort_chunks.len().div_ceil(32);
    let session_cohorts: Vec<SuccinctSessionCohort<'_>> = cohort_chunks
        .iter()
        .map(|(a, y, d)| SuccinctSessionCohort {
            context,
            activations: a,
            served_outputs: y,
            diagonals: d,
        })
        .collect();

    // A) Baseline legacy 3-bit heuristic witness PCS schedule
    let (def_levels, def_ids) =
        legacy_witness_pcs_schedule(preview.committed_column_count(), preview.padded_rows, 500);
    let def_base_salts: Vec<[u8; 64]> = (0..(1usize
        << (def_levels[0].log_cols + def_levels[0].blowup_bits)))
        .map(|i| det_salt(def_ids[0], i))
        .collect();
    let t0 = Instant::now();
    let def_receipt = anchor.prove_session_succinct_tile(
        &session_cohorts,
        replies,
        &backend,
        &source.packed,
        &source.tree,
        &source.columns.as_slice(),
        make_salts(&anchor.levels, &anchor.source_ids),
        &def_levels,
        &def_ids,
        def_base_salts,
        make_salts(&def_levels, &def_ids),
        false,
        &limits,
    )?;
    let default_prove_ms = t0.elapsed().as_secs_f64() * 1e3;

    let def_pins: Vec<[u8; 64]> = def_receipt
        .obry_frames
        .iter()
        .map(|f| obry_v2_frame_digest(f))
        .collect();
    let def_vcohorts: Vec<SuccinctVerifyCohort<'_>> = cohort_chunks
        .iter()
        .zip(&def_receipt.obry_frames)
        .zip(&def_pins)
        .map(|(((a, _, _), obry), &pinned)| SuccinctVerifyCohort {
            context,
            activations: a,
            obry,
            pinned_obry_digest: pinned,
        })
        .collect();
    let t1 = Instant::now();
    anchor.verify_session_succinct_tile(
        &def_vcohorts,
        replies,
        &def_receipt.obrs,
        &def_receipt.obpo,
        &def_levels,
        &def_ids,
        &limits,
    )?;
    let default_verify_ms = t1.elapsed().as_secs_f64() * 1e3;

    // B) Policy-3 DP optimal_witness_pcs_schedule (<= 2^-372/tile, 336 tiles <= 2^-363.6 << 2^-360)
    let max_hi_blowup = if std::env::args().any(|a| a == "--b3") {
        3
    } else {
        2
    };
    let (dp_levels, dp_ids) = optimal_witness_pcs_schedule(
        preview.committed_column_count(),
        preview.padded_rows,
        500,
        20,
        max_hi_blowup,
        372,
    )?;
    let dp_err = succinct_projection_interactive_error(&anchor, positions, &dp_levels)?;
    let dp_security_bits = -dp_err.log2();
    let dp_base_salts: Vec<[u8; 64]> = (0..(1usize
        << (dp_levels[0].log_cols + dp_levels[0].blowup_bits)))
        .map(|i| det_salt(dp_ids[0], i))
        .collect();
    let t2 = Instant::now();
    let dp_receipt = anchor.prove_session_succinct_tile(
        &session_cohorts,
        replies,
        &backend,
        &source.packed,
        &source.tree,
        &source.columns.as_slice(),
        make_salts(&anchor.levels, &anchor.source_ids),
        &dp_levels,
        &dp_ids,
        dp_base_salts,
        make_salts(&dp_levels, &dp_ids),
        false,
        &limits,
    )?;
    let dp_prove_ms = t2.elapsed().as_secs_f64() * 1e3;

    let dp_pins: Vec<[u8; 64]> = dp_receipt
        .obry_frames
        .iter()
        .map(|f| obry_v2_frame_digest(f))
        .collect();
    let dp_vcohorts: Vec<SuccinctVerifyCohort<'_>> = cohort_chunks
        .iter()
        .zip(&dp_receipt.obry_frames)
        .zip(&dp_pins)
        .map(|(((a, _, _), obry), &pinned)| SuccinctVerifyCohort {
            context,
            activations: a,
            obry,
            pinned_obry_digest: pinned,
        })
        .collect();
    let t3 = Instant::now();
    anchor.verify_session_succinct_tile(
        &dp_vcohorts,
        replies,
        &dp_receipt.obrs,
        &dp_receipt.obpo,
        &dp_levels,
        &dp_ids,
        &limits,
    )?;
    let dp_verify_ms = t3.elapsed().as_secs_f64() * 1e3;

    // Measure live round-tripped savings of obrs_packed codecs on the real proof!
    let (_, _, def_proof, def_pcs) = decode_obrs_v2(&def_receipt.obrs, &limits)?;
    let (_, v_w, dp_proof, dp_pcs) = decode_obrs_v2(&dp_receipt.obrs, &limits)?;

    let max_tot = MAX_LOOKUP_PARTITION_SIZE as u64;
    let cap = limits.max_obp_bytes;

    // 1. Canonical mu_16 + mu_14 roundtrip + timing (best of 11).
    let mu16_raw = 4 + dp_proof.mu_16_sparse.len() * 6;
    let mu14_raw = 4 + dp_proof.mu_14_sparse.len() * 6;
    let mut mu_enc_us = f64::INFINITY;
    let mut mu_dec_us = f64::INFINITY;
    let mut mu16_c = Vec::new();
    let mut mu14_c = Vec::new();
    for _ in 0..11 {
        let ts = Instant::now();
        mu16_c = encode_mu_sparse_compact(&dp_proof.mu_16_sparse, RANGE16_TABLE_LEN, max_tot, cap)?;
        mu14_c = encode_mu_sparse_compact(&dp_proof.mu_14_sparse, RANGE14_TABLE_LEN, max_tot, cap)?;
        mu_enc_us = mu_enc_us.min(ts.elapsed().as_secs_f64() * 1e6);

        let td = Instant::now();
        let d16 = decode_mu_sparse_compact(&mu16_c, RANGE16_TABLE_LEN, max_tot, cap)?;
        let d14 = decode_mu_sparse_compact(&mu14_c, RANGE14_TABLE_LEN, max_tot, cap)?;
        mu_dec_us = mu_dec_us.min(td.elapsed().as_secs_f64() * 1e6);
        assert_eq!(d16, dp_proof.mu_16_sparse);
        assert_eq!(d14, dp_proof.mu_14_sparse);
    }

    // 2. Canonical 31-bit Ext16 + g(1)-omitted algebraic serialization roundtrip!
    // Note: unified_rounds[0] retains all 4 Ext16 elements because round0_sum = v_w - v_l is
    // checked after the single-pass oracle call; unified_rounds[1..], ALL GKR rounds, and ALL
    // fold rounds omit g(1) = claim - g(0).
    let mut alg_buf = Vec::new();
    write_ext16_packed31(v_w, &mut alg_buf);
    alg_buf.push(dp_proof.unified_rounds.len() as u8);
    if let Some((first, rest)) = dp_proof.unified_rounds.split_first() {
        for &v in first {
            write_ext16_packed31(v, &mut alg_buf);
        }
        for r in rest {
            CompactCubicRound([r[0], r[2], r[3]]).write_packed31(&mut alg_buf);
        }
    }
    for vec_f in [
        &dp_proof.col_evals_at_s,
        &dp_proof.col_evals_at_lut16,
        &dp_proof.col_evals_at_lut14,
    ] {
        alg_buf.push(vec_f.len() as u8);
        for &v in vec_f {
            write_ext16_packed31(v, &mut alg_buf);
        }
    }
    let cg16 = CompactRangeLookupGkrProof::from_full(&dp_proof.range16_gkr)?;
    cg16.write_packed31(&mut alg_buf)?;
    match &dp_proof.range14_gkr {
        Some(g14) => {
            alg_buf.push(1);
            let cg14 = CompactRangeLookupGkrProof::from_full(g14)?;
            cg14.write_packed31(&mut alg_buf)?;
        }
        None => alg_buf.push(0),
    }
    alg_buf.push(dp_proof.fold_rounds.len() as u8);
    for r in &dp_proof.fold_rounds {
        CompactQuadRound([r[0], r[2]]).write_packed31(&mut alg_buf);
    }

    // Verify exact decode of the compact algebraic stream!
    let mut cur = WireCursor::new(&alg_buf);
    assert_eq!(read_ext16_packed31(&mut cur)?, v_w);
    let u_len = usize::from(cur.read_u8()?);
    assert_eq!(u_len, dp_proof.unified_rounds.len());
    if u_len > 0 {
        let r0 = [
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
        ];
        assert_eq!(r0, dp_proof.unified_rounds[0]);
        for expected in &dp_proof.unified_rounds[1..] {
            let cc = CompactCubicRound::read_packed31(&mut cur)?;
            assert_eq!(cc.0, [expected[0], expected[2], expected[3]]);
        }
    }
    for expected in [
        &dp_proof.col_evals_at_s,
        &dp_proof.col_evals_at_lut16,
        &dp_proof.col_evals_at_lut14,
    ] {
        let n = usize::from(cur.read_u8()?);
        assert_eq!(n, expected.len());
        for &ev in expected {
            assert_eq!(read_ext16_packed31(&mut cur)?, ev);
        }
    }
    assert_eq!(CompactRangeLookupGkrProof::read_packed31(&mut cur)?, cg16);
    if cur.read_u8()? == 1 {
        let cg14 = CompactRangeLookupGkrProof::from_full(dp_proof.range14_gkr.as_ref().unwrap())?;
        assert_eq!(CompactRangeLookupGkrProof::read_packed31(&mut cur)?, cg14);
    }
    let f_len = usize::from(cur.read_u8()?);
    assert_eq!(f_len, dp_proof.fold_rounds.len());
    for expected in &dp_proof.fold_rounds {
        let cq = CompactQuadRound::read_packed31(&mut cur)?;
        assert_eq!(cq.0, [expected[0], expected[2]]);
    }
    cur.ensure_empty(None)?;

    // Compute exact raw algebraic byte slice inside OBRS v1 (excluding header/roots/mu/pcs).
    let gkr_raw = |g: &oboro::ir::native_fp::carry_collapse::RangeLookupGkrProof| -> usize {
        let rounds: usize = g.layers.iter().map(|l| l.rounds.len()).sum();
        2 * F::WIRE_BYTES
            + 4
            + g.layers.len() * (4 + 4 * F::WIRE_BYTES)
            + rounds * 4 * F::WIRE_BYTES
    };
    let alg_f_raw_bytes = F::WIRE_BYTES
        + 4
        + dp_proof.unified_rounds.len() * 4 * F::WIRE_BYTES
        + 12
        + (dp_proof.col_evals_at_s.len()
            + dp_proof.col_evals_at_lut16.len()
            + dp_proof.col_evals_at_lut14.len())
            * F::WIRE_BYTES
        + gkr_raw(&dp_proof.range16_gkr)
        + 1
        + dp_proof.range14_gkr.as_ref().map_or(0, gkr_raw)
        + 4
        + dp_proof.fold_rounds.len() * 3 * F::WIRE_BYTES;

    let obry_v1_bytes: usize = cohort_chunks
        .iter()
        .map(|(_, y, _)| encode_obry_v1(y, ROWS, cap).unwrap().len())
        .sum();
    let obry_v2_bytes: usize = cohort_chunks
        .iter()
        .map(|(_, y, _)| encode_obry_v2(y, ROWS, cap).unwrap().len())
        .sum();

    // Fixed framing overhead in OBRS (16 header + 4 flags/meta + 8 rows/k + 128 roots + 4 pcs_len = 160 B).
    let fixed_obrs_meta = 16 + 4 + 8 + 128 + 4;
    let obrs_v1_raw_bytes = fixed_obrs_meta + mu16_raw + mu14_raw + alg_f_raw_bytes + def_pcs.len();
    let obrs_compact_bytes =
        fixed_obrs_meta + mu16_c.len() + mu14_c.len() + alg_buf.len() + dp_pcs.len();

    assert_eq!(def_proof.mu_16_sparse, dp_proof.mu_16_sparse);

    Ok(AuditRow {
        positions,
        outputs: positions * ROWS,
        obry_v1_bytes,
        obry_v2_bytes,
        obrs_v1_bytes: obrs_v1_raw_bytes,
        obrs_compact_bytes,
        mu_raw_bytes: mu16_raw + mu14_raw,
        mu_compact_bytes: mu16_c.len() + mu14_c.len(),
        mu_enc_us,
        mu_dec_us,
        alg_f_raw_bytes,
        alg_f_compact_bytes: alg_buf.len(),
        wit_pcs_default_bytes: def_pcs.len(),
        wit_pcs_dp_bytes: dp_pcs.len(),
        default_levels: def_levels.len(),
        dp_levels: dp_levels.len(),
        default_prove_ms,
        dp_prove_ms,
        default_verify_ms,
        dp_verify_ms,
        dp_security_bits,
        obpo_v3_bytes: dp_receipt.obpo.len(),
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let emit_json = std::env::args().any(|a| a == "--json");
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../docs/measurements/llama31-8b-layer0-q/input.bf16");
    let raw = std::fs::read(&path)?;
    let base_act: Vec<u16> = raw
        .chunks_exact(2)
        .map(|b| u16::from_le_bytes([b[0], b[1]]))
        .collect();
    let mut rng = SplitMix64(0x0b07_0a17_2026_0003);
    let weights: Vec<u16> = (0..ROWS * K)
        .map(|_| f32_to_bf16(rng.next_normal(0.02) as f32))
        .collect();

    let mut rows = Vec::new();
    for p in [32usize, 256, 1024] {
        rows.push(audit_positions(p, &base_act, &weights)?);
    }

    if emit_json {
        println!("{{");
        println!("  \"schema_version\": 1,");
        println!("  \"kind\": \"obrs_compact_audit_and_policy3_dp_cpu_surrogate_bench\",");
        println!("  \"evidence_class\": \"cpu_host_surrogate\",");
        println!("  \"measured_hardware_claims_permitted\": false,");
        println!("  \"host\": \"agent-dev-01 (16-core AMD EPYC-Milan, AVX2+SHA-NI, release proving,simd-sha512)\",");
        println!("  \"fixture\": \"docs/measurements/llama31-8b-layer0-q/input.bf16 (ROWS=128, K=4096)\",");
        println!("  \"results\": [");
        for (idx, r) in rows.iter().enumerate() {
            let comma = if idx + 1 < rows.len() { "," } else { "" };
            let obrs_save_pct =
                (1.0 - r.obrs_compact_bytes as f64 / r.obrs_v1_bytes as f64) * 100.0;
            let mu_save_pct = (1.0 - r.mu_compact_bytes as f64 / r.mu_raw_bytes as f64) * 100.0;
            let alg_save_pct =
                (1.0 - r.alg_f_compact_bytes as f64 / r.alg_f_raw_bytes as f64) * 100.0;
            let pcs_save_pct =
                (1.0 - r.wit_pcs_dp_bytes as f64 / r.wit_pcs_default_bytes as f64) * 100.0;
            let obry_save_pct = (1.0 - r.obry_v2_bytes as f64 / r.obry_v1_bytes as f64) * 100.0;
            println!(
                "    {{\"positions\": {}, \"outputs\": {}, \"obry_v1_bytes\": {}, \"obry_v2_bytes\": {}, \"obry_save_pct\": {:.2}, \"obrs_v1_bytes\": {}, \"obrs_compact_bytes\": {}, \"obrs_save_pct\": {:.2}, \"mu_raw_bytes\": {}, \"mu_compact_bytes\": {}, \"mu_save_pct\": {:.2}, \"mu_enc_us\": {:.1}, \"mu_dec_us\": {:.1}, \"alg_f_raw_bytes\": {}, \"alg_f_compact_bytes\": {}, \"alg_f_save_pct\": {:.2}, \"wit_pcs_default_bytes\": {}, \"wit_pcs_dp_bytes\": {}, \"wit_pcs_save_pct\": {:.2}, \"default_levels\": {}, \"dp_levels\": {}, \"default_prove_ms\": {:.2}, \"dp_prove_ms\": {:.2}, \"default_verify_ms\": {:.2}, \"dp_verify_ms\": {:.2}, \"dp_policy3_security_bits\": {:.2}, \"obpo_v3_bytes\": {}}}{}",
                r.positions,
                r.outputs,
                r.obry_v1_bytes,
                r.obry_v2_bytes,
                obry_save_pct,
                r.obrs_v1_bytes,
                r.obrs_compact_bytes,
                obrs_save_pct,
                r.mu_raw_bytes,
                r.mu_compact_bytes,
                mu_save_pct,
                r.mu_enc_us,
                r.mu_dec_us,
                r.alg_f_raw_bytes,
                r.alg_f_compact_bytes,
                alg_save_pct,
                r.wit_pcs_default_bytes,
                r.wit_pcs_dp_bytes,
                pcs_save_pct,
                r.default_levels,
                r.dp_levels,
                r.default_prove_ms,
                r.dp_prove_ms,
                r.default_verify_ms,
                r.dp_verify_ms,
                r.dp_security_bits,
                r.obpo_v3_bytes,
                comma
            );
        }
        println!("  ]");
        println!("}}");
        return Ok(());
    }

    println!("=== Wave 5 Live OBRS Compaction + Policy-3 DP Witness PCS Audit (agent-dev-01) ===");
    println!("EvidenceClass: cpu_host_surrogate (measured_hardware_claims_permitted: false)");
    for r in &rows {
        let obrs_pct = (1.0 - r.obrs_compact_bytes as f64 / r.obrs_v1_bytes as f64) * 100.0;
        let mu_pct = (1.0 - r.mu_compact_bytes as f64 / r.mu_raw_bytes as f64) * 100.0;
        let alg_pct = (1.0 - r.alg_f_compact_bytes as f64 / r.alg_f_raw_bytes as f64) * 100.0;
        let pcs_pct = (1.0 - r.wit_pcs_dp_bytes as f64 / r.wit_pcs_default_bytes as f64) * 100.0;
        let obry_pct = (1.0 - r.obry_v2_bytes as f64 / r.obry_v1_bytes as f64) * 100.0;
        println!(
            "\n--- P={} ({} outputs) | Policy-3 DP security: {:.2} bits (>= 360) ---",
            r.positions, r.outputs, r.dp_security_bits
        );
        println!(
            "  OBRS total: {} -> {} B (-{:.2}%, -{} B)",
            r.obrs_v1_bytes,
            r.obrs_compact_bytes,
            obrs_pct,
            r.obrs_v1_bytes - r.obrs_compact_bytes
        );
        println!(
            "    mu_16+mu_14: {} -> {} B (-{:.2}%, enc {:.1} us, dec {:.1} us)",
            r.mu_raw_bytes, r.mu_compact_bytes, mu_pct, r.mu_enc_us, r.mu_dec_us
        );
        println!(
            "    alg Ext16 (31b + omit g1): {} -> {} B (-{:.2}%)",
            r.alg_f_raw_bytes, r.alg_f_compact_bytes, alg_pct
        );
        println!(
            "    wit_pcs ({}->{} lvls): {} -> {} B (-{:.2}%)",
            r.default_levels, r.dp_levels, r.wit_pcs_default_bytes, r.wit_pcs_dp_bytes, pcs_pct
        );
        println!(
            "  Live prove/verify wall-time (default -> DP): prove {:.1} -> {:.1} ms ({:.2}x) | verify {:.1} -> {:.1} ms ({:.2}x)",
            r.default_prove_ms,
            r.dp_prove_ms,
            r.default_prove_ms / r.dp_prove_ms,
            r.default_verify_ms,
            r.dp_verify_ms,
            r.default_verify_ms / r.dp_verify_ms
        );
        println!(
            "  OBRY v1 -> v2: {} -> {} B (-{:.2}%) | OBPO v3: {} B",
            r.obry_v1_bytes, r.obry_v2_bytes, obry_pct, r.obpo_v3_bytes
        );
    }
    Ok(())
}
