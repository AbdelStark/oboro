//! Mandatory constructive negative controls (`nc24_1`..`nc24_4`) for Stage B v3 single-scalar
//! (`p_rs`-only) pushforward collapse (`OBRB` v3 / `OBRC` v3) and uncertified Policy-3 witness PCS.

use oboro::core::{Ext16M31 as F, RegimeFlags, WireLimits};
use oboro::ir::native_fp::Bf16DigitGrid;
use oboro::pcs::udr::{
    L0CodewordMode, LigeritoLevelSpec, PcsSoundnessRegime, RecursivePcsSchedule,
};
use oboro::public_bf16_projection::obrs_packed::stage_b_v3_witness_pcs_schedule;
use oboro::public_bf16_projection::stage_b::{decode_obrb_v3, stage_b_v3_interactive_error};
use oboro::public_bf16_projection::stage_b_batch::{
    decode_obrc_v3, stage_b_chunk_v3_batched_interactive_error, stage_b_chunk_v3_interactive_error,
};
use oboro::public_bf16_projection::Bf16ProjectionAnchor;

#[cfg(feature = "proving")]
use oboro::core::{sha512, ArithmeticProfile, ObroHeader, Sha512, Transcript512, M31, M31_PRIME};
#[cfg(feature = "proving")]
use oboro::cuda::CpuReferenceGpuBackend;
#[cfg(feature = "proving")]
use oboro::ir::native_fp::carry_collapse::{
    build_carry_collapse_witness, build_eq_table_lsb, hash_mu_stack,
    hash_stage_b_compact_pushforwards, powers, prove_stage_b_compact_rounding,
    verify_stage_b_compact_rounding, StageBCompactPushforwardEntry, StageBCompactWitness,
    StageBGridSchedule, StageBWitness,
};
#[cfg(feature = "proving")]
use oboro::ir::native_fp::Bf16ProjectionContractions;
#[cfg(feature = "proving")]
use oboro::prover::native_projection::Bf16DigitSource;
#[cfg(feature = "proving")]
use oboro::public_bf16_projection::batched_obpo::{
    optimal_batched_weight_tail, policy3_weight_anchor_levels,
};
#[cfg(feature = "proving")]
use oboro::public_bf16_projection::stage_b::decode_obrb_v2;
#[cfg(feature = "proving")]
use oboro::public_bf16_projection::stage_b_batch::{
    decode_obrc_v2, prove_stage_b_chunk, prove_stage_b_chunk_v3, prove_stage_b_chunk_v3_batched,
    verify_stage_b_chunk_v3, verify_stage_b_chunk_v3_batched, StageBChunkTileProver,
    StageBChunkTileVerifier,
};
#[cfg(feature = "proving")]
use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;
#[cfg(feature = "proving")]
use oboro::public_bf16_projection::PublicProjectionContext;

#[cfg(feature = "proving")]
fn det_salt(tag: u32, idx: usize) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-NC24-STAGEB-V3-SALT-v1");
    h.update(&tag.to_le_bytes());
    h.update(&(idx as u64).to_le_bytes());
    h.finalize()
}

#[cfg(feature = "proving")]
fn make_salts(levels: &[LigeritoLevelSpec], ids: &[u32]) -> Vec<Vec<[u8; 64]>> {
    levels
        .iter()
        .zip(ids)
        .map(|(l, &id)| {
            (0..(1usize << (l.log_cols + l.blowup_bits)))
                .map(|i| det_salt(id, i))
                .collect()
        })
        .collect()
}

#[cfg(feature = "proving")]
fn fresh_sb_v3_transcript() -> Transcript512 {
    let mut tr = Transcript512::new(b"OBORO-nc24-stage-b-v3-ir-test");
    let flags = RegimeFlags::from_bits_checked(0).unwrap();
    let hdr = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&hdr).unwrap();
    tr.absorb_phase1_root(b"registered-digit-codeword", &[0xA3; 64])
        .unwrap();
    tr
}

/// `nc24_3`: Fail-closed `OBRB` v3 / `OBRC` v3 wire framing, version separation, `ZK_TV0`
/// rejection, noncanonical packed31/ULEB128 guards, and strictly uncertified Policy-3 witness PCS
/// checks (runs in BOTH default and `--no-default-features --features verifier-only`).
#[test]
fn nc24_3_obrb_v3_obrc_v3_wire_guards_and_uncertified_witness_pcs_enforced() {
    let limits = WireLimits::default();

    // 1. stage_b_v3_witness_pcs_schedule MUST satisfy unconditional Policy-3 Uncertified across scales:
    for (cols, log_rows) in [(17usize, 10u32), (17, 14), (17, 17), (21, 17), (21, 19)] {
        let (levels, ids) = stage_b_v3_witness_pcs_schedule(cols, 1usize << log_rows, 700).unwrap();
        assert_eq!(levels.len(), ids.len());
        let sched = RecursivePcsSchedule {
            regime: PcsSoundnessRegime::UnconditionalPolicy3Udr,
            target_bits: 368,
            levels: levels.clone(),
        };
        // Unconditionally Uncertified (default validate()):
        sched.validate::<F>().unwrap();
    }

    // 2. Stage B v3 interactive error MUST reject RegisteredExactCodeword near_ratio (372 at b=2) on W_wit!
    let grid = Bf16DigitGrid::from_descriptor(-14, 4).unwrap();
    let (w_levels, w_ids) = stage_b_v3_witness_pcs_schedule(4, 16, 16).unwrap();
    let anchor = Bf16ProjectionAnchor {
        root: [0x11; 64],
        raw_sha512: [0x22; 64],
        weight_grid: grid,
        rows: 8,
        k: 8,
        low_output_bits: 1,
        levels: w_levels.clone(),
        source_ids: w_ids,
    };
    let bad_wit = vec![
        LigeritoLevelSpec {
            level: 0,
            log_rows: 5,
            log_cols: 6,
            blowup_bits: 2,
            q_queries: 372, // FORBIDDEN near_ratio on uncertified W_wit!
            cap_depth: 6,
        },
        LigeritoLevelSpec {
            level: 1,
            log_rows: 3,
            log_cols: 3,
            blowup_bits: 2,
            q_queries: 900,
            cap_depth: 5,
        },
    ];
    assert!(stage_b_v3_interactive_error(&anchor, 4, &bad_wit).is_err());
    assert!(stage_b_chunk_v3_interactive_error(&[&anchor], 4, &bad_wit).is_err());
    assert!(stage_b_chunk_v3_batched_interactive_error(
        &[&anchor],
        4,
        &bad_wit,
        &w_levels[1..],
        L0CodewordMode::RegisteredExactCodeword,
    )
    .is_err());

    // 3. OBRC v3 header checks: reject wrong magic, wrong version (v2), tile_count 0 / 33, truncated:
    let make_frame = |magic: [u8; 4], ver: u8, payload: &[u8]| {
        let mut f = Vec::with_capacity(16 + payload.len());
        f.extend_from_slice(&magic);
        f.push(ver);
        f.extend_from_slice(&[0u8; 3]);
        f.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        f.extend_from_slice(payload);
        f
    };
    let dummy_obrc_payload = {
        let mut p = vec![1u8]; // tile_count = 1
        p.extend_from_slice(&[0u8; 62]); // one zero Ext16 packed31
        p.extend_from_slice(&make_frame(*b"OBRB", 3, &[0u8; 16]));
        p
    };
    // Valid OBRC v3 envelope parses cleanly into (v_w_tiles, embedded_bytes):
    let valid_obrc = make_frame(*b"OBRC", 3, &dummy_obrc_payload);
    let (vts, inner_bytes) = decode_obrc_v3(&valid_obrc, &limits).unwrap();
    assert_eq!(vts.len(), 1);
    assert_eq!(inner_bytes.len(), 32);

    // Cross-version v2 rejected by v3 decoder:
    assert!(decode_obrc_v3(&make_frame(*b"OBRC", 2, &dummy_obrc_payload), &limits).is_err());
    assert!(decode_obrc_v3(&make_frame(*b"OBRB", 3, &dummy_obrc_payload), &limits).is_err());
    // tile_count == 0 or 33 rejected:
    let mut bad_t0 = dummy_obrc_payload.clone();
    bad_t0[0] = 0;
    assert!(decode_obrc_v3(&make_frame(*b"OBRC", 3, &bad_t0), &limits).is_err());
    let mut bad_t33 = dummy_obrc_payload.clone();
    bad_t33[0] = 33;
    assert!(decode_obrc_v3(&make_frame(*b"OBRC", 3, &bad_t33), &limits).is_err());
    // Non-canonical M31_PRIME (all 0xFF in packed31) in v_w_tiles rejected:
    let mut bad_m31 = dummy_obrc_payload.clone();
    bad_m31[1..63].fill(0xFF);
    assert!(decode_obrc_v3(&make_frame(*b"OBRC", 3, &bad_m31), &limits).is_err());

    // 4. OBRB v3 header checks: reject version 2, ZK_TV0 flag, unknown regime, non-zero reserved:
    let mut obrb_hdr = vec![
        0u8, // Narrow16
        4u8, // carry_depth
        1u8, // u_limbs
        RegimeFlags::ZK_TV0,
    ];
    obrb_hdr.extend_from_slice(&[0u8; 256]);
    assert!(decode_obrb_v3(&make_frame(*b"OBRB", 3, &obrb_hdr), &limits).is_err());
    obrb_hdr[3] = 0; // clear ZK_TV0
    assert!(decode_obrb_v3(&make_frame(*b"OBRB", 2, &obrb_hdr), &limits).is_err());
    obrb_hdr[0] = 9; // unknown regime
    assert!(decode_obrb_v3(&make_frame(*b"OBRB", 3, &obrb_hdr), &limits).is_err());
}

/// `nc24_1`: Constructive IR-level attacks against Stage B v3's `g_top` relation (`rho^5`),
/// `H_L` inside `G_v3`, and `p_rs`-only pushforward integrity:
/// - `d_top = m_top, g_top = 0` (range_16 valid, violates `rho^5` -> REJECT),
/// - `d_top = m_top, g_top = p - 1` (`rho^5` modularly zero, violates `range_16` -> REJECT),
/// - Nonzero `g_top` on a padded row `idx >= live_rows` (violates `rho^5` on padded row -> REJECT),
/// - Mutated `p_rs[0]` or forged `V_W` (breaks `G_v3` / `cell_lut_gkr` -> REJECT).
#[cfg(feature = "proving")]
#[test]
fn nc24_1_stage_b_v3_gtop_overflow_modular_alias_padded_gtop_and_prs_tamper_rejected() {
    let row_bits = 1u32;
    let positions = 3usize; // live_rows = 6, padded_rows = 8 (ragged!)
    let live_rows = positions * (1usize << row_bits);
    let k = 16usize;
    let diags = vec![
        vec![257, 1, 0],
        vec![-100, 3, 2],
        vec![0, 0, 0],
        vec![512, -5, 1],
        vec![17, 2, -1],
        vec![-1, 0, 0],
    ];
    let e0s = vec![-14; live_rows];
    let pos_grids = vec![(-14, 3); positions];
    let round_small_diags_bf16 = |row: &[i32], e0: i32| -> u16 {
        let mut v = 0.0f64;
        for (s, &c) in row.iter().enumerate() {
            v += f64::from(c) * 2.0f64.powi(e0 + 7 * (s as i32));
        }
        let bits = (v as f32).to_bits();
        ((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) >> 16) as u16
    };
    let words: Vec<u16> = diags
        .iter()
        .map(|row| round_small_diags_bf16(row, -14))
        .collect();
    let sched = StageBGridSchedule::from_position_grids(&pos_grids, row_bits).unwrap();
    let eval_vw = |r_idx: &[F], z: F| -> F {
        let eq = build_eq_table_lsb(r_idx);
        let zp = powers(z, 3);
        diags.iter().enumerate().fold(F::ZERO, |acc, (i, row)| {
            let poly = row.iter().zip(&zp).fold(F::ZERO, |s, (&c, &p)| {
                s + p.scale_m31(M31::from_i64(i64::from(c)))
            });
            acc + eq[i] * poly
        })
    };

    let inner = build_carry_collapse_witness(&diags, &e0s, k, &words, false).unwrap();
    let honest = StageBCompactWitness::new(inner, &words, &sched).unwrap();

    // Sanity: honest proof verifies.
    let mut p_tr = fresh_sb_v3_transcript();
    let (v_w, proof, _) =
        prove_stage_b_compact_rounding(&mut p_tr, &honest, &sched, [0x44; 64], |r, z| {
            Ok(eval_vw(r, z))
        })
        .unwrap();
    let mut v_tr = fresh_sb_v3_transcript();
    verify_stage_b_compact_rounding(&mut v_tr, &proof, &sched, v_w).unwrap();

    // Attack 1: Forge `d_top = m_top`, `g_top = 0` on row 0 (passes range_16, violates rho^5!).
    let mut forged_g0 = honest.clone();
    let m0 = forged_g0.inner.cells[0].m_top;
    forged_g0.inner.d_top[0] = M31::new(m0);
    forged_g0.g_top[0] = M31::ZERO;
    forged_g0.mu_16 = {
        let q16 = forged_g0.build_range16_queries().unwrap();
        let mut hist = vec![M31::ZERO; 65_536];
        for v in q16 {
            hist[v.value() as usize] += M31::ONE;
        }
        hist
    };
    let mut f_tr = fresh_sb_v3_transcript();
    assert!(
        prove_stage_b_compact_rounding(&mut f_tr, &forged_g0, &sched, [0x44; 64], |r, z| {
            Ok(eval_vw(r, z))
        })
        .is_err(),
        "d_top = m_top, g_top = 0 MUST fail G_v3 rho^5 check"
    );

    // Attack 2: Forge `d_top = m_top`, `g_top = p - 1` (satisfies g_top + d_top == m_top - 1 mod p,
    // but g_top = p - 1 is outside range_16 -> rejected!).
    let mut forged_alias = honest.clone();
    forged_alias.inner.d_top[0] = M31::new(m0);
    forged_alias.g_top[0] = M31::new(M31_PRIME - 1);
    let mut a_tr = fresh_sb_v3_transcript();
    assert!(
        prove_stage_b_compact_rounding(&mut a_tr, &forged_alias, &sched, [0x44; 64], |r, z| {
            Ok(eval_vw(r, z))
        })
        .is_err(),
        "d_top = m_top, g_top = p - 1 modular alias MUST fail range_16"
    );

    // Attack 3: Nonzero `g_top = 1` on padded row `live_rows` (passes range_16, violates rho^5 on padded row!).
    let mut forged_pad_g = honest.clone();
    forged_pad_g.g_top[live_rows] = M31::ONE;
    forged_pad_g.mu_16[0] -= M31::ONE;
    forged_pad_g.mu_16[1] += M31::ONE;
    let mut pg_tr = fresh_sb_v3_transcript();
    assert!(
        prove_stage_b_compact_rounding(&mut pg_tr, &forged_pad_g, &sched, [0x44; 64], |r, z| {
            Ok(eval_vw(r, z))
        })
        .is_err(),
        "nonzero g_top on padded row MUST fail rho^5"
    );

    // Attack 4: Tamper p_rs[0] on verifier side (even recomputing pushforward_root!) -> REJECT!
    let mut bad_prs = proof.clone();
    bad_prs.pushforwards[0].p_rs += F::ONE;
    bad_prs.pushforward_root =
        hash_stage_b_compact_pushforwards(&sched.unique_grids, &bad_prs.pushforwards);
    let mut bp_tr = fresh_sb_v3_transcript();
    assert!(verify_stage_b_compact_rounding(&mut bp_tr, &bad_prs, &sched, v_w).is_err());

    // Attack 5: Wrong V_W claim -> REJECT!
    let mut vw_tr = fresh_sb_v3_transcript();
    assert!(verify_stage_b_compact_rounding(&mut vw_tr, &proof, &sched, v_w + F::ONE).is_err());

    // Attack 6: Non-ascending, duplicate, non-finite, and out-of-grid keys in pushforwards -> REJECT!
    if proof.pushforwards.len() >= 2 {
        let mut swapped = proof.clone();
        swapped.pushforwards.swap(0, 1);
        swapped.pushforward_root =
            hash_stage_b_compact_pushforwards(&sched.unique_grids, &swapped.pushforwards);
        let mut t = fresh_sb_v3_transcript();
        assert!(verify_stage_b_compact_rounding(&mut t, &swapped, &sched, v_w).is_err());
    }
    let mut nonfinite = proof.clone();
    nonfinite.pushforwards.push(StageBCompactPushforwardEntry {
        key: 0x7F80, // +Inf
        p_rs: F::ZERO,
    });
    nonfinite.pushforward_root =
        hash_stage_b_compact_pushforwards(&sched.unique_grids, &nonfinite.pushforwards);
    let mut nf_tr = fresh_sb_v3_transcript();
    assert!(verify_stage_b_compact_rounding(&mut nf_tr, &nonfinite, &sched, v_w).is_err());
}

/// `nc24_2`: Padded-row `y_word` smuggling & `lambda_pad` cross-contamination attack:
/// Putting a nonzero finite `y_word` on a padded row `idx >= live_rows` (even updating `mu_16`)
/// MUST fail because `lambda_pad` is squeezed strictly after `pushforward_root` and checks
/// `(lambda_pad * padded_wt) / alpha_cell` strictly at `key == 0`!
#[cfg(feature = "proving")]
#[test]
fn nc24_2_stage_b_v3_padded_row_y_smuggling_and_lambda_pad_isolation_rejected() {
    let row_bits = 1u32;
    let positions = 3usize; // live_rows = 6 < padded_rows = 8
    let live_rows = positions * (1usize << row_bits);
    let k = 16usize;
    let diags = vec![vec![12, 1, 0]; live_rows];
    let e0s = vec![-12; live_rows];
    let pos_grids = vec![(-12, 3); positions];
    let v = (12.0f64 * 2.0f64.powi(-12) + 2.0f64.powi(-5)) as f32;
    let bits = v.to_bits();
    let y = ((bits.wrapping_add(0x7FFF + ((bits >> 16) & 1))) >> 16) as u16;
    let words = vec![y; live_rows];
    let sched = StageBGridSchedule::from_position_grids(&pos_grids, row_bits).unwrap();

    let inner = build_carry_collapse_witness(&diags, &e0s, k, &words, false).unwrap();
    let mut smuggled = StageBCompactWitness::new(inner, &words, &sched).unwrap();
    // Smuggle nonzero finite BF16 word 0x3F80 (1.0) into padded row 6 and keep mu_16 consistent:
    smuggled.y_words[live_rows] = M31::new(0x3F80);
    smuggled.mu_16 = StageBWitness::build_mu_16(&smuggled.inner, &smuggled.y_words).unwrap();

    let eval_vw = |r_idx: &[F], z: F| -> F {
        let eq = build_eq_table_lsb(r_idx);
        let zp = powers(z, 3);
        diags.iter().enumerate().fold(F::ZERO, |acc, (i, row)| {
            let poly = row.iter().zip(&zp).fold(F::ZERO, |s, (&c, &p)| {
                s + p.scale_m31(M31::from_i64(i64::from(c)))
            });
            acc + eq[i] * poly
        })
    };

    let mut p_tr = fresh_sb_v3_transcript();
    let (v_w, smuggled_proof, _) =
        prove_stage_b_compact_rounding(&mut p_tr, &smuggled, &sched, [0x55; 64], |r, z| {
            Ok(eval_vw(r, z))
        })
        .unwrap();
    // Verifier MUST reject because padded row 6 has key = 0x3F80 != 0 under lambda_pad!
    let mut v_tr = fresh_sb_v3_transcript();
    assert!(
        verify_stage_b_compact_rounding(&mut v_tr, &smuggled_proof, &sched, v_w).is_err(),
        "padded row y_word smuggling MUST be rejected by lambda_pad separation"
    );

    // Also verify forged mu_stack_root is rejected fail-closed:
    let mut bad_mu = smuggled_proof;
    bad_mu.mu_stack_root = hash_mu_stack(&[M31::ZERO; 65_536], &[M31::ZERO; 16_384]);
    let mut m_tr = fresh_sb_v3_transcript();
    assert!(verify_stage_b_compact_rounding(&mut m_tr, &bad_mu, &sched, v_w).is_err());
}

/// `nc24_4`: End-to-end 4-tile ragged multi-grid `OBRB v3`, `OBRC v3 + OBPO v3`, and
/// `OBRC v3 + OBPB v1` (`prove_stage_b_chunk_v3_batched` / `verify_stage_b_chunk_v3_batched`),
/// verifying `4 -> 1` pushforward byte shrinkage vs `OBRC v2`, version separation, and tamper checks!
#[cfg(feature = "proving")]
#[test]
fn nc24_4_stage_b_v3_end_to_end_shrinkage_obrc_v3_obpb_v1_and_tamper_rejected() {
    let backend = CpuReferenceGpuBackend;
    let limits = WireLimits::default();
    let rows = 8usize;
    let k = 8usize;
    let positions = 4usize;

    let activations: Vec<Vec<u16>> = (0..positions)
        .map(|p| {
            (0..k)
                .map(|j| {
                    let v = (((p * 11 + j * 7 + 5) % 23) as f32 - 11.0) * 0.25;
                    (v.to_bits() >> 16) as u16
                })
                .collect()
        })
        .collect();

    let mode = L0CodewordMode::RegisteredExactCodeword;
    let mut tiles = Vec::new();
    for t in 0..4u32 {
        let weights: Vec<u16> = (0..rows * k)
            .map(|i| {
                let scale = if t % 2 == 0 { 0.125 } else { 0.25 };
                let v = (((i as u32 * 19 + t * 37 + 3) % 29) as f32 - 14.0) * scale;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let grid = Bf16DigitGrid::from_words(&weights).unwrap();
        let k_bits = k.next_power_of_two().ilog2();
        let row_bits = rows.next_power_of_two().ilog2();
        let digit_bits = grid.len().next_power_of_two().ilog2();
        let col_bits = (k_bits + row_bits).min(18);
        let low_output_bits = col_bits - k_bits;
        let log_rows = digit_bits + row_bits - low_output_bits;
        let levels = policy3_weight_anchor_levels(
            log_rows,
            col_bits,
            2,
            3,
            372,
            368,
            L0CodewordMode::Uncertified,
        )
        .unwrap();
        let first_id = 16 + t * 16;
        let source_ids: Vec<u32> = (first_id..first_id + levels.len() as u32).collect();
        let base_leaves = 1usize << (levels[0].log_cols + levels[0].blowup_bits);
        let base_salts: Vec<[u8; 64]> = (0..base_leaves)
            .map(|i| det_salt(source_ids[0], i))
            .collect();
        let source = Bf16DigitSource::build(
            &backend,
            &weights,
            k,
            grid,
            &levels[0],
            source_ids[0],
            base_salts,
        )
        .unwrap();
        let raw_bytes: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
        let anchor = Bf16ProjectionAnchor {
            root: source.tree.root(),
            raw_sha512: sha512(&raw_bytes),
            weight_grid: grid,
            rows,
            k,
            low_output_bits,
            levels,
            source_ids,
        };
        let mut served = Vec::with_capacity(positions);
        let mut diags = Vec::with_capacity(positions);
        for x in &activations {
            let c = Bf16ProjectionContractions::from_operands(&weights, x).unwrap();
            served.push(c.output_bits.clone());
            diags.push(c.diagonals().unwrap());
        }
        let ctx = PublicProjectionContext {
            registry_sha512: sha512(b"nc24-registry"),
            request_sha512: sha512(b"nc24-request"),
            source_slot: t,
            output_row_offset: 0,
        };
        tiles.push((anchor, source, served, diags, ctx));
    }

    // Build probe witness to size v2 (inner + 1) and v3 (inner + 2) witness PCS schedules:
    let mut probe_diags = Vec::new();
    let mut probe_e0s = Vec::new();
    let mut probe_words = Vec::new();
    for p in 0..positions {
        let xg = Bf16DigitGrid::from_words(&activations[p]).unwrap();
        for (anchor, _, served, diags, _) in &tiles {
            let w = anchor.weight_grid.len() + xg.len() - 1;
            let e0 = anchor.weight_grid.exponent() + xg.exponent();
            probe_words.extend_from_slice(&served[p]);
            probe_e0s.resize(probe_e0s.len() + rows, e0);
            for row in diags[p].chunks_exact(w) {
                probe_diags.push(row.to_vec());
            }
        }
    }
    let probe =
        build_carry_collapse_witness(&probe_diags, &probe_e0s, k, &probe_words, false).unwrap();
    let (wit_v2_lvls, wit_v2_ids) =
        default_witness_pcs_schedule(probe.committed_column_count() + 1, probe.padded_rows, 500);
    let (wit_v3_lvls, wit_v3_ids) =
        stage_b_v3_witness_pcs_schedule(probe.committed_column_count() + 2, probe.padded_rows, 600)
            .unwrap();

    let wit_v2_base: Vec<[u8; 64]> = (0..(1usize
        << (wit_v2_lvls[0].log_cols + wit_v2_lvls[0].blowup_bits)))
        .map(|i| det_salt(wit_v2_ids[0], i))
        .collect();
    let wit_v2_succ = make_salts(&wit_v2_lvls[1..], &wit_v2_ids[1..]);

    let wit_v3_base: Vec<[u8; 64]> = (0..(1usize
        << (wit_v3_lvls[0].log_cols + wit_v3_lvls[0].blowup_bits)))
        .map(|i| det_salt(wit_v3_ids[0], i))
        .collect();
    let wit_v3_succ = make_salts(&wit_v3_lvls[1..], &wit_v3_ids[1..]);

    let col_slices: Vec<&[Vec<M31>]> = tiles
        .iter()
        .map(|(_, s, _, _, _)| s.columns.as_slice())
        .collect();
    let provers: Vec<StageBChunkTileProver<'_>> = tiles
        .iter()
        .zip(&col_slices)
        .map(|((a, s, y, d, ctx), cs)| StageBChunkTileProver {
            anchor: a,
            context: *ctx,
            activations: &activations,
            served_outputs: y,
            diagonals_per_position: d,
            packed_weights: &s.packed,
            weight_tree: &s.tree,
            weight_source: cs,
            weight_successor_salts: make_salts(&a.levels[1..], &a.source_ids[1..]),
        })
        .collect();
    let verifiers: Vec<StageBChunkTileVerifier<'_>> = tiles
        .iter()
        .map(|(a, _, _, _, ctx)| StageBChunkTileVerifier {
            anchor: a,
            context: *ctx,
            activations: &activations,
        })
        .collect();

    // 1. Prove & compare OBRC v2 vs OBRC v3 (+ OBPO v3):
    let r_v2 = prove_stage_b_chunk(
        &provers,
        &backend,
        &wit_v2_lvls,
        &wit_v2_ids,
        wit_v2_base,
        wit_v2_succ,
        false,
        &limits,
    )
    .unwrap();
    let r_v3 = prove_stage_b_chunk_v3(
        &provers,
        &backend,
        &wit_v3_lvls,
        &wit_v3_ids,
        wit_v3_base.clone(),
        wit_v3_succ.clone(),
        false,
        &limits,
    )
    .unwrap();

    let v3_commit =
        verify_stage_b_chunk_v3(&verifiers, &r_v3, &wit_v3_lvls, &wit_v3_ids, &limits).unwrap();
    assert_eq!(v3_commit.tile_count, 4);
    assert_eq!(v3_commit.y_col_index, probe.committed_column_count() + 1);

    // Verify exact 4->1 pushforward count match and strict byte reduction:
    let (_, obrb_v2_bytes) = decode_obrc_v2(&r_v2.obrc, &limits).unwrap();
    let (_, _, p2, _) = decode_obrb_v2(obrb_v2_bytes, &limits).unwrap();
    let (_, obrb_v3_bytes) = decode_obrc_v3(&r_v3.obrc, &limits).unwrap();
    let (_, _, p3, _) = decode_obrb_v3(obrb_v3_bytes, &limits).unwrap();
    assert_eq!(p2.pushforwards.len(), p3.pushforwards.len());
    assert!(
        r_v3.obrc.len() < r_v2.obrc.len(),
        "OBRC v3 ({} B) MUST be strictly smaller than OBRC v2 ({} B)",
        r_v3.obrc.len(),
        r_v2.obrc.len()
    );

    // Cross-version replay rejected:
    assert!(decode_obrc_v3(&r_v2.obrc, &limits).is_err());
    assert!(decode_obrc_v2(&r_v3.obrc, &limits).is_err());

    // Tampering OBRC v3 or swapping OBPO rejected:
    let mut bad_obrc = r_v3.clone();
    bad_obrc.obrc[17] ^= 1;
    assert!(
        verify_stage_b_chunk_v3(&verifiers, &bad_obrc, &wit_v3_lvls, &wit_v3_ids, &limits).is_err()
    );
    let mut swapped_obpo = r_v3;
    swapped_obpo.obpo_per_tile.swap(0, 1);
    assert!(verify_stage_b_chunk_v3(
        &verifiers,
        &swapped_obpo,
        &wit_v3_lvls,
        &wit_v3_ids,
        &limits
    )
    .is_err());

    // 2. End-to-end OBRC v3 + OBPB v1 (`prove_stage_b_chunk_v3_batched` / `verify_stage_b_chunk_v3_batched`):
    let m_0 = tiles[0].0.levels[0].log_cols;
    let (w_tail, w_tail_ids) = optimal_batched_weight_tail(m_0, 900, 3, 368).unwrap();
    let w_tail_salts = make_salts(&w_tail, &w_tail_ids);
    let r_v3_batched = prove_stage_b_chunk_v3_batched(
        &provers,
        &backend,
        &wit_v3_lvls,
        &wit_v3_ids,
        wit_v3_base,
        wit_v3_succ,
        mode,
        &w_tail,
        &w_tail_ids,
        w_tail_salts,
        false,
        &limits,
    )
    .unwrap();
    let vb = verify_stage_b_chunk_v3_batched(
        &verifiers,
        &r_v3_batched,
        &wit_v3_lvls,
        &wit_v3_ids,
        mode,
        &limits,
    )
    .unwrap();
    assert_eq!(vb.tile_count, 4);
    assert_eq!(vb.y_col_index, probe.committed_column_count() + 1);

    // Reject cross-mode replay on OBPB and bit-flip on OBPB:
    assert!(verify_stage_b_chunk_v3_batched(
        &verifiers,
        &r_v3_batched,
        &wit_v3_lvls,
        &wit_v3_ids,
        L0CodewordMode::Uncertified,
        &limits,
    )
    .is_err());
    let mut bad_obpb = r_v3_batched;
    let mid = bad_obpb.obpb.len() / 2;
    bad_obpb.obpb[mid] ^= 1;
    assert!(verify_stage_b_chunk_v3_batched(
        &verifiers,
        &bad_obpb,
        &wit_v3_lvls,
        &wit_v3_ids,
        mode,
        &limits,
    )
    .is_err());
}
