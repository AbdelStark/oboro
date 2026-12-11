//! Mandatory constructive negative controls (`nc18_1`..`nc18_6`) for RFC-0015 Stage B
//! committed-output succinct BF16 single-rounding proofs (`OBRB` v1 + compact `OBPO` v3,
//! zero `OBRY` bytes and zero `OBPC` bytes on disk).
//!
//! Every test constructs an explicit adversarial witness, pushforward, cross-grid modular wrap,
//! padded-row smuggling, transcript ordering, or wire forgery and asserts deterministic
//! verifier rejection.

#[cfg(feature = "proving")]
use oboro::core::{ArithmeticProfile, ObroHeader, Transcript512, M31};
use oboro::core::{Ext16M31 as F, ExtensionField, RegimeFlags, WireError, WireLimits, M31_PRIME};
use oboro::ir::native_fp::carry_collapse::CarryRegime;
#[cfg(feature = "proving")]
use oboro::ir::native_fp::carry_collapse::{
    build_carry_collapse_witness, build_eq_table_lsb, eval_prefix_eq2, eval_prefix_eq3,
    hash_stage_b_pushforwards, powers, prove_stage_b_committed_rounding, reject_table_pole,
    verify_stage_b_committed_rounding, StageBCommittedRoundingProof, StageBGridSchedule,
    StageBPushforwardEntry, StageBWitness, MAX_STAGE_B_UNIQUE_GRIDS, RANGE16_TABLE_LEN,
};
#[cfg(feature = "proving")]
use oboro::ir::IrError;
use oboro::public_bf16_projection::stage_b::decode_obrb_v1;
use oboro::{OboroError, VerifyError};

#[cfg(feature = "proving")]
fn make_transcript(tag: &[u8]) -> Transcript512 {
    let mut tr = Transcript512::new(tag);
    let flags = RegimeFlags::from_bits_checked(0).unwrap();
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header).unwrap();
    tr
}

#[cfg(feature = "proving")]
fn eval_diagonals_vw(diags: &[Vec<i32>], r_idx: &[F], z: F) -> F {
    let eq = build_eq_table_lsb(r_idx);
    let max_len = diags.iter().map(Vec::len).max().unwrap_or(1);
    let zp = powers(z, max_len);
    let mut total = F::ZERO;
    for (i, row) in diags.iter().enumerate() {
        let mut poly = F::ZERO;
        for (&c, &zpow) in row.iter().zip(&zp) {
            if c != 0 {
                poly += zpow.scale_m31(M31::from_i64(i64::from(c)));
            }
        }
        total += eq[i] * poly;
    }
    total
}

#[cfg(feature = "proving")]
fn prove_and_verify_stage_b_raw(
    witness: &StageBWitness,
    schedule: &StageBGridSchedule,
    diags: &[Vec<i32>],
    tag: &[u8],
) -> Result<(F, StageBCommittedRoundingProof), IrError> {
    let mut pt = make_transcript(tag);
    let (v_w, proof, _) =
        prove_stage_b_committed_rounding(&mut pt, witness, schedule, [0x42; 64], |r, z| {
            Ok(eval_diagonals_vw(diags, r, z))
        })?;
    let mut vt = make_transcript(tag);
    verify_stage_b_committed_rounding(&mut vt, &proof, schedule, v_w)?;
    Ok((v_w, proof))
}

#[cfg(feature = "proving")]
#[test]
fn nc18_1_nonfinite_and_cross_grid_wrap_committed_y_rejected() {
    // 1. StageBWitness::new must reject NaN and ±Inf fail-closed.
    let diags = vec![vec![2, 4], vec![0, 0]];
    let e0s = vec![-9, -9];
    let honest_served = vec![0x3f80u16, 0x0000];
    let schedule = StageBGridSchedule::from_position_grids(&[(-9, 2), (-9, 2)], 0).unwrap();
    let inner = build_carry_collapse_witness(&diags, &e0s, 2, &honest_served, false).unwrap();

    for bad_word in [0x7f80u16, 0xff80, 0x7fc0, 0xffff] {
        assert!(StageBWitness::new(inner.clone(), &[bad_word, 0x0000], &schedule).is_err());
    }

    // Honest Stage B proof passes.
    let honest_wit = StageBWitness::new(inner.clone(), &honest_served, &schedule).unwrap();
    prove_and_verify_stage_b_raw(&honest_wit, &schedule, &diags, b"nc18-1-honest").unwrap();

    // 2. Bypassing StageBWitness::new to commit NaN (0x7fc0) into y_words (with consistent
    //    range_16 histogram!) MUST be rejected fail-closed by the Stage B verifier.
    let mut nan_wit = honest_wit.clone();
    nan_wit.y_words[0] = M31::new(0x7fc0);
    nan_wit.mu_16 = StageBWitness::build_mu_16(&nan_wit.inner, &nan_wit.y_words).unwrap();
    let err_nan =
        prove_and_verify_stage_b_raw(&nan_wit, &schedule, &diags, b"nc18-1-nan").unwrap_err();
    assert!(matches!(err_nan, IrError::InvalidLookup { .. }));

    // 3. Cross-grid M31 modular wrap attack:
    //    2 distinct grids: pos 0 -> grid_id = 0 (-9, 2), pos 1 -> grid_id = 1 (-8, 2).
    //    Malicious prover commits y_words[1] = M31_PRIME - 65_536 + 0x3f80 at gid = 1,
    //    so key_m31 = y_words[1] + 65_536 * 1 == 0x3f80 (mod M31_PRIME), masquerading as
    //    (grid_id = 0, word = 0x3f80) in cell_lut!
    //    range_16 inclusion of y_words MUST catch y_words[1] >= 65_536 fail-closed!
    let diags_2g = vec![vec![2, 4], vec![2, 4]];
    let e0s_2g = vec![-9, -8];
    // At e0=-9: 514 * 2^-9 = 1 + 2^-8 -> 0x3f80.
    // At e0=-8: 514 * 2^-8 = 2 + 2^-7 -> 0x4000.
    let honest_2g = vec![0x3f80u16, 0x4000];
    let sched_2g = StageBGridSchedule::from_position_grids(&[(-9, 2), (-8, 2)], 0).unwrap();
    let inner_2g = build_carry_collapse_witness(&diags_2g, &e0s_2g, 2, &honest_2g, false).unwrap();
    let honest_wit_2g = StageBWitness::new(inner_2g, &honest_2g, &sched_2g).unwrap();
    prove_and_verify_stage_b_raw(&honest_wit_2g, &sched_2g, &diags_2g, b"nc18-1-2g-honest")
        .unwrap();

    // Forge y_words[1] = M31_PRIME - 65_536 + 0x3f80 (masquerading grid 1 as grid 0!).
    let mut wrap_wit = honest_wit_2g.clone();
    wrap_wit.y_words[1] = M31::new(M31_PRIME - 65_536 + 0x3f80);
    // Keep honest mu_16 (since out-of-range y_words cannot exist in range_16 table).
    let err_wrap =
        prove_and_verify_stage_b_raw(&wrap_wit, &sched_2g, &diags_2g, b"nc18-1-wrap").unwrap_err();
    assert!(matches!(err_wrap, IrError::InvalidLookup { .. }));
}

#[cfg(feature = "proving")]
#[test]
fn nc18_2_forged_pushforward_weight_key_order_and_padded_row_y_smuggling_rejected() {
    // Ragged live_rows = 3, padded_rows = 4 (row 3 is a padding row).
    let diags = vec![vec![2, 4], vec![0, 0], vec![128, 0]];
    let e0s = vec![-9, -9, -9];
    // 514*2^-9 -> 0x3f80, 0 -> 0x0000, 128*2^-9 = 0.25 -> 0x3e80.
    let served = vec![0x3f80u16, 0x0000, 0x3e80];
    let schedule =
        StageBGridSchedule::from_position_grids(&[(-9, 2), (-9, 2), (-9, 2)], 0).unwrap();
    let inner = build_carry_collapse_witness(&diags, &e0s, 2, &served, false).unwrap();
    let honest_wit = StageBWitness::new(inner, &served, &schedule).unwrap();
    let (v_w, proof) =
        prove_and_verify_stage_b_raw(&honest_wit, &schedule, &diags, b"nc18-2-honest").unwrap();
    assert_eq!(proof.pushforwards.len(), 3);

    // 1. Sum-preserving +1/-1 shift across two pushforward entries (mutating p_r, p_rs, p_ts, p_lut)
    //    rejected both without updating root AND if root is recomputed (transcript diverges!).
    for update_root in [false, true] {
        let mut tampered = proof.clone();
        tampered.pushforwards[0].p_r += F::ONE;
        tampered.pushforwards[1].p_r -= F::ONE;
        if update_root {
            tampered.pushforward_root =
                hash_stage_b_pushforwards(&schedule.unique_grids, &tampered.pushforwards);
        }
        let mut vt = make_transcript(b"nc18-2-honest");
        assert!(verify_stage_b_committed_rounding(&mut vt, &tampered, &schedule, v_w).is_err());
    }

    // 2. Unsorted pushforward keys rejected.
    let mut swapped = proof.clone();
    swapped.pushforwards.swap(0, 1);
    swapped.pushforward_root =
        hash_stage_b_pushforwards(&schedule.unique_grids, &swapped.pushforwards);
    let mut vt = make_transcript(b"nc18-2-honest");
    assert!(verify_stage_b_committed_rounding(&mut vt, &swapped, &schedule, v_w).is_err());

    // 3. Duplicate pushforward key rejected.
    let mut dup = proof.clone();
    dup.pushforwards.push(dup.pushforwards[0]);
    dup.pushforward_root = hash_stage_b_pushforwards(&schedule.unique_grids, &dup.pushforwards);
    let mut vt = make_transcript(b"nc18-2-honest");
    assert!(verify_stage_b_committed_rounding(&mut vt, &dup, &schedule, v_w).is_err());

    // 4. Out-of-range grid_id key injected into pushforwards rejected.
    let mut bad_gid = proof.clone();
    bad_gid.pushforwards.push(StageBPushforwardEntry {
        key: (1u32 << 16) | 0x3f80,
        p_r: F::ZERO,
        p_rs: F::ZERO,
        p_ts: F::ZERO,
        p_lut: F::ZERO,
    });
    bad_gid.pushforward_root =
        hash_stage_b_pushforwards(&schedule.unique_grids, &bad_gid.pushforwards);
    let mut vt = make_transcript(b"nc18-2-honest");
    assert!(verify_stage_b_committed_rounding(&mut vt, &bad_gid, &schedule, v_w).is_err());

    // 5. Padded-row y_words smuggling: forge y_words[3] = 0x3f80 on padding row 3 >= live_rows=3!
    //    Even with completely valid range_16 multiplicities, the degree-4 lambda_w^4 padded-row
    //    zero-binding term in cell_lut GKR MUST reject fail-closed!
    let mut pad_smuggle = honest_wit.clone();
    pad_smuggle.y_words[3] = M31::new(0x3f80);
    pad_smuggle.mu_16 =
        StageBWitness::build_mu_16(&pad_smuggle.inner, &pad_smuggle.y_words).unwrap();
    assert!(
        prove_and_verify_stage_b_raw(&pad_smuggle, &schedule, &diags, b"nc18-2-pad-smuggle")
            .is_err()
    );
}

#[cfg(feature = "proving")]
#[test]
fn nc18_3_committed_y_wrong_rounding_midpoint_and_signed_zero_rejected() {
    let diags = vec![vec![2, 4], vec![0, 0]];
    let e0s = vec![-9, -9];
    let schedule = StageBGridSchedule::from_position_grids(&[(-9, 2), (-9, 2)], 0).unwrap();

    // 1. Midpoint tie-to-even flip: C = 1 + 2^-8 must round to 0x3f80 (even), NOT 0x3f81 (odd).
    let forged_tie = vec![0x3f81u16, 0x0000];
    assert!(build_carry_collapse_witness(&diags, &e0s, 2, &forged_tie, false).is_err());
    // Construct a witness for honest [0x3f80, 0x0000] and swap committed y_words[0] to 0x3f81
    // (updating mu_16 honestly so range_16 passes — rounding cell mismatch MUST catch it!).
    let honest_inner =
        build_carry_collapse_witness(&diags, &e0s, 2, &[0x3f80, 0x0000], false).unwrap();
    let mut tie_wit =
        StageBWitness::new(honest_inner.clone(), &[0x3f80, 0x0000], &schedule).unwrap();
    tie_wit.y_words[0] = M31::new(0x3f81);
    tie_wit.mu_16 = StageBWitness::build_mu_16(&tie_wit.inner, &tie_wit.y_words).unwrap();
    assert!(prove_and_verify_stage_b_raw(&tie_wit, &schedule, &diags, b"nc18-3-tie").is_err());

    // 2. Signed zero flip: exact 0 must round to +0.0 (0x0000), NOT -0.0 (0x8000).
    let mut negzero_wit = StageBWitness::new(honest_inner, &[0x3f80, 0x0000], &schedule).unwrap();
    negzero_wit.y_words[1] = M31::new(0x8000);
    negzero_wit.mu_16 =
        StageBWitness::build_mu_16(&negzero_wit.inner, &negzero_wit.y_words).unwrap();
    assert!(
        prove_and_verify_stage_b_raw(&negzero_wit, &schedule, &diags, b"nc18-3-negzero").is_err()
    );
}

#[cfg(feature = "proving")]
#[test]
fn nc18_4_pre_absorption_pushforward_order_and_multi_grid_cell_pole_rejected() {
    // 1. Multi-grid cell pole guard rejects every integer in 0..(16 * 65_536) without resampling.
    let max_table = MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN;
    for pole in [0u32, 1, 65_535, 65_536, (max_table - 1) as u32] {
        assert!(matches!(
            reject_table_pole(F::from_m31(M31::new(pole)), max_table),
            Err(IrError::InvalidLookup { .. })
        ));
    }
    reject_table_pole(F::from_m31(M31::new(max_table as u32)), max_table).unwrap();

    // 2. > 16 unique grids rejected fail-closed.
    let too_many: Vec<(i32, usize)> = (0..=MAX_STAGE_B_UNIQUE_GRIDS)
        .map(|i| (-10 + i as i32, 2))
        .collect();
    assert!(StageBGridSchedule::from_position_grids(&too_many, 0).is_err());

    // 3. Tampering pushforward_root, wit_root, mu_stack_root, or v_w rejected.
    let diags = vec![vec![2, 4], vec![0, 0]];
    let e0s = vec![-9, -9];
    let served = vec![0x3f80u16, 0x0000];
    let schedule = StageBGridSchedule::from_position_grids(&[(-9, 2), (-9, 2)], 0).unwrap();
    let inner = build_carry_collapse_witness(&diags, &e0s, 2, &served, false).unwrap();
    let wit = StageBWitness::new(inner, &served, &schedule).unwrap();
    let (v_w, proof) =
        prove_and_verify_stage_b_raw(&wit, &schedule, &diags, b"nc18-4-base").unwrap();

    let mut bad_pf_root = proof.clone();
    bad_pf_root.pushforward_root[0] ^= 1;
    let mut vt = make_transcript(b"nc18-4-base");
    assert!(verify_stage_b_committed_rounding(&mut vt, &bad_pf_root, &schedule, v_w).is_err());

    let mut bad_wit_root = proof.clone();
    bad_wit_root.wit_root[0] ^= 1;
    let mut vt = make_transcript(b"nc18-4-base");
    assert!(verify_stage_b_committed_rounding(&mut vt, &bad_wit_root, &schedule, v_w).is_err());

    let mut bad_mu_root = proof.clone();
    bad_mu_root.mu_stack_root[0] ^= 1;
    let mut vt = make_transcript(b"nc18-4-base");
    assert!(verify_stage_b_committed_rounding(&mut vt, &bad_mu_root, &schedule, v_w).is_err());

    let mut vt = make_transcript(b"nc18-4-base");
    assert!(verify_stage_b_committed_rounding(&mut vt, &proof, &schedule, v_w + F::ONE).is_err());
}

#[cfg(feature = "proving")]
#[test]
fn nc18_5_ragged_prefix_eq_and_multi_grid_stage_b_end_to_end() {
    use oboro::core::sha512;
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid};
    use oboro::pcs::{CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512};
    use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;
    use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};

    // 1. Exhaustive brute-force check of O(n) eval_prefix_eq2 and eval_prefix_eq3 for n=0 and n=4.
    assert_eq!(eval_prefix_eq2(0, &[], &[]), F::ZERO);
    assert_eq!(eval_prefix_eq2(1, &[], &[]), F::ONE);
    assert_eq!(eval_prefix_eq3(0, &[], &[], &[]), F::ZERO);
    assert_eq!(eval_prefix_eq3(1, &[], &[], &[]), F::ONE);

    let mk_pt = |seed: u32| -> Vec<F> {
        (0..4)
            .map(|i| {
                let mut coeffs = [M31::ZERO; 16];
                for (c, dst) in coeffs.iter_mut().enumerate() {
                    *dst = M31::new(seed + (i as u32) * 31 + (c as u32) * 7 + 3);
                }
                F::from_m31_limbs(coeffs)
            })
            .collect()
    };
    let a = mk_pt(11);
    let b = mk_pt(101);
    let c = mk_pt(211);
    let eq_a = build_eq_table_lsb(&a);
    let eq_b = build_eq_table_lsb(&b);
    let eq_c = build_eq_table_lsb(&c);
    for live in 0..=16 {
        let naive2: F = (0..live).fold(F::ZERO, |acc, i| acc + eq_a[i] * eq_c[i]);
        let naive3: F = (0..live).fold(F::ZERO, |acc, i| acc + eq_a[i] * eq_b[i] * eq_c[i]);
        assert_eq!(eval_prefix_eq2(live, &a, &c), naive2);
        assert_eq!(eval_prefix_eq3(live, &a, &b, &c), naive3);
    }

    // 2. Helper to build a portable registered tile of arbitrary (rows, k) and run full Stage B.
    let run_tile = |rows: usize,
                    k: usize,
                    low_output_bits: u32,
                    w_words: &[u16],
                    activations: &[Vec<u16>],
                    force_wide23: bool| {
        let weight_grid = Bf16DigitGrid::from_words(w_words).unwrap();
        let dw = weight_grid.len();
        let row_bits = rows.next_power_of_two().ilog2();
        let r_pow2 = 1usize << row_bits;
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
                weight_grid.digits(w_words[o * k + j], &mut wd).unwrap();
                for (w_idx, &dig) in wd.iter().enumerate() {
                    let mat_row = w_idx * hi_len + o_hi;
                    let mat_col = o_lo * k_pow2 + j;
                    packed_weights[mat_row * phys_cols + mat_col] = dig;
                }
            }
        }
        let depth = log_cols + 2;
        let domain = 1usize << depth;
        let fft = CircleFftPlan::new(depth).unwrap();
        let mut columns = vec![vec![M31::ZERO; phys_rows]; domain];
        let mut evals = vec![M31::ZERO; domain];
        for r in 0..phys_rows {
            let row_m31: Vec<M31> = packed_weights[r * phys_cols..(r + 1) * phys_cols]
                .iter()
                .map(|&v| M31::from_i64(i64::from(v)))
                .collect();
            fft.forward_eval_m31(&row_m31, &mut evals).unwrap();
            for (col, &ev) in columns.iter_mut().zip(&evals) {
                col[r] = ev;
            }
        }
        let weight_tree =
            SaltedMerkleTree512::build(41, &columns, vec![[0x41; 64]; domain]).unwrap();
        let levels = vec![
            LigeritoLevelSpec {
                level: 0,
                log_rows,
                log_cols,
                blowup_bits: 2,
                cap_depth: 2,
                q_queries: 920,
            },
            LigeritoLevelSpec {
                level: 1,
                log_rows: 1,
                log_cols: log_cols - 1,
                blowup_bits: 2,
                cap_depth: 2,
                q_queries: 920,
            },
        ];
        let raw_bytes: Vec<u8> = w_words.iter().flat_map(|x| x.to_le_bytes()).collect();
        let anchor = Bf16ProjectionAnchor {
            root: weight_tree.root(),
            raw_sha512: sha512(&raw_bytes),
            weight_grid,
            rows,
            k,
            low_output_bits,
            levels: levels.clone(),
            source_ids: vec![41, 42],
        };

        let mut served_outputs = Vec::new();
        let mut diagonals_per_pos = Vec::new();
        let mut flat_words = Vec::new();
        let mut flat_diags = Vec::new();
        let mut flat_e0s = Vec::new();
        for x in activations {
            let xg = Bf16DigitGrid::from_words(x).unwrap();
            let dx = xg.len();
            let width = dw + dx - 1;
            let e0 = weight_grid.exponent() + xg.exponent();
            let mut y = Vec::with_capacity(rows);
            let mut pos_d = vec![0i32; rows * width];
            let mut xd = vec![0i8; dx];
            for o in 0..rows {
                y.push(bf16_dot(&w_words[o * k..(o + 1) * k], x).unwrap().bits);
                for j in 0..k {
                    weight_grid.digits(w_words[o * k + j], &mut wd).unwrap();
                    xg.digits(x[j], &mut xd).unwrap();
                    for a_i in 0..dw {
                        for b_i in 0..dx {
                            pos_d[o * width + a_i + b_i] += i32::from(wd[a_i]) * i32::from(xd[b_i]);
                        }
                    }
                }
                flat_diags.push(pos_d[o * width..(o + 1) * width].to_vec());
                flat_e0s.push(e0);
            }
            for _ in rows..r_pow2 {
                flat_diags.push(vec![0i32; width]);
                flat_e0s.push(e0);
            }
            flat_words.extend_from_slice(&y);
            flat_words.resize(flat_words.len() + (r_pow2 - rows), 0x0000);
            served_outputs.push(y);
            diagonals_per_pos.push(pos_d);
        }

        let probe =
            build_carry_collapse_witness(&flat_diags, &flat_e0s, k, &flat_words, force_wide23)
                .unwrap();
        let num_cols = probe.committed_column_count() + 1;
        let (wit_levels, wit_source_ids) =
            default_witness_pcs_schedule(num_cols, probe.padded_rows, 500);
        let w_succ_salts: Vec<Vec<[u8; 64]>> = levels[1..]
            .iter()
            .map(|l| vec![[0x51; 64]; 1usize << (l.log_cols + l.blowup_bits)])
            .collect();
        let wit_base_salts =
            vec![[0x61; 64]; 1usize << (wit_levels[0].log_cols + wit_levels[0].blowup_bits)];
        let wit_succ_salts: Vec<Vec<[u8; 64]>> = wit_levels[1..]
            .iter()
            .map(|l| vec![[0x71; 64]; 1usize << (l.log_cols + l.blowup_bits)])
            .collect();
        let ctx = PublicProjectionContext {
            registry_sha512: [0x22; 64],
            request_sha512: [0x33; 64],
            source_slot: 7,
            output_row_offset: 0,
        };
        let limits = WireLimits::default();
        let receipt = anchor
            .prove_stage_b_committed_projection(
                &ctx,
                activations,
                &served_outputs,
                &diagonals_per_pos,
                &CpuReferenceGpuBackend,
                &packed_weights,
                &weight_tree,
                &columns.as_slice(),
                w_succ_salts,
                &wit_levels,
                &wit_source_ids,
                wit_base_salts,
                wit_succ_salts,
                force_wide23,
                &limits,
            )
            .unwrap();
        let verified = anchor
            .verify_stage_b_committed_projection(
                &ctx,
                activations,
                &receipt,
                &wit_levels,
                &wit_source_ids,
                &limits,
            )
            .unwrap();
        assert_eq!(verified.y_col_index, probe.committed_column_count());
        assert_eq!(verified.live_rows, activations.len() * r_pow2);
        assert_eq!(verified.padded_rows, probe.padded_rows);
        (anchor, ctx, receipt, wit_levels, wit_source_ids, probe)
    };

    // (a) Singleton n = 0 (rows=1, k=8, P=1 -> live_rows=1, padded_rows=1).
    run_tile(
        1,
        8,
        0,
        &[
            0x3f80, 0xbf80, 0x4000, 0x0000, 0x3f00, 0xc000, 0x3f80, 0x4040,
        ],
        &[vec![
            0x3f80, 0x4000, 0xbf80, 0x3f80, 0x4040, 0x0000, 0x3f00, 0xbf80,
        ]],
        false,
    );

    // (b) Ragged R=3, K=3, P=3 with THREE DISTINCT (e0, s_p) grids across positions!
    let w_ragged = [
        0x3f80u16, 0x4000, 0xbf80, // row 0: [1, 2, -1]
        0x4040, 0x0000, 0x3f00, // row 1: [3, 0, 0.5]
        0xc000, 0x3f80, 0x4080, // row 2: [-2, 1, 4]
    ];
    let acts_3grids = vec![
        vec![0x3f80, 0x3f80, 0x0000], // pos 0: grid e0 near 0
        vec![0x4600, 0x4580, 0x0000], // pos 1: large magnitudes (different e0)
        vec![0x3800, 0x3f80, 0x4500], // pos 2: wide dynamic range (different s_p AND e0!)
    ];
    // Narrow16 mode
    let (_, _, _, _, _, narrow_probe) = run_tile(3, 3, 1, &w_ragged, &acts_3grids, false);
    assert_eq!(narrow_probe.regime, CarryRegime::Narrow16);
    // Wide23 fixed-complete mode (data-independent carry depth!)
    let (_, _, _, _, _, wide_probe) = run_tile(3, 3, 1, &w_ragged, &acts_3grids, true);
    assert_eq!(wide_probe.regime, CarryRegime::Wide23);
    assert!(wide_probe.carry_depth >= narrow_probe.carry_depth);
}

#[test]
fn nc18_6_obrb_wire_header_zk_flag_and_bitflip_rejected() {
    let limits = WireLimits::default();

    // 1. Minimal synthetic OBRB v1 header & decode checks (run under BOTH default & verifier-only!).
    let make_obrb = |magic: [u8; 4], version: u16, reserved: [u8; 2], payload: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(&magic);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&reserved);
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
        out
    };
    let mut base_payload = vec![
        CarryRegime::Narrow16 as u8, // regime
        4,                           // carry_depth
        1,                           // u_limbs
        0,                           // flags
    ];
    base_payload.extend_from_slice(&2u32.to_le_bytes()); // live_rows
    base_payload.extend_from_slice(&4u32.to_le_bytes()); // k_width
    base_payload.extend_from_slice(&[0u8; 64 * 3]); // wit_root, mu_stack_root, pushforward_root
    base_payload.extend_from_slice(&[0u8; F::WIRE_BYTES]); // v_w
    base_payload.extend_from_slice(&0u32.to_le_bytes()); // mu_16 len
    base_payload.extend_from_slice(&0u32.to_le_bytes()); // mu_14 len
    base_payload.extend_from_slice(&0u32.to_le_bytes()); // pf_len = 0 (invalid!)

    // Wrong magic (OBRS passed to decode_obrb_v1).
    assert!(decode_obrb_v1(&make_obrb(*b"OBRS", 1, [0, 0], &base_payload), &limits).is_err());
    // Wrong version.
    assert!(decode_obrb_v1(&make_obrb(*b"OBRB", 2, [0, 0], &base_payload), &limits).is_err());
    // Non-zero reserved byte in 16-byte header.
    assert!(decode_obrb_v1(&make_obrb(*b"OBRB", 1, [0, 1], &base_payload), &limits).is_err());
    // Empty pushforward table (pf_len == 0) rejected.
    assert!(decode_obrb_v1(&make_obrb(*b"OBRB", 1, [0, 0], &base_payload), &limits).is_err());

    // ZK_TV0 flag -> ConfidentialProfileUnavailable.
    let mut zk_payload = base_payload.clone();
    zk_payload[3] = RegimeFlags::ZK_TV0;
    let err_zk = decode_obrb_v1(&make_obrb(*b"OBRB", 1, [0, 0], &zk_payload), &limits).unwrap_err();
    assert!(matches!(
        err_zk,
        OboroError::Verify(VerifyError::ConfidentialProfileUnavailable)
    ));

    // Unknown regime flag bit -> InvalidRegimeFlags.
    let mut bad_flag = base_payload.clone();
    bad_flag[3] = 0x80;
    let err_flag = decode_obrb_v1(&make_obrb(*b"OBRB", 1, [0, 0], &bad_flag), &limits).unwrap_err();
    assert!(matches!(
        err_flag,
        OboroError::Wire(WireError::InvalidRegimeFlags { flags: 0x80 })
    ));

    // u_limbs > (carry_depth - 1) / 2 rejected.
    let mut bad_u = base_payload.clone();
    bad_u[2] = 2; // carry_depth=4 -> max u_limbs=1
    assert!(decode_obrb_v1(&make_obrb(*b"OBRB", 1, [0, 0], &bad_u), &limits).is_err());

    // k_width == 0 and k_width > 16384 rejected.
    let mut bad_k0 = base_payload.clone();
    bad_k0[8..12].copy_from_slice(&0u32.to_le_bytes());
    assert!(decode_obrb_v1(&make_obrb(*b"OBRB", 1, [0, 0], &bad_k0), &limits).is_err());
    let mut bad_kbig = base_payload.clone();
    bad_kbig[8..12].copy_from_slice(&16_385u32.to_le_bytes());
    assert!(decode_obrb_v1(&make_obrb(*b"OBRB", 1, [0, 0], &bad_kbig), &limits).is_err());

    // Noncanonical Ext16M31 limb (M31_PRIME) in v_w rejected.
    let mut bad_vw = base_payload.clone();
    let vw_off = 4 + 8 + 64 * 3;
    bad_vw[vw_off..vw_off + 4].copy_from_slice(&M31_PRIME.to_le_bytes());
    assert!(decode_obrb_v1(&make_obrb(*b"OBRB", 1, [0, 0], &bad_vw), &limits).is_err());

    // 2. End-to-end OBRB v1 + OBPO v3 tamper & bit-flip checks under `proving`.
    #[cfg(feature = "proving")]
    {
        use oboro::core::sha512;
        use oboro::cuda::CpuReferenceGpuBackend;
        use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid};
        use oboro::pcs::{CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512};
        use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;
        use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};

        let w = [
            0x3f80u16, 0x4300, 0x4040, 0x4080, 0xbf80, 0x4000, 0xc300, 0x0000,
        ];
        let weight_grid = Bf16DigitGrid::from_words(&w).unwrap();
        let packed_rows = [[1i8, 0, 3, 4, -1, 2, 0, 0], [0, 1, 0, 0, 0, 0, -1, 0]];
        let packed_weights: Vec<i8> = packed_rows.iter().flatten().copied().collect();
        let fft = CircleFftPlan::new(5).unwrap();
        let mut columns = vec![vec![M31::ZERO; 2]; 32];
        let mut evals = vec![M31::ZERO; 32];
        for (r, row) in packed_rows.iter().enumerate() {
            let row_m31: Vec<M31> = row.iter().map(|&v| M31::from_i64(i64::from(v))).collect();
            fft.forward_eval_m31(&row_m31, &mut evals).unwrap();
            for (col, &ev) in columns.iter_mut().zip(&evals) {
                col[r] = ev;
            }
        }
        let weight_tree = SaltedMerkleTree512::build(61, &columns, vec![[0x61; 64]; 32]).unwrap();
        let levels = vec![
            LigeritoLevelSpec {
                level: 0,
                log_rows: 1,
                log_cols: 3,
                blowup_bits: 2,
                cap_depth: 2,
                q_queries: 920,
            },
            LigeritoLevelSpec {
                level: 1,
                log_rows: 1,
                log_cols: 2,
                blowup_bits: 2,
                cap_depth: 2,
                q_queries: 920,
            },
        ];
        let raw_bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let anchor = Bf16ProjectionAnchor {
            root: weight_tree.root(),
            raw_sha512: sha512(&raw_bytes),
            weight_grid,
            rows: 2,
            k: 4,
            low_output_bits: 1,
            levels: levels.clone(),
            source_ids: vec![61, 62],
        };
        let acts = vec![
            vec![0x3f80u16, 0x4000, 0x0000, 0x3f80],
            vec![0xbf80, 0x3f80, 0x3f00, 0x4000],
        ];
        let mut served = Vec::new();
        let mut diags = Vec::new();
        let mut flat_w = Vec::new();
        let mut flat_d = Vec::new();
        let mut flat_e0 = Vec::new();
        for x in &acts {
            let xg = Bf16DigitGrid::from_words(x).unwrap();
            let width = weight_grid.len() + xg.len() - 1;
            let e0 = weight_grid.exponent() + xg.exponent();
            let y = vec![
                bf16_dot(&w[0..4], x).unwrap().bits,
                bf16_dot(&w[4..8], x).unwrap().bits,
            ];
            let mut pos_d = vec![0i32; 2 * width];
            let mut wd = vec![0i8; weight_grid.len()];
            let mut xd = vec![0i8; xg.len()];
            for o in 0..2 {
                for j in 0..4 {
                    weight_grid.digits(w[o * 4 + j], &mut wd).unwrap();
                    xg.digits(x[j], &mut xd).unwrap();
                    for a in 0..wd.len() {
                        for b in 0..xd.len() {
                            pos_d[o * width + a + b] += i32::from(wd[a]) * i32::from(xd[b]);
                        }
                    }
                }
                flat_d.push(pos_d[o * width..(o + 1) * width].to_vec());
                flat_e0.push(e0);
            }
            flat_w.extend_from_slice(&y);
            served.push(y);
            diags.push(pos_d);
        }
        let probe = build_carry_collapse_witness(&flat_d, &flat_e0, 4, &flat_w, false).unwrap();
        let (wit_levels, wit_source_ids) = default_witness_pcs_schedule(
            probe.committed_column_count() + 1,
            probe.padded_rows,
            700,
        );
        let ctx = PublicProjectionContext {
            registry_sha512: [0x11; 64],
            request_sha512: [0x22; 64],
            source_slot: 3,
            output_row_offset: 0,
        };
        let receipt = anchor
            .prove_stage_b_committed_projection(
                &ctx,
                &acts,
                &served,
                &diags,
                &CpuReferenceGpuBackend,
                &packed_weights,
                &weight_tree,
                &columns.as_slice(),
                vec![vec![[0x81; 64]; 16]],
                &wit_levels,
                &wit_source_ids,
                vec![[0x82; 64]; 1usize << (wit_levels[0].log_cols + wit_levels[0].blowup_bits)],
                wit_levels[1..]
                    .iter()
                    .map(|l| vec![[0x83; 64]; 1usize << (l.log_cols + l.blowup_bits)])
                    .collect(),
                false,
                &limits,
            )
            .unwrap();
        anchor
            .verify_stage_b_committed_projection(
                &ctx,
                &acts,
                &receipt,
                &wit_levels,
                &wit_source_ids,
                &limits,
            )
            .unwrap();

        // Bit-flips across OBRB v1 (pushforward_root, pushforwards, GKR, compact witness PCS).
        for pos in [
            16 + 12 + 64 * 2,
            16 + 12 + 64 * 3 + 10,
            receipt.obrb.len() / 2,
            receipt.obrb.len() - 1,
        ] {
            let mut bad = receipt.clone();
            bad.obrb[pos] ^= 0x01;
            assert!(anchor
                .verify_stage_b_committed_projection(
                    &ctx,
                    &acts,
                    &bad,
                    &wit_levels,
                    &wit_source_ids,
                    &limits,
                )
                .is_err());
        }

        // Trailing byte appended to OBRB rejected.
        let mut trailing = receipt.clone();
        trailing.obrb.push(0x00);
        assert!(anchor
            .verify_stage_b_committed_projection(
                &ctx,
                &acts,
                &trailing,
                &wit_levels,
                &wit_source_ids,
                &limits,
            )
            .is_err());

        // Bit-flips across compact OBPO v3 rejected.
        for pos in [16 + 8, receipt.obpo.len() / 2, receipt.obpo.len() - 1] {
            let mut bad = receipt.clone();
            bad.obpo[pos] ^= 0x01;
            assert!(anchor
                .verify_stage_b_committed_projection(
                    &ctx,
                    &acts,
                    &bad,
                    &wit_levels,
                    &wit_source_ids,
                    &limits,
                )
                .is_err());
        }

        // Context swap rejected.
        let bad_ctx = PublicProjectionContext {
            source_slot: ctx.source_slot + 1,
            ..ctx
        };
        assert!(anchor
            .verify_stage_b_committed_projection(
                &bad_ctx,
                &acts,
                &receipt,
                &wit_levels,
                &wit_source_ids,
                &limits,
            )
            .is_err());
    }
}
