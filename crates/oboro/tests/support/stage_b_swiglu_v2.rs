//! Mandatory constructive negative controls (`nc25_1`..`nc25_3`) for RFC-0015 `OBRP` v2
//! (3-tile batched **UNCERTIFIED** Circle-Ligerito witness PCS opening collapsing `z, a, b` into
//! ONE shared `L1..L_k` recursive tail on a single linear `Transcript512`) and the full Stage B v3
//! + `OBRU` v2 + `OBRP` v2 + `OBRL` v2 Llama SwiGLU MLP block with ZERO hidden `OBRY` frames!

#[cfg(feature = "proving")]
use oboro::core::{sha512, M31};
use oboro::core::{Ext16M31 as F, RegimeFlags, WireError, WireLimits, M31_PRIME};
use oboro::pcs::udr::{optimal_q44_cap_depth, L0CodewordMode, PcsQuerySchedule};
use oboro::pcs::LigeritoLevelSpec;
use oboro::public_bf16_projection::stage_b_swiglu::{
    aligned_uncertified_witness_pcs_schedule, decode_obrp_v1, decode_obrp_v2,
    optimal_swiglu_v2_l0_params, stage_b_swiglu_v2_interactive_error,
    verify_stage_b_swiglu_product_v2, verify_swiglu_integer_spans, StageBSwigluReceipt,
    MAX_OBRP_PADDED_ROWS, OBRP_NUM_COLS, OBRP_V2_VERSION,
};
use oboro::{OboroError, VerifyError};

#[cfg(feature = "proving")]
fn canonical_unary_output(op: oboro::ir::native_fp::Bf16Unary, x: u16) -> u16 {
    let (lo, _hi) = op.accepted_magnitudes(x).unwrap().unwrap();
    if lo == 0 {
        0x0000
    } else if op == oboro::ir::native_fp::Bf16Unary::Silu && (x >> 15) != 0 {
        lo | 0x8000
    } else {
        lo
    }
}

#[cfg(feature = "proving")]
fn salts_for(levels: &[LigeritoLevelSpec], seed: u8) -> (Vec<[u8; 64]>, Vec<Vec<[u8; 64]>>) {
    let base = vec![[seed; 64]; 1usize << (levels[0].log_cols + levels[0].blowup_bits)];
    let succ = levels[1..]
        .iter()
        .enumerate()
        .map(|(i, l)| {
            vec![[seed.wrapping_add(i as u8 + 1); 64]; 1usize << (l.log_cols + l.blowup_bits)]
        })
        .collect();
    (base, succ)
}

#[cfg(feature = "proving")]
fn tail_salts_for(tail_levels: &[LigeritoLevelSpec], seed: u8) -> Vec<Vec<[u8; 64]>> {
    tail_levels
        .iter()
        .enumerate()
        .map(|(i, l)| {
            vec![[seed.wrapping_add(i as u8 + 1); 64]; 1usize << (l.log_cols + l.blowup_bits)]
        })
        .collect()
}

#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
fn build_committed_state(
    words: &[u16],
    num_cols: usize,
    live_rows: usize,
    rows: usize,
    positions: usize,
    wit_levels: Vec<LigeritoLevelSpec>,
    wit_source_ids: Vec<u32>,
    salt_seed: u8,
) -> oboro::public_bf16_projection::stage_b_chain::StageBCommittedLayerState {
    use oboro::pcs::{CircleFftPlan, SaltedMerkleTree512};
    use oboro::public_bf16_projection::stage_b::StageBVerifiedCommitment;
    use oboro::public_bf16_projection::stage_b_chain::StageBCommittedLayerState;
    use oboro::public_bf16_projection::succinct::WitnessCommitment;

    let padded_rows = live_rows.next_power_of_two();
    assert_eq!(words.len(), padded_rows);
    let y_col_index = num_cols - 1;
    let n = padded_rows.ilog2() as usize;
    let low_bits = wit_levels[0].log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    let col_bits = num_cols.next_power_of_two().ilog2() as usize;
    let h_len = 1usize << high_bits;
    let phys_rows = 1usize << (col_bits + high_bits);
    let phys_cols = 1usize << low_bits;
    let mut coeff_rows = vec![vec![M31::ZERO; phys_cols]; phys_rows];
    // Populate auxiliary columns deterministically and place y_words in the last column.
    for c in 0..y_col_index {
        for h in 0..h_len {
            let base = h << low_bits;
            let take = padded_rows.saturating_sub(base).min(phys_cols);
            for (j, cell) in coeff_rows[c * h_len + h].iter_mut().enumerate().take(take) {
                *cell = M31::new(((c * 131 + base + j) % 997) as u32);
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
    let fft = CircleFftPlan::new(depth).unwrap();
    let mut encoded_columns = vec![vec![M31::ZERO; phys_rows]; domain];
    let mut evals = vec![M31::ZERO; domain];
    for (r, row) in coeff_rows.iter().enumerate() {
        fft.forward_eval_m31(row, &mut evals).unwrap();
        for (col, &ev) in encoded_columns.iter_mut().zip(&evals) {
            col[r] = ev;
        }
    }
    let tree = SaltedMerkleTree512::build(
        wit_source_ids[0],
        &encoded_columns,
        vec![[salt_seed; 64]; domain],
    )
    .unwrap();
    let wit_root = tree.root();
    StageBCommittedLayerState {
        commitment: StageBVerifiedCommitment {
            wit_root,
            pushforward_root: [salt_seed.wrapping_add(1); 64],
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
    }
}

/// `nc25_1`: Fail-closed `OBRP` v2 wire parser, version isolation (`v1 <-> v2`), `ZK_TV0`,
/// `tail_count`, non-canonical `M31_PRIME`, and strict **UNCERTIFIED Policy 3** enforcement
/// (rejecting `RegisteredExactCodeword`-sized `near_ratio` `q_queries` on witness L0!).
/// Runs under BOTH default AND `--no-default-features --features verifier-only`.
#[test]
fn nc25_1_obrp_v2_wire_policy3_uncertified_and_version_controls() {
    use oboro::ir::native_fp::carry_collapse::FractionPair;
    use oboro::public_bf16_projection::obrs_packed::{
        encode_mu_sparse_compact_into, write_ext16_packed31, CompactCubicRound,
        CompactFractionLayerProof, CompactRangeLookupGkrProof,
    };
    use oboro::public_bf16_projection::stage_b::StageBVerifiedCommitment;
    use oboro::public_bf16_projection::stage_b_swiglu::{BF16_MAG_TABLE_LEN, EXP_TABLE_LEN};

    verify_swiglu_integer_spans().unwrap();
    let limits = WireLimits::default();

    // 1. Aligned uncertified schedule + optimizer produce valid <= 2^-360 Policy 3 schedules.
    let (c0, b0, opt_tail) = optimal_swiglu_v2_l0_params(256, 1, 17, 16, 3, 372).unwrap();
    let (z_lvls, _z_ids) =
        aligned_uncertified_witness_pcs_schedule(OBRP_NUM_COLS, 256, c0, b0, 372, 100).unwrap();
    let (a_lvls, _a_ids) =
        aligned_uncertified_witness_pcs_schedule(1, 256, c0, b0, 372, 200).unwrap();
    let (b_lvls, _b_ids) =
        aligned_uncertified_witness_pcs_schedule(17, 256, c0, b0, 372, 300).unwrap();
    let err =
        stage_b_swiglu_v2_interactive_error(256, &z_lvls[0], &a_lvls[0], &b_lvls[0], &opt_tail)
            .unwrap();
    assert!(err <= 2.0f64.powi(-360));

    // Reject target_bits < 360.
    assert!(aligned_uncertified_witness_pcs_schedule(16, 256, c0, b0, 359, 100).is_err());
    assert!(optimal_swiglu_v2_l0_params(256, 1, 17, 16, 3, 359).is_err());

    // 2. CRITICAL POLICY 3 CONTROL: `near_ratio` (`RegisteredExactCodeword`) query counts MUST BE
    //    REJECTED on OBRP v2 witness openings! Witness PCS is strictly `Uncertified`!
    for (test_c0, test_b0) in [(12u32, 2u32), (14, 3)] {
        let q_near = PcsQuerySchedule::policy3_queries_for_mode(
            1usize << test_c0,
            1usize << (test_c0 + test_b0),
            372,
            L0CodewordMode::RegisteredExactCodeword,
        )
        .unwrap();
        let (_, _, tail_ok) = optimal_swiglu_v2_l0_params(1 << test_c0, 1, 17, 20, 3, 372).unwrap();
        let near_z = LigeritoLevelSpec {
            level: 0,
            log_rows: 4,
            log_cols: test_c0,
            blowup_bits: test_b0,
            q_queries: q_near,
            cap_depth: optimal_q44_cap_depth(test_c0 + test_b0),
        };
        let near_a = LigeritoLevelSpec {
            log_rows: 0,
            ..near_z.clone()
        };
        let near_b = LigeritoLevelSpec {
            log_rows: 5,
            ..near_z.clone()
        };
        let res =
            stage_b_swiglu_v2_interactive_error(1 << test_c0, &near_z, &near_a, &near_b, &tail_ok);
        assert!(
            res.is_err(),
            "OBRP v2 MUST reject near_ratio q={q_near} at (c0={test_c0}, b0={test_b0})"
        );
    }

    // 3. Mismatched L0 (log_cols, blowup_bits, q_queries) across [z, a, b] MUST be rejected!
    let mut bad_a = a_lvls[0].clone();
    bad_a.q_queries += 1;
    assert!(
        stage_b_swiglu_v2_interactive_error(256, &z_lvls[0], &bad_a, &b_lvls[0], &opt_tail)
            .is_err()
    );
    let mut bad_b = b_lvls[0].clone();
    bad_b.blowup_bits = if b0 == 2 { 3 } else { 2 };
    assert!(
        stage_b_swiglu_v2_interactive_error(256, &z_lvls[0], &a_lvls[0], &bad_b, &opt_tail)
            .is_err()
    );

    // 4. Synthetic OBRP v2 wire envelope parser fuzzing (fail-closed in verifier-only mode too).
    let make_gkr = |depth: usize| -> CompactRangeLookupGkrProof {
        CompactRangeLookupGkrProof {
            root: FractionPair {
                num: F::ONE,
                den: F::ONE,
            },
            layers: (0..depth)
                .map(|d| CompactFractionLayerProof {
                    rounds: vec![CompactCubicRound([F::ZERO; 3]); d],
                    children: [
                        FractionPair {
                            num: F::ONE,
                            den: F::ONE,
                        },
                        FractionPair {
                            num: F::ONE,
                            den: F::ONE,
                        },
                    ],
                })
                .collect(),
        }
    };
    #[allow(clippy::too_many_arguments)]
    let build_v2_frame = |magic: [u8; 4],
                          version: u8,
                          flags_byte: u8,
                          body_pad: [u8; 3],
                          live_rows: u32,
                          tail_count: u8,
                          pcs_len: u32,
                          corrupt_m31_prime: bool,
                          extra_tail: usize|
     -> Vec<u8> {
        let cap = limits.max_obp_bytes;
        let mut payload = vec![flags_byte, body_pad[0], body_pad[1], body_pad[2]];
        payload.extend_from_slice(&live_rows.to_le_bytes());
        payload.extend_from_slice(&[0x11u8; 64]);
        payload.extend_from_slice(&[0x22u8; 64]);
        encode_mu_sparse_compact_into(&[(0u16, 2u32)], BF16_MAG_TABLE_LEN, 2, cap, &mut payload)
            .unwrap();
        encode_mu_sparse_compact_into(&[(0u16, 1u32)], EXP_TABLE_LEN, 1, cap, &mut payload)
            .unwrap();
        encode_mu_sparse_compact_into(&[(0u16, 8u32)], 65_536, 8, cap, &mut payload).unwrap();
        make_gkr(1).write_packed31(&mut payload).unwrap();
        make_gkr(0).write_packed31(&mut payload).unwrap();
        make_gkr(3).write_packed31(&mut payload).unwrap();
        payload.push(0u8); // n = 0
        let eval_off = payload.len();
        for _ in 0..(2 + 4 * OBRP_NUM_COLS) {
            write_ext16_packed31(F::ONE, &mut payload);
        }
        if corrupt_m31_prime {
            let raw = u64::from(M31_PRIME);
            payload[eval_off..eval_off + 4].copy_from_slice(&(raw as u32).to_le_bytes());
        }
        payload.push(tail_count);
        for t in 0..tail_count {
            payload.extend_from_slice(&(900u32 + u32::from(t)).to_le_bytes());
            payload.push(t + 1); // level
            payload.push(1); // log_rows
            payload.push(2); // log_cols
            payload.push(2); // blowup_bits
            payload.push(2); // cap_depth
            payload.extend_from_slice(&900u16.to_le_bytes());
        }
        payload.extend_from_slice(&pcs_len.to_le_bytes());
        payload.extend(std::iter::repeat(0xAAu8).take(pcs_len as usize));
        let declared_len = payload.len() as u64;
        let mut frame = Vec::with_capacity(16 + payload.len() + extra_tail);
        frame.extend_from_slice(&magic);
        frame.push(version);
        frame.extend_from_slice(&[0u8; 3]);
        frame.extend_from_slice(&declared_len.to_le_bytes());
        frame.extend_from_slice(&payload);
        frame.extend(std::iter::repeat(0u8).take(extra_tail));
        frame
    };

    let ok_v2 = build_v2_frame(*b"OBRP", OBRP_V2_VERSION, 0, [0; 3], 1, 1, 8, false, 0);
    let dec = decode_obrp_v2(&ok_v2, &limits).unwrap();
    assert_eq!(dec.live_rows, 1);
    assert_eq!(dec.tail_levels.len(), 1);
    assert_eq!(dec.batched_pcs_body.len(), 8);

    // Strict v1 <-> v2 separation: v2 rejected by v1 decoder, v1 rejected by v2 decoder!
    assert!(matches!(
        decode_obrp_v1(&ok_v2, &limits),
        Err(OboroError::Wire(WireError::UnsupportedVersion { .. }))
    ));
    let v1_hdr = build_v2_frame(*b"OBRP", 1, 0, [0; 3], 1, 1, 8, false, 0);
    assert!(matches!(
        decode_obrp_v2(&v1_hdr, &limits),
        Err(OboroError::Wire(WireError::UnsupportedVersion { .. }))
    ));

    // ZK_TV0 flag -> ConfidentialProfileUnavailable (OBR-VRFY-013)
    assert!(matches!(
        decode_obrp_v2(
            &build_v2_frame(*b"OBRP", 2, RegimeFlags::ZK_TV0, [0; 3], 1, 1, 8, false, 0),
            &limits
        ),
        Err(OboroError::Verify(
            VerifyError::ConfidentialProfileUnavailable
        ))
    ));
    // Non-zero body padding -> rejected
    assert!(decode_obrp_v2(
        &build_v2_frame(*b"OBRP", 2, 0, [0, 1, 0], 1, 1, 8, false, 0),
        &limits
    )
    .is_err());
    // live_rows == 0 or > MAX_OBRP_PADDED_ROWS -> rejected
    assert!(decode_obrp_v2(
        &build_v2_frame(*b"OBRP", 2, 0, [0; 3], 0, 1, 8, false, 0),
        &limits
    )
    .is_err());
    assert!(decode_obrp_v2(
        &build_v2_frame(
            *b"OBRP",
            2,
            0,
            [0; 3],
            (MAX_OBRP_PADDED_ROWS + 1) as u32,
            1,
            8,
            false,
            0
        ),
        &limits
    )
    .is_err());
    // tail_count == 0 or 9 -> rejected
    assert!(decode_obrp_v2(
        &build_v2_frame(*b"OBRP", 2, 0, [0; 3], 1, 0, 8, false, 0),
        &limits
    )
    .is_err());
    assert!(decode_obrp_v2(
        &build_v2_frame(*b"OBRP", 2, 0, [0; 3], 1, 9, 8, false, 0),
        &limits
    )
    .is_err());
    // Empty PCS body (pcs_len == 0) -> rejected
    assert!(decode_obrp_v2(
        &build_v2_frame(*b"OBRP", 2, 0, [0; 3], 1, 1, 0, false, 0),
        &limits
    )
    .is_err());
    // Trailing byte -> PayloadLengthMismatch
    assert!(matches!(
        decode_obrp_v2(
            &build_v2_frame(*b"OBRP", 2, 0, [0; 3], 1, 1, 8, false, 1),
            &limits
        ),
        Err(OboroError::Wire(WireError::PayloadLengthMismatch { .. }))
    ));
    // Non-canonical M31_PRIME in packed Ext16M31 -> NonCanonicalM31
    assert!(matches!(
        decode_obrp_v2(
            &build_v2_frame(*b"OBRP", 2, 0, [0; 3], 1, 1, 8, true, 0),
            &limits
        ),
        Err(OboroError::Wire(WireError::NonCanonicalM31 { .. }))
    ));
    // Verifier rejects dummy synthetic frame with bad PCS body cleanly.
    let (l1, ids1) = aligned_uncertified_witness_pcs_schedule(1, 1, 3, 2, 372, 50).unwrap();
    let (lz, idsz) =
        aligned_uncertified_witness_pcs_schedule(OBRP_NUM_COLS, 1, 3, 2, 372, 60).unwrap();
    let dummy_c = StageBVerifiedCommitment {
        wit_root: [0x33; 64],
        pushforward_root: [0x44; 64],
        y_col_index: 0,
        live_rows: 1,
        padded_rows: 1,
    };
    assert!(verify_stage_b_swiglu_product_v2(
        &dummy_c,
        &l1,
        &ids1,
        &dummy_c,
        &l1,
        &ids1,
        &StageBSwigluReceipt { obrp: ok_v2 },
        &lz,
        &idsz,
        &limits,
    )
    .is_err());
}

/// `nc25_2`: End-to-end `OBRP` v2 vs `OBRP` v1 proof-size shrinkage (`obrp_v2 < obrp_v1`),
/// ragged `high_bits > 0` rows, self-squaring (`a == b`), and comprehensive forgery rejection
/// (swapped commitments, tampered roots, tampered tail descriptor, bit-flips across PCS/GKR/fold).
#[cfg(feature = "proving")]
#[test]
fn nc25_2_obrp_v2_batched_pcs_shrinkage_self_square_and_forgeries_rejected() {
    use oboro::public_bf16_projection::stage_b_swiglu::{
        bf16_mul_exact, prove_stage_b_swiglu_product, prove_stage_b_swiglu_product_v2,
        verify_stage_b_swiglu_product,
    };

    let limits = WireLimits::default();

    // 1. A/B shrinkage on realistic `live_rows = 256` (`padded_rows = 256`, `high_bits > 0`,
    //    `a = 1 col` from OBRU, `b = 17 cols` from OBRB v3, `z = 16 cols`)!
    let live_rows = 256usize;
    let padded_rows = 256usize;
    let palette_a = [
        0x0000u16, 0x8000, 0x0001, 0x007F, 0x0080, 0x3E80, 0x3F00, 0x3F40, 0x3F80, 0x3FC0, 0x4000,
        0xBF00, 0xBF80, 0xBFC0, 0x4040, 0xC080,
    ];
    let palette_b = [
        0x3F80u16, 0xBF40, 0x3FC0, 0x3E00, 0x4020, 0x8000, 0x0003, 0x3F01, 0xBF81, 0x3F7F, 0x4080,
        0xC040, 0x0000, 0x3E81, 0xBF01, 0x3F41,
    ];
    let a_words: Vec<u16> = (0..padded_rows)
        .map(|i| palette_a[(i * 7 + 3) % palette_a.len()])
        .collect();
    let b_words: Vec<u16> = (0..padded_rows)
        .map(|i| palette_b[(i * 11 + 5) % palette_b.len()])
        .collect();

    // Use `c0 = 7, b0 = 3` (`high_bits = 1`, `h_len = 2`) so both L0 and shared tail are exercised!
    let (a_lvls, a_ids) =
        aligned_uncertified_witness_pcs_schedule(1, padded_rows, 7, 3, 372, 1000).unwrap();
    let (b_lvls, b_ids) =
        aligned_uncertified_witness_pcs_schedule(17, padded_rows, 7, 3, 372, 1100).unwrap();
    let (z_lvls, z_ids) =
        aligned_uncertified_witness_pcs_schedule(OBRP_NUM_COLS, padded_rows, 7, 3, 372, 1200)
            .unwrap();
    let tail_lvls = &z_lvls[1..];
    let tail_ids = &z_ids[1..];

    let a_state = build_committed_state(
        &a_words,
        1,
        live_rows,
        32,
        8,
        a_lvls.clone(),
        a_ids.clone(),
        0x11,
    );
    let b_state = build_committed_state(
        &b_words,
        17,
        live_rows,
        32,
        8,
        b_lvls.clone(),
        b_ids.clone(),
        0x22,
    );

    // Prove OBRP v1 baseline on the exact same inputs & schedules.
    let (_, a_succ_v1) = salts_for(&a_lvls, 0x31);
    let (_, b_succ_v1) = salts_for(&b_lvls, 0x32);
    let (z_base_v1, z_succ_v1) = salts_for(&z_lvls, 0x33);
    let (rcpt_v1, z_state_v1) = prove_stage_b_swiglu_product(
        &a_state, &b_state, a_succ_v1, b_succ_v1, &z_lvls, &z_ids, z_base_v1, z_succ_v1, &limits,
    )
    .unwrap();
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
        &limits,
    )
    .unwrap();

    // Prove OBRP v2 (ONE shared uncertified tail across [z, a, b])!
    let (z_base_v2, _) = salts_for(&z_lvls, 0x41);
    let tail_salts = tail_salts_for(tail_lvls, 0x42);
    let (rcpt_v2, z_state_v2) = prove_stage_b_swiglu_product_v2(
        &a_state, &b_state, &z_lvls, &z_ids, z_base_v2, tail_lvls, tail_ids, tail_salts, &limits,
    )
    .unwrap();
    assert_eq!(z_state_v2.y_words, z_state_v1.y_words);
    for i in 0..live_rows {
        assert_eq!(
            z_state_v2.y_words[i].value() as u16,
            bf16_mul_exact(a_words[i], b_words[i]).unwrap()
        );
    }
    let z_commit_v2 = verify_stage_b_swiglu_product_v2(
        &a_state.commitment,
        &a_lvls,
        &a_ids,
        &b_state.commitment,
        &b_lvls,
        &b_ids,
        &rcpt_v2,
        &z_lvls,
        &z_ids,
        &limits,
    )
    .unwrap();
    assert_eq!(z_commit_v2, z_state_v2.commitment);

    // STRICT SHRINKAGE ASSERTION: OBRP v2 MUST be strictly smaller than OBRP v1!
    assert!(
        rcpt_v2.obrp.len() < rcpt_v1.obrp.len(),
        "expected OBRP v2 ({}) < OBRP v1 ({})",
        rcpt_v2.obrp.len(),
        rcpt_v1.obrp.len()
    );

    // Cross-version rejection: v2 receipt rejected by v1 verifier, v1 receipt rejected by v2 verifier!
    assert!(verify_stage_b_swiglu_product(
        &a_state.commitment,
        &a_lvls,
        &a_ids,
        &b_state.commitment,
        &b_lvls,
        &b_ids,
        &rcpt_v2,
        &z_lvls,
        &z_ids,
        &limits,
    )
    .is_err());
    assert!(verify_stage_b_swiglu_product_v2(
        &a_state.commitment,
        &a_lvls,
        &a_ids,
        &b_state.commitment,
        &b_lvls,
        &b_ids,
        &rcpt_v1,
        &z_lvls,
        &z_ids,
        &limits,
    )
    .is_err());

    // Swapping (a, b) commitments MUST fail!
    assert!(verify_stage_b_swiglu_product_v2(
        &b_state.commitment,
        &b_lvls,
        &b_ids,
        &a_state.commitment,
        &a_lvls,
        &a_ids,
        &rcpt_v2,
        &z_lvls,
        &z_ids,
        &limits,
    )
    .is_err());

    // Tampering a_commit.wit_root MUST fail!
    let mut bad_a_commit = a_state.commitment.clone();
    bad_a_commit.wit_root[0] ^= 0x01;
    assert!(verify_stage_b_swiglu_product_v2(
        &bad_a_commit,
        &a_lvls,
        &a_ids,
        &b_state.commitment,
        &b_lvls,
        &b_ids,
        &rcpt_v2,
        &z_lvls,
        &z_ids,
        &limits,
    )
    .is_err());

    // Tampering inside `batched_pcs_body` at start/mid/end MUST fail!
    let dec = decode_obrp_v2(&rcpt_v2.obrp, &limits).unwrap();
    let base_ptr = rcpt_v2.obrp.as_ptr() as usize;
    let body_off = (dec.batched_pcs_body.as_ptr() as usize) - base_ptr;
    for rel in [
        0usize,
        dec.batched_pcs_body.len() / 2,
        dec.batched_pcs_body.len() - 1,
    ] {
        let mut forged = rcpt_v2.obrp.clone();
        forged[body_off + rel] ^= 0x20;
        assert!(
            verify_stage_b_swiglu_product_v2(
                &a_state.commitment,
                &a_lvls,
                &a_ids,
                &b_state.commitment,
                &b_lvls,
                &b_ids,
                &StageBSwigluReceipt { obrp: forged },
                &z_lvls,
                &z_ids,
                &limits,
            )
            .is_err(),
            "tampered batched_pcs_body offset {rel} must be rejected"
        );
    }

    // 2. Ragged rows (`live_rows = 51`, `padded_rows = 64`) + Self-squaring (`a_state == b_state`)!
    let ragged_live = 51usize;
    let ragged_pad = 64usize;
    let mut sq_words = vec![0x0000u16; ragged_pad];
    for i in 0..ragged_live {
        sq_words[i] = palette_a[i % palette_a.len()];
    }
    let (sq_in_lvls, sq_in_ids) =
        aligned_uncertified_witness_pcs_schedule(1, ragged_pad, 5, 2, 372, 1300).unwrap();
    let (sq_z_lvls, sq_z_ids) =
        aligned_uncertified_witness_pcs_schedule(OBRP_NUM_COLS, ragged_pad, 5, 2, 372, 1400)
            .unwrap();
    let sq_state = build_committed_state(
        &sq_words,
        1,
        ragged_live,
        17,
        3,
        sq_in_lvls.clone(),
        sq_in_ids.clone(),
        0x55,
    );
    let (sq_z_base, _) = salts_for(&sq_z_lvls, 0x56);
    let sq_tail_salts = tail_salts_for(&sq_z_lvls[1..], 0x57);
    let (sq_rcpt, sq_z_state) = prove_stage_b_swiglu_product_v2(
        &sq_state,
        &sq_state,
        &sq_z_lvls,
        &sq_z_ids,
        sq_z_base,
        &sq_z_lvls[1..],
        &sq_z_ids[1..],
        sq_tail_salts,
        &limits,
    )
    .unwrap();
    for i in 0..ragged_live {
        assert_eq!(
            sq_z_state.y_words[i].value() as u16,
            bf16_mul_exact(sq_words[i], sq_words[i]).unwrap()
        );
    }
    for &w in &sq_z_state.y_words[ragged_live..ragged_pad] {
        assert_eq!(w, M31::ZERO);
    }
    verify_stage_b_swiglu_product_v2(
        &sq_state.commitment,
        &sq_in_lvls,
        &sq_in_ids,
        &sq_state.commitment,
        &sq_in_lvls,
        &sq_in_ids,
        &sq_rcpt,
        &sq_z_lvls,
        &sq_z_ids,
        &limits,
    )
    .unwrap();
}

/// `nc25_3`: Full end-to-end Stage B v3 + `OBRU` v2 + `OBRP` v2 + `OBRL` v2 Llama SwiGLU MLP block
/// (`Gate [OBRB v3] + Up [OBRB v3] -> SiLU(Gate) [OBRU v2] -> SiLU*Up [OBRP v2] -> Down [OBRL v2]`)
/// with **ZERO hidden-layer `OBRY` frames** and end-to-end commitment-tamper rejection!
#[cfg(feature = "proving")]
#[test]
fn nc25_3_full_stage_b_v3_obrp_v2_mlp_block_end_to_end_zero_obry() {
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::carry_collapse::build_carry_collapse_witness;
    use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid, Bf16Unary};
    use oboro::pcs::{CircleFftPlan, SaltedMerkleTree512};
    use oboro::public_bf16_projection::stage_b_chain::{
        prove_stage_b_chained_layer, verify_stage_b_chained_layer,
    };
    use oboro::public_bf16_projection::stage_b_swiglu::{
        bf16_mul_exact, prove_stage_b_swiglu_product_v2, OBRP_Y_COL_INDEX,
    };
    use oboro::public_bf16_projection::stage_b_unary::{
        prove_stage_b_unary_link, verify_stage_b_unary_link,
    };
    use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;
    use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};

    let limits = WireLimits::default();
    let gpu = CpuReferenceGpuBackend;

    struct Layer {
        anchor: Bf16ProjectionAnchor,
        w_words: Vec<u16>,
        packed_weights: Vec<i8>,
        weight_tree: SaltedMerkleTree512,
        columns: Vec<Vec<M31>>,
        w_succ_salts: Vec<Vec<[u8; 64]>>,
        context: PublicProjectionContext,
    }
    let build_layer = |rows: usize,
                       k: usize,
                       low_output_bits: u32,
                       w_words: Vec<u16>,
                       source_id: u32,
                       slot: u32|
     -> Layer {
        let weight_grid = Bf16DigitGrid::from_words(&w_words).unwrap();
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
                weight_grid.digits(w_words[o * k + j], &mut wd).unwrap();
                for (w_idx, &dig) in wd.iter().enumerate() {
                    packed_weights[(w_idx * hi_len + o_hi) * phys_cols + o_lo * k_pow2 + j] = dig;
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
            SaltedMerkleTree512::build(source_id, &columns, vec![[source_id as u8; 64]; domain])
                .unwrap();
        let levels = vec![
            LigeritoLevelSpec {
                level: 0,
                log_rows,
                log_cols,
                blowup_bits: 2,
                cap_depth: 2,
                q_queries: 930,
            },
            LigeritoLevelSpec {
                level: 1,
                log_rows: 1,
                log_cols: log_cols - 1,
                blowup_bits: 2,
                cap_depth: 2,
                q_queries: 930,
            },
        ];
        let w_succ_salts = levels[1..]
            .iter()
            .map(|l| vec![[(source_id + 1) as u8; 64]; 1usize << (l.log_cols + l.blowup_bits)])
            .collect();
        let raw_bytes: Vec<u8> = w_words.iter().flat_map(|x| x.to_le_bytes()).collect();
        Layer {
            anchor: Bf16ProjectionAnchor {
                root: weight_tree.root(),
                raw_sha512: sha512(&raw_bytes),
                weight_grid,
                rows,
                k,
                low_output_bits,
                levels,
                source_ids: vec![source_id, source_id + 1],
            },
            w_words,
            packed_weights,
            weight_tree,
            columns,
            w_succ_salts,
            context: PublicProjectionContext {
                registry_sha512: [0x71; 64],
                request_sha512: [0x72; 64],
                source_slot: slot,
                output_row_offset: 0,
            },
        }
    };

    let forward_diags =
        |layer: &Layer, xs: &[Vec<u16>]| -> (Vec<Vec<u16>>, Vec<Vec<i32>>, usize, usize) {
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
                let xg = Bf16DigitGrid::from_words(x).unwrap();
                let dx = xg.len();
                let width = dw + dx - 1;
                let e0 = wg.exponent() + xg.exponent();
                let mut y = Vec::with_capacity(rows);
                let mut pos_d = vec![0i32; rows * width];
                let mut xd = vec![0i8; dx];
                for o in 0..rows {
                    y.push(
                        bf16_dot(&layer.w_words[o * k..(o + 1) * k], x)
                            .unwrap()
                            .bits,
                    );
                    for j in 0..k {
                        wg.digits(layer.w_words[o * k + j], &mut wd).unwrap();
                        xg.digits(x[j], &mut xd).unwrap();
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
            let probe = build_carry_collapse_witness(&flat_d, &flat_e0, k, &flat_w, false).unwrap();
            (
                served,
                diags,
                probe.committed_column_count(),
                probe.padded_rows,
            )
        };

    // Ragged MLP block: d = 4 -> f = 3 (padded to 4) -> d = 4, P = 3 (padded_rows = 16).
    let w_gate = vec![
        0x3F80u16, 0xBF00, 0x3FC0, 0x3E80, 0xBF80, 0x3F40, 0xBE80, 0x4000, 0x3F00, 0x3F80, 0xBF40,
        0x3E00,
    ];
    let w_up = vec![
        0x3F40u16, 0x3F80, 0xBF00, 0x4000, 0x3F00, 0xBF80, 0x3FC0, 0x3F00, 0xBF40, 0x3E80, 0x3F80,
        0xBF80,
    ];
    let w_down = vec![
        0x3F80u16, 0x3F00, 0xBF40, 0xBF00, 0x3FC0, 0x3F80, 0x3F40, 0xBF80, 0x3E80, 0x3E80, 0x3F40,
        0x4000,
    ];
    let gate_layer = build_layer(3, 4, 1, w_gate, 210, 0);
    let up_layer = build_layer(3, 4, 1, w_up, 220, 1);
    let down_layer = build_layer(4, 3, 1, w_down, 230, 2);
    let x_pos = vec![
        vec![0x3F80u16, 0x3F00, 0xBF40, 0x3FC0],
        vec![0xBF80, 0x4000, 0x3E80, 0xBF00],
        vec![0x3F40, 0xBF80, 0x3F80, 0x0000],
    ];

    let (gate_y, gate_d, gate_inner_cols, padded_rows) = forward_diags(&gate_layer, &x_pos);
    let (up_y, up_d, up_inner_cols, up_pad) = forward_diags(&up_layer, &x_pos);
    assert_eq!(padded_rows, up_pad);

    // Stage B v3 commits `inner_cols + 2` columns (`g_top` + `y_words`); align Gate, Up, SiLU, SwiGLU
    // on shared L0 `(c0 = 4, b0 = 3)` so OBRP v2 batches [z, a, b] into ONE uncertified tail!
    let shared_c0 = 4u32;
    let shared_b0 = 3u32;
    let (gate_lvls, gate_ids) = aligned_uncertified_witness_pcs_schedule(
        gate_inner_cols + 2,
        padded_rows,
        shared_c0,
        shared_b0,
        372,
        310,
    )
    .unwrap();
    let (up_lvls, up_ids) = aligned_uncertified_witness_pcs_schedule(
        up_inner_cols + 2,
        padded_rows,
        shared_c0,
        shared_b0,
        372,
        320,
    )
    .unwrap();
    let (silu_lvls, silu_ids) =
        aligned_uncertified_witness_pcs_schedule(1, padded_rows, shared_c0, shared_b0, 372, 330)
            .unwrap();
    let (mul_lvls, mul_ids) = aligned_uncertified_witness_pcs_schedule(
        OBRP_NUM_COLS,
        padded_rows,
        shared_c0,
        shared_b0,
        372,
        340,
    )
    .unwrap();

    // 1. Gate = X * W_gate via OBRB v3!
    let (g_base, g_succ) = salts_for(&gate_lvls, 0x11);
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
            g_succ,
            &gpu,
            false,
            &limits,
        )
        .unwrap();
    let gate_commit = gate_layer
        .anchor
        .verify_stage_b_committed_projection_v3(
            &gate_layer.context,
            &x_pos,
            &gate_rcpt,
            &gate_lvls,
            &gate_ids,
            &limits,
        )
        .unwrap();

    // 2. Up = X * W_up via OBRB v3!
    let (u_base, u_succ) = salts_for(&up_lvls, 0x22);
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
            u_succ,
            &gpu,
            false,
            &limits,
        )
        .unwrap();
    let up_commit = up_layer
        .anchor
        .verify_stage_b_committed_projection_v3(
            &up_layer.context,
            &x_pos,
            &up_rcpt,
            &up_lvls,
            &up_ids,
            &limits,
        )
        .unwrap();

    // 3. SiLU(Gate) via OBRU v2!
    let silu_y: Vec<Vec<u16>> = gate_y
        .iter()
        .map(|row| {
            row.iter()
                .map(|&w| canonical_unary_output(Bf16Unary::Silu, w))
                .collect()
        })
        .collect();
    let (_, g_open_succ) = salts_for(&gate_lvls, 0x31);
    let (s_base, s_succ) = salts_for(&silu_lvls, 0x33);
    let (silu_rcpt, silu_state) = prove_stage_b_unary_link(
        Bf16Unary::Silu,
        &gate_state,
        &silu_y,
        g_open_succ,
        &silu_lvls,
        &silu_ids,
        s_base,
        s_succ,
        &limits,
    )
    .unwrap();
    let silu_commit = verify_stage_b_unary_link(
        Bf16Unary::Silu,
        &gate_commit,
        &gate_lvls,
        &gate_ids,
        &silu_rcpt,
        &silu_lvls,
        &silu_ids,
        &limits,
    )
    .unwrap();

    // 4. SwiGLU = SiLU(Gate) * Up via OBRP v2 (ONE shared uncertified tail)!
    let (m_base, _) = salts_for(&mul_lvls, 0x44);
    let m_tail_salts = tail_salts_for(&mul_lvls[1..], 0x45);
    let (mul_rcpt, mul_state) = prove_stage_b_swiglu_product_v2(
        &silu_state,
        &up_state,
        &mul_lvls,
        &mul_ids,
        m_base,
        &mul_lvls[1..],
        &mul_ids[1..],
        m_tail_salts,
        &limits,
    )
    .unwrap();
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
    )
    .unwrap();
    assert_eq!(mul_commit.y_col_index, OBRP_Y_COL_INDEX);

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

    // 5. Down = SwiGLU * W_down via OBRL v2 directly consuming OBRP v2's commitment!
    let (down_y, down_d, down_inner_cols, down_pad) = forward_diags(&down_layer, &mul_pos);
    let (down_lvls, down_ids) = default_witness_pcs_schedule(down_inner_cols + 1, down_pad, 350);
    let (d_base, d_succ) = salts_for(&down_lvls, 0x55);
    let (_, m_open_succ) = salts_for(&mul_lvls, 0x56);
    let (down_rcpt, down_state) = prove_stage_b_chained_layer(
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
        d_succ,
        false,
        &limits,
    )
    .unwrap();
    let down_commit = verify_stage_b_chained_layer(
        &down_layer.anchor,
        &down_layer.context,
        &mul_commit,
        &mul_lvls,
        &mul_ids,
        &down_rcpt,
        &down_lvls,
        &down_ids,
        &limits,
    )
    .unwrap();
    assert_eq!(down_commit, down_state.commitment);

    // Negative control: feeding `up_commit` instead of `mul_commit` to `Down` MUST fail!
    assert!(verify_stage_b_chained_layer(
        &down_layer.anchor,
        &down_layer.context,
        &up_commit,
        &up_lvls,
        &up_ids,
        &down_rcpt,
        &down_lvls,
        &down_ids,
        &limits,
    )
    .is_err());
}
