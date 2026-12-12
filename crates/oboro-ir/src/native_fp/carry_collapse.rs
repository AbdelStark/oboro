//! Succinct BF16 single-rounding argument (`OBRS` v1, RFC-0015).
//!
//! Proves `Y[p, o] = R_CR(sum_k W[o, k] * X[p, k])` directly against the
//! registered radix-128 weight opening (`C(z) - L(z) = D_even(z) + (128 - z) Q(z)`)
//! with radix-`128^2` (`16,384`) residual limbs, wrap-free `M31` carries
//! (`Narrow16` -> `Wide23` zero-abort deterministic escalation), unified degree-3
//! rounding sumcheck, `Q49-1r` binary fraction-tree GKR range proofs (`range_16`
//! and `range_14`), and multi-point evaluation folding into one Circle-Ligerito
//! witness opening claim.

mod cell;
mod product;
mod range;
mod rounding;
mod sparse;
mod stage_b;
mod stage_b_v3;
mod sumcheck;

pub use cell::{
    bf16_rounding_cell, build_carry_collapse_witness, build_carry_collapse_witness_borrowed,
    Bf16RoundingCell, CarryCollapseWitness, CarryRegime, CellBoundaryMode, CARRY_RADIX,
    MAX_CARRY_DEPTH, MAX_DIAGONALS, MAX_LOOKUP_PARTITION_SIZE, MAX_M_TOP, NARROW16_BIAS,
    RANGE14_TABLE_LEN, RANGE16_TABLE_LEN, RESIDUAL_RADIX, WIDE23_BIAS,
};
pub use product::{ProductEvaluator, ProductLayer, ProductProof};
pub use rounding::{
    prove_succinct_bf16_rounding, prove_windowed_bf16_rounding, verify_succinct_bf16_rounding,
    verify_windowed_bf16_rounding, HostRoundingProver, QuadEvaluator, RoundingPoints,
    RoundingProver, UnifiedEvaluator, WindowedResult, WindowedRoundingOpening,
    WindowedRoundingProof, MAX_ROUNDING_WINDOWS,
};
pub use sparse::{build_public_window_witness, PublicCarryCorrections};
pub use stage_b::{
    eval_prefix_eq2, eval_prefix_eq3, hash_stage_b_pushforwards, prove_stage_b_committed_rounding,
    verify_stage_b_committed_rounding, StageBCommittedRoundingProof, StageBGridSchedule,
    StageBOpeningClaim, StageBPushforwardEntry, StageBWitness, MAX_STAGE_B_UNIQUE_GRIDS,
};
pub use stage_b_v3::{
    hash_stage_b_compact_pushforwards, prove_stage_b_compact_rounding,
    verify_stage_b_compact_rounding, CompactGkrLayerProof, CompactGkrProof,
    StageBCompactPushforwardEntry, StageBCompactRoundingProof, StageBCompactWitness,
    G_TOP_RELATION_MAX_SPAN,
};
pub use sumcheck::{
    build_eq_table_lsb, eval_cubic, eval_eq_point, eval_mle_m31_lsb, hash_mu_stack, powers,
    reject_table_pole, CellMleEvals, FractionLayerProof, FractionPair, PublicServedOutputOracle,
    RangeLookupGkrProof, RoundingOutputOracle, SuccinctRoundingOpeningClaim, SuccinctRoundingProof,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native_fp::{accumulator::ExactDot, Bf16ProjectionContractions};
    use oboro_core::{
        ArithmeticProfile, Ext16M31 as F, ObroHeader, RegimeFlags, Transcript512, M31,
    };

    fn fresh_transcript() -> Transcript512 {
        let mut tr = Transcript512::new(b"OBORO-succinct-bf16-rounding-ext16-v1");
        let flags = RegimeFlags::from_bits_checked(0).expect("public Stage A flags");
        let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
        tr.absorb_wire_header(&header).unwrap();
        tr.absorb_phase1_root(b"registered-digit-codeword", &[0x55; 64])
            .unwrap();
        tr
    }

    fn eval_diagonals_vw(diagonals: &[Vec<i32>], r_idx: &[F], z: F) -> F {
        let eq = build_eq_table_lsb(r_idx);
        let max_s = diagonals.iter().map(Vec::len).max().unwrap_or(0);
        let z_pows = powers(z, max_s);
        diagonals
            .iter()
            .enumerate()
            .fold(F::ZERO, |acc, (row_idx, row)| {
                let poly = row.iter().zip(&z_pows).fold(F::ZERO, |s, (&c, &zp)| {
                    s + zp.scale_m31(M31::from_i64(i64::from(c)))
                });
                acc + eq[row_idx] * poly
            })
    }

    fn eval_batched_witness(witness: &CarryCollapseWitness, r_pcs: &[F], eta_col: F) -> F {
        let cols = witness.committed_columns();
        let cp = powers(eta_col, cols.len());
        cols.iter().zip(&cp).fold(F::ZERO, |acc, (col, &p)| {
            acc + p * eval_mle_m31_lsb(col, r_pcs)
        })
    }

    #[test]
    fn exhaustive_bf16_cells_match_exact_dot_oracle_and_reject_nonfinite() {
        for raw in 0x7F80u16..=0x7FFF {
            assert!(bf16_rounding_cell(raw, -266, 16, 75).is_err());
            assert!(bf16_rounding_cell(raw | 0x8000, -266, 16, 75).is_err());
        }
        // Check coarse-grid -0 infeasibility and +0 singleton with M_top = 1.
        for e0 in [-133, -10, 0, 120] {
            assert!(bf16_rounding_cell(0x8000, e0, 16_384, 1).is_err());
            let pos0 = bf16_rounding_cell(0x0000, e0, 16_384, 1).unwrap();
            assert_eq!(
                (pos0.u_top, pos0.m_top, pos0.mode),
                (0, 1, CellBoundaryMode::ClosedOpen)
            );
        }
        // -0 at e0 = -134 is exact singleton {-1}.
        let neg0_134 = bf16_rounding_cell(0x8000, -134, 16_384, 1).unwrap();
        assert_eq!(neg0_134.l_digits, [-1, 0, 0]);
        assert_eq!(neg0_134.m_top, 1);

        // Exhaustively check all 65,280 finite BF16 words at representative grids.
        for raw in 0u16..0x7F80 {
            let exp = (raw >> 7) & 0xFF;
            let unit = i32::from(exp.max(1)) - 134;
            for sign in [0u16, 0x8000] {
                let word = raw | sign;
                for e0 in [unit - 2, unit - 1, unit] {
                    if !(-266..=254).contains(&e0) {
                        continue;
                    }
                    let cell = match bf16_rounding_cell(word, e0, 16_384, 75) {
                        Ok(c) => c,
                        Err(_) => continue,
                    };
                    assert!((1..=MAX_M_TOP).contains(&cell.m_top));
                    // Reconstruct L_base in i128 (here sh <= 2, so exact in i128).
                    let l_base: i128 = (0..3).fold(0i128, |acc, off| {
                        acc + i128::from(cell.l_digits[off])
                            * 128i128.pow((cell.l_start + off) as u32)
                    });
                    let w_raw = i128::from(cell.m_top) * 16_384i128.pow(cell.u_top as u32);
                    let (l_int, u_int) = match cell.mode {
                        CellBoundaryMode::ClosedClosed => (l_base, l_base + w_raw),
                        CellBoundaryMode::OpenOpen => (l_base + 1, l_base + w_raw - 1),
                        CellBoundaryMode::ClosedOpen => (l_base, l_base + w_raw - 1),
                    };
                    let round = |v: i128| {
                        let mut dot = ExactDot::default();
                        dot.add(v, e0).unwrap();
                        dot.round_bf16()
                    };
                    assert_eq!(round(l_int).unwrap(), word);
                    assert_eq!(round(u_int).unwrap(), word);
                    assert_ne!(round(l_int - 1).ok(), Some(word));
                    assert_ne!(round(u_int + 1).ok(), Some(word));
                }
            }
        }
    }

    #[test]
    fn standalone_fraction_transcript_is_stable() {
        let d = vec![vec![0, 0, 514]; 5];
        let w = build_carry_collapse_witness(&d, &[-23; 5], 4, &[0x3f80; 5], true).unwrap();
        let oracle =
            PublicServedOutputOracle::from_cells(5, w.u_limbs, w.carry_depth, w.cells.clone())
                .unwrap();
        let mut tr = fresh_transcript();
        let (v, p, opening) =
            prove_succinct_bf16_rounding(&mut tr, &w, &oracle, [7; 64], |r, z| {
                Ok(eval_diagonals_vw(&d, r, z))
            })
            .unwrap();
        let mut replay = fresh_transcript();
        assert_eq!(
            verify_succinct_bf16_rounding(&mut replay, &p, &oracle, v).unwrap(),
            opening
        );
        for mut tr in [tr, replay] {
            let next: F = tr
                .squeeze_ext(oboro_core::ChallengePhase::Sumcheck, b"after")
                .unwrap();
            assert_eq!(
                next.to_m31_limbs().map(|x| x.value()),
                [
                    69705743, 2016179293, 1014938689, 2003110536, 208988499, 1897620063,
                    1743448491, 1177649871, 1483010701, 838085170, 1671202905, 1082606396,
                    1215955018, 1032714854, 1379022605, 1220142632
                ]
            );
        }
    }

    #[test]
    fn zero_lower_endpoint_survives_carry_trimming() {
        for e0 in -266..=254 {
            let diags = [vec![0, 0]];
            let w = build_carry_collapse_witness(&diags, &[e0], 4, &[0], false).unwrap();
            w.check_public_shape().unwrap();
            let oracle =
                PublicServedOutputOracle::from_cells(1, w.u_limbs, w.carry_depth, w.cells.clone())
                    .unwrap();
            if e0 == -156 {
                assert_eq!(w.cells[0].l_start, w.carry_depth);
                let (v, proof, opening) = prove_succinct_bf16_rounding(
                    &mut fresh_transcript(),
                    &w,
                    &oracle,
                    [7; 64],
                    |_, _| Ok(F::ZERO),
                )
                .unwrap();
                assert_eq!(
                    verify_succinct_bf16_rounding(&mut fresh_transcript(), &proof, &oracle, v,)
                        .unwrap(),
                    opening
                );
                let (proof, opening, _) = prove_windowed_bf16_rounding::<ProductProof>(
                    &mut fresh_transcript(),
                    &[w],
                    [7; 64],
                    0,
                    &HostRoundingProver,
                    |_, _| Ok(vec![F::ZERO]),
                )
                .unwrap();
                assert!(proof.windows[0]
                    .range14_gkr
                    .as_ref()
                    .unwrap()
                    .layers
                    .is_empty());
                assert_eq!(
                    verify_windowed_bf16_rounding(
                        &mut fresh_transcript(),
                        &proof.windows,
                        &proof.weight_values,
                        &[&oracle],
                    )
                    .unwrap(),
                    opening
                );
            }
        }
    }

    #[test]
    fn power_of_two_clamp_regression_for_neg_zero_at_exact_carry_depth() {
        // Regression from security-gate #27: s_p = 1, e_0 = -175, K = 16,384, Y = -0 (0x8000).
        for e0 in [-266, -200, -175, -174, -150, -135, -134] {
            let w_neg =
                build_carry_collapse_witness(&[vec![-1]], &[e0], 16_384, &[0x8000], true).unwrap();
            assert_eq!(w_neg.carry_depth, 5);
            let w_pos =
                build_carry_collapse_witness(&[vec![0]], &[e0], 16_384, &[0x0000], true).unwrap();
            assert_eq!(w_pos.carry_depth, 5);
        }
    }

    #[test]
    fn end_to_end_prove_verify_narrow16_wide23_and_adversarial_boundaries() {
        // Batch combining:
        // 0: exact midpoint 1 + 2^-8 -> 0x3f80 (CC, aux=1)
        // 1: midpoint + 2^-266 sticky bit -> 0x3f81 (OO, aux=inv)
        // 2: exact 0 -> +0 (CC)
        // 3: -2^-266 -> -0 (CO clamped)
        // 4: power-of-two lower midpoint 1 - 2^-9 -> 0x3f80 (CC, M_top = 3 * 2^r)
        // 5: 1 - 2^-9 - 2^-266 -> 0x3f7f (OO)
        // 6: max finite below overflow 511*2^119 - 2^-266 -> 0x7f7f (OO)
        let mut row1 = vec![0i32; 37];
        row1[0] = 1;
        row1[36] = 257 * 64; // 257 * 2^-8 + 2^-266 on e0 = -266

        let mut row4 = vec![0i32; 37];
        row4[36] = 511 * 32; // 511 * 2^-9 on e0 = -266

        let mut row5 = vec![0i32; 37];
        row5[0] = -1;
        row5[36] = 511 * 32; // 511 * 2^-9 - 2^-266 on e0 = -266

        let mut row6 = vec![0i32; 56];
        row6[0] = -1;
        row6[55] = 511; // 511 * 2^119 - 2^-266 on e0 = -266

        let diags = vec![vec![257], row1, vec![0], vec![-1], row4, row5, row6];
        let e0s = vec![-8, -266, -266, -266, -266, -266, -266];
        let words = vec![0x3F80, 0x3F81, 0x0000, 0x8000, 0x3F80, 0x3F7F, 0x7F7F];
        let s_ps: Vec<usize> = diags.iter().map(Vec::len).collect();

        for force_wide23 in [false, true] {
            let witness =
                build_carry_collapse_witness(&diags, &e0s, 4_096, &words, force_wide23).unwrap();
            assert_eq!(
                witness.regime,
                if force_wide23 {
                    CarryRegime::Wide23
                } else {
                    CarryRegime::Narrow16
                }
            );
            let oracle = PublicServedOutputOracle::from_served_words(
                &words,
                &e0s,
                4_096,
                &s_ps,
                witness.u_limbs,
                witness.carry_depth,
            )
            .unwrap();
            let wit_root = [0xA5; 64];
            let mut p_tr = fresh_transcript();
            let (v_w, proof, p_open) =
                prove_succinct_bf16_rounding(&mut p_tr, &witness, &oracle, wit_root, |r_idx, z| {
                    Ok(eval_diagonals_vw(&diags, r_idx, z))
                })
                .unwrap();

            let mut v_tr = fresh_transcript();
            let v_open = verify_succinct_bf16_rounding(&mut v_tr, &proof, &oracle, v_w).unwrap();
            assert_eq!(p_open, v_open);
            assert_eq!(
                eval_batched_witness(&witness, &v_open.r_pcs, v_open.eta_col),
                v_open.value
            );
        }
    }

    #[test]
    fn only_public_windows_trim_zero_diagonals() {
        let mut rows = vec![vec![0; MAX_DIAGONALS]; 3];
        for depth in [2, 43, MAX_DIAGONALS] {
            rows[2].fill(0);
            rows[2][depth - 2] = -128;
            rows[2][depth - 1] = 1;
            for fixed in [false, true] {
                let w = build_carry_collapse_witness(&rows, &[0; 3], 4, &[0; 3], fixed).unwrap();
                w.check_public_shape().unwrap();
                assert_eq!(w.carry_depth, if fixed { MAX_CARRY_DEPTH } else { depth });
                assert_eq!(
                    w.q_lo[depth - 2][2].value(),
                    if fixed { 65535 } else { 32767 }
                );
            }
        }
        rows[0][MAX_DIAGONALS - 1] = i32::MIN;
        assert!(build_carry_collapse_witness(&rows, &[0; 3], 4, &[0; 3], false).is_err());
    }

    #[test]
    fn large_ragged_histograms_match_padded_query_tables() {
        let n = 32_769;
        let rows = vec![&[128, -1][..]; n];
        let w = build_carry_collapse_witness_borrowed(&rows, &vec![0; n], 4, &vec![0; n], true)
            .unwrap();
        w.check_public_shape().unwrap();
        for (mut expected, queries) in [
            (w.mu_16.clone(), w.build_range16_queries().unwrap()),
            (w.mu_14.clone(), w.build_range14_queries().unwrap()),
        ] {
            for q in queries {
                expected[q.value() as usize] -= M31::ONE;
            }
            assert!(expected.iter().all(|&x| x == M31::ZERO));
        }
    }

    #[test]
    fn auxiliary_inverses_match_each_scalar_across_blocks() {
        let mut values: Vec<_> = (0..515u32)
            .map(|i| match i % 5 {
                0 => M31::ZERO,
                1 => M31::ONE,
                _ => M31::new(1 + i * 1201),
            })
            .collect();
        let original = values.clone();
        cell::invert_aux(&mut values).unwrap();
        for (x, inv) in original.into_iter().zip(values) {
            assert_eq!(inv, x.inv().unwrap_or(M31::ZERO));
        }
    }

    #[test]
    fn signed_carry_columns_keep_bias_and_padding() {
        for (carries, regime) in [
            ([-32768, 0, 32767], CarryRegime::Narrow16),
            ([-4_000_000, 32768, 4_000_000], CarryRegime::Wide23),
        ] {
            // 128q - 128q is exactly zero for both signs.
            let rows = carries.map(|q| vec![128 * q, -q]);
            let w = build_carry_collapse_witness(&rows, &[0; 3], 16_384, &[0; 3], false).unwrap();
            assert_eq!(w.regime, regime);
            w.check_public_shape().unwrap();
            for (i, q) in carries.into_iter().chain([0]).enumerate() {
                let hi = w.q_hi.first().map_or(0, |col| col[i].value());
                assert_eq!(
                    (hi << 16) + w.q_lo[0][i].value(),
                    (q + regime.abs_max()) as u32
                );
            }
        }
    }

    #[test]
    fn automatic_zero_abort_escalation_to_wide23_at_max_k_16384() {
        // C_0 = 2 * 16_384 * 127^2 = 528_515_072 forces |q_0| > 4,129,000 >> 32,768.
        let c0 = 2 * 16_384 * 127 * 127;
        let mut dot = ExactDot::default();
        dot.add(i128::from(c0), -40).unwrap();
        let expected_y = dot.round_bf16().unwrap();

        let diags = vec![vec![c0], vec![-c0]];
        let expected_neg = expected_y ^ 0x8000;
        let e0s = vec![-40, -40];
        let words = vec![expected_y, expected_neg];
        let s_ps = vec![1, 1];

        let witness = build_carry_collapse_witness(&diags, &e0s, 16_384, &words, false).unwrap();
        assert_eq!(witness.regime, CarryRegime::Wide23);
        let oracle = PublicServedOutputOracle::from_served_words(
            &words,
            &e0s,
            16_384,
            &s_ps,
            witness.u_limbs,
            witness.carry_depth,
        )
        .unwrap();
        let mut p_tr = fresh_transcript();
        let (v_w, proof, p_open) =
            prove_succinct_bf16_rounding(&mut p_tr, &witness, &oracle, [0x33; 64], |r_idx, z| {
                Ok(eval_diagonals_vw(&diags, r_idx, z))
            })
            .unwrap();
        let mut v_tr = fresh_transcript();
        let v_open = verify_succinct_bf16_rounding(&mut v_tr, &proof, &oracle, v_w).unwrap();
        assert_eq!(p_open, v_open);
        assert_eq!(
            eval_batched_witness(&witness, &v_open.r_pcs, v_open.eta_col),
            v_open.value
        );
    }

    #[test]
    fn differential_against_bf16_projection_contractions_oracle() {
        // Deterministic PRNG producing 64 rows x K=64 finite BF16 contractions.
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_bf16 = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            let raw = (state >> 48) as u16;
            // Map exponent into [110, 134] (realistic LLM magnitudes) and occasional subnormals/zeros.
            if raw & 0x1F == 0 {
                return if raw & 0x8000 != 0 { 0x8000 } else { 0x0000 };
            }
            let sign = raw & 0x8000;
            let exp = 110 + ((raw >> 7) % 25);
            let frac = raw & 0x7F;
            sign | (exp << 7) | frac
        };

        let k = 64;
        let rows = 37; // deliberately non-power-of-two!
        let weights: Vec<u16> = (0..rows * k).map(|_| next_bf16()).collect();
        let input: Vec<u16> = (0..k).map(|_| next_bf16()).collect();
        let contr = Bf16ProjectionContractions::from_operands(&weights, &input).unwrap();
        let flat_diags = contr.diagonals().unwrap();
        let width = contr.weight_grid.len() + contr.input_grid.len() - 1;
        let diags: Vec<Vec<i32>> = flat_diags.chunks_exact(width).map(|c| c.to_vec()).collect();
        let e0 = contr.weight_grid.exponent() + contr.input_grid.exponent();
        let e0s = vec![e0; rows];
        let s_ps = vec![width; rows];

        let witness =
            build_carry_collapse_witness(&diags, &e0s, k, &contr.output_bits, false).unwrap();
        assert_eq!(witness.padded_rows, 64);
        assert_eq!(witness.regime, CarryRegime::Narrow16);
        let oracle = PublicServedOutputOracle::from_served_words(
            &contr.output_bits,
            &e0s,
            k,
            &s_ps,
            witness.u_limbs,
            witness.carry_depth,
        )
        .unwrap();
        let mut p_tr = fresh_transcript();
        let (v_w, proof, p_open) =
            prove_succinct_bf16_rounding(&mut p_tr, &witness, &oracle, [0x77; 64], |r_idx, z| {
                Ok(eval_diagonals_vw(&diags, r_idx, z))
            })
            .unwrap();
        let mut v_tr = fresh_transcript();
        let v_open = verify_succinct_bf16_rounding(&mut v_tr, &proof, &oracle, v_w).unwrap();
        assert_eq!(p_open, v_open);
        assert_eq!(
            eval_batched_witness(&witness, &v_open.r_pcs, v_open.eta_col),
            v_open.value
        );
    }

    #[test]
    fn range_queries_replace_every_column_and_zero_the_unused_suffix() {
        let mut queries = vec![M31::ONE; 512];
        let ptr = queries.as_ptr();
        for (wide, exponent, ds) in [
            (true, -23, vec![1, 0, 512]),
            (false, -23, vec![1, 0, 512]),
            (false, -9, vec![256, 2]),
        ] {
            let w =
                build_carry_collapse_witness(&vec![ds; 3], &[exponent; 3], 4, &[0x3f80; 3], wide)
                    .unwrap();
            let (n16, n14) = w
                .regime
                .lookup_lengths(w.live_rows, w.carry_depth, w.u_limbs)
                .unwrap();
            let mut expected = w.q_lo.concat();
            expected.extend_from_slice(&w.d_top);
            expected.extend(
                w.cells
                    .iter()
                    .zip(&w.d_top)
                    .map(|(c, &d)| M31::new(c.m_top - 1) - d),
            );
            expected.resize(n16, M31::ZERO);
            w.fill_range16_queries(&mut queries).unwrap();
            assert_eq!(queries, expected);
            let mut expected = w.d_limbs.concat();
            expected.extend(w.q_hi.iter().flatten());
            expected.extend(w.q_hi.iter().flatten().map(|&x| M31::new(127) - x));
            expected.resize(n14, M31::ZERO);
            w.fill_range14_queries(&mut queries).unwrap();
            assert_eq!(queries, expected);
            assert_eq!(ptr, queries.as_ptr());
        }
        assert!(queries.is_empty());
    }

    #[test]
    fn parallel_and_soa_stage_a_and_stage_b_large_batch_parity() {
        // Ragged 3,000-row batch (padded = 4,096) crossing every parallel worker threshold
        // and 8-wide SoA Ext16M31 block across both Narrow16/Wide23 Stage A and multi-grid Stage B.
        let live_rows = 3_000usize; // 750 positions * 4 rows/pos (row_bits = 2)
        let row_bits = 2u32;
        let positions = live_rows / (1usize << row_bits);
        let k = 64usize;
        let mut pos_grids = Vec::with_capacity(positions);
        let mut diags = Vec::with_capacity(live_rows);
        let mut e0s = Vec::with_capacity(live_rows);
        let mut words = Vec::with_capacity(live_rows);
        let mut s_ps = Vec::with_capacity(live_rows);
        let mut state = 0x517C_C1B7_2722_0A95u64;
        for p in 0..positions {
            let (e0, width) = if p % 2 == 0 { (-14, 3) } else { (-10, 4) };
            pos_grids.push((e0, width));
            for _ in 0..(1usize << row_bits) {
                let mut row = Vec::with_capacity(width);
                let mut exact = ExactDot::default();
                for s in 0..width {
                    state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    let raw = ((state >> 48) as i32 % 401) - 200;
                    row.push(raw);
                    exact.add(i128::from(raw), e0 + 7 * (s as i32)).unwrap();
                }
                let y = exact.round_bf16().unwrap();
                diags.push(row);
                e0s.push(e0);
                words.push(y);
                s_ps.push(width);
            }
        }

        // 1. Stage A Narrow16 (N=4,096) + Wide23 (N=2,048) parity + direct mu_16/mu_14 histogram match.
        for (force_wide23, rows_n) in [(false, live_rows), (true, 1_100usize)] {
            let witness = build_carry_collapse_witness(
                &diags[..rows_n],
                &e0s[..rows_n],
                k,
                &words[..rows_n],
                force_wide23,
            )
            .unwrap();
            assert_eq!(witness.padded_rows, rows_n.next_power_of_two());
            let q16 = witness.build_range16_queries().unwrap();
            let mut h16 = vec![0u32; RANGE16_TABLE_LEN];
            for &v in &q16 {
                h16[v.value() as usize] += 1;
            }
            for (a, &b) in h16.iter().zip(&witness.mu_16) {
                assert_eq!(*a, b.value());
            }
            let q14 = witness.build_range14_queries().unwrap();
            let mut h14 = vec![0u32; RANGE14_TABLE_LEN];
            for &v in &q14 {
                h14[v.value() as usize] += 1;
            }
            for (a, &b) in h14.iter().zip(&witness.mu_14) {
                assert_eq!(*a, b.value());
            }
            let oracle = PublicServedOutputOracle::from_served_words(
                &words[..rows_n],
                &e0s[..rows_n],
                k,
                &s_ps[..rows_n],
                witness.u_limbs,
                witness.carry_depth,
            )
            .unwrap();
            let mut p_tr = fresh_transcript();
            let (v_w, proof, p_open) = prove_succinct_bf16_rounding(
                &mut p_tr,
                &witness,
                &oracle,
                [0x42; 64],
                |r_idx, z| Ok(eval_diagonals_vw(&diags[..rows_n], r_idx, z)),
            )
            .unwrap();
            let mut v_tr = fresh_transcript();
            let v_open = verify_succinct_bf16_rounding(&mut v_tr, &proof, &oracle, v_w).unwrap();
            assert_eq!(p_open, v_open);
            assert_eq!(
                eval_batched_witness(&witness, &v_open.r_pcs, v_open.eta_col),
                v_open.value
            );
        }

        // 2. Stage B multi-grid ragged committed-output parity.
        let inner = build_carry_collapse_witness(&diags, &e0s, k, &words, false).unwrap();
        let sched = StageBGridSchedule::from_position_grids(&pos_grids, row_bits).unwrap();
        assert_eq!(sched.unique_grids.len(), 2);
        let sb = StageBWitness::new(inner, &words, &sched).unwrap();
        let mut p_tr = fresh_transcript();
        let (v_w, sb_proof, p_open) =
            prove_stage_b_committed_rounding(&mut p_tr, &sb, &sched, [0x99; 64], |r_idx, z| {
                Ok(eval_diagonals_vw(&diags, r_idx, z))
            })
            .unwrap();
        let mut v_tr = fresh_transcript();
        let v_open = verify_stage_b_committed_rounding(&mut v_tr, &sb_proof, &sched, v_w).unwrap();
        assert_eq!(p_open, v_open);
        let cols = sb.committed_columns();
        let cp = powers(v_open.eta_col, cols.len());
        let expected_val = cols.iter().zip(&cp).fold(F::ZERO, |acc, (col, &p)| {
            acc + p * eval_mle_m31_lsb(col, &v_open.r_pcs)
        });
        assert_eq!(expected_val, v_open.value);
    }
}
