//! Differential parity and negative-control tests verifying bit-for-bit
//! agreement between `oboro-cuda`'s in-HBM Carry-Collapse witness builder
//! (`carry_collapse_witness` / `carry_collapse_witness_leaves`) and `oboro-ir`'s
//! RFC-0015 `build_carry_collapse_witness` + `prove/verify_succinct_bf16_rounding`.

use oboro_core::{ArithmeticProfile, Ext16M31 as F, ObroHeader, RegimeFlags, Transcript512, M31};
use oboro_cuda::{
    CarryCollapseRegime, CarryCollapseWitnessBatch, CpuReferenceGpuBackend, GpuKernelBackend,
};
use oboro_ir::native_fp::carry_collapse::{
    build_carry_collapse_witness, build_eq_table_lsb, eval_mle_m31_lsb, powers,
    prove_stage_b_committed_rounding, prove_succinct_bf16_rounding,
    verify_stage_b_committed_rounding, verify_succinct_bf16_rounding, CarryCollapseWitness,
    CarryRegime, PublicServedOutputOracle, StageBGridSchedule, StageBWitness,
};
use oboro_ir::native_fp::Bf16ProjectionContractions;

fn assert_matches_ir_witness(batch: &CarryCollapseWitnessBatch, ir: &CarryCollapseWitness) {
    assert_eq!(batch.live_rows, ir.live_rows);
    assert_eq!(batch.padded_rows, ir.padded_rows);
    assert_eq!(batch.k_width, ir.k_width);
    assert_eq!(batch.u_limbs, ir.u_limbs);
    assert_eq!(batch.carry_depth, ir.carry_depth);
    let expected_regime = match ir.regime {
        CarryRegime::Narrow16 => CarryCollapseRegime::Narrow16,
        CarryRegime::Wide23 => CarryCollapseRegime::Wide23,
    };
    assert_eq!(batch.regime, expected_regime);

    let ir_cols = ir.committed_columns();
    assert_eq!(batch.num_cols(), ir_cols.len());
    for (col_idx, ir_col) in ir_cols.iter().enumerate() {
        assert_eq!(
            batch.column(col_idx),
            *ir_col,
            "committed M31 witness column {col_idx} diverged from oboro-ir"
        );
    }
    assert_eq!(batch.mu_16, ir.mu_16, "mu_16 histogram diverged");
    assert_eq!(batch.mu_14, ir.mu_14, "mu_14 histogram diverged");
}

fn fresh_transcript() -> Transcript512 {
    let mut tr = Transcript512::new(b"OBORO-gpu-carry-collapse-parity-v1");
    let flags = RegimeFlags::from_bits_checked(0).unwrap();
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header).unwrap();
    tr.absorb_phase1_root(b"registered-digit-codeword", &[0x42; 64])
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

#[test]
fn gpu_carry_collapse_matches_ir_witness_and_proves_stage_a_and_stage_b() {
    // Deterministic BF16 projection fixture with ragged non-power-of-two rows (37 -> 64).
    let mut state = 0xD1B5_4A32_D192_ED03u64;
    let mut next_bf16 = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let raw = (state >> 48) as u16;
        if raw & 0x1F == 0 {
            return if raw & 0x8000 != 0 { 0x8000 } else { 0x0000 };
        }
        let sign = raw & 0x8000;
        let exp = 112 + ((raw >> 7) % 24);
        let frac = raw & 0x7F;
        sign | (exp << 7) | frac
    };

    let k = 64usize;
    let rows = 37usize;
    let weights: Vec<u16> = (0..rows * k).map(|_| next_bf16()).collect();
    let input: Vec<u16> = (0..k).map(|_| next_bf16()).collect();
    let contr = Bf16ProjectionContractions::from_operands(&weights, &input).unwrap();
    let flat_diags = contr.diagonals().unwrap();
    let s_p = contr.weight_grid.len() + contr.input_grid.len() - 1;
    let nested_diags: Vec<Vec<i32>> = flat_diags.chunks_exact(s_p).map(|c| c.to_vec()).collect();
    let e0 = contr.weight_grid.exponent() + contr.input_grid.exponent();
    let e0s = vec![e0; rows];
    let s_ps = vec![s_p; rows];

    for force_wide23 in [false, true] {
        let ir =
            build_carry_collapse_witness(&nested_diags, &e0s, k, &contr.output_bits, force_wide23)
                .unwrap();

        // Both GPU-derived Y (`None`) and caller-verified Y (`Some`) must match oboro-ir bit-for-bit.
        for served_in in [None, Some(contr.output_bits.as_slice())] {
            let batch = CpuReferenceGpuBackend
                .carry_collapse_witness(&flat_diags, &e0s, served_in, k, s_p, force_wide23)
                .unwrap();
            assert_eq!(batch.served_words, contr.output_bits);
            assert_matches_ir_witness(&batch, &ir);
        }

        // Verify fused zero-PCIe-round-trip leaves match direct Circle M31 commitment of ir columns.
        let n = ir.padded_rows * 4;
        let salts: Vec<[u8; 64]> = (0..n)
            .map(|i| {
                let mut s = [0xA5u8; 64];
                s[..8].copy_from_slice(&(i as u64).to_le_bytes());
                s
            })
            .collect();
        let committed = CpuReferenceGpuBackend
            .carry_collapse_witness_leaves(
                0xBEEF,
                &flat_diags,
                &e0s,
                None,
                k,
                s_p,
                force_wide23,
                &salts,
            )
            .unwrap();
        assert_eq!(committed.served_words, contr.output_bits);
        assert_eq!(committed.mu_16, ir.mu_16);
        assert_eq!(committed.mu_14, ir.mu_14);

        let mut flat_ir_cols = Vec::with_capacity(ir.committed_column_count() * ir.padded_rows);
        for col in ir.committed_columns() {
            flat_ir_cols.extend_from_slice(col);
        }
        let mut expected_leaves = vec![[0u8; 64]; n];
        CpuReferenceGpuBackend
            .circle_m31_source_leaves(
                0xBEEF,
                &flat_ir_cols,
                ir.padded_rows,
                &salts,
                &mut expected_leaves,
            )
            .unwrap();
        assert_eq!(committed.leaves, expected_leaves);

        // End-to-end succinct rounding prove/verify against the witness built from GPU outputs.
        let oracle = PublicServedOutputOracle::from_served_words(
            &committed.served_words,
            &e0s,
            k,
            &s_ps,
            committed.u_limbs,
            committed.carry_depth,
        )
        .unwrap();
        let mut p_tr = fresh_transcript();
        let (v_w, proof, p_open) = prove_succinct_bf16_rounding(
            &mut p_tr,
            &ir,
            &oracle,
            committed.leaves[0],
            |r_idx, z| Ok(eval_diagonals_vw(&nested_diags, r_idx, z)),
        )
        .unwrap();
        let mut v_tr = fresh_transcript();
        let v_open = verify_succinct_bf16_rounding(&mut v_tr, &proof, &oracle, v_w).unwrap();
        assert_eq!(p_open, v_open);

        // Verify batched evaluation claim matches the GPU witness columns directly.
        let gpu_batch = CpuReferenceGpuBackend
            .carry_collapse_witness(&flat_diags, &e0s, None, k, s_p, force_wide23)
            .unwrap();
        let cp = powers(v_open.eta_col, gpu_batch.num_cols());
        let eval = (0..gpu_batch.num_cols()).fold(F::ZERO, |acc, idx| {
            acc + cp[idx] * eval_mle_m31_lsb(gpu_batch.column(idx), &v_open.r_pcs)
        });
        assert_eq!(eval, v_open.value);
    }
}

#[test]
fn gpu_carry_collapse_covers_wide23_escalation_midpoints_clamping_and_coarse_grids() {
    // 1. Automatic Wide23 escalation at max K = 16,384.
    let c_max = 2 * 16_384 * 127 * 127;
    let flat = [c_max, -c_max, 0, -1];
    let e0s = [-40, -40, -134, -134];
    let batch = CpuReferenceGpuBackend
        .carry_collapse_witness(&flat, &e0s, None, 16_384, 1, false)
        .unwrap();
    assert_eq!(batch.regime, CarryCollapseRegime::Wide23);
    assert_eq!(batch.served_words[2], 0x0000); // +0.0
    assert_eq!(batch.served_words[3], 0x8000); // -0.0 exact singleton at e0 = -134
    let nested: Vec<Vec<i32>> = flat.iter().map(|&c| vec![c]).collect();
    let ir =
        build_carry_collapse_witness(&nested, &e0s, 16_384, &batch.served_words, false).unwrap();
    assert_matches_ir_witness(&batch, &ir);

    // 2. Exact ClosedClosed upper midpoint (aux == 1), OpenOpen (aux == S_low^-1),
    //    clamped +/-0 at fine grid e0 = -200, power-of-two BF16 (0x3F80 = 1.0), and coarse grid.
    // At e0 = -10, BF16 1.0 (0x3F80, unit=-7, grid_exp=-9, sh=1, even) has:
    //   l_num = 4*128 - 1 = 511, u_num = 4*128 + 2 = 514 -> [1022, 1028] -> exact CC upper midpoint I = 1028!
    // At e0 = -10, BF16 1.0 + 1 ulp (0x3F81, odd) has OO cell [1029, 1035] -> I = 1031 gives OO!
    // At e0 = -200, I = +5 -> clamped +0, I = -5 -> clamped -0.
    // At e0 = 0 (coarse grid for BF16 1.0, grid_exp=-9 < e0=0), I = 1 -> coarse CO cell.
    let cases_flat = [1028, 0, 1031, 0, 5, 0, -5, 0, 1, 0];
    let cases_e0 = [-10, -10, -200, -200, 0];
    let batch2 = CpuReferenceGpuBackend
        .carry_collapse_witness(&cases_flat, &cases_e0, None, 16, 2, false)
        .unwrap();
    assert_eq!(
        batch2.served_words,
        vec![0x3F80, 0x3F81, 0x0000, 0x8000, 0x3F80]
    );
    // Row 0 is exact CC midpoint => aux == M31::ONE!
    assert_eq!(batch2.column(batch2.u_limbs + 1)[0], M31::ONE);
    // Row 1 is OpenOpen => aux != 0 and aux != 1!
    let oo_aux = batch2.column(batch2.u_limbs + 1)[1];
    assert!(oo_aux != M31::ZERO && oo_aux != M31::ONE);
    let nested2: Vec<Vec<i32>> = cases_flat.chunks_exact(2).map(|c| c.to_vec()).collect();
    let ir2 =
        build_carry_collapse_witness(&nested2, &cases_e0, 16, &batch2.served_words, false).unwrap();
    assert_matches_ir_witness(&batch2, &ir2);
}

#[test]
fn gpu_carry_collapse_rejects_forged_outputs_nonfinite_and_out_of_bound_diagonals() {
    // 1. Tampered served BF16 word rejected fail-closed.
    assert!(CpuReferenceGpuBackend
        .carry_collapse_witness(&[1028], &[-10], Some(&[0x3F81]), 16, 1, false)
        .is_err());
    // 2. Non-finite BF16 words (+inf, -inf, NaN) rejected.
    for bad in [0x7F80u16, 0xFF80, 0x7FC0, 0xFFFF] {
        assert!(CpuReferenceGpuBackend
            .carry_collapse_witness(&[0], &[0], Some(&[bad]), 16, 1, false)
            .is_err());
    }
    // 3. Diagonal exceeding 2 * K * 127^2 rejected (for K = 1, bound = 32,258).
    assert!(CpuReferenceGpuBackend
        .carry_collapse_witness(&[32_259], &[0], None, 1, 1, false)
        .is_err());
    // 4. Coarse-grid -0.0 infeasible at e0 = -133 rejected.
    assert!(CpuReferenceGpuBackend
        .carry_collapse_witness(&[0], &[-133], Some(&[0x8000]), 16, 1, false)
        .is_err());
    // 5. BF16 overflow (2^128) rejected fail-closed when deriving Y.
    assert!(CpuReferenceGpuBackend
        .carry_collapse_witness(&[256], &[120], None, 16, 1, false)
        .is_err());
}

#[test]
fn gpu_stage_b_carry_collapse_matches_ir_stage_b_witness_and_verifies_end_to_end() {
    // Multi-grid, non-power-of-two position count (3 positions x 8 outputs = 24 live -> 32 padded)
    // with 3 distinct e0 exponents across positions, exercising Narrow16 and Stage B Wide23 FixedComplete.
    let row_bits = 3u32; // R* = 8 outputs per position
    let r_pow2 = 1usize << row_bits;
    let positions = 3usize;
    let live_rows = positions * r_pow2;
    let k_width = 64usize;
    let s_p = 4usize;
    let pos_e0s = [-10i32, -40, -134];
    let pos_grids: Vec<(i32, usize)> = pos_e0s.iter().map(|&e0| (e0, s_p)).collect();
    let schedule = StageBGridSchedule::from_position_grids(&pos_grids, row_bits).unwrap();

    let mut flat_diags = Vec::with_capacity(live_rows * s_p);
    let mut e0s = Vec::with_capacity(live_rows);
    for (p, &e0) in pos_e0s.iter().enumerate() {
        for o in 0..r_pow2 {
            e0s.push(e0);
            if p == 0 && o == 0 {
                // Exact CC upper midpoint (1.0 = 0x3F80)
                flat_diags.extend_from_slice(&[1028, 0, 0, 0]);
            } else if p == 0 && o == 1 {
                // Exact OO cell (1.0 + 1 ulp = 0x3F81)
                flat_diags.extend_from_slice(&[1031, 0, 0, 0]);
            } else if p == 2 && o == 0 {
                // Exact singleton -0.0 at e0 = -134
                flat_diags.extend_from_slice(&[-1, 0, 0, 0]);
            } else if p == 2 && o == 1 {
                // +0.0
                flat_diags.extend_from_slice(&[0, 0, 0, 0]);
            } else {
                for s in 0..s_p {
                    let v = (((p * 17 + o * 31 + s * 13) as i32) - 90) * 11;
                    flat_diags.push(v);
                }
            }
        }
    }
    let nested_diags: Vec<Vec<i32>> = flat_diags.chunks_exact(s_p).map(|c| c.to_vec()).collect();

    for force_wide23 in [false, true] {
        let gpu_sb = CpuReferenceGpuBackend
            .stage_b_carry_collapse_witness(&flat_diags, &e0s, None, k_width, s_p, force_wide23)
            .unwrap();
        let ir_inner = build_carry_collapse_witness(
            &nested_diags,
            &e0s,
            k_width,
            &gpu_sb.served_words,
            force_wide23,
        )
        .unwrap();
        let ir_sb = StageBWitness::new(ir_inner, &gpu_sb.served_words, &schedule).unwrap();

        // Bit-for-bit parity on every committed column (including y_words at y_col_index),
        // padded y_words == 0 invariant, Stage B mu_16 (with y_words), and mu_14.
        assert_eq!(gpu_sb.y_col_index, ir_sb.y_col_index());
        assert_eq!(gpu_sb.num_cols(), ir_sb.committed_column_count());
        for (col_idx, ir_col) in ir_sb.committed_columns().iter().enumerate() {
            assert_eq!(
                gpu_sb.column(col_idx),
                *ir_col,
                "Stage B witness column {col_idx} diverged (force_wide23={force_wide23})"
            );
        }
        assert!(gpu_sb.y_words_col()[live_rows..]
            .iter()
            .all(|&v| v == M31::ZERO));
        assert_eq!(gpu_sb.mu_16, ir_sb.mu_16, "Stage B mu_16 diverged");
        assert_eq!(gpu_sb.mu_14, ir_sb.inner.mu_14, "Stage B mu_14 diverged");

        // Fused zero-Y, zero-W_wit PCIe leaves must match direct Circle M31 commitment of StageBWitness.
        let n = ir_sb.inner.padded_rows * 4;
        let salts: Vec<[u8; 64]> = (0..n)
            .map(|i| {
                let mut s = [0x5Au8; 64];
                s[..8].copy_from_slice(&(i as u64).to_le_bytes());
                s
            })
            .collect();
        let gpu_comm = CpuReferenceGpuBackend
            .stage_b_carry_collapse_witness_leaves(
                0x57B1,
                &flat_diags,
                &e0s,
                None,
                k_width,
                s_p,
                force_wide23,
                &salts,
            )
            .unwrap();
        assert_eq!(gpu_comm.y_col_index, ir_sb.y_col_index());
        assert_eq!(gpu_comm.num_cols, ir_sb.committed_column_count());
        assert_eq!(gpu_comm.mu_16, ir_sb.mu_16);
        assert_eq!(gpu_comm.mu_14, ir_sb.inner.mu_14);

        let mut flat_ir_cols =
            Vec::with_capacity(ir_sb.committed_column_count() * ir_sb.inner.padded_rows);
        for col in ir_sb.committed_columns() {
            flat_ir_cols.extend_from_slice(col);
        }
        let mut expected_leaves = vec![[0u8; 64]; n];
        CpuReferenceGpuBackend
            .circle_m31_source_leaves(
                0x57B1,
                &flat_ir_cols,
                ir_sb.inner.padded_rows,
                &salts,
                &mut expected_leaves,
            )
            .unwrap();
        assert_eq!(gpu_comm.leaves, expected_leaves);

        // End-to-end Stage B committed-Y prove & verify with batched opening claim checked directly
        // against the GPU witness matrix W_wit || y_words.
        let mut p_tr = fresh_transcript();
        let (v_w, proof, p_open) = prove_stage_b_committed_rounding(
            &mut p_tr,
            &ir_sb,
            &schedule,
            gpu_comm.leaves[0],
            |r_idx, z| Ok(eval_diagonals_vw(&nested_diags, r_idx, z)),
        )
        .unwrap();
        let mut v_tr = fresh_transcript();
        let v_open = verify_stage_b_committed_rounding(&mut v_tr, &proof, &schedule, v_w).unwrap();
        assert_eq!(p_open, v_open);

        let cp = powers(v_open.eta_col, gpu_sb.num_cols());
        let eval = (0..gpu_sb.num_cols()).fold(F::ZERO, |acc, idx| {
            acc + cp[idx] * eval_mle_m31_lsb(gpu_sb.column(idx), &v_open.r_pcs)
        });
        assert_eq!(eval, v_open.value);
    }
}
