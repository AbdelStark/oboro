//! Differential parity and negative-control tests verifying bit-for-bit
//! agreement between `oboro-cuda`'s in-HBM Carry-Collapse witness builder
//! (`carry_collapse_witness` / `carry_collapse_witness_leaves`) and `oboro-ir`'s
//! RFC-0015 `build_carry_collapse_witness` + `prove/verify_succinct_bf16_rounding`.

use oboro_core::{
    ArithmeticProfile, ChallengePhase, Ext16M31 as F, ExtensionField, ObroHeader, RegimeFlags,
    Transcript512, INV3_M31, M31,
};
use oboro_cuda::{
    CarryCollapseRegime, CarryCollapseWitnessBatch, CpuReferenceGpuBackend, GpuKernelBackend,
};
use oboro_ir::native_fp::carry_collapse::{
    build_carry_collapse_witness, build_eq_table_lsb, eval_mle_m31_lsb, hash_mu_stack, powers,
    prove_stage_b_committed_rounding, prove_stage_b_compact_rounding, prove_succinct_bf16_rounding,
    verify_stage_b_committed_rounding, verify_stage_b_compact_rounding,
    verify_succinct_bf16_rounding, CarryCollapseWitness, CarryRegime, CellBoundaryMode,
    PublicServedOutputOracle, StageBCompactWitness, StageBGridSchedule, StageBWitness,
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
        let eq_pcs = CpuReferenceGpuBackend
            .carry_collapse_expand_eq(&v_open.r_pcs)
            .unwrap();
        let gpu_col_evals = CpuReferenceGpuBackend
            .carry_collapse_eval_m31_cols(
                &gpu_sb.witness_cols,
                &eq_pcs,
                gpu_sb.num_cols(),
                gpu_sb.padded_rows,
            )
            .unwrap();
        let eval = F::dot(&gpu_col_evals, &cp);
        assert_eq!(eval, v_open.value);
        // Verify Stage B weighted fraction-tree builder matches exact weighted rational sum.
        let alpha_cell = v_open.z + F::from_i64(777_777);
        let keys: Vec<M31> = gpu_sb
            .y_words_col()
            .iter()
            .zip(&ir_sb.grid_ids)
            .map(|(&w, &g)| M31::new((u32::from(g) << 16) | w.value()))
            .collect();
        let weights_cell = eq_pcs;
        let tree = CpuReferenceGpuBackend
            .carry_collapse_gkr_build_tree(&keys, Some(&weights_cell), alpha_cell, true)
            .unwrap();
        let (root_num, root_den) = *tree.last().unwrap();
        let expected_sum = weights_cell
            .iter()
            .zip(&keys)
            .fold(F::ZERO, |acc, (&w, &k)| {
                acc + w * (alpha_cell - F::from_m31(k)).inv().unwrap()
            });
        assert_eq!(root_num, expected_sum * root_den);
    }
}

fn eval_cubic_local([y0, y1, y2, y3]: [F; 4], x: F) -> F {
    let d1 = y1 - y0;
    let d2 = (y2 - y1) - d1;
    let d3 = (y3 - y2) - (y2 - y1) - d2;
    let choose2 = (x * (x - F::ONE)).halve();
    y0 + x * d1 + choose2 * (d2 + ((x - F::from_i64(2)) * d3).scale_m31(M31::new(INV3_M31)))
}

fn eval_quad_local([y0, y1, y2]: [F; 3], x: F) -> F {
    let d1 = y1 - y0;
    let d2 = y2 - y1 - d1;
    let choose2 = (x * (x - F::ONE)).halve();
    y0 + x * d1 + choose2 * d2
}

fn scalars_le(values: impl IntoIterator<Item = F>) -> Vec<u8> {
    let mut out = Vec::new();
    for v in values {
        v.write_le_bytes(&mut out);
    }
    out
}

/// Runs the binary fraction-tree GKR prover driven strictly by `GpuKernelBackend`
/// Carry-Collapse GKR kernels and asserts exact round-by-round parity with `expected`.
fn assert_gpu_gkr_matches_ir(
    backend: &dyn GpuKernelBackend,
    tr: &mut Transcript512,
    label: &[u8],
    queries: &[M31],
    alpha: F,
    expected: &oboro_ir::native_fp::carry_collapse::RangeLookupGkrProof,
) -> Vec<F> {
    let len = queries.len();
    let depth = len.ilog2() as usize;
    let flat_tree = backend
        .carry_collapse_gkr_build_tree(queries, None, alpha, true)
        .unwrap();
    // Unpack flat_tree [level_{D-1} (len/2), level_{D-2} (len/4), ..., root (1)] into levels[0..depth].
    let mut levels: Vec<Vec<(F, F)>> = Vec::with_capacity(depth);
    let mut off = 0usize;
    let mut width = len / 2;
    while width >= 1 {
        levels.push(flat_tree[off..off + width].to_vec());
        off += width;
        width /= 2;
    }
    levels.reverse(); // levels[0] = root (len 1), levels[depth-1] = level above leaves (len/2)

    let root = levels[0][0];
    assert_eq!(root.0, expected.root.num);
    assert_eq!(root.1, expected.root.den);
    tr.absorb_bytes(label, &scalars_le([root.0, root.1]))
        .unwrap();

    let two_alpha = alpha + alpha;
    let alpha_sq = alpha * alpha;
    let mut point_lsb: Vec<F> = Vec::new();
    let mut parent = root;

    for (d, exp_layer) in expected.layers.iter().enumerate() {
        let (end_c0, end_c1, next_pt) = if d == 0 {
            let (c0, c1) = if depth == 1 {
                (
                    (F::ONE, alpha - F::from_m31(queries[0])),
                    (F::ONE, alpha - F::from_m31(queries[1])),
                )
            } else {
                (levels[1][0], levels[1][1])
            };
            assert!(exp_layer.rounds.is_empty());
            (c0, c1, Vec::new())
        } else if d + 1 == depth {
            tr.absorb_bytes(b"rfc0015-gkr-parent", &scalars_le([parent.0, parent.1]))
                .unwrap();
            let eta: F = tr
                .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")
                .unwrap();
            let mut eq_tbl = backend.carry_collapse_expand_eq(&point_lsb).unwrap();
            let mut claim = parent.0 + eta * parent.1;
            let mut next_pt = Vec::with_capacity(d);

            // Round 0 via carry_collapse_gkr_leaf_round0
            let [a0, a1, a2] = backend
                .carry_collapse_gkr_leaf_round0(&eq_tbl, queries)
                .unwrap();
            let c0 = two_alpha + eta * alpha_sq;
            let c1 = F::ONE + eta * alpha;
            let eval_at = |i: usize| c0 * a0[i] - c1 * a1[i] + eta * a2[i];
            let m0 = eval_at(0);
            let msg0 = [m0, claim - m0, eval_at(1), eval_at(2)];
            assert_eq!(msg0, exp_layer.rounds[0], "GKR leaf round 0 diverged");
            tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_le(msg0))
                .unwrap();
            let r0: F = tr
                .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")
                .unwrap();
            claim = eval_cubic_local(msg0, r0);
            next_pt.push(r0);
            eq_tbl = backend
                .carry_collapse_fold_ext16(&eq_tbl, r0, 1, eq_tbl.len() / 2, 1)
                .unwrap();
            let mut leaf_state = backend
                .carry_collapse_gkr_leaf_fold0(queries, alpha, r0, eta)
                .unwrap();

            for (r_idx, &exp_round) in exp_layer.rounds.iter().enumerate().take(d).skip(1) {
                let m023 = backend
                    .carry_collapse_gkr_leaf_cubic(&eq_tbl, &leaf_state)
                    .unwrap();
                let msg = [m023[0], claim - m023[0], m023[1], m023[2]];
                assert_eq!(msg, exp_round, "GKR leaf round {r_idx} diverged");
                tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_le(msg))
                    .unwrap();
                let r: F = tr
                    .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")
                    .unwrap();
                claim = eval_cubic_local(msg, r);
                next_pt.push(r);
                eq_tbl = backend
                    .carry_collapse_fold_ext16(&eq_tbl, r, 1, eq_tbl.len() / 2, 1)
                    .unwrap();
                let flat_ls: Vec<F> = leaf_state.iter().flat_map(|s| s.iter().copied()).collect();
                let folded = backend
                    .carry_collapse_fold_ext16(&flat_ls, r, 1, leaf_state.len() / 2, 3)
                    .unwrap();
                leaf_state = folded.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
            }
            (
                (F::ONE, leaf_state[0][0]),
                (F::ONE, leaf_state[0][1]),
                next_pt,
            )
        } else {
            tr.absorb_bytes(b"rfc0015-gkr-parent", &scalars_le([parent.0, parent.1]))
                .unwrap();
            let eta: F = tr
                .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-eta")
                .unwrap();
            let mut eq_tbl = backend.carry_collapse_expand_eq(&point_lsb).unwrap();
            let mut state = backend
                .carry_collapse_gkr_init_internal_state(&levels[d + 1], eta)
                .unwrap();
            let mut claim = parent.0 + eta * parent.1;
            let mut next_pt = Vec::with_capacity(d);
            for (r_idx, &exp_round) in exp_layer.rounds.iter().enumerate().take(d) {
                let m023 = backend
                    .carry_collapse_gkr_internal_cubic(&eq_tbl, &state)
                    .unwrap();
                let msg = [m023[0], claim - m023[0], m023[1], m023[2]];
                assert_eq!(msg, exp_round, "GKR internal d={d} round {r_idx} diverged");
                tr.absorb_bytes(b"rfc0015-gkr-cubic", &scalars_le(msg))
                    .unwrap();
                let r: F = tr
                    .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-coord")
                    .unwrap();
                claim = eval_cubic_local(msg, r);
                next_pt.push(r);
                eq_tbl = backend
                    .carry_collapse_fold_ext16(&eq_tbl, r, 1, eq_tbl.len() / 2, 1)
                    .unwrap();
                let flat_st: Vec<F> = state.iter().flat_map(|s| s.iter().copied()).collect();
                let folded = backend
                    .carry_collapse_fold_ext16(&flat_st, r, 1, state.len() / 2, 4)
                    .unwrap();
                state = folded
                    .chunks_exact(4)
                    .map(|c| [c[0], c[1], c[2], c[3]])
                    .collect();
            }
            let s = state[0];
            ((s[0], s[1]), (s[3] - eta * s[2], s[2]), next_pt)
        };

        assert_eq!(end_c0.0, exp_layer.children[0].num);
        assert_eq!(end_c0.1, exp_layer.children[0].den);
        assert_eq!(end_c1.0, exp_layer.children[1].num);
        assert_eq!(end_c1.1, exp_layer.children[1].den);
        tr.absorb_bytes(
            b"rfc0015-gkr-children",
            &scalars_le([end_c0.0, end_c0.1, end_c1.0, end_c1.1]),
        )
        .unwrap();
        let branch: F = tr
            .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-gkr-branch")
            .unwrap();
        let mut next_full = Vec::with_capacity(d + 1);
        next_full.push(branch);
        next_full.extend_from_slice(&next_pt);
        point_lsb = next_full;
        parent = (
            end_c0.0 + (end_c1.0 - end_c0.0) * branch,
            end_c0.1 + (end_c1.1 - end_c0.1) * branch,
        );
    }
    point_lsb
}

#[test]
fn gpu_carry_collapse_sumcheck_and_logup_gkr_match_ir_bit_for_bit() {
    let backend = CpuReferenceGpuBackend;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next_bf16 = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let raw = (state >> 48) as u16;
        let sign = raw & 0x8000;
        let exp = 116 + ((raw >> 7) % 18);
        let frac = raw & 0x7F;
        sign | (exp << 7) | frac
    };

    let k = 64usize;
    let rows = 13usize; // pads to 16 (n = 4)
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
        let oracle = PublicServedOutputOracle::from_served_words(
            &contr.output_bits,
            &e0s,
            k,
            &s_ps,
            ir.u_limbs,
            ir.carry_depth,
        )
        .unwrap();
        let wit_root = [0x33u8; 64];
        let mut ref_tr = fresh_transcript();
        let (v_w, ref_proof, ref_open) =
            prove_succinct_bf16_rounding(&mut ref_tr, &ir, &oracle, wit_root, |r_idx, z| {
                Ok(eval_diagonals_vw(&nested_diags, r_idx, z))
            })
            .unwrap();

        // Replay the ENTIRE Stage A prover strictly via GpuKernelBackend sumcheck/GKR/MLE kernels!
        let padded = ir.padded_rows;
        let n = padded.ilog2() as usize;
        let num_carries = ir.num_carries();
        let u_limbs = ir.u_limbs;
        let mut tr = fresh_transcript();
        tr.absorb_u64(b"rfc0015-live-rows", ir.live_rows as u64)
            .unwrap();
        tr.absorb_u64(b"rfc0015-k-width", ir.k_width as u64)
            .unwrap();
        tr.absorb_bytes(b"rfc0015-carry-regime", &[ir.regime as u8])
            .unwrap();
        tr.absorb_u64(b"rfc0015-carry-depth", ir.carry_depth as u64)
            .unwrap();
        tr.absorb_u64(b"rfc0015-u-limbs", u_limbs as u64).unwrap();
        tr.absorb_phase1_root(b"rounding-witness-root", &wit_root)
            .unwrap();
        let mu_root = hash_mu_stack(&ir.mu_16, &ir.mu_14);
        tr.begin_lookup_phase(&mu_root, 0).unwrap();
        let alpha_16: F = tr.squeeze_lookup_challenge(b"rfc0015-alpha-16").unwrap();
        let alpha_14: F = tr.squeeze_lookup_challenge(b"rfc0015-alpha-14").unwrap();
        let mut r_idx = Vec::with_capacity(n);
        for _ in 0..n {
            r_idx.push(
                tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-row-coord")
                    .unwrap(),
            );
        }
        let z: F = tr
            .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-digit-point")
            .unwrap();
        assert_eq!(r_idx, ref_open.r_idx);
        assert_eq!(z, ref_open.z);
        tr.absorb_bytes(b"rfc0015-weight-claim-vw", &scalars_le([v_w]))
            .unwrap();
        let mut tau = Vec::with_capacity(n);
        for _ in 0..n {
            tau.push(
                tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-tau-coord")
                    .unwrap(),
            );
        }
        let rho: F = tr
            .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-constraint-rho")
            .unwrap();

        // 1. Expand eq_r & eq_tau via GPU kernel and build unified sumcheck tables.
        let eq_r = backend.carry_collapse_expand_eq(&r_idx).unwrap();
        let eq_tau_orig = backend.carry_collapse_expand_eq(&tau).unwrap();
        let z_pows = powers(z, ir.carry_depth);
        let z2_pows = powers(z * z, u_limbs + 1);
        let factor = F::from_i64(128) - z;
        let k_bias = factor
            * z_pows[..num_carries]
                .iter()
                .copied()
                .fold(F::ZERO, |a, b| a + b)
            * F::from_i64(i64::from(ir.regime.abs_max()));

        let mut ext_tables = vec![F::ZERO; (8 + 2 * u_limbs) * padded];
        let mut v_l = F::ZERO;
        for idx in 0..padded {
            let cell = &ir.cells[idx];
            let eqt = eq_tau_orig[idx];
            ext_tables[7 * padded + idx] = eqt;
            for u in 0..u_limbs {
                if u >= cell.u_top {
                    ext_tables[(8 + u) * padded + idx] = eqt;
                } else {
                    ext_tables[(8 + u_limbs + u) * padded + idx] = eqt;
                }
            }
            let mut lin = -k_bias;
            for u in 0..u_limbs {
                lin += z2_pows[u].scale_m31(ir.d_limbs[u][idx]);
            }
            for s in 0..num_carries {
                lin += (factor * z_pows[s]).scale_m31(ir.q_lo[s][idx]);
                if ir.regime == CarryRegime::Wide23 {
                    lin += (factor * z_pows[s])
                        .scale_m31(M31::new(65_536))
                        .scale_m31(ir.q_hi[s][idx]);
                }
            }
            ext_tables[padded + idx] = lin;
            if idx < ir.live_rows {
                let eqr = eq_r[idx];
                ext_tables[idx] = eqr;
                let hd = eqr * z2_pows[cell.u_top];
                ext_tables[2 * padded + idx] = hd;
                for off in 0..3 {
                    let d = cell.l_digits[off];
                    if d != 0 {
                        v_l +=
                            eqr.scale_m31(M31::from_i64(i64::from(d))) * z_pows[cell.l_start + off];
                    }
                }
                match cell.mode {
                    CellBoundaryMode::ClosedClosed => {
                        ext_tables[5 * padded + idx] = eqt;
                        ext_tables[3 * padded + idx] = hd.scale_m31(M31::new(cell.m_top));
                    }
                    CellBoundaryMode::OpenOpen => ext_tables[6 * padded + idx] = eqt,
                    CellBoundaryMode::ClosedOpen => ext_tables[4 * padded + idx] = eqt,
                }
            } else {
                ext_tables[4 * padded + idx] = eqt;
            }
        }
        let mut wit_m31 = Vec::with_capacity((2 + u_limbs) * padded);
        wit_m31.extend_from_slice(&ir.d_top);
        wit_m31.extend_from_slice(&ir.aux);
        for col in ir.d_limbs.iter().take(u_limbs) {
            wit_m31.extend_from_slice(col);
        }

        let rho2 = rho * rho;
        let rho3 = rho2 * rho;
        let rho4 = rho3 * rho;
        let mut claim = v_w - v_l;
        let mut s_star = Vec::with_capacity(n);
        let mut wit_ext: Vec<F> = Vec::new();
        let mut half = padded / 2;

        for (round_idx, &exp_round) in ref_proof.unified_rounds.iter().enumerate().take(n) {
            let [ab, age, aco, acc, aoo] = if round_idx == 0 {
                backend
                    .carry_collapse_unified_cubic_round0(&ext_tables, &wit_m31, half, u_limbs)
                    .unwrap()
            } else {
                backend
                    .carry_collapse_unified_cubic_round_n(&ext_tables, &wit_ext, half, u_limbs)
                    .unwrap()
            };
            let comb =
                |t: usize| ab[t] + rho * age[t] + rho2 * aco[t] + rho3 * acc[t] + rho4 * aoo[t];
            let m0 = comb(0);
            let msg = [m0, claim - m0, comb(1), comb(2)];
            assert_eq!(
                msg, exp_round,
                "unified cubic round {round_idx} diverged (force_wide23={force_wide23})"
            );
            tr.absorb_bytes(b"rfc0015-unified-cubic", &scalars_le(msg))
                .unwrap();
            let r: F = tr
                .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-unified-coord")
                .unwrap();
            claim = eval_cubic_local(msg, r);
            s_star.push(r);
            ext_tables = backend
                .carry_collapse_fold_ext16(&ext_tables, r, 8 + 2 * u_limbs, half, 1)
                .unwrap();
            if round_idx == 0 {
                wit_ext = backend
                    .carry_collapse_fold_m31_to_ext16(&wit_m31, r, 2 + u_limbs, half)
                    .unwrap();
            } else {
                wit_ext = backend
                    .carry_collapse_fold_ext16(&wit_ext, r, 2 + u_limbs, half, 1)
                    .unwrap();
            }
            half /= 2;
        }

        // 2. Column MLE evaluations at s_star via GPU kernel.
        let ir_cols = ir.committed_columns();
        let num_cols = ir_cols.len();
        let mut flat_wit = Vec::with_capacity(num_cols * padded);
        for c in &ir_cols {
            flat_wit.extend_from_slice(c);
        }
        let eq_s = backend.carry_collapse_expand_eq(&s_star).unwrap();
        let evals_s = backend
            .carry_collapse_eval_m31_cols(&flat_wit, &eq_s, num_cols, padded)
            .unwrap();
        assert_eq!(evals_s, ref_proof.col_evals_at_s);

        // 3. Binary fraction-tree GKR proofs for range_16 and range_14 via GPU kernels.
        let q16 = ir.build_range16_queries().unwrap();
        let r_lut_16 = assert_gpu_gkr_matches_ir(
            &backend,
            &mut tr,
            b"rfc0015-range16-root",
            &q16,
            alpha_16,
            &ref_proof.range16_gkr,
        );
        let eq_16 = backend.carry_collapse_expand_eq(&r_lut_16[..n]).unwrap();
        let evals_16 = backend
            .carry_collapse_eval_m31_cols(&flat_wit, &eq_16, num_cols, padded)
            .unwrap();
        assert_eq!(evals_16, ref_proof.col_evals_at_lut16);

        let q14 = ir.build_range14_queries().unwrap();
        let eq_14 = if let Some(ref exp14) = ref_proof.range14_gkr {
            let r_lut_14 = assert_gpu_gkr_matches_ir(
                &backend,
                &mut tr,
                b"rfc0015-range14-root",
                &q14,
                alpha_14,
                exp14,
            );
            let eq14 = backend.carry_collapse_expand_eq(&r_lut_14[..n]).unwrap();
            let evals_14 = backend
                .carry_collapse_eval_m31_cols(&flat_wit, &eq14, num_cols, padded)
                .unwrap();
            assert_eq!(evals_14, ref_proof.col_evals_at_lut14);
            Some(eq14)
        } else {
            None
        };

        // 4. Multi-point folding sumcheck via carry_collapse_quad_round + carry_collapse_fold_ext16.
        let col_pows = powers(ref_open.eta_col, num_cols);
        let mut w_batched = vec![F::ZERO; padded];
        for (col, &cp) in ir_cols.iter().zip(&col_pows) {
            for (dst, &v) in w_batched.iter_mut().zip(col.iter()) {
                *dst += cp.scale_m31(v);
            }
        }
        // Absorb claims and squeeze fold RLCs matching oboro-ir to verify exact fold_rounds!
        let total_claims = evals_s.len() + evals_16.len() + ref_proof.col_evals_at_lut14.len();
        tr.begin_typed_claim_batch::<F>(total_claims).unwrap();
        for &v in &evals_s {
            tr.absorb_virtual_claim(b"rfc0015-col-at-s", v).unwrap();
        }
        for &v in &evals_16 {
            tr.absorb_virtual_claim(b"rfc0015-col-at-lut16", v).unwrap();
        }
        for &v in &ref_proof.col_evals_at_lut14 {
            tr.absorb_virtual_claim(b"rfc0015-col-at-lut14", v).unwrap();
        }
        let eta_col: F = tr.squeeze_batch_rlc_challenge(b"rfc0015-col-rlc").unwrap();
        let eta_16: F = tr
            .squeeze_ext(ChallengePhase::Rlc, b"rfc0015-point-16-rlc")
            .unwrap();
        let eta_14: Option<F> = if ref_proof.col_evals_at_lut14.is_empty() {
            None
        } else {
            Some(
                tr.squeeze_ext(ChallengePhase::Rlc, b"rfc0015-point-14-rlc")
                    .unwrap(),
            )
        };
        assert_eq!(eta_col, ref_open.eta_col);

        let mut eq_comb = eq_s;
        for (d, &e) in eq_comb.iter_mut().zip(&eq_16) {
            *d += eta_16 * e;
        }
        let mut fold_claim = F::dot(&evals_s, &col_pows) + eta_16 * F::dot(&evals_16, &col_pows);
        if let (Some(e14), Some(t14)) = (eta_14, eq_14.as_deref()) {
            for (d, &e) in eq_comb.iter_mut().zip(t14) {
                *d += e14 * e;
            }
            fold_claim += e14 * F::dot(&ref_proof.col_evals_at_lut14, &col_pows);
        }

        let mut r_pcs = Vec::with_capacity(n);
        for (round_idx, &exp_round) in ref_proof.fold_rounds.iter().enumerate().take(n) {
            let [m0, m2] = backend
                .carry_collapse_quad_round(&eq_comb, &w_batched)
                .unwrap();
            let msg = [m0, fold_claim - m0, m2];
            assert_eq!(msg, exp_round, "fold round {round_idx} diverged");
            tr.absorb_bytes(b"rfc0015-fold-quad", &scalars_le(msg))
                .unwrap();
            let r: F = tr
                .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-fold-coord")
                .unwrap();
            fold_claim = eval_quad_local(msg, r);
            r_pcs.push(r);
            let h = eq_comb.len() / 2;
            eq_comb = backend
                .carry_collapse_fold_ext16(&eq_comb, r, 1, h, 1)
                .unwrap();
            w_batched = backend
                .carry_collapse_fold_ext16(&w_batched, r, 1, h, 1)
                .unwrap();
        }
        assert_eq!(r_pcs, ref_open.r_pcs);
        assert_eq!(w_batched[0], ref_open.value);
    }
}

#[test]
fn gpu_stage_b_v3_prs_only_unified_sumcheck_and_mle_match_ir_bit_for_bit() {
    let backend = CpuReferenceGpuBackend;
    let row_bits = 3u32; // R* = 8 outputs per position
    let r_pow2 = 1usize << row_bits;
    let pos_e0s = [-10i32, -40, -134];
    let s_p = 4usize;
    let k_width = 64usize;
    let live_rows = pos_e0s.len() * r_pow2;
    let pos_grids: Vec<(i32, usize)> = pos_e0s.iter().map(|&e0| (e0, s_p)).collect();
    let schedule = StageBGridSchedule::from_position_grids(&pos_grids, row_bits).unwrap();

    let mut flat_diags = Vec::with_capacity(live_rows * s_p);
    let mut e0s = Vec::with_capacity(live_rows);
    for (p, &e0) in pos_e0s.iter().enumerate() {
        for o in 0..r_pow2 {
            e0s.push(e0);
            if p == 0 && o == 0 {
                flat_diags.extend_from_slice(&[1028, 0, 0, 0]);
            } else if p == 0 && o == 1 {
                flat_diags.extend_from_slice(&[1031, 0, 0, 0]);
            } else {
                for s in 0..s_p {
                    flat_diags.push((((p * 19 + o * 29 + s * 11) as i32) - 80) * 9);
                }
            }
        }
    }
    let nested_diags: Vec<Vec<i32>> = flat_diags.chunks_exact(s_p).map(|c| c.to_vec()).collect();
    let gpu_sb = backend
        .stage_b_carry_collapse_witness(&flat_diags, &e0s, None, k_width, s_p, true)
        .unwrap();
    let ir_inner =
        build_carry_collapse_witness(&nested_diags, &e0s, k_width, &gpu_sb.served_words, true)
            .unwrap();
    let ir_v3 = StageBCompactWitness::new(ir_inner, &gpu_sb.served_words, &schedule).unwrap();
    let wit_root = [0x77u8; 64];

    let mut ref_tr = fresh_transcript();
    let (v_w, ref_proof, ref_open) =
        prove_stage_b_compact_rounding(&mut ref_tr, &ir_v3, &schedule, wit_root, |r_idx, z| {
            Ok(eval_diagonals_vw(&nested_diags, r_idx, z))
        })
        .unwrap();
    let mut v_tr = fresh_transcript();
    let v_open = verify_stage_b_compact_rounding(&mut v_tr, &ref_proof, &schedule, v_w).unwrap();
    assert_eq!(ref_open, v_open);

    // Replay Stage B v3 unified degree-3 sumcheck (rho^5 g_top + tau = r_idx + h_const) strictly
    // via GpuKernelBackend::carry_collapse_unified_cubic_v3_{round0,round_n} + fold + eval_m31_cols!
    let inner = &ir_v3.inner;
    let padded = inner.padded_rows;
    let n = padded.ilog2() as usize;
    let num_carries = inner.num_carries();
    let u_limbs = inner.u_limbs;

    let mut tr = fresh_transcript();
    tr.absorb_bytes(
        b"rfc0015-stage-b-protocol",
        b"OBORO-rfc0015-stage-b-v3-prs-only",
    )
    .unwrap();
    tr.absorb_u64(b"rfc0015-live-rows", inner.live_rows as u64)
        .unwrap();
    tr.absorb_u64(b"rfc0015-k-width", inner.k_width as u64)
        .unwrap();
    tr.absorb_bytes(b"rfc0015-carry-regime", &[inner.regime as u8])
        .unwrap();
    tr.absorb_u64(b"rfc0015-carry-depth", inner.carry_depth as u64)
        .unwrap();
    tr.absorb_u64(b"rfc0015-u-limbs", u_limbs as u64).unwrap();
    tr.absorb_phase1_root(b"rounding-witness-root", &wit_root)
        .unwrap();
    let mu_root = hash_mu_stack(&ir_v3.mu_16, &inner.mu_14);
    tr.begin_lookup_phase(&mu_root, 0).unwrap();
    let _alpha_16: F = tr.squeeze_lookup_challenge(b"rfc0015-alpha-16").unwrap();
    let _alpha_14: F = tr.squeeze_lookup_challenge(b"rfc0015-alpha-14").unwrap();
    let mut r_idx = Vec::with_capacity(n);
    for _ in 0..n {
        r_idx.push(
            tr.squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-row-coord")
                .unwrap(),
        );
    }
    let z: F = tr
        .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-digit-point")
        .unwrap();
    tr.absorb_bytes(b"rfc0015-weight-claim-vw", &scalars_le([v_w]))
        .unwrap();
    let rho: F = tr
        .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-constraint-rho")
        .unwrap();

    let rho2 = rho * rho;
    let rho3 = rho2 * rho;
    let rho4 = rho3 * rho;
    let rho5 = rho4 * rho;
    let eq_r = backend.carry_collapse_expand_eq(&r_idx).unwrap();
    let z_pows = powers(z, inner.carry_depth);
    let z2_pows = powers(z * z, u_limbs + 1);
    let factor = F::from_i64(128) - z;
    let k_bias = factor
        * z_pows[..num_carries]
            .iter()
            .copied()
            .fold(F::ZERO, |a, b| a + b)
        * F::from_i64(i64::from(inner.regime.abs_max()));

    let mut ext_tables = vec![F::ZERO; (8 + 2 * u_limbs) * padded];
    for idx in 0..padded {
        let cell = &inner.cells[idx];
        let eqr = eq_r[idx];
        ext_tables[7 * padded + idx] = eqr;
        for u in 0..u_limbs {
            if u >= cell.u_top {
                ext_tables[(8 + u) * padded + idx] = eqr;
            } else {
                ext_tables[(8 + u_limbs + u) * padded + idx] = eqr;
            }
        }
        let mut lin = -k_bias;
        for u in 0..u_limbs {
            lin += z2_pows[u].scale_m31(inner.d_limbs[u][idx]);
        }
        for s in 0..num_carries {
            lin += (factor * z_pows[s]).scale_m31(inner.q_lo[s][idx]);
            if inner.regime == CarryRegime::Wide23 {
                lin += (factor * z_pows[s])
                    .scale_m31(M31::new(65_536))
                    .scale_m31(inner.q_hi[s][idx]);
            }
        }
        ext_tables[padded + idx] = lin;
        if idx < inner.live_rows {
            ext_tables[idx] = eqr;
            let hd = eqr * z2_pows[cell.u_top];
            ext_tables[2 * padded + idx] = hd;
            let mut l_poly = F::ZERO;
            for off in 0..3 {
                let d = cell.l_digits[off];
                if d != 0 {
                    l_poly += z_pows[cell.l_start + off].scale_m31(M31::from_i64(i64::from(d)));
                }
            }
            let mut c_val = eqr * l_poly;
            if cell.m_top > 1 {
                c_val -= (rho5 * eqr).scale_m31(M31::new(cell.m_top - 1));
            }
            match cell.mode {
                CellBoundaryMode::ClosedClosed => {
                    ext_tables[5 * padded + idx] = eqr;
                    ext_tables[3 * padded + idx] = hd.scale_m31(M31::new(cell.m_top));
                }
                CellBoundaryMode::OpenOpen => c_val -= rho4 * eqr,
                CellBoundaryMode::ClosedOpen => ext_tables[4 * padded + idx] = eqr,
            }
            ext_tables[6 * padded + idx] = c_val;
        } else {
            ext_tables[4 * padded + idx] = eqr;
        }
    }

    let mut wit_m31 = Vec::with_capacity((3 + u_limbs) * padded);
    wit_m31.extend_from_slice(&inner.d_top);
    wit_m31.extend_from_slice(&inner.aux);
    for col in inner.d_limbs.iter().take(u_limbs) {
        wit_m31.extend_from_slice(col);
    }
    for (&gt, &dt) in ir_v3.g_top.iter().zip(&inner.d_top) {
        wit_m31.push(gt + dt);
    }

    let mut claim = v_w;
    let mut s_star = Vec::with_capacity(n);
    let mut wit_ext: Vec<F> = Vec::new();
    let mut half = padded / 2;

    for (round_idx, &exp_compact) in ref_proof.unified_rounds.iter().enumerate().take(n) {
        let [ab, age, aco, acc, aoo, agt] = if round_idx == 0 {
            backend
                .carry_collapse_unified_cubic_v3_round0(&ext_tables, &wit_m31, half, u_limbs)
                .unwrap()
        } else {
            backend
                .carry_collapse_unified_cubic_v3_round_n(&ext_tables, &wit_ext, half, u_limbs)
                .unwrap()
        };
        let comb = |t: usize| {
            ab[t] + rho * age[t] + rho2 * aco[t] + rho3 * acc[t] + rho4 * aoo[t] + rho5 * agt[t]
        };
        let m0 = comb(0);
        let msg = [m0, claim - m0, comb(1), comb(2)];
        // Stage B v3 omits g(1) on the wire ([g(0), g(2), g(3)]) while preserving exact Transcript512 replay!
        assert_eq!(
            [msg[0], msg[2], msg[3]],
            exp_compact,
            "Stage B v3 unified cubic round {round_idx} diverged"
        );
        tr.absorb_bytes(b"rfc0015-unified-cubic-v3", &scalars_le(msg))
            .unwrap();
        let r: F = tr
            .squeeze_ext(ChallengePhase::Sumcheck, b"rfc0015-unified-coord-v3")
            .unwrap();
        claim = eval_cubic_local(msg, r);
        s_star.push(r);
        ext_tables = backend
            .carry_collapse_fold_ext16(&ext_tables, r, 8 + 2 * u_limbs, half, 1)
            .unwrap();
        if round_idx == 0 {
            wit_ext = backend
                .carry_collapse_fold_m31_to_ext16(&wit_m31, r, 3 + u_limbs, half)
                .unwrap();
        } else {
            wit_ext = backend
                .carry_collapse_fold_ext16(&wit_ext, r, 3 + u_limbs, half, 1)
                .unwrap();
        }
        half /= 2;
    }

    let v3_cols = ir_v3.committed_columns();
    let num_cols = v3_cols.len();
    let mut flat_v3 = Vec::with_capacity(num_cols * padded);
    for c in &v3_cols {
        flat_v3.extend_from_slice(c);
    }
    let eq_s = backend.carry_collapse_expand_eq(&s_star).unwrap();
    let evals_s = backend
        .carry_collapse_eval_m31_cols(&flat_v3, &eq_s, num_cols, padded)
        .unwrap();
    assert_eq!(evals_s, ref_proof.col_evals_at_s);
}

#[test]
fn paired_carry_sweeps_match_independent_witness_for_every_width() {
    use oboro_ir::native_fp::carry_collapse::{
        build_carry_collapse_witness_borrowed, MAX_DIAGONALS,
    };
    let mut seed = 0x8e51_a3c9u32;
    for width in 1..=MAX_DIAGONALS {
        let mut flat = vec![0; 17 * width];
        let last = (width - 1).min(50);
        for row in flat.chunks_exact_mut(width) {
            for c in &mut row[..=last] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *c = (seed as i32) >> 3;
            }
        }
        let e0s = [(-20 - 7 * last as i32).max(-266); 17];
        let batch = CpuReferenceGpuBackend
            .carry_collapse_witness(&flat, &e0s, None, 16_384, width, true)
            .unwrap();
        let rows: Vec<_> = flat.chunks_exact(width).collect();
        let ir =
            build_carry_collapse_witness_borrowed(&rows, &e0s, 16_384, &batch.served_words, true)
                .unwrap();
        assert_matches_ir_witness(&batch, &ir);
    }
}
