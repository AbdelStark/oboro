//! Mandatory constructive negative controls (`nc21_1`..`nc21_5`) for RFC-0015 Stage B
//! committed BF16 unary operator links (`OBRU` v2: `Exp`, `Sigmoid`, `SiLU`) and end-to-end
//! nonlinear MLP chaining (`W_0 -> SiLU -> W_1` with ZERO hidden `OBRY` frames on disk!).

#[cfg(feature = "proving")]
use oboro::core::{sha512, M31};
use oboro::core::{Ext16M31 as F, ExtensionField, RegimeFlags, WireError, WireLimits, M31_PRIME};
use oboro::public_bf16_projection::obrs_packed::EXT16_PACKED_BYTES;
use oboro::public_bf16_projection::stage_b_unary::{decode_obru_v1, decode_obru_v2};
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
struct UnaryChainLayer {
    anchor: oboro::public_bf16_projection::Bf16ProjectionAnchor,
    w_words: Vec<u16>,
    packed_weights: Vec<i8>,
    weight_tree: oboro::pcs::SaltedMerkleTree512,
    columns: Vec<Vec<M31>>,
    w_succ_salts: Vec<Vec<[u8; 64]>>,
    context: oboro::public_bf16_projection::PublicProjectionContext,
}

#[cfg(feature = "proving")]
fn build_layer(
    rows: usize,
    k: usize,
    low_output_bits: u32,
    w_words: Vec<u16>,
    source_id: u32,
    slot: u32,
) -> UnaryChainLayer {
    use oboro::ir::native_fp::Bf16DigitGrid;
    use oboro::pcs::{CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512};
    use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};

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
    let w_succ_salts: Vec<Vec<[u8; 64]>> = levels[1..]
        .iter()
        .map(|l| vec![[(source_id + 1) as u8; 64]; 1usize << (l.log_cols + l.blowup_bits)])
        .collect();
    let raw_bytes: Vec<u8> = w_words.iter().flat_map(|x| x.to_le_bytes()).collect();
    let anchor = Bf16ProjectionAnchor {
        root: weight_tree.root(),
        raw_sha512: sha512(&raw_bytes),
        weight_grid,
        rows,
        k,
        low_output_bits,
        levels,
        source_ids: vec![source_id, source_id + 1],
    };
    UnaryChainLayer {
        anchor,
        w_words,
        packed_weights,
        weight_tree,
        columns,
        w_succ_salts,
        context: PublicProjectionContext {
            registry_sha512: [0x44; 64],
            request_sha512: [0x55; 64],
            source_slot: slot,
            output_row_offset: 0,
        },
    }
}

#[cfg(feature = "proving")]
#[allow(clippy::type_complexity)]
fn forward_linear(
    layer: &UnaryChainLayer,
    activations: &[Vec<u16>],
    wit_source_base: u32,
) -> (
    Vec<Vec<u16>>,
    Vec<Vec<i32>>,
    Vec<oboro::pcs::LigeritoLevelSpec>,
    Vec<u32>,
) {
    use oboro::ir::native_fp::carry_collapse::build_carry_collapse_witness;
    use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid};
    use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;

    let rows = layer.anchor.rows;
    let k = layer.anchor.k;
    let r_pow2 = rows.next_power_of_two();
    let wg = layer.anchor.weight_grid;
    let dw = wg.len();
    let mut wd = vec![0i8; dw];
    let mut served = Vec::with_capacity(activations.len());
    let mut diags = Vec::with_capacity(activations.len());
    let mut flat_w = Vec::new();
    let mut flat_d = Vec::new();
    let mut flat_e0 = Vec::new();
    for x in activations {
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
    let (wl, ws) = default_witness_pcs_schedule(
        probe.committed_column_count() + 1,
        probe.padded_rows,
        wit_source_base,
    );
    (served, diags, wl, ws)
}

#[cfg(feature = "proving")]
fn salts_for(
    levels: &[oboro::pcs::LigeritoLevelSpec],
    tag: u8,
) -> (Vec<[u8; 64]>, Vec<Vec<[u8; 64]>>) {
    let base = vec![[tag; 64]; 1usize << (levels[0].log_cols + levels[0].blowup_bits)];
    let succ = levels[1..]
        .iter()
        .map(|l| vec![[tag.wrapping_add(1); 64]; 1usize << (l.log_cols + l.blowup_bits)])
        .collect();
    (base, succ)
}

#[cfg(feature = "proving")]
#[test]
fn nc21_1_nonlinear_mlp_chain_w0_silu_w1_zero_obry_end_to_end() {
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::Bf16Unary;
    use oboro::public_bf16_projection::stage_b_chain::{
        prove_stage_b_anchor_layer, prove_stage_b_chained_layer, verify_stage_b_chained_layer,
    };
    use oboro::public_bf16_projection::stage_b_unary::{
        prove_stage_b_unary_link, verify_stage_b_unary_link,
    };
    use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;

    let limits = WireLimits::default();
    // Full nonlinear 2-layer MLP block across ragged P = 3 positions and ragged hidden dim = 3:
    //   X_0 (public) -> W_0 (3x4) -> Y_0 [COMMITTED] -> SiLU (OBRU v1) -> Z_0 [COMMITTED] -> W_1 (4x3, OBRL v1) -> Y_1 [COMMITTED]
    let w0_layer = build_layer(
        3,
        4,
        1,
        vec![
            0x3f80, 0xbf80, 0x3f00, 0x4000, // row 0
            0x3f00, 0x3f80, 0xbf00, 0x0000, // row 1
            0xbf80, 0x3f00, 0x3f80, 0xbf00, // row 2
        ],
        10,
        0,
    );
    let w1_layer = build_layer(
        4,
        3,
        1,
        vec![
            0x3f80, 0x3f00, 0xbf80, // row 0
            0xbf00, 0x3f80, 0x3f00, // row 1
            0x3f00, 0xbf80, 0x3f80, // row 2
            0x4000, 0x0000, 0xbf00, // row 3
        ],
        20,
        1,
    );
    let x0 = vec![
        vec![0x3f80u16, 0x4000, 0xbf80, 0x3f00],
        vec![0x4100, 0xbf80, 0x3f80, 0x0000],
        vec![0x3e00, 0x3f80, 0x4040, 0xbf00],
    ];

    // 1. Layer 0 linear projection -> commit0 (0 B OBRY).
    let (y0, d0, wl0, ws0) = forward_linear(&w0_layer, &x0, 300);
    let (b0, s0) = salts_for(&wl0, 0x31);
    let (rec0, state0) = prove_stage_b_anchor_layer(
        &w0_layer.anchor,
        &w0_layer.context,
        &x0,
        &y0,
        &d0,
        &CpuReferenceGpuBackend,
        &w0_layer.packed_weights,
        &w0_layer.weight_tree,
        &w0_layer.columns.as_slice(),
        w0_layer.w_succ_salts.clone(),
        &wl0,
        &ws0,
        b0,
        s0,
        false,
        &limits,
    )
    .unwrap();
    let commit0 = w0_layer
        .anchor
        .verify_stage_b_committed_projection(&w0_layer.context, &x0, &rec0, &wl0, &ws0, &limits)
        .unwrap();

    // 2. Nonlinear SiLU transition (OBRU v1): commit0 -> commit_silu (0 B OBRY!).
    let z0_silu: Vec<Vec<u16>> = y0
        .iter()
        .map(|row| {
            row.iter()
                .map(|&w| canonical_unary_output(Bf16Unary::Silu, w))
                .collect()
        })
        .collect();
    let (wl_u, ws_u) = default_witness_pcs_schedule(1, commit0.padded_rows, 400);
    let (bu, su) = salts_for(&wl_u, 0x41);
    let (_, in_su) = salts_for(&wl0, 0x45);
    let (rec_silu, state_silu) = prove_stage_b_unary_link(
        Bf16Unary::Silu,
        &state0,
        &z0_silu,
        in_su,
        &wl_u,
        &ws_u,
        bu,
        su,
        &limits,
    )
    .unwrap();
    let commit_silu = verify_stage_b_unary_link(
        Bf16Unary::Silu,
        &commit0,
        &wl0,
        &ws0,
        &rec_silu,
        &wl_u,
        &ws_u,
        &limits,
    )
    .unwrap();
    assert_eq!(commit_silu, state_silu.commitment);

    // 3. Downstream linear Layer 1 directly consumes commit_silu (OBRL v1 — ZERO hidden OBRY!).
    let (y1, d1, wl1, ws1) = forward_linear(&w1_layer, &z0_silu, 500);
    let (b1, s1) = salts_for(&wl1, 0x51);
    let (_, prev_su) = salts_for(&wl_u, 0x55);
    let (rec1, state1) = prove_stage_b_chained_layer(
        &w1_layer.anchor,
        &w1_layer.context,
        &state_silu,
        &z0_silu,
        &y1,
        &d1,
        &CpuReferenceGpuBackend,
        &w1_layer.packed_weights,
        &w1_layer.weight_tree,
        &w1_layer.columns.as_slice(),
        w1_layer.w_succ_salts.clone(),
        prev_su,
        &wl1,
        &ws1,
        b1,
        s1,
        false,
        &limits,
    )
    .unwrap();
    let commit1 = verify_stage_b_chained_layer(
        &w1_layer.anchor,
        &w1_layer.context,
        &commit_silu,
        &wl_u,
        &ws_u,
        &rec1,
        &wl1,
        &ws1,
        &limits,
    )
    .unwrap();
    assert_eq!(commit1, state1.commitment);

    // 4. Verify Exp & Sigmoid ALSO work cleanly on ragged live_rows=12 < padded_rows=16
    //    (where op(0) != 0, exercising the gamma^2 * is_live padded-row separation!).
    for (idx, op) in [Bf16Unary::Exp, Bf16Unary::Sigmoid].into_iter().enumerate() {
        let out_words: Vec<Vec<u16>> = y0
            .iter()
            .map(|row| row.iter().map(|&w| canonical_unary_output(op, w)).collect())
            .collect();
        let (wl_op, ws_op) =
            default_witness_pcs_schedule(1, commit0.padded_rows, 420 + (idx as u32) * 10);
        let (b_op, s_op) = salts_for(&wl_op, 0x61 + idx as u8);
        let (_, in_s_op) = salts_for(&wl0, 0x65 + idx as u8);
        let (rec_op, _) = prove_stage_b_unary_link(
            op, &state0, &out_words, in_s_op, &wl_op, &ws_op, b_op, s_op, &limits,
        )
        .unwrap();
        verify_stage_b_unary_link(op, &commit0, &wl0, &ws0, &rec_op, &wl_op, &ws_op, &limits)
            .unwrap();

        // Wrong expected_op rejected!
        assert!(verify_stage_b_unary_link(
            Bf16Unary::Silu,
            &commit0,
            &wl0,
            &ws0,
            &rec_op,
            &wl_op,
            &ws_op,
            &limits,
        )
        .is_err());
    }

    // 5. Swapped in_commit.wit_root or tampered y_col_index rejected!
    let mut bad_root = commit0.clone();
    bad_root.wit_root[0] ^= 0x01;
    assert!(verify_stage_b_unary_link(
        Bf16Unary::Silu,
        &bad_root,
        &wl0,
        &ws0,
        &rec_silu,
        &wl_u,
        &ws_u,
        &limits,
    )
    .is_err());

    let mut bad_col = commit0.clone();
    bad_col.y_col_index = bad_col.y_col_index.saturating_sub(1);
    assert!(verify_stage_b_unary_link(
        Bf16Unary::Silu,
        &bad_col,
        &wl0,
        &ws0,
        &rec_silu,
        &wl_u,
        &ws_u,
        &limits,
    )
    .is_err());
}

#[cfg(feature = "proving")]
#[test]
fn nc21_2_forged_unary_output_beyond_half_ulp_and_wrong_sign_rejected() {
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::Bf16Unary;
    use oboro::public_bf16_projection::stage_b_chain::prove_stage_b_anchor_layer;
    use oboro::public_bf16_projection::stage_b_unary::{
        prove_stage_b_unary_link, verify_stage_b_unary_link,
    };
    use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;

    let limits = WireLimits::default();
    let layer = build_layer(
        2,
        4,
        1,
        vec![
            0x3f80, 0xbf80, 0x4000, 0x3f00, 0x3f00, 0x3f80, 0xbf80, 0x0000,
        ],
        110,
        0,
    );
    let x0 = vec![
        vec![0x3f80u16, 0x4000, 0xbf80, 0x3f00],
        vec![0xbf80, 0x3f80, 0x4040, 0x3f00],
    ];
    let (y0, d0, wl0, ws0) = forward_linear(&layer, &x0, 600);
    let (b0, s0) = salts_for(&wl0, 0x61);
    let (rec0, state0) = prove_stage_b_anchor_layer(
        &layer.anchor,
        &layer.context,
        &x0,
        &y0,
        &d0,
        &CpuReferenceGpuBackend,
        &layer.packed_weights,
        &layer.weight_tree,
        &layer.columns.as_slice(),
        layer.w_succ_salts.clone(),
        &wl0,
        &ws0,
        b0,
        s0,
        false,
        &limits,
    )
    .unwrap();
    let commit0 = layer
        .anchor
        .verify_stage_b_committed_projection(&layer.context, &x0, &rec0, &wl0, &ws0, &limits)
        .unwrap();

    let honest_out: Vec<Vec<u16>> = y0
        .iter()
        .map(|row| {
            row.iter()
                .map(|&w| canonical_unary_output(Bf16Unary::Silu, w))
                .collect()
        })
        .collect();
    let (wl_u, ws_u) = default_witness_pcs_schedule(1, commit0.padded_rows, 700);

    // 1. Prover rejects output off by >= 2 ULPs, flipped sign, or NaN/Inf.
    for forged_word in [
        honest_out[0][0].wrapping_add(2),
        honest_out[0][0] ^ 0x8000,
        0x7fc0,
        0x7f80,
    ] {
        let mut bad_out = honest_out.clone();
        bad_out[0][0] = forged_word;
        let (bu, su) = salts_for(&wl_u, 0x71);
        let (_, in_su) = salts_for(&wl0, 0x75);
        assert!(prove_stage_b_unary_link(
            Bf16Unary::Silu,
            &state0,
            &bad_out,
            in_su,
            &wl_u,
            &ws_u,
            bu,
            su,
            &limits,
        )
        .is_err());
    }

    // 2. Honest proof passes, then byte-flips across every OBRU section fail verification.
    let (bu, su) = salts_for(&wl_u, 0x71);
    let (_, in_su) = salts_for(&wl0, 0x75);
    let (rec_u, _) = prove_stage_b_unary_link(
        Bf16Unary::Silu,
        &state0,
        &honest_out,
        in_su,
        &wl_u,
        &ws_u,
        bu,
        su,
        &limits,
    )
    .unwrap();
    verify_stage_b_unary_link(
        Bf16Unary::Silu,
        &commit0,
        &wl0,
        &ws0,
        &rec_u,
        &wl_u,
        &ws_u,
        &limits,
    )
    .unwrap();

    let n = rec_u.obru.len();
    for pos in [16 + 10, 16 + 80, 16 + 150, n / 3, (2 * n) / 3, n - 1] {
        let mut bad = rec_u.clone();
        bad.obru[pos] ^= 0x01;
        assert!(verify_stage_b_unary_link(
            Bf16Unary::Silu,
            &commit0,
            &wl0,
            &ws0,
            &bad,
            &wl_u,
            &ws_u,
            &limits,
        )
        .is_err());
    }
}

#[cfg(feature = "proving")]
#[test]
fn nc21_3_eval_prefix_eq1_exhaustive_and_high_bits_unary_link() {
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::carry_collapse::build_eq_table_lsb;
    use oboro::ir::native_fp::Bf16Unary;
    use oboro::public_bf16_projection::stage_b_chain::prove_stage_b_anchor_layer;
    use oboro::public_bf16_projection::stage_b_unary::{
        eval_prefix_eq1, prove_stage_b_unary_link, verify_stage_b_unary_link,
    };
    use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;

    // 1. Exhaustive brute-force check of O(n) eval_prefix_eq1 across n = 0..=4 and all live in 0..=2^n.
    for n in 0..=4usize {
        let r: Vec<F> = (0..n)
            .map(|i| {
                let mut limbs = [M31::ZERO; 16];
                for (c, dst) in limbs.iter_mut().enumerate() {
                    *dst = M31::new(29 + (i as u32) * 41 + (c as u32) * 13);
                }
                F::from_m31_limbs(limbs)
            })
            .collect();
        let eq = build_eq_table_lsb(&r);
        for live in 0..=(1usize << n) {
            let naive: F = (0..live).fold(F::ZERO, |acc, i| acc + eq[i]);
            assert_eq!(eval_prefix_eq1(live, &r), naive);
        }
    }

    // 2. High-bits > 0 (n = 7 -> padded_rows = 128, low_bits = 6, h_len = 2) end-to-end OBRU v1!
    let limits = WireLimits::default();
    let layer = build_layer(
        8,
        4,
        2,
        vec![0x3f80u16, 0xbf80, 0x4000, 0x3f00]
            .into_iter()
            .cycle()
            .take(32)
            .collect(),
        150,
        0,
    );
    let x0: Vec<Vec<u16>> = (0..16)
        .map(|p| {
            if p % 2 == 0 {
                vec![0x3f80, 0x4000, 0xbf80, 0x3f00]
            } else {
                vec![0xbf80, 0x3f80, 0x4040, 0x0000]
            }
        })
        .collect();
    let (y0, d0, wl0, ws0) = forward_linear(&layer, &x0, 800);
    let (b0, s0) = salts_for(&wl0, 0x81);
    let (rec0, state0) = prove_stage_b_anchor_layer(
        &layer.anchor,
        &layer.context,
        &x0,
        &y0,
        &d0,
        &CpuReferenceGpuBackend,
        &layer.packed_weights,
        &layer.weight_tree,
        &layer.columns.as_slice(),
        layer.w_succ_salts.clone(),
        &wl0,
        &ws0,
        b0,
        s0,
        false,
        &limits,
    )
    .unwrap();
    let commit0 = layer
        .anchor
        .verify_stage_b_committed_projection(&layer.context, &x0, &rec0, &wl0, &ws0, &limits)
        .unwrap();

    let out_words: Vec<Vec<u16>> = y0
        .iter()
        .map(|row| {
            row.iter()
                .map(|&w| canonical_unary_output(Bf16Unary::Sigmoid, w))
                .collect()
        })
        .collect();
    let (wl_u, ws_u) = default_witness_pcs_schedule(1, commit0.padded_rows, 850);
    assert!(wl_u[0].log_cols < 7, "exercise high_bits > 0 on out_wit");
    let (bu, su) = salts_for(&wl_u, 0x85);
    let (_, in_su) = salts_for(&wl0, 0x89);
    let (rec_u, state_u) = prove_stage_b_unary_link(
        Bf16Unary::Sigmoid,
        &state0,
        &out_words,
        in_su,
        &wl_u,
        &ws_u,
        bu,
        su,
        &limits,
    )
    .unwrap();
    let verified = verify_stage_b_unary_link(
        Bf16Unary::Sigmoid,
        &commit0,
        &wl0,
        &ws0,
        &rec_u,
        &wl_u,
        &ws_u,
        &limits,
    )
    .unwrap();
    assert_eq!(verified, state_u.commitment);
}

#[test]
fn nc21_4_obru_wire_header_zk_flag_noncanonical_and_trailing_bytes_rejected() {
    let limits = WireLimits::default();
    let make_frame = |magic: [u8; 4], version: u16, reserved: [u8; 2], payload: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(&magic);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&reserved);
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
        out
    };

    let mut payload = vec![3u8, 0, 0, 0]; // Silu, flags=0, pad=[0, 0]
    payload.extend_from_slice(&1u32.to_le_bytes()); // live_rows = 1
    payload.extend_from_slice(&[0u8; 64 * 2]); // wit_root_out, pair_mu_root
    payload.extend_from_slice(&1u32.to_le_bytes()); // mu_len = 1
    payload.extend_from_slice(&0u32.to_le_bytes()); // key = (0, 0)
    payload.extend_from_slice(&1u32.to_le_bytes()); // count = 1
    payload.extend_from_slice(&[0u8; F::WIRE_BYTES * 2]); // gkr root
    payload.extend_from_slice(&0u32.to_le_bytes()); // layers_len = 0
    payload.extend_from_slice(&[0u8; F::WIRE_BYTES * 2]); // x_at_r_lut, y_at_r_lut
    payload.extend_from_slice(&1u32.to_le_bytes()); // in_pcs_len = 1
    payload.push(0xAA);
    payload.extend_from_slice(&1u32.to_le_bytes()); // out_pcs_len = 1
    payload.push(0xBB);

    // Valid synthetic frame decodes cleanly.
    decode_obru_v1(&make_frame(*b"OBRU", 1, [0, 0], &payload), &limits).unwrap();

    // 1. Wrong magic / version / reserved header bytes rejected.
    assert!(decode_obru_v1(&make_frame(*b"OBRL", 1, [0, 0], &payload), &limits).is_err());
    assert!(decode_obru_v1(&make_frame(*b"OBRU", 2, [0, 0], &payload), &limits).is_err());
    assert!(decode_obru_v1(&make_frame(*b"OBRU", 1, [0, 1], &payload), &limits).is_err());

    // 2. Unknown op tag (0, 4) rejected.
    for bad_op in [0u8, 4] {
        let mut p = payload.clone();
        p[0] = bad_op;
        assert!(decode_obru_v1(&make_frame(*b"OBRU", 1, [0, 0], &p), &limits).is_err());
    }

    // 3. ZK_TV0 -> ConfidentialProfileUnavailable; unknown flag 0x80 -> InvalidRegimeFlags.
    let mut zk_p = payload.clone();
    zk_p[1] = RegimeFlags::ZK_TV0;
    assert!(matches!(
        decode_obru_v1(&make_frame(*b"OBRU", 1, [0, 0], &zk_p), &limits).unwrap_err(),
        OboroError::Verify(VerifyError::ConfidentialProfileUnavailable)
    ));
    let mut flag_p = payload.clone();
    flag_p[1] = 0x80;
    assert!(matches!(
        decode_obru_v1(&make_frame(*b"OBRU", 1, [0, 0], &flag_p), &limits).unwrap_err(),
        OboroError::Wire(WireError::InvalidRegimeFlags { flags: 0x80 })
    ));

    // 4. Non-zero body padding byte rejected.
    let mut pad_p = payload.clone();
    pad_p[2] = 1;
    assert!(decode_obru_v1(&make_frame(*b"OBRU", 1, [0, 0], &pad_p), &limits).is_err());

    // 5. Noncanonical M31_PRIME in x_at_r_lut rejected.
    let mut noncanon = payload.clone();
    let x_off = 4 + 4 + 128 + 4 + 8 + 2 * F::WIRE_BYTES + 4;
    noncanon[x_off..x_off + 4].copy_from_slice(&M31_PRIME.to_le_bytes());
    assert!(decode_obru_v1(&make_frame(*b"OBRU", 1, [0, 0], &noncanon), &limits).is_err());

    // 6. Trailing byte rejected.
    let mut trailing = payload.clone();
    trailing.push(0x00);
    assert!(decode_obru_v1(&make_frame(*b"OBRU", 1, [0, 0], &trailing), &limits).is_err());
}

#[test]
fn nc21_5_obru_v2_version_separation_compact_gkr_and_pair_mu_guards_rejected() {
    let limits = WireLimits::default();
    let make_frame = |magic: [u8; 4], version: u16, reserved: [u8; 2], payload: &[u8]| -> Vec<u8> {
        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(&magic);
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&reserved);
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(payload);
        out
    };

    let build_payload = |mu_len: u32, mu_bytes: &[u8]| -> Vec<u8> {
        let mut p = vec![3u8, 0, 0, 0]; // Silu, flags=0, pad=[0, 0]
        p.extend_from_slice(&1u32.to_le_bytes()); // live_rows = 1
        p.extend_from_slice(&[0u8; 64 * 2]); // wit_root_out, pair_mu_root
        p.extend_from_slice(&mu_len.to_le_bytes());
        p.extend_from_slice(mu_bytes);
        // depth-0 CompactRangeLookupGkrProof: root (2 * 62 B) + layers_len (0u8)
        p.extend_from_slice(&[0u8; EXT16_PACKED_BYTES * 2]);
        p.push(0u8);
        p.extend_from_slice(&[0u8; EXT16_PACKED_BYTES * 2]); // x_at_r_lut, y_at_r_lut
        p.extend_from_slice(&1u32.to_le_bytes()); // in_pcs_len = 1
        p.push(0xAA);
        p.extend_from_slice(&1u32.to_le_bytes()); // out_pcs_len = 1
        p.push(0xBB);
        p
    };

    // Valid synthetic OBRU v2: 1 pair (key=0 -> 0x00, count=1 -> count-1=0 -> 0x00).
    let payload = build_payload(1, &[0x00, 0x00]);
    let valid_obru_v2 = make_frame(*b"OBRU", 2, [0, 0], &payload);
    let dec = decode_obru_v2(&valid_obru_v2, &limits).unwrap();
    assert_eq!(dec.pair_mu, vec![(0, 1)]);

    // 1. Strict magic & version separation.
    assert!(decode_obru_v1(&valid_obru_v2, &limits).is_err());
    assert!(decode_obru_v2(&make_frame(*b"OBRL", 2, [0, 0], &payload), &limits).is_err());
    assert!(decode_obru_v2(&make_frame(*b"OBRU", 1, [0, 0], &payload), &limits).is_err());
    assert!(decode_obru_v2(&make_frame(*b"OBRU", 3, [0, 0], &payload), &limits).is_err());
    assert!(decode_obru_v2(&make_frame(*b"OBRU", 2, [0, 1], &payload), &limits).is_err());

    // 2. Unknown op, ZK_TV0, unknown flag, non-zero body pad, live_rows == 0.
    for bad_op in [0u8, 4] {
        let mut p = payload.clone();
        p[0] = bad_op;
        assert!(decode_obru_v2(&make_frame(*b"OBRU", 2, [0, 0], &p), &limits).is_err());
    }
    let mut zk_p = payload.clone();
    zk_p[1] = RegimeFlags::ZK_TV0;
    assert!(matches!(
        decode_obru_v2(&make_frame(*b"OBRU", 2, [0, 0], &zk_p), &limits).unwrap_err(),
        OboroError::Verify(VerifyError::ConfidentialProfileUnavailable)
    ));
    let mut flag_p = payload.clone();
    flag_p[1] = 0x80;
    assert!(matches!(
        decode_obru_v2(&make_frame(*b"OBRU", 2, [0, 0], &flag_p), &limits).unwrap_err(),
        OboroError::Wire(WireError::InvalidRegimeFlags { flags: 0x80 })
    ));
    let mut pad_p = payload.clone();
    pad_p[2] = 1;
    assert!(decode_obru_v2(&make_frame(*b"OBRU", 2, [0, 0], &pad_p), &limits).is_err());
    let mut zero_live = payload.clone();
    zero_live[4..8].copy_from_slice(&0u32.to_le_bytes());
    assert!(decode_obru_v2(&make_frame(*b"OBRU", 2, [0, 0], &zero_live), &limits).is_err());

    // 3. pair_mu guards: mu_len == 0, overlong ULEB128 gap/cnt, key overflow, count > 2^27.
    assert!(decode_obru_v2(
        &make_frame(*b"OBRU", 2, [0, 0], &build_payload(0, &[])),
        &limits
    )
    .is_err());
    assert!(decode_obru_v2(
        &make_frame(*b"OBRU", 2, [0, 0], &build_payload(1, &[0x80, 0x00, 0x00])),
        &limits
    )
    .is_err());
    assert!(decode_obru_v2(
        &make_frame(*b"OBRU", 2, [0, 0], &build_payload(1, &[0x00, 0x80, 0x00])),
        &limits
    )
    .is_err());
    // Key overflow: first key = u32::MAX ([0xff, 0xff, 0xff, 0xff, 0x0f]), second entry -> prev + 1 overflows u32!
    assert!(decode_obru_v2(
        &make_frame(
            *b"OBRU",
            2,
            [0, 0],
            &build_payload(2, &[0xff, 0xff, 0xff, 0xff, 0x0f, 0x00, 0x00, 0x00]),
        ),
        &limits,
    )
    .is_err());
    // Count > MAX_LOOKUP_PARTITION_SIZE (2^27): cnt_m1 = 2^27 -> [0x80, 0x80, 0x80, 0x40] -> cnt = 2^27 + 1 rejected!
    assert!(decode_obru_v2(
        &make_frame(
            *b"OBRU",
            2,
            [0, 0],
            &build_payload(1, &[0x00, 0x80, 0x80, 0x80, 0x40]),
        ),
        &limits,
    )
    .is_err());

    // 4. Noncanonical M31_PRIME in packed 31-bit x_at_r_lut & trailing byte rejected.
    let x_off = 4 + 4 + 128 + 4 + 2 + 2 * EXT16_PACKED_BYTES + 1;
    let mut bad_x = payload.clone();
    bad_x[x_off] = 0xff;
    bad_x[x_off + 1] = 0xff;
    bad_x[x_off + 2] = 0xff;
    bad_x[x_off + 3] = 0x7f;
    assert!(decode_obru_v2(&make_frame(*b"OBRU", 2, [0, 0], &bad_x), &limits).is_err());
    let mut trailing = valid_obru_v2.clone();
    trailing.push(0x00);
    assert!(decode_obru_v2(&trailing, &limits).is_err());

    // 5. End-to-end version downgrade & strict byte-reduction check under `proving`.
    #[cfg(feature = "proving")]
    {
        use oboro::cuda::CpuReferenceGpuBackend;
        use oboro::ir::native_fp::Bf16Unary;
        use oboro::public_bf16_projection::stage_b_chain::prove_stage_b_anchor_layer;
        use oboro::public_bf16_projection::stage_b_unary::{
            prove_stage_b_unary_link, verify_stage_b_unary_link,
        };
        use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;

        let layer = build_layer(
            8,
            4,
            2,
            vec![0x3f80u16, 0xbf80, 0x4000, 0x3f00]
                .into_iter()
                .cycle()
                .take(32)
                .collect(),
            155,
            0,
        );
        let x0: Vec<Vec<u16>> = (0..16)
            .map(|p| {
                if p % 2 == 0 {
                    vec![0x3f80, 0x4000, 0xbf80, 0x3f00]
                } else {
                    vec![0xbf80, 0x3f80, 0x4040, 0x0000]
                }
            })
            .collect();
        let (y0, d0, wl0, ws0) = forward_linear(&layer, &x0, 810);
        let (b0, s0) = salts_for(&wl0, 0x82);
        let (rec0, state0) = prove_stage_b_anchor_layer(
            &layer.anchor,
            &layer.context,
            &x0,
            &y0,
            &d0,
            &CpuReferenceGpuBackend,
            &layer.packed_weights,
            &layer.weight_tree,
            &layer.columns.as_slice(),
            layer.w_succ_salts.clone(),
            &wl0,
            &ws0,
            b0,
            s0,
            false,
            &limits,
        )
        .unwrap();
        let commit0 = layer
            .anchor
            .verify_stage_b_committed_projection(&layer.context, &x0, &rec0, &wl0, &ws0, &limits)
            .unwrap();
        let out_words: Vec<Vec<u16>> = y0
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&w| canonical_unary_output(Bf16Unary::Silu, w))
                    .collect()
            })
            .collect();
        let (wl_u, ws_u) = default_witness_pcs_schedule(1, commit0.padded_rows, 860);
        let (bu, su) = salts_for(&wl_u, 0x86);
        let (_, in_su) = salts_for(&wl0, 0x8a);
        let (rec_u, _) = prove_stage_b_unary_link(
            Bf16Unary::Silu,
            &state0,
            &out_words,
            in_su,
            &wl_u,
            &ws_u,
            bu,
            su,
            &limits,
        )
        .unwrap();

        assert_eq!(u16::from_le_bytes([rec_u.obru[4], rec_u.obru[5]]), 2);
        let dec_u = decode_obru_v2(&rec_u.obru, &limits).unwrap();
        let v1_non_pcs = 16
            + 4
            + 4
            + 128
            + 4
            + dec_u.pair_mu.len() * 8
            + 2 * F::WIRE_BYTES
            + 4
            + dec_u
                .unary_lut_gkr
                .layers
                .iter()
                .map(|l| 4 + l.rounds.len() * 4 * F::WIRE_BYTES + 4 * F::WIRE_BYTES)
                .sum::<usize>()
            + 2 * F::WIRE_BYTES;
        let v2_non_pcs =
            rec_u.obru.len() - (4 + dec_u.in_pcs_body.len() + 4 + dec_u.out_pcs_body.len());
        assert!(
            v2_non_pcs < v1_non_pcs,
            "OBRU v2 non-PCS ({v2_non_pcs} B) must beat OBRU v1 ({v1_non_pcs} B)"
        );

        // Downgrading OBRU v2 version header to v1 MUST fail-closed!
        let mut bad_v1 = rec_u.clone();
        bad_v1.obru[4..6].copy_from_slice(&1u16.to_le_bytes());
        assert!(verify_stage_b_unary_link(
            Bf16Unary::Silu,
            &commit0,
            &wl0,
            &ws0,
            &bad_v1,
            &wl_u,
            &ws_u,
            &limits,
        )
        .is_err());
    }
}
