//! Mandatory constructive negative controls (`nc22_1`..`nc22_4`) for RFC-0015 Stage B
//! committed BF16 elementwise product (`OBRP` v1: `Z[i] = R_CR(A[i] * B[i])`) and the
//! complete end-to-end Llama SwiGLU MLP block (`X -> {Gate, Up} -> SiLU(Gate) -> SiLU*Up -> Down`)
//! with **ZERO hidden-layer `OBRY` frames and ZERO `OBPC` diagonals**!

#[cfg(feature = "proving")]
use oboro::core::{sha512, M31};
use oboro::core::{Ext16M31 as F, RegimeFlags, WireError, WireLimits, M31_PRIME};
use oboro::public_bf16_projection::stage_b_swiglu::{
    decode_obrp_v1, stage_b_swiglu_interactive_error, verify_swiglu_integer_spans,
    MAX_OBRP_PADDED_ROWS, OBRP_NUM_COLS,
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
struct SwigluChainLayer {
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
) -> SwigluChainLayer {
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
    SwigluChainLayer {
        anchor,
        w_words,
        packed_weights,
        weight_tree,
        columns,
        w_succ_salts,
        context: PublicProjectionContext {
            registry_sha512: [0x61; 64],
            request_sha512: [0x62; 64],
            source_slot: slot,
            output_row_offset: 0,
        },
    }
}

#[cfg(feature = "proving")]
#[allow(clippy::type_complexity)]
fn forward_linear(
    layer: &SwigluChainLayer,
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
    let (wit_levels, wit_source_ids) = default_witness_pcs_schedule(
        probe.committed_column_count() + 1,
        probe.padded_rows,
        wit_source_base,
    );
    (served, diags, wit_levels, wit_source_ids)
}

#[cfg(feature = "proving")]
fn salts_for(
    levels: &[oboro::pcs::LigeritoLevelSpec],
    seed: u8,
) -> (Vec<[u8; 64]>, Vec<Vec<[u8; 64]>>) {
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
fn build_single_col_committed_state(
    words: &[u16],
    live_rows: usize,
    rows: usize,
    positions: usize,
    wit_levels: Vec<oboro::pcs::LigeritoLevelSpec>,
    wit_source_ids: Vec<u32>,
    salt_seed: u8,
) -> oboro::public_bf16_projection::stage_b_chain::StageBCommittedLayerState {
    use oboro::pcs::{CircleFftPlan, SaltedMerkleTree512};
    use oboro::public_bf16_projection::stage_b::StageBVerifiedCommitment;
    use oboro::public_bf16_projection::stage_b_chain::StageBCommittedLayerState;
    use oboro::public_bf16_projection::succinct::WitnessCommitment;

    let padded_rows = live_rows.next_power_of_two();
    assert_eq!(words.len(), padded_rows);
    let n = padded_rows.ilog2() as usize;
    let low_bits = wit_levels[0].log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    let h_len = 1usize << high_bits;
    let phys_cols = 1usize << low_bits;
    let y_words: Vec<M31> = words.iter().map(|&w| M31::new(u32::from(w))).collect();
    let mut coeff_rows = vec![vec![M31::ZERO; phys_cols]; h_len];
    for (h, dst) in coeff_rows.iter_mut().enumerate() {
        let base = h << low_bits;
        let take = padded_rows.saturating_sub(base).min(phys_cols);
        dst[..take].copy_from_slice(&y_words[base..base + take]);
    }
    let depth = wit_levels[0].log_cols + wit_levels[0].blowup_bits;
    let fft = CircleFftPlan::new(depth).unwrap();
    let domain = fft.domain_size();
    let mut encoded_columns = vec![vec![M31::ZERO; h_len]; domain];
    let mut evals = vec![M31::ZERO; domain];
    for (r, row) in coeff_rows.iter().enumerate() {
        fft.forward_eval_m31(row, &mut evals).unwrap();
        for (&v, dst_col) in evals.iter().zip(&mut encoded_columns) {
            dst_col[r] = v;
        }
    }
    let base_salts = vec![[salt_seed; 64]; domain];
    let tree = SaltedMerkleTree512::build(wit_source_ids[0], &encoded_columns, base_salts).unwrap();
    let wit_root = tree.root();
    StageBCommittedLayerState {
        commitment: StageBVerifiedCommitment {
            wit_root,
            pushforward_root: [salt_seed; 64],
            y_col_index: 0,
            live_rows,
            padded_rows,
        },
        wit_commit: WitnessCommitment {
            coeff_rows,
            tree,
            encoded_columns,
        },
        y_words,
        rows,
        positions,
        wit_levels,
        wit_source_ids,
    }
}

/// `nc22_1`: Full end-to-end Llama-style SwiGLU MLP block
/// (`X -> {Gate, Up} [OBRB] -> SiLU(Gate) [OBRU] -> SiLU(Gate) * Up [OBRP] -> Down [OBRL]`)
/// across ragged `P = 3` positions and ragged intermediate width `3` (in `r_pow2 = 4`) with
/// **ZERO hidden `OBRY` frames and ZERO `OBPC` diagonals**! Rejects swapped `(a, b)` commitments,
/// substituted `Gate` vs `SiLU(Gate)` commitments, tampered `wit_root`/`y_col_index`, and tampered
/// `OBRP` -> `Down` link!
#[cfg(feature = "proving")]
#[test]
fn nc22_1_full_swiglu_mlp_block_gate_up_silu_mul_down_zero_obry_end_to_end() {
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::Bf16Unary;
    use oboro::public_bf16_projection::stage_b_chain::{
        prove_stage_b_anchor_layer, prove_stage_b_chained_layer, verify_stage_b_chained_layer,
    };
    use oboro::public_bf16_projection::stage_b_swiglu::{
        bf16_mul_exact, prove_stage_b_swiglu_product, verify_stage_b_swiglu_product, OBRP_NUM_COLS,
        OBRP_Y_COL_INDEX,
    };
    use oboro::public_bf16_projection::stage_b_unary::{
        prove_stage_b_unary_link, verify_stage_b_unary_link,
    };
    use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;

    let limits = WireLimits::default();
    let gpu = CpuReferenceGpuBackend;

    // Ragged MLP: input d = 4 -> intermediate f = 3 (padded to r_pow2 = 4) -> output d = 4, P = 3.
    let w_gate = vec![
        0x3F80u16, 0xBF00, 0x3FC0, 0x3E80, // row 0: [1.0, -0.5, 1.5, 0.25]
        0xBF80, 0x3F40, 0xBE80, 0x4000, // row 1: [-1.0, 0.75, -0.25, 2.0]
        0x3F00, 0x3F80, 0xBF40, 0x3E00, // row 2: [0.5, 1.0, -0.75, 0.125]
    ];
    let w_up = vec![
        0x3F40u16, 0x3F80, 0xBF00, 0x4000, // row 0: [0.75, 1.0, -0.5, 2.0]
        0x3F00, 0xBF80, 0x3FC0, 0x3F00, // row 1: [0.5, -1.0, 1.5, 0.5]
        0xBF40, 0x3E80, 0x3F80, 0xBF80, // row 2: [-0.75, 0.25, 1.0, -1.0]
    ];
    let w_down = vec![
        0x3F80u16, 0x3F00, 0xBF40, // row 0
        0xBF00, 0x3FC0, 0x3F80, // row 1
        0x3F40, 0xBF80, 0x3E80, // row 2
        0x3E80, 0x3F40, 0x4000, // row 3
    ];
    let gate_layer = build_layer(3, 4, 1, w_gate, 210, 0);
    let up_layer = build_layer(3, 4, 1, w_up, 220, 1);
    let down_layer = build_layer(4, 3, 1, w_down, 230, 2);

    let x_pos = vec![
        vec![0x3F80u16, 0x3F00, 0xBF40, 0x3FC0],
        vec![0xBF80, 0x4000, 0x3E80, 0xBF00],
        vec![0x3F40, 0xBF80, 0x3F80, 0x0000],
    ];

    // 1. Anchor layer Gate = X * W_gate (OBRB, 0 B OBRY)
    let (gate_y, gate_d, gate_w_lvls, gate_w_ids) = forward_linear(&gate_layer, &x_pos, 310);
    let (g_base, g_succ) = salts_for(&gate_w_lvls, 0x11);
    let (gate_rcpt, gate_state) = prove_stage_b_anchor_layer(
        &gate_layer.anchor,
        &gate_layer.context,
        &x_pos,
        &gate_y,
        &gate_d,
        &gpu,
        &gate_layer.packed_weights,
        &gate_layer.weight_tree,
        &gate_layer.columns.as_slice(),
        gate_layer.w_succ_salts.clone(),
        &gate_w_lvls,
        &gate_w_ids,
        g_base,
        g_succ,
        false,
        &limits,
    )
    .unwrap();
    let gate_commit = gate_layer
        .anchor
        .verify_stage_b_committed_projection(
            &gate_layer.context,
            &x_pos,
            &gate_rcpt,
            &gate_w_lvls,
            &gate_w_ids,
            &limits,
        )
        .unwrap();

    // 2. Anchor layer Up = X * W_up (OBRB, 0 B OBRY)
    let (up_y, up_d, up_w_lvls, up_w_ids) = forward_linear(&up_layer, &x_pos, 320);
    let (u_base, u_succ) = salts_for(&up_w_lvls, 0x22);
    let (up_rcpt, up_state) = prove_stage_b_anchor_layer(
        &up_layer.anchor,
        &up_layer.context,
        &x_pos,
        &up_y,
        &up_d,
        &gpu,
        &up_layer.packed_weights,
        &up_layer.weight_tree,
        &up_layer.columns.as_slice(),
        up_layer.w_succ_salts.clone(),
        &up_w_lvls,
        &up_w_ids,
        u_base,
        u_succ,
        false,
        &limits,
    )
    .unwrap();
    let up_commit = up_layer
        .anchor
        .verify_stage_b_committed_projection(
            &up_layer.context,
            &x_pos,
            &up_rcpt,
            &up_w_lvls,
            &up_w_ids,
            &limits,
        )
        .unwrap();

    // 3. Unary link H_silu = SiLU(Gate) (OBRU, 0 B OBRY)
    let silu_y: Vec<Vec<u16>> = gate_y
        .iter()
        .map(|row| {
            row.iter()
                .map(|&w| canonical_unary_output(Bf16Unary::Silu, w))
                .collect()
        })
        .collect();
    let (silu_w_lvls, silu_w_ids) = default_witness_pcs_schedule(1, gate_commit.padded_rows, 330);
    let (_, g_open_succ) = salts_for(&gate_w_lvls, 0x31);
    let (s_base, s_succ) = salts_for(&silu_w_lvls, 0x33);
    let (silu_rcpt, silu_state) = prove_stage_b_unary_link(
        Bf16Unary::Silu,
        &gate_state,
        &silu_y,
        g_open_succ,
        &silu_w_lvls,
        &silu_w_ids,
        s_base,
        s_succ,
        &limits,
    )
    .unwrap();
    let silu_commit = verify_stage_b_unary_link(
        Bf16Unary::Silu,
        &gate_commit,
        &gate_w_lvls,
        &gate_w_ids,
        &silu_rcpt,
        &silu_w_lvls,
        &silu_w_ids,
        &limits,
    )
    .unwrap();

    // 4. Committed BF16 SwiGLU product H_mul = SiLU(Gate) * Up (OBRP v1, 0 B OBRY!)
    let (mul_w_lvls, mul_w_ids) =
        default_witness_pcs_schedule(OBRP_NUM_COLS, silu_commit.padded_rows, 340);
    let (_, s_open_succ) = salts_for(&silu_w_lvls, 0x41);
    let (_, u_open_succ) = salts_for(&up_w_lvls, 0x42);
    let (m_base, m_succ) = salts_for(&mul_w_lvls, 0x44);
    let (mul_rcpt, mul_state) = prove_stage_b_swiglu_product(
        &silu_state,
        &up_state,
        s_open_succ,
        u_open_succ,
        &mul_w_lvls,
        &mul_w_ids,
        m_base,
        m_succ,
        &limits,
    )
    .unwrap();
    let mul_commit = verify_stage_b_swiglu_product(
        &silu_commit,
        &silu_w_lvls,
        &silu_w_ids,
        &up_commit,
        &up_w_lvls,
        &up_w_ids,
        &mul_rcpt,
        &mul_w_lvls,
        &mul_w_ids,
        &limits,
    )
    .unwrap();
    assert_eq!(mul_commit.y_col_index, OBRP_Y_COL_INDEX);
    assert_eq!(mul_commit.live_rows, 12);
    assert_eq!(mul_commit.padded_rows, 16);

    // Confirm mul_state.y_words matches clear reference bit-for-bit & zero on padded rows!
    let mul_y_ref: Vec<Vec<u16>> = silu_y
        .iter()
        .zip(&up_y)
        .map(|(sa, ub)| {
            sa.iter()
                .zip(ub)
                .map(|(&a, &b)| bf16_mul_exact(a, b).unwrap())
                .collect()
        })
        .collect();
    for (p, row) in mul_y_ref.iter().enumerate() {
        for (o, &expected) in row.iter().enumerate() {
            assert_eq!(mul_state.y_words[p * 4 + o].value() as u16, expected);
        }
        assert_eq!(mul_state.y_words[p * 4 + 3], M31::ZERO);
    }
    for &w in &mul_state.y_words[12..16] {
        assert_eq!(w, M31::ZERO);
    }

    // 5. Chained Down projection Out = H_mul * W_down (OBRL, 0 B OBRY & 0 B OBPC!)
    let (down_y, down_d, down_w_lvls, down_w_ids) = forward_linear(&down_layer, &mul_y_ref, 350);
    let (_, m_open_succ) = salts_for(&mul_w_lvls, 0x51);
    let (d_base, d_succ) = salts_for(&down_w_lvls, 0x55);
    let (down_rcpt, down_state) = prove_stage_b_chained_layer(
        &down_layer.anchor,
        &down_layer.context,
        &mul_state,
        &mul_y_ref,
        &down_y,
        &down_d,
        &gpu,
        &down_layer.packed_weights,
        &down_layer.weight_tree,
        &down_layer.columns.as_slice(),
        down_layer.w_succ_salts.clone(),
        m_open_succ,
        &down_w_lvls,
        &down_w_ids,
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
        &mul_w_lvls,
        &mul_w_ids,
        &down_rcpt,
        &down_w_lvls,
        &down_w_ids,
        &limits,
    )
    .unwrap();
    assert_eq!(down_commit.wit_root, down_state.commitment.wit_root);
    assert_eq!(down_commit.live_rows, 12);

    // Constructive negative controls on the full SwiGLU MLP block:
    // (a) Swapping (a_commit, b_commit) MUST fail!
    assert!(verify_stage_b_swiglu_product(
        &up_commit,
        &up_w_lvls,
        &up_w_ids,
        &silu_commit,
        &silu_w_lvls,
        &silu_w_ids,
        &mul_rcpt,
        &mul_w_lvls,
        &mul_w_ids,
        &limits,
    )
    .is_err());
    // (b) Substituting Gate commit instead of SiLU(Gate) commit MUST fail!
    assert!(verify_stage_b_swiglu_product(
        &gate_commit,
        &gate_w_lvls,
        &gate_w_ids,
        &up_commit,
        &up_w_lvls,
        &up_w_ids,
        &mul_rcpt,
        &mul_w_lvls,
        &mul_w_ids,
        &limits,
    )
    .is_err());
    // (c) Tampering wit_root or y_col_index on a_commit / b_commit MUST fail!
    let mut bad_a = silu_commit.clone();
    bad_a.wit_root[0] ^= 0x01;
    assert!(verify_stage_b_swiglu_product(
        &bad_a,
        &silu_w_lvls,
        &silu_w_ids,
        &up_commit,
        &up_w_lvls,
        &up_w_ids,
        &mul_rcpt,
        &mul_w_lvls,
        &mul_w_ids,
        &limits,
    )
    .is_err());
    let mut bad_b = up_commit.clone();
    bad_b.y_col_index = bad_b.y_col_index.saturating_sub(1);
    assert!(verify_stage_b_swiglu_product(
        &silu_commit,
        &silu_w_lvls,
        &silu_w_ids,
        &bad_b,
        &up_w_lvls,
        &up_w_ids,
        &mul_rcpt,
        &mul_w_lvls,
        &mul_w_ids,
        &limits,
    )
    .is_err());
    // (d) Tampering mul_commit.wit_root fed into Down projection MUST fail!
    let mut bad_mul = mul_commit;
    bad_mul.wit_root[31] ^= 0x80;
    assert!(verify_stage_b_chained_layer(
        &down_layer.anchor,
        &down_layer.context,
        &bad_mul,
        &mul_w_lvls,
        &mul_w_ids,
        &down_rcpt,
        &down_w_lvls,
        &down_w_ids,
        &limits,
    )
    .is_err());
}

/// `nc22_2`: Exhaustive boundary torture test for `OBRP` v1 (exact midpoints even/odd, subnormals,
/// subnormal-to-normal carry-out, `sh = 16` underflow rounding UP to `0x0001` vs `sh = 17`
/// underflow to `±0.0`, exact signed-zero `sign_a ^ sign_b`, razor-sharp `0x7F7F` max finite,
/// fail-closed overflow & non-finite rejection, and forged evaluation/round/table attacks).
#[cfg(feature = "proving")]
#[test]
fn nc22_2_bf16_mul_midpoint_subnormal_underflow_overflow_and_signed_zero_forgeries_rejected() {
    use oboro::ir::native_fp::NativeFpError;
    use oboro::public_bf16_projection::stage_b_swiglu::{
        bf16_mul_exact, prove_stage_b_swiglu_product, verify_stage_b_swiglu_product,
        StageBSwigluReceipt, OBRP_NUM_COLS,
    };
    use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;

    let limits = WireLimits::default();
    let pairs: [(u16, u16, u16); 16] = [
        (0x0000, 0x3F80, 0x0000), // +0 * +1 = +0
        (0x8000, 0x3F80, 0x8000), // -0 * +1 = -0
        (0x8000, 0xBF80, 0x0000), // -0 * -1 = +0
        (0x8000, 0x8000, 0x0000), // -0 * -0 = +0
        (0x0001, 0x3F00, 0x0000), // exact midpoint at 0 (even q=0 -> down)
        (0x0003, 0x3F00, 0x0002), // exact midpoint 1.5*2^-133 (odd q=1 -> up to 2)
        (0x0001, 0x3F01, 0x0001), // strictly above midpoint -> 0x0001
        (0x007F, 0x3F80, 0x007F), // max subnormal * 1.0
        (0x007F, 0x4000, 0x00FE), // subnormal * 2.0 -> normal crossing
        (0x1E7F, 0x1DFF, 0x0001), // sh=16 underflow rounding UP to 0x0001
        (0x1DFF, 0x1DFF, 0x0000), // sh=17 strict underflow -> +0
        (0x9DFF, 0x1DFF, 0x8000), // sh=17 strict negative underflow -> -0
        (0x5F96, 0x5F5A, 0x7F7F), // razor-sharp max finite (150*218 = 32700 -> 0x7F7F)
        (0x3FFF, 0x3FFF, 0x407E), // near-2 * near-2 binade rounding
        (0x3F81, 0x3F81, 0x3F82), // normal tie-to-even check
        (0xBF81, 0x3FC0, 0xBFC2), // negative normal * 1.5
    ];
    for &(a, b, expected) in &pairs {
        assert_eq!(bf16_mul_exact(a, b), Ok(expected));
    }

    let a_words: Vec<u16> = pairs.iter().map(|p| p.0).collect();
    let b_words: Vec<u16> = pairs.iter().map(|p| p.1).collect();
    let (in_lvls, a_ids) = default_witness_pcs_schedule(1, 16, 410);
    let (_, b_ids) = default_witness_pcs_schedule(1, 16, 420);
    let (z_lvls, z_ids) = default_witness_pcs_schedule(OBRP_NUM_COLS, 16, 430);

    let a_state =
        build_single_col_committed_state(&a_words, 16, 16, 1, in_lvls.clone(), a_ids.clone(), 0x71);
    let b_state =
        build_single_col_committed_state(&b_words, 16, 16, 1, in_lvls.clone(), b_ids.clone(), 0x72);
    let (_, a_succ) = salts_for(&in_lvls, 0x73);
    let (_, b_succ) = salts_for(&in_lvls, 0x74);
    let (z_base, z_succ) = salts_for(&z_lvls, 0x75);

    let (rcpt, z_state) = prove_stage_b_swiglu_product(
        &a_state, &b_state, a_succ, b_succ, &z_lvls, &z_ids, z_base, z_succ, &limits,
    )
    .unwrap();
    for (i, &(_, _, expected)) in pairs.iter().enumerate() {
        assert_eq!(z_state.y_words[i].value() as u16, expected);
    }
    verify_stage_b_swiglu_product(
        &a_state.commitment,
        &in_lvls,
        &a_ids,
        &b_state.commitment,
        &in_lvls,
        &b_ids,
        &rcpt,
        &z_lvls,
        &z_ids,
        &limits,
    )
    .unwrap();

    // Prover MUST fail-closed on overflow (both razor carry-out 0x7F80 AND high exponent) and NaN/Inf!
    for (bad_a, bad_b, expected_err) in [
        (0x5F9Bu16, 0x5F53u16, NativeFpError::Overflow), // 155*211=32705 -> 0x7F80
        (0x7F7F, 0x4000, NativeFpError::Overflow),       // E_sum >= 1394
        (0x7FC0, 0x3F80, NativeFpError::NonFinite),      // NaN
        (0x3F80, 0xFF80, NativeFpError::NonFinite),      // -Inf
    ] {
        assert_eq!(bf16_mul_exact(bad_a, bad_b), Err(expected_err));
        let mut a_bad = a_words.clone();
        let mut b_bad = b_words.clone();
        a_bad[0] = bad_a;
        b_bad[0] = bad_b;
        let sa = build_single_col_committed_state(
            &a_bad,
            16,
            16,
            1,
            in_lvls.clone(),
            a_ids.clone(),
            0x81,
        );
        let sb = build_single_col_committed_state(
            &b_bad,
            16,
            16,
            1,
            in_lvls.clone(),
            b_ids.clone(),
            0x82,
        );
        let (_, as1) = salts_for(&in_lvls, 0x83);
        let (_, bs1) = salts_for(&in_lvls, 0x84);
        let (zb1, zs1) = salts_for(&z_lvls, 0x85);
        assert!(prove_stage_b_swiglu_product(
            &sa, &sb, as1, bs1, &z_lvls, &z_ids, zb1, zs1, &limits
        )
        .is_err());
    }

    // Flip bytes across key payload regions (wit_root_z, lut_mu_root, mu/GKR/sumcheck/evals) -> ALL rejected!
    let len = rcpt.obrp.len();
    for pos in [
        24usize,     // wit_root_z
        90,          // lut_mu_root
        160,         // dec_mu/exp_mu/r16_mu
        len / 4,     // GKR layers
        len / 2,     // zerocheck/evals/fold
        len * 3 / 4, // PCS openings
        len - 17,    // tail PCS
    ] {
        let mut forged = rcpt.obrp.clone();
        forged[pos] ^= 0x01;
        assert!(
            verify_stage_b_swiglu_product(
                &a_state.commitment,
                &in_lvls,
                &a_ids,
                &b_state.commitment,
                &in_lvls,
                &b_ids,
                &StageBSwigluReceipt { obrp: forged },
                &z_lvls,
                &z_ids,
                &limits,
            )
            .is_err(),
            "tampered OBRP byte at offset {pos} must be rejected"
        );
    }
}

/// `nc22_3`: Exercises `high_bits > 0` (`live_rows = 96`, `padded_rows = 128`, `n = 7`,
/// `low_bits = 4`, `high_bits = 3`, `h_len = 8`) AND self-squaring (`a_commit == b_commit`),
/// asserting exact zeroing of all 32 padded rows and rejecting 1-byte tampers inside each of the
/// three embedded Circle-Ligerito PCS bodies (`z_pcs`, `a_pcs`, `b_pcs`).
#[cfg(feature = "proving")]
#[test]
fn nc22_3_high_bits_nonzero_and_self_square_and_pcs_tamper_rejected() {
    use oboro::pcs::LigeritoLevelSpec;
    use oboro::public_bf16_projection::stage_b_swiglu::{
        bf16_mul_exact, prove_stage_b_swiglu_product, verify_stage_b_swiglu_product,
        StageBSwigluReceipt, OBRP_NUM_COLS,
    };

    let limits = WireLimits::default();
    let live_rows = 96usize;
    let padded_rows = 128usize; // n = 7
    let mut words = vec![0x0000u16; padded_rows];
    let palette = [
        0x3F80u16, 0xBF00, 0x3FC0, 0x4020, 0x007F, 0x8001, 0x8000, 0x3F01,
    ];
    for i in 0..live_rows {
        words[i] = palette[i % palette.len()];
    }

    // Force low_bits = 4 -> high_bits = 7 - 4 = 3 (h_len = 8)!
    let in_lvls = vec![
        LigeritoLevelSpec {
            level: 0,
            log_rows: 3, // col_bits(0) + high_bits(3)
            log_cols: 4,
            blowup_bits: 2,
            cap_depth: 2,
            q_queries: 930,
        },
        LigeritoLevelSpec {
            level: 1,
            log_rows: 1,
            log_cols: 3,
            blowup_bits: 2,
            cap_depth: 2,
            q_queries: 930,
        },
    ];
    let z_lvls = vec![
        LigeritoLevelSpec {
            level: 0,
            log_rows: 7, // col_bits(4) + high_bits(3)
            log_cols: 4,
            blowup_bits: 2,
            cap_depth: 2,
            q_queries: 930,
        },
        LigeritoLevelSpec {
            level: 1,
            log_rows: 1,
            log_cols: 3,
            blowup_bits: 2,
            cap_depth: 2,
            q_queries: 930,
        },
    ];
    let in_ids = vec![510u32, 511];
    let z_ids = vec![520u32, 521];
    let state = build_single_col_committed_state(
        &words,
        live_rows,
        16,
        6,
        in_lvls.clone(),
        in_ids.clone(),
        0x91,
    );
    let (_, a_succ) = salts_for(&in_lvls, 0x92);
    let (_, b_succ) = salts_for(&in_lvls, 0x93);
    let (z_base, z_succ) = salts_for(&z_lvls, 0x94);

    // Self-squaring: a_state == b_state (same wit_root, same y_col_index)!
    let (rcpt, z_state) = prove_stage_b_swiglu_product(
        &state, &state, a_succ, b_succ, &z_lvls, &z_ids, z_base, z_succ, &limits,
    )
    .unwrap();
    for i in 0..live_rows {
        assert_eq!(
            z_state.y_words[i].value() as u16,
            bf16_mul_exact(words[i], words[i]).unwrap()
        );
    }
    for &w in &z_state.y_words[live_rows..padded_rows] {
        assert_eq!(w, M31::ZERO);
    }
    verify_stage_b_swiglu_product(
        &state.commitment,
        &in_lvls,
        &in_ids,
        &state.commitment,
        &in_lvls,
        &in_ids,
        &rcpt,
        &z_lvls,
        &z_ids,
        &limits,
    )
    .unwrap();

    // Locate each of the three PCS bodies inside `rcpt.obrp` and tamper 1 byte in each!
    let dec = decode_obrp_v1(&rcpt.obrp, &limits).unwrap();
    let base_ptr = rcpt.obrp.as_ptr() as usize;
    for (name, slice) in [
        ("z_pcs", dec.z_pcs_body),
        ("a_pcs", dec.a_pcs_body),
        ("b_pcs", dec.b_pcs_body),
    ] {
        let offset = (slice.as_ptr() as usize) - base_ptr + slice.len() / 2;
        let mut forged = rcpt.obrp.clone();
        forged[offset] ^= 0x40;
        assert!(
            verify_stage_b_swiglu_product(
                &state.commitment,
                &in_lvls,
                &in_ids,
                &state.commitment,
                &in_lvls,
                &in_ids,
                &StageBSwigluReceipt { obrp: forged },
                &z_lvls,
                &z_ids,
                &limits,
            )
            .is_err(),
            "tampered {name} body must be rejected"
        );
    }

    // Edge case: `live_rows = 1` (`padded_rows = 1`, `n = 0`) proves and verifies end-to-end!
    let (in_lvls_1, in_ids_1) =
        oboro::public_bf16_projection::succinct::default_witness_pcs_schedule(1, 1, 530);
    let (z_lvls_1, z_ids_1) = oboro::public_bf16_projection::succinct::default_witness_pcs_schedule(
        OBRP_NUM_COLS,
        1,
        540,
    );
    let s1 = build_single_col_committed_state(
        &[0x3FC0u16], // 1.5 -> 1.5 * 1.5 = 2.25 (0x4010)
        1,
        1,
        1,
        in_lvls_1.clone(),
        in_ids_1.clone(),
        0xA1,
    );
    let (_, as1) = salts_for(&in_lvls_1, 0xA2);
    let (_, bs1) = salts_for(&in_lvls_1, 0xA3);
    let (zb1, zs1) = salts_for(&z_lvls_1, 0xA4);
    let (rcpt1, z1) =
        prove_stage_b_swiglu_product(&s1, &s1, as1, bs1, &z_lvls_1, &z_ids_1, zb1, zs1, &limits)
            .unwrap();
    assert_eq!(z1.y_words[0].value() as u16, 0x4010);
    verify_stage_b_swiglu_product(
        &s1.commitment,
        &in_lvls_1,
        &in_ids_1,
        &s1.commitment,
        &in_lvls_1,
        &in_ids_1,
        &rcpt1,
        &z_lvls_1,
        &z_ids_1,
        &limits,
    )
    .unwrap();
    assert_eq!(OBRP_NUM_COLS, 16);
}

/// `nc22_4`: Fail-closed `OBRP` v1 wire header, `ZK_TV0`, body padding, `live_rows`, non-canonical
/// `M31_PRIME` packed `Ext16M31`, and Policy 3 soundness checks (runs under BOTH default AND
/// `--no-default-features --features verifier-only`!).
#[test]
fn nc22_4_obrp_wire_header_zk_flag_noncanonical_and_trailing_bytes_rejected() {
    use oboro::ir::native_fp::carry_collapse::FractionPair;
    use oboro::pcs::LigeritoLevelSpec;
    use oboro::public_bf16_projection::obrs_packed::{
        encode_mu_sparse_compact_into, write_ext16_packed31, CompactCubicRound,
        CompactFractionLayerProof, CompactRangeLookupGkrProof,
    };
    use oboro::public_bf16_projection::stage_b::StageBVerifiedCommitment;
    use oboro::public_bf16_projection::stage_b_swiglu::{
        decode_bf16_mag_entry, decode_exp_table_key, verify_stage_b_swiglu_product,
        StageBSwigluReceipt, BF16_MAG_TABLE_LEN, EXP_TABLE_LEN,
    };

    verify_swiglu_integer_spans().unwrap();
    assert!(decode_bf16_mag_entry(0x7F80).is_none());
    assert!(decode_exp_table_key((1393 << 1) | 1).is_none());

    // Policy 3 interactive error <= 2^-360 verified even in verifier-only mode!
    let lvls = vec![
        LigeritoLevelSpec {
            level: 0,
            log_rows: 4,
            log_cols: 4,
            blowup_bits: 2,
            cap_depth: 2,
            q_queries: 930,
        },
        LigeritoLevelSpec {
            level: 1,
            log_rows: 1,
            log_cols: 3,
            blowup_bits: 2,
            cap_depth: 2,
            q_queries: 930,
        },
    ];
    let eps = stage_b_swiglu_interactive_error(16, &lvls, &lvls, &lvls).unwrap();
    assert!(eps <= 2.0f64.powi(-360));
    assert!(stage_b_swiglu_interactive_error(0, &lvls, &lvls, &lvls).is_err());
    assert!(
        stage_b_swiglu_interactive_error(MAX_OBRP_PADDED_ROWS + 1, &lvls, &lvls, &lvls).is_err()
    );

    // Build a structurally valid minimal `live_rows = 1` (`n = 0`) OBRP v1 frame.
    let limits = WireLimits::default();
    let cap = limits.max_obp_bytes;
    let make_gkr = |depth: usize| -> CompactRangeLookupGkrProof {
        let pair = FractionPair {
            num: F::ONE,
            den: F::ONE,
        };
        let layers = (0..depth)
            .map(|d| CompactFractionLayerProof {
                rounds: vec![CompactCubicRound([F::ONE; 3]); d],
                children: [pair, pair],
            })
            .collect();
        CompactRangeLookupGkrProof { root: pair, layers }
    };
    let build_frame = |magic: [u8; 4],
                       version: u8,
                       hdr_res: [u8; 3],
                       flags: u8,
                       body_pad: [u8; 3],
                       live_rows: u32,
                       exp_key: u16,
                       r16_depth: usize,
                       corrupt_m31_prime: bool,
                       extra_tail: usize|
     -> Vec<u8> {
        let mut payload = vec![flags, body_pad[0], body_pad[1], body_pad[2]];
        payload.extend_from_slice(&live_rows.to_le_bytes());
        payload.extend_from_slice(&[0x11u8; 64]); // wit_root_z
        payload.extend_from_slice(&[0x22u8; 64]); // lut_mu_root
        encode_mu_sparse_compact_into(&[(0u16, 2u32)], BF16_MAG_TABLE_LEN, 2, cap, &mut payload)
            .unwrap();
        encode_mu_sparse_compact_into(&[(exp_key, 1u32)], EXP_TABLE_LEN, 1, cap, &mut payload)
            .unwrap();
        encode_mu_sparse_compact_into(&[(0u16, 8u32)], 65_536, 8, cap, &mut payload).unwrap();
        make_gkr(1).write_packed31(&mut payload).unwrap();
        make_gkr(0).write_packed31(&mut payload).unwrap();
        make_gkr(r16_depth).write_packed31(&mut payload).unwrap();
        payload.push(0u8); // n = 0
        let eval_offset = payload.len();
        for _ in 0..(2 + 4 * OBRP_NUM_COLS) {
            write_ext16_packed31(F::ONE, &mut payload);
        }
        if corrupt_m31_prime {
            // Write raw limb 0 = M31_PRIME (0x7FFF_FFFF) into first 31 bits of a_at_r_dec!
            let raw = u64::from(M31_PRIME);
            payload[eval_offset..eval_offset + 4].copy_from_slice(&(raw as u32).to_le_bytes());
        }
        for _ in 0..3 {
            payload.extend_from_slice(&4u32.to_le_bytes());
            payload.extend_from_slice(&[0xAA; 4]);
        }
        let declared_len = payload.len() as u64;
        let mut frame = Vec::with_capacity(16 + payload.len() + extra_tail);
        frame.extend_from_slice(&magic);
        frame.push(version);
        frame.extend_from_slice(&hdr_res);
        frame.extend_from_slice(&declared_len.to_le_bytes());
        frame.extend_from_slice(&payload);
        frame.extend(std::iter::repeat(0u8).take(extra_tail));
        frame
    };

    // Baseline synthetic frame decodes cleanly!
    let ok_frame = build_frame(*b"OBRP", 1, [0; 3], 0, [0; 3], 1, 0, 3, false, 0);
    let dec = decode_obrp_v1(&ok_frame, &limits).unwrap();
    assert_eq!(dec.live_rows, 1);

    // Wrong magic -> InvalidMagic
    assert!(matches!(
        decode_obrp_v1(
            &build_frame(*b"OBRU", 1, [0; 3], 0, [0; 3], 1, 0, 3, false, 0),
            &limits
        ),
        Err(OboroError::Wire(WireError::InvalidMagic { .. }))
    ));
    // Unsupported versions -> UnsupportedVersion
    for v in [0u8, 2, 255] {
        assert!(matches!(
            decode_obrp_v1(
                &build_frame(*b"OBRP", v, [0; 3], 0, [0; 3], 1, 0, 3, false, 0),
                &limits
            ),
            Err(OboroError::Wire(WireError::UnsupportedVersion { .. }))
        ));
    }
    // Non-zero header reserved byte -> NonZeroReservedByte
    assert!(matches!(
        decode_obrp_v1(
            &build_frame(*b"OBRP", 1, [0, 1, 0], 0, [0; 3], 1, 0, 3, false, 0),
            &limits
        ),
        Err(OboroError::Wire(WireError::NonZeroReservedByte { .. }))
    ));
    // Trailing byte -> PayloadLengthMismatch
    assert!(matches!(
        decode_obrp_v1(
            &build_frame(*b"OBRP", 1, [0; 3], 0, [0; 3], 1, 0, 3, false, 1),
            &limits
        ),
        Err(OboroError::Wire(WireError::PayloadLengthMismatch { .. }))
    ));
    // ZK_TV0 flag -> ConfidentialProfileUnavailable
    assert!(matches!(
        decode_obrp_v1(
            &build_frame(
                *b"OBRP",
                1,
                [0; 3],
                RegimeFlags::ZK_TV0,
                [0; 3],
                1,
                0,
                3,
                false,
                0
            ),
            &limits
        ),
        Err(OboroError::Verify(
            VerifyError::ConfidentialProfileUnavailable
        ))
    ));
    // Unknown flag bit -> InvalidRegimeFlags
    assert!(matches!(
        decode_obrp_v1(
            &build_frame(*b"OBRP", 1, [0; 3], 0x80, [0; 3], 1, 0, 3, false, 0),
            &limits
        ),
        Err(OboroError::Wire(WireError::InvalidRegimeFlags { .. }))
    ));
    // Non-zero body padding -> rejected
    assert!(decode_obrp_v1(
        &build_frame(*b"OBRP", 1, [0; 3], 0, [0, 0, 1], 1, 0, 3, false, 0),
        &limits
    )
    .is_err());
    // Wrong GKR depth -> rejected at parse time!
    assert!(decode_obrp_v1(
        &build_frame(*b"OBRP", 1, [0; 3], 0, [0; 3], 1, 0, 2, false, 0),
        &limits
    )
    .is_err());
    // live_rows == 0 or > MAX_OBRP_PADDED_ROWS -> rejected
    assert!(decode_obrp_v1(
        &build_frame(*b"OBRP", 1, [0; 3], 0, [0; 3], 0, 0, 3, false, 0),
        &limits
    )
    .is_err());
    assert!(decode_obrp_v1(
        &build_frame(
            *b"OBRP",
            1,
            [0; 3],
            0,
            [0; 3],
            (MAX_OBRP_PADDED_ROWS + 1) as u32,
            0,
            3,
            false,
            0
        ),
        &limits
    )
    .is_err());
    // Non-canonical M31_PRIME in packed Ext16M31 -> NonCanonicalM31
    assert!(matches!(
        decode_obrp_v1(
            &build_frame(*b"OBRP", 1, [0; 3], 0, [0; 3], 1, 0, 3, true, 0),
            &limits
        ),
        Err(OboroError::Wire(WireError::NonCanonicalM31 { .. }))
    ));
    // Invalid gap key in exp_mu (e_sum = 499, key = 998 < EXP_TABLE_LEN) -> rejected by verifier!
    let bad_exp_frame = build_frame(*b"OBRP", 1, [0; 3], 0, [0; 3], 1, 499 << 1, 3, false, 0);
    let dummy_commit = StageBVerifiedCommitment {
        wit_root: [0x33u8; 64],
        pushforward_root: [0x44u8; 64],
        y_col_index: 0,
        live_rows: 1,
        padded_rows: 1,
    };
    let ids = vec![10u32, 11];
    assert!(verify_stage_b_swiglu_product(
        &dummy_commit,
        &lvls,
        &ids,
        &dummy_commit,
        &lvls,
        &ids,
        &StageBSwigluReceipt {
            obrp: bad_exp_frame
        },
        &lvls,
        &ids,
        &limits,
    )
    .is_err());
}
