//! Mandatory constructive negative controls (`nc20_1`..`nc20_5`) for end-to-end
//! RFC-0015 Stage B multi-layer activation chaining (`OBRL` v2 + compact `OBPO` v3):
//! verifies multi-layer `X_0 -> W_0 -> Y_0 (committed) -> W_1 -> Y_1 (committed) -> W_2 -> Y_2`
//! with ZERO hidden-layer `OBRY` frames and ZERO `OBPC` diagonal frames!

#[cfg(feature = "proving")]
use oboro::core::{sha512, M31};
use oboro::core::{Ext16M31 as F, ExtensionField, RegimeFlags, WireLimits, M31_PRIME};
#[cfg(feature = "proving")]
use oboro::public_bf16_projection::obrs_packed::CompactQuadRound;
use oboro::public_bf16_projection::obrs_packed::EXT16_PACKED_BYTES;
use oboro::public_bf16_projection::stage_b::{decode_obrb_v1, decode_obrb_v2};
use oboro::public_bf16_projection::stage_b_chain::{decode_obrl_v1, decode_obrl_v2};
use oboro::{OboroError, VerifyError};

#[cfg(feature = "proving")]
struct ChainLayerFixture {
    anchor: oboro::public_bf16_projection::Bf16ProjectionAnchor,
    w_words: Vec<u16>,
    packed_weights: Vec<i8>,
    weight_tree: oboro::pcs::SaltedMerkleTree512,
    columns: Vec<Vec<M31>>,
    w_succ_salts: Vec<Vec<[u8; 64]>>,
    context: oboro::public_bf16_projection::PublicProjectionContext,
}

#[cfg(feature = "proving")]
fn build_chain_layer(
    rows: usize,
    k: usize,
    low_output_bits: u32,
    w_words: Vec<u16>,
    source_id: u32,
    slot: u32,
) -> ChainLayerFixture {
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
    ChainLayerFixture {
        anchor,
        w_words,
        packed_weights,
        weight_tree,
        columns,
        w_succ_salts,
        context: PublicProjectionContext {
            registry_sha512: [0x55; 64],
            request_sha512: [0x66; 64],
            source_slot: slot,
            output_row_offset: 0,
        },
    }
}

#[cfg(feature = "proving")]
#[allow(clippy::type_complexity)]
fn forward_layer(
    layer: &ChainLayerFixture,
    activations: &[Vec<u16>],
    force_wide23: bool,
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
    let probe = build_carry_collapse_witness(&flat_d, &flat_e0, k, &flat_w, force_wide23).unwrap();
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
fn nc20_1_three_layer_ragged_multi_grid_zero_obry_chain_and_commitment_swap_rejected() {
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::public_bf16_projection::stage_b_chain::{
        prove_stage_b_anchor_layer, prove_stage_b_chained_layer, verify_stage_b_chained_layer,
    };

    let limits = WireLimits::default();
    // 3-layer ragged chain across P = 3 ragged positions with distinct grids per position:
    //   Layer 0: (rows=3, k=4)  X_0 -> Y_0 (committed in wit_root_0, 0 B OBRY!)
    //   Layer 1: (rows=4, k=3)  Y_0 -> Y_1 (committed in wit_root_1, 0 B OBRY!)
    //   Layer 2: (rows=2, k=4)  Y_1 -> Y_2 (committed in wit_root_2, 0 B OBRY!)
    let layer0 = build_chain_layer(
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
    let layer1 = build_chain_layer(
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
    let layer2 = build_chain_layer(
        2,
        4,
        1,
        vec![
            0x3f80, 0xbf00, 0x3f00, 0xbf80, // row 0
            0x3f00, 0x3f80, 0xbf80, 0x3f00, // row 1
        ],
        30,
        2,
    );

    let x0 = vec![
        vec![0x3f80u16, 0x4000, 0xbf80, 0x3f00],
        vec![0x4200, 0xbf80, 0x3f80, 0x0000],
        vec![0x3e00, 0x3f80, 0x4040, 0xbf00],
    ];

    // Layer 0 (anchor layer taking public X_0).
    let (y0, d0, wl0, ws0) = forward_layer(&layer0, &x0, false, 300);
    let (b0, s0) = salts_for(&wl0, 0x31);
    let (rec0, state0) = prove_stage_b_anchor_layer(
        &layer0.anchor,
        &layer0.context,
        &x0,
        &y0,
        &d0,
        &CpuReferenceGpuBackend,
        &layer0.packed_weights,
        &layer0.weight_tree,
        &layer0.columns.as_slice(),
        layer0.w_succ_salts.clone(),
        &wl0,
        &ws0,
        b0,
        s0,
        false,
        &limits,
    )
    .unwrap();
    let commit0 = layer0
        .anchor
        .verify_stage_b_committed_projection(&layer0.context, &x0, &rec0, &wl0, &ws0, &limits)
        .unwrap();
    assert_eq!(commit0, state0.commitment);

    // Layer 1 (chained directly from commit0 — verifier NEVER sees y0 or y1!).
    let (y1, d1, wl1, ws1) = forward_layer(&layer1, &y0, false, 400);
    let (b1, s1) = salts_for(&wl1, 0x41);
    let (_, prev_s0) = salts_for(&wl0, 0x45);
    let (rec1, state1) = prove_stage_b_chained_layer(
        &layer1.anchor,
        &layer1.context,
        &state0,
        &y0,
        &y1,
        &d1,
        &CpuReferenceGpuBackend,
        &layer1.packed_weights,
        &layer1.weight_tree,
        &layer1.columns.as_slice(),
        layer1.w_succ_salts.clone(),
        prev_s0,
        &wl1,
        &ws1,
        b1,
        s1,
        false,
        &limits,
    )
    .unwrap();
    let commit1 = verify_stage_b_chained_layer(
        &layer1.anchor,
        &layer1.context,
        &commit0,
        &wl0,
        &ws0,
        &rec1,
        &wl1,
        &ws1,
        &limits,
    )
    .unwrap();
    assert_eq!(commit1, state1.commitment);

    // Layer 2 (chained directly from commit1 — verifier NEVER sees y0, y1, OR y2!).
    let (y2, d2, wl2, ws2) = forward_layer(&layer2, &y1, true, 500);
    let (b2, s2) = salts_for(&wl2, 0x51);
    let (_, prev_s1) = salts_for(&wl1, 0x55);
    let (rec2, state2) = prove_stage_b_chained_layer(
        &layer2.anchor,
        &layer2.context,
        &state1,
        &y1,
        &y2,
        &d2,
        &CpuReferenceGpuBackend,
        &layer2.packed_weights,
        &layer2.weight_tree,
        &layer2.columns.as_slice(),
        layer2.w_succ_salts.clone(),
        prev_s1,
        &wl2,
        &ws2,
        b2,
        s2,
        true,
        &limits,
    )
    .unwrap();
    let commit2 = verify_stage_b_chained_layer(
        &layer2.anchor,
        &layer2.context,
        &commit1,
        &wl1,
        &ws1,
        &rec2,
        &wl2,
        &ws2,
        &limits,
    )
    .unwrap();
    assert_eq!(commit2, state2.commitment);

    // Negative control A: swap commit0 with a DIFFERENT valid Layer 0 commitment -> rejected!
    let mut x0_alt = x0.clone();
    x0_alt[0][0] = 0x4040;
    let (y0_alt, d0_alt, wl0_alt, ws0_alt) = forward_layer(&layer0, &x0_alt, false, 300);
    let (b0_alt, s0_alt) = salts_for(&wl0_alt, 0x71);
    let (rec0_alt, _) = prove_stage_b_anchor_layer(
        &layer0.anchor,
        &layer0.context,
        &x0_alt,
        &y0_alt,
        &d0_alt,
        &CpuReferenceGpuBackend,
        &layer0.packed_weights,
        &layer0.weight_tree,
        &layer0.columns.as_slice(),
        layer0.w_succ_salts.clone(),
        &wl0_alt,
        &ws0_alt,
        b0_alt,
        s0_alt,
        false,
        &limits,
    )
    .unwrap();
    let commit0_alt = layer0
        .anchor
        .verify_stage_b_committed_projection(
            &layer0.context,
            &x0_alt,
            &rec0_alt,
            &wl0_alt,
            &ws0_alt,
            &limits,
        )
        .unwrap();
    assert_ne!(commit0_alt.wit_root, commit0.wit_root);
    assert!(verify_stage_b_chained_layer(
        &layer1.anchor,
        &layer1.context,
        &commit0_alt,
        &wl0_alt,
        &ws0_alt,
        &rec1,
        &wl1,
        &ws1,
        &limits,
    )
    .is_err());

    // Negative control B: tamper commit0.y_col_index -> rejected!
    let mut bad_col_commit = commit0.clone();
    bad_col_commit.y_col_index = bad_col_commit.y_col_index.saturating_sub(1);
    assert!(verify_stage_b_chained_layer(
        &layer1.anchor,
        &layer1.context,
        &bad_col_commit,
        &wl0,
        &ws0,
        &rec1,
        &wl1,
        &ws1,
        &limits,
    )
    .is_err());

    // Negative control C: prover supplying forged plain activations disagreeing with state0.y_words rejected!
    let mut forged_y0 = y0.clone();
    forged_y0[0][0] ^= 0x0001;
    let (_, prev_s0_bad) = salts_for(&wl0, 0x45);
    let (b1_bad, s1_bad) = salts_for(&wl1, 0x41);
    assert!(prove_stage_b_chained_layer(
        &layer1.anchor,
        &layer1.context,
        &state0,
        &forged_y0,
        &y1,
        &d1,
        &CpuReferenceGpuBackend,
        &layer1.packed_weights,
        &layer1.weight_tree,
        &layer1.columns.as_slice(),
        layer1.w_succ_salts.clone(),
        prev_s0_bad,
        &wl1,
        &ws1,
        b1_bad,
        s1_bad,
        false,
        &limits,
    )
    .is_err());
}

#[cfg(feature = "proving")]
#[test]
fn nc20_2_forged_hidden_activation_bilinear_eval_and_pushforward_tamper_rejected() {
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::public_bf16_projection::stage_b_chain::{
        prove_stage_b_anchor_layer, prove_stage_b_chained_layer, verify_stage_b_chained_layer,
    };

    let limits = WireLimits::default();
    let layer0 = build_chain_layer(
        2,
        4,
        1,
        vec![
            0x3f80, 0xbf80, 0x4000, 0x3f00, 0x3f00, 0x3f80, 0xbf80, 0x0000,
        ],
        110,
        0,
    );
    let layer1 = build_chain_layer(
        4,
        2,
        2,
        vec![
            0x3f80, 0x3f00, 0xbf80, 0x3f80, 0x3f00, 0xbf00, 0x4000, 0x3f80,
        ],
        120,
        1,
    );
    let x0 = vec![
        vec![0x3f80u16, 0x4000, 0xbf80, 0x3f00],
        vec![0xbf80, 0x3f80, 0x4040, 0x3f00],
    ];
    let (y0, d0, wl0, ws0) = forward_layer(&layer0, &x0, false, 600);
    let (b0, s0) = salts_for(&wl0, 0x61);
    let (rec0, state0) = prove_stage_b_anchor_layer(
        &layer0.anchor,
        &layer0.context,
        &x0,
        &y0,
        &d0,
        &CpuReferenceGpuBackend,
        &layer0.packed_weights,
        &layer0.weight_tree,
        &layer0.columns.as_slice(),
        layer0.w_succ_salts.clone(),
        &wl0,
        &ws0,
        b0,
        s0,
        false,
        &limits,
    )
    .unwrap();
    let commit0 = layer0
        .anchor
        .verify_stage_b_committed_projection(&layer0.context, &x0, &rec0, &wl0, &ws0, &limits)
        .unwrap();

    let (y1, d1, wl1, ws1) = forward_layer(&layer1, &y0, false, 700);
    let (b1, s1) = salts_for(&wl1, 0x71);
    let (_, prev_s0) = salts_for(&wl0, 0x75);
    let (rec1, _) = prove_stage_b_chained_layer(
        &layer1.anchor,
        &layer1.context,
        &state0,
        &y0,
        &y1,
        &d1,
        &CpuReferenceGpuBackend,
        &layer1.packed_weights,
        &layer1.weight_tree,
        &layer1.columns.as_slice(),
        layer1.w_succ_salts.clone(),
        prev_s0,
        &wl1,
        &ws1,
        b1,
        s1,
        false,
        &limits,
    )
    .unwrap();
    verify_stage_b_chained_layer(
        &layer1.anchor,
        &layer1.context,
        &commit0,
        &wl0,
        &ws0,
        &rec1,
        &wl1,
        &ws1,
        &limits,
    )
    .unwrap();

    // Sweep byte-flips across OBRL (x_grids, embedded OBRB, bilinear sumcheck, pushforwards, GKR, prev_y PCS).
    let n = rec1.obrl.len();
    for pos in [16 + 5, 16 + 40, n / 4, n / 2, (3 * n) / 4, n - 1] {
        let mut bad = rec1.clone();
        bad.obrl[pos] ^= 0x01;
        assert!(verify_stage_b_chained_layer(
            &layer1.anchor,
            &layer1.context,
            &commit0,
            &wl0,
            &ws0,
            &bad,
            &wl1,
            &ws1,
            &limits,
        )
        .is_err());
    }

    // Bit-flips across OBPO v3 weight opening rejected.
    let m = rec1.obpo.len();
    for pos in [16 + 8, m / 2, m - 1] {
        let mut bad = rec1.clone();
        bad.obpo[pos] ^= 0x01;
        assert!(verify_stage_b_chained_layer(
            &layer1.anchor,
            &layer1.context,
            &commit0,
            &wl0,
            &ws0,
            &bad,
            &wl1,
            &ws1,
            &limits,
        )
        .is_err());
    }

    // Product-preserving bilinear forgery: scale eval_u_w * 2 and eval_u_x / 2 so
    // eval_u_w * eval_u_x == running STILL HOLDS — act_pushforwards + OBPO v3 MUST reject!
    {
        use oboro::public_bf16_projection::obrs_packed::write_ext16_packed31;
        let dec = decode_obrl_v2(&rec1.obrl, &limits).unwrap();
        let two = F::from_m31(M31::new(2));
        let inv2 = two.inv().unwrap();
        let bad_uw = dec.eval_u_w * two;
        let bad_ux = dec.eval_u_x * inv2;
        assert_eq!(bad_uw * bad_ux, dec.eval_u_w * dec.eval_u_x);
        let mut forged_obrl = rec1.obrl.clone();
        // Locate eval_u_w right after header(16) + grid_len(4) + grids(3*P) + obrb_len(4) + obrb + bil_len(1) + compact bil_rounds.
        let off = 16
            + 4
            + 3 * dec.x_grids.len()
            + 4
            + dec.obrb_bytes.len()
            + 1
            + dec.bilinear_rounds.len() * CompactQuadRound::PACKED_BYTES;
        let mut uw_bytes = Vec::new();
        write_ext16_packed31(bad_uw, &mut uw_bytes);
        let mut ux_bytes = Vec::new();
        write_ext16_packed31(bad_ux, &mut ux_bytes);
        forged_obrl[off..off + EXT16_PACKED_BYTES].copy_from_slice(&uw_bytes);
        forged_obrl[off + EXT16_PACKED_BYTES..off + 2 * EXT16_PACKED_BYTES]
            .copy_from_slice(&ux_bytes);
        let forged_rec = oboro::public_bf16_projection::stage_b_chain::StageBChainedLayerReceipt {
            obrl: forged_obrl,
            obpo: rec1.obpo.clone(),
        };
        assert!(verify_stage_b_chained_layer(
            &layer1.anchor,
            &layer1.context,
            &commit0,
            &wl0,
            &ws0,
            &forged_rec,
            &wl1,
            &ws1,
            &limits,
        )
        .is_err());
    }

    // Context source_slot swap rejected.
    let bad_ctx = oboro::public_bf16_projection::PublicProjectionContext {
        source_slot: layer1.context.source_slot + 1,
        ..layer1.context
    };
    assert!(verify_stage_b_chained_layer(
        &layer1.anchor,
        &bad_ctx,
        &commit0,
        &wl0,
        &ws0,
        &rec1,
        &wl1,
        &ws1,
        &limits,
    )
    .is_err());
}

#[cfg(feature = "proving")]
#[test]
fn nc20_3_forged_x_grid_out_of_range_and_trailing_bytes_rejected() {
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::public_bf16_projection::stage_b_chain::{
        prove_stage_b_anchor_layer, prove_stage_b_chained_layer, verify_stage_b_chained_layer,
    };

    let limits = WireLimits::default();
    let layer0 = build_chain_layer(
        2,
        4,
        1,
        vec![
            0x3f80, 0xbf80, 0x4000, 0x3f00, 0x3f00, 0x3f80, 0xbf80, 0x0000,
        ],
        130,
        0,
    );
    let layer1 = build_chain_layer(
        4,
        2,
        2,
        vec![
            0x3f80, 0x3f00, 0xbf80, 0x3f80, 0x3f00, 0xbf00, 0x4000, 0x3f80,
        ],
        140,
        1,
    );
    let x0 = vec![vec![0x3f80u16, 0x4000, 0xbf80, 0x3f00]];
    let (y0, d0, wl0, ws0) = forward_layer(&layer0, &x0, false, 800);
    let (b0, s0) = salts_for(&wl0, 0x81);
    let (rec0, state0) = prove_stage_b_anchor_layer(
        &layer0.anchor,
        &layer0.context,
        &x0,
        &y0,
        &d0,
        &CpuReferenceGpuBackend,
        &layer0.packed_weights,
        &layer0.weight_tree,
        &layer0.columns.as_slice(),
        layer0.w_succ_salts.clone(),
        &wl0,
        &ws0,
        b0,
        s0,
        false,
        &limits,
    )
    .unwrap();
    let commit0 = layer0
        .anchor
        .verify_stage_b_committed_projection(&layer0.context, &x0, &rec0, &wl0, &ws0, &limits)
        .unwrap();

    let (y1, d1, wl1, ws1) = forward_layer(&layer1, &y0, false, 850);
    let (b1, s1) = salts_for(&wl1, 0x85);
    let (_, prev_s0) = salts_for(&wl0, 0x89);
    let (rec1, _) = prove_stage_b_chained_layer(
        &layer1.anchor,
        &layer1.context,
        &state0,
        &y0,
        &y1,
        &d1,
        &CpuReferenceGpuBackend,
        &layer1.packed_weights,
        &layer1.weight_tree,
        &layer1.columns.as_slice(),
        layer1.w_succ_salts.clone(),
        prev_s0,
        &wl1,
        &ws1,
        b1,
        s1,
        false,
        &limits,
    )
    .unwrap();

    // Shift x_grids[0] exponent upward by +20 so committed y0 words cannot fit x_grids[0] -> rejected!
    let mut bad_grid = rec1.clone();
    let orig_exp = i16::from_le_bytes([bad_grid.obrl[20], bad_grid.obrl[21]]);
    let forged_exp = orig_exp + 20;
    bad_grid.obrl[20..22].copy_from_slice(&forged_exp.to_le_bytes());
    assert!(verify_stage_b_chained_layer(
        &layer1.anchor,
        &layer1.context,
        &commit0,
        &wl0,
        &ws0,
        &bad_grid,
        &wl1,
        &ws1,
        &limits,
    )
    .is_err());

    // Trailing byte appended to OBRL -> rejected!
    let mut trailing = rec1.clone();
    trailing.obrl.push(0x00);
    assert!(verify_stage_b_chained_layer(
        &layer1.anchor,
        &layer1.context,
        &commit0,
        &wl0,
        &ws0,
        &trailing,
        &wl1,
        &ws1,
        &limits,
    )
    .is_err());

    // Multi-row high_bits > 0 (n = 7 -> padded_rows = 128, low_bits = 6, h_len = 2) end-to-end chain check!
    let layer0_big = build_chain_layer(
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
    let layer1_big = build_chain_layer(
        4,
        8,
        1,
        vec![0x3f80u16, 0x3f00, 0xbf80, 0x4000]
            .into_iter()
            .cycle()
            .take(32)
            .collect(),
        160,
        1,
    );
    let x0_big: Vec<Vec<u16>> = (0..16)
        .map(|p| {
            if p % 2 == 0 {
                vec![0x3f80, 0x4000, 0xbf80, 0x3f00]
            } else {
                vec![0xbf80, 0x3f80, 0x4040, 0x0000]
            }
        })
        .collect();
    let (y0_b, d0_b, wl0_b, ws0_b) = forward_layer(&layer0_big, &x0_big, false, 900);
    assert!(wl0_b[0].log_cols < 7, "exercise high_bits > 0 path");
    let (b0_b, s0_b) = salts_for(&wl0_b, 0x91);
    let (rec0_b, state0_b) = prove_stage_b_anchor_layer(
        &layer0_big.anchor,
        &layer0_big.context,
        &x0_big,
        &y0_b,
        &d0_b,
        &CpuReferenceGpuBackend,
        &layer0_big.packed_weights,
        &layer0_big.weight_tree,
        &layer0_big.columns.as_slice(),
        layer0_big.w_succ_salts.clone(),
        &wl0_b,
        &ws0_b,
        b0_b,
        s0_b,
        false,
        &limits,
    )
    .unwrap();
    let commit0_b = layer0_big
        .anchor
        .verify_stage_b_committed_projection(
            &layer0_big.context,
            &x0_big,
            &rec0_b,
            &wl0_b,
            &ws0_b,
            &limits,
        )
        .unwrap();
    let (y1_b, d1_b, wl1_b, ws1_b) = forward_layer(&layer1_big, &y0_b, false, 950);
    let (b1_b, s1_b) = salts_for(&wl1_b, 0x95);
    let (_, prev_s0_b) = salts_for(&wl0_b, 0x99);
    let (rec1_b, state1_b) = prove_stage_b_chained_layer(
        &layer1_big.anchor,
        &layer1_big.context,
        &state0_b,
        &y0_b,
        &y1_b,
        &d1_b,
        &CpuReferenceGpuBackend,
        &layer1_big.packed_weights,
        &layer1_big.weight_tree,
        &layer1_big.columns.as_slice(),
        layer1_big.w_succ_salts.clone(),
        prev_s0_b,
        &wl1_b,
        &ws1_b,
        b1_b,
        s1_b,
        false,
        &limits,
    )
    .unwrap();
    let commit1_b = verify_stage_b_chained_layer(
        &layer1_big.anchor,
        &layer1_big.context,
        &commit0_b,
        &wl0_b,
        &ws0_b,
        &rec1_b,
        &wl1_b,
        &ws1_b,
        &limits,
    )
    .unwrap();
    assert_eq!(commit1_b, state1_b.commitment);
}

#[test]
fn nc20_4_obrl_wire_header_zk_flag_noncanonical_and_trailing_bytes_rejected() {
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

    // Synthetic embedded OBRB carrying ZK_TV0 flag to assert ConfidentialProfileUnavailable propagates.
    let mut zk_obrb_payload = vec![1u8, 4, 1, RegimeFlags::ZK_TV0];
    zk_obrb_payload.extend_from_slice(&2u32.to_le_bytes());
    zk_obrb_payload.extend_from_slice(&4u32.to_le_bytes());
    zk_obrb_payload.extend_from_slice(&[0u8; 64 * 3 + F::WIRE_BYTES + 12]);
    let zk_obrb = make_frame(*b"OBRB", 1, [0, 0], &zk_obrb_payload);

    let mut payload = Vec::new();
    payload.extend_from_slice(&1u32.to_le_bytes()); // grid_len = 1
    payload.extend_from_slice(&0i16.to_le_bytes()); // exp = 0
    payload.push(1u8); // len = 1
    payload.extend_from_slice(&(zk_obrb.len() as u32).to_le_bytes());
    payload.extend_from_slice(&zk_obrb);
    payload.extend_from_slice(&0u32.to_le_bytes()); // bil_len = 0
    payload.extend_from_slice(&[0u8; F::WIRE_BYTES * 2]); // eval_u_w, eval_u_x
    payload.extend_from_slice(&[0u8; 64]); // act_pf_root
    payload.extend_from_slice(&1u32.to_le_bytes()); // pf_len = 1
    payload.extend_from_slice(&0u32.to_le_bytes()); // key = 0
    payload.extend_from_slice(&[0u8; F::WIRE_BYTES]); // val = 0
                                                      // depth-0 GKR: root (2 * F) + layers_len (0u32)
    payload.extend_from_slice(&[0u8; F::WIRE_BYTES * 2]);
    payload.extend_from_slice(&0u32.to_le_bytes());
    payload.extend_from_slice(&[0u8; F::WIRE_BYTES]); // y_prev_at_r_act
    payload.extend_from_slice(&1u32.to_le_bytes()); // pcs_len = 1
    payload.push(0xAA); // dummy pcs byte

    // 1. Wrong magic / version / reserved header bytes rejected.
    assert!(decode_obrl_v1(&make_frame(*b"OBRB", 1, [0, 0], &payload), &limits).is_err());
    assert!(decode_obrl_v1(&make_frame(*b"OBRL", 2, [0, 0], &payload), &limits).is_err());
    assert!(decode_obrl_v1(&make_frame(*b"OBRL", 1, [0, 1], &payload), &limits).is_err());

    // 2. Invalid grid_len == 0 and invalid Bf16DigitGrid descriptor (exp = -200) rejected.
    let mut bad_glen = payload.clone();
    bad_glen[0..4].copy_from_slice(&0u32.to_le_bytes());
    assert!(decode_obrl_v1(&make_frame(*b"OBRL", 1, [0, 0], &bad_glen), &limits).is_err());
    let mut bad_exp = payload.clone();
    bad_exp[4..6].copy_from_slice(&(-200i16).to_le_bytes());
    assert!(decode_obrl_v1(&make_frame(*b"OBRL", 1, [0, 0], &bad_exp), &limits).is_err());

    // 3. Noncanonical Ext16M31 limb (M31_PRIME) inside eval_u_w rejected.
    let mut bad_eval = payload.clone();
    let eval_off = 4 + 3 + 4 + zk_obrb.len() + 4;
    bad_eval[eval_off..eval_off + 4].copy_from_slice(&M31_PRIME.to_le_bytes());
    assert!(decode_obrl_v1(&make_frame(*b"OBRL", 1, [0, 0], &bad_eval), &limits).is_err());

    // 4. Trailing byte rejected.
    let mut trailing = payload.clone();
    trailing.push(0x00);
    assert!(decode_obrl_v1(&make_frame(*b"OBRL", 1, [0, 0], &trailing), &limits).is_err());

    // 5. Embedded OBRB with ZK_TV0 -> ConfidentialProfileUnavailable.
    let valid_obrl = make_frame(*b"OBRL", 1, [0, 0], &payload);
    let dec = decode_obrl_v1(&valid_obrl, &limits).unwrap();
    let err = decode_obrb_v1(dec.obrb_bytes, &limits).unwrap_err();
    assert!(matches!(
        err,
        OboroError::Verify(VerifyError::ConfidentialProfileUnavailable)
    ));
}

#[test]
fn nc20_5_obrl_v2_version_separation_compact_rounds_and_pushforward_guards_rejected() {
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

    // Synthetic embedded OBRB v2 carrying ZK_TV0 flag.
    let mut zk_obrb_v2_payload = vec![1u8, 4, 1, RegimeFlags::ZK_TV0];
    zk_obrb_v2_payload.extend_from_slice(&2u32.to_le_bytes());
    zk_obrb_v2_payload.extend_from_slice(&4u32.to_le_bytes());
    zk_obrb_v2_payload.extend_from_slice(&[0u8; 64 * 3 + EXT16_PACKED_BYTES + 8]);
    let zk_obrb_v2 = make_frame(*b"OBRB", 2, [0, 0], &zk_obrb_v2_payload);

    let build_payload = |pf_len: u32, pf_bytes: &[u8]| -> Vec<u8> {
        let mut p = Vec::new();
        p.extend_from_slice(&1u32.to_le_bytes()); // grid_len = 1
        p.extend_from_slice(&0i16.to_le_bytes()); // exp = 0
        p.push(1u8); // len = 1
        p.extend_from_slice(&(zk_obrb_v2.len() as u32).to_le_bytes());
        p.extend_from_slice(&zk_obrb_v2);
        p.push(0u8); // bil_len = 0
        p.extend_from_slice(&[0u8; EXT16_PACKED_BYTES * 2]); // eval_u_w, eval_u_x
        p.extend_from_slice(&[0u8; 64]); // act_pf_root
        p.extend_from_slice(&pf_len.to_le_bytes());
        p.extend_from_slice(pf_bytes);
        // depth-0 CompactRangeLookupGkrProof: root (2 * 62 B) + layers_len (0u8)
        p.extend_from_slice(&[0u8; EXT16_PACKED_BYTES * 2]);
        p.push(0u8);
        p.extend_from_slice(&[0u8; EXT16_PACKED_BYTES]); // y_prev_at_r_act
        p.extend_from_slice(&1u32.to_le_bytes()); // pcs_len = 1
        p.push(0xAA);
        p
    };

    let mut valid_pf = vec![0x00u8]; // key = 0 (canonical 1-byte ULEB128)
    valid_pf.extend_from_slice(&[0u8; EXT16_PACKED_BYTES]);
    let payload = build_payload(1, &valid_pf);
    let valid_obrl_v2 = make_frame(*b"OBRL", 2, [0, 0], &payload);

    // 1. Strict magic & version separation.
    assert!(decode_obrl_v1(&valid_obrl_v2, &limits).is_err());
    assert!(decode_obrl_v2(&make_frame(*b"OBRB", 2, [0, 0], &payload), &limits).is_err());
    assert!(decode_obrl_v2(&make_frame(*b"OBRL", 1, [0, 0], &payload), &limits).is_err());
    assert!(decode_obrl_v2(&make_frame(*b"OBRL", 3, [0, 0], &payload), &limits).is_err());
    assert!(decode_obrl_v2(&make_frame(*b"OBRL", 2, [0, 1], &payload), &limits).is_err());

    // 2. Grid bounds, bilinear depth > 20, noncanonical M31_PRIME in eval_u_w.
    let mut bad_glen = payload.clone();
    bad_glen[0..4].copy_from_slice(&0u32.to_le_bytes());
    assert!(decode_obrl_v2(&make_frame(*b"OBRL", 2, [0, 0], &bad_glen), &limits).is_err());
    let mut bad_exp = payload.clone();
    bad_exp[4..6].copy_from_slice(&(-200i16).to_le_bytes());
    assert!(decode_obrl_v2(&make_frame(*b"OBRL", 2, [0, 0], &bad_exp), &limits).is_err());
    let bil_off = 4 + 3 + 4 + zk_obrb_v2.len();
    let mut bad_bil = payload.clone();
    bad_bil[bil_off] = 21;
    assert!(decode_obrl_v2(&make_frame(*b"OBRL", 2, [0, 0], &bad_bil), &limits).is_err());
    let eval_off = bil_off + 1;
    let mut bad_eval = payload.clone();
    bad_eval[eval_off] = 0xff;
    bad_eval[eval_off + 1] = 0xff;
    bad_eval[eval_off + 2] = 0xff;
    bad_eval[eval_off + 3] = 0x7f;
    assert!(decode_obrl_v2(&make_frame(*b"OBRL", 2, [0, 0], &bad_eval), &limits).is_err());

    // 3. Activation pushforward guards: pf_len == 0, overlong ULEB128, OOR key (16 * 65_536), M31_PRIME.
    assert!(decode_obrl_v2(
        &make_frame(*b"OBRL", 2, [0, 0], &build_payload(0, &[])),
        &limits
    )
    .is_err());
    let mut overlong_pf = vec![0x80u8, 0x00u8];
    overlong_pf.extend_from_slice(&[0u8; EXT16_PACKED_BYTES]);
    assert!(decode_obrl_v2(
        &make_frame(*b"OBRL", 2, [0, 0], &build_payload(1, &overlong_pf)),
        &limits
    )
    .is_err());
    let mut oor_pf = vec![0x80u8, 0x80u8, 0x40u8]; // 1_048_576 == 16 * 65_536
    oor_pf.extend_from_slice(&[0u8; EXT16_PACKED_BYTES]);
    assert!(decode_obrl_v2(
        &make_frame(*b"OBRL", 2, [0, 0], &build_payload(1, &oor_pf)),
        &limits
    )
    .is_err());
    let mut bad_pf_val = valid_pf.clone();
    bad_pf_val[1] = 0xff;
    bad_pf_val[2] = 0xff;
    bad_pf_val[3] = 0xff;
    bad_pf_val[4] = 0x7f;
    assert!(decode_obrl_v2(
        &make_frame(*b"OBRL", 2, [0, 0], &build_payload(1, &bad_pf_val)),
        &limits
    )
    .is_err());

    // 4. Trailing byte rejected, and embedded OBRB v2 with ZK_TV0 -> ConfidentialProfileUnavailable.
    let mut trailing = valid_obrl_v2.clone();
    trailing.push(0x00);
    assert!(decode_obrl_v2(&trailing, &limits).is_err());
    let dec = decode_obrl_v2(&valid_obrl_v2, &limits).unwrap();
    let err = decode_obrb_v2(dec.obrb_bytes, &limits).unwrap_err();
    assert!(matches!(
        err,
        OboroError::Verify(VerifyError::ConfidentialProfileUnavailable)
    ));

    // 5. End-to-end version downgrade & compaction check under `proving`.
    #[cfg(feature = "proving")]
    {
        use oboro::cuda::CpuReferenceGpuBackend;
        use oboro::public_bf16_projection::stage_b_chain::{
            prove_stage_b_anchor_layer, prove_stage_b_chained_layer, verify_stage_b_chained_layer,
        };
        let layer0 = build_chain_layer(
            2,
            4,
            1,
            vec![
                0x3f80, 0xbf80, 0x4000, 0x3f00, 0x3f00, 0x3f80, 0xbf80, 0x0000,
            ],
            170,
            0,
        );
        let layer1 = build_chain_layer(
            4,
            2,
            2,
            vec![
                0x3f80, 0x3f00, 0xbf80, 0x3f80, 0x3f00, 0xbf00, 0x4000, 0x3f80,
            ],
            180,
            1,
        );
        let x0 = vec![
            vec![0x3f80u16, 0x4000, 0xbf80, 0x3f00],
            vec![0xbf80, 0x3f80, 0x4040, 0x3f00],
        ];
        let (y0, d0, wl0, ws0) = forward_layer(&layer0, &x0, false, 620);
        let (b0, s0) = salts_for(&wl0, 0x62);
        let (rec0, state0) = prove_stage_b_anchor_layer(
            &layer0.anchor,
            &layer0.context,
            &x0,
            &y0,
            &d0,
            &CpuReferenceGpuBackend,
            &layer0.packed_weights,
            &layer0.weight_tree,
            &layer0.columns.as_slice(),
            layer0.w_succ_salts.clone(),
            &wl0,
            &ws0,
            b0,
            s0,
            false,
            &limits,
        )
        .unwrap();
        let commit0 = layer0
            .anchor
            .verify_stage_b_committed_projection(&layer0.context, &x0, &rec0, &wl0, &ws0, &limits)
            .unwrap();
        let (y1, d1, wl1, ws1) = forward_layer(&layer1, &y0, false, 720);
        let (b1, s1) = salts_for(&wl1, 0x72);
        let (_, prev_s0) = salts_for(&wl0, 0x76);
        let (rec1, _) = prove_stage_b_chained_layer(
            &layer1.anchor,
            &layer1.context,
            &state0,
            &y0,
            &y1,
            &d1,
            &CpuReferenceGpuBackend,
            &layer1.packed_weights,
            &layer1.weight_tree,
            &layer1.columns.as_slice(),
            layer1.w_succ_salts.clone(),
            prev_s0,
            &wl1,
            &ws1,
            b1,
            s1,
            false,
            &limits,
        )
        .unwrap();

        assert_eq!(u16::from_le_bytes([rec1.obrl[4], rec1.obrl[5]]), 2);
        let dec1 = decode_obrl_v2(&rec1.obrl, &limits).unwrap();
        assert_eq!(
            u16::from_le_bytes([dec1.obrb_bytes[4], dec1.obrb_bytes[5]]),
            2
        );
        // Verify OBRL v2 is strictly shorter than equivalent OBRL v1 non-PCS framing on the same proof.
        let v1_non_obrb_link_bytes = 4
            + dec1.bilinear_rounds.len() * 3 * F::WIRE_BYTES
            + 2 * F::WIRE_BYTES
            + 64
            + 4
            + dec1.act_pushforwards.len() * (4 + F::WIRE_BYTES)
            + 2 * F::WIRE_BYTES
            + 4
            + dec1
                .act_lut_gkr
                .layers
                .iter()
                .map(|l| 4 + l.rounds.len() * 4 * F::WIRE_BYTES + 4 * F::WIRE_BYTES)
                .sum::<usize>()
            + F::WIRE_BYTES;
        let v2_non_obrb_link_bytes = rec1.obrl.len()
            - (16
                + 4
                + 3 * dec1.x_grids.len()
                + 4
                + dec1.obrb_bytes.len()
                + 4
                + dec1.prev_y_pcs_body.len());
        assert!(
            v2_non_obrb_link_bytes < v1_non_obrb_link_bytes,
            "OBRL v2 link section ({v2_non_obrb_link_bytes} B) must beat OBRL v1 ({v1_non_obrb_link_bytes} B)"
        );

        // Downgrading OBRL v2 header to v1 MUST fail-closed!
        let mut bad_v1_obrl = rec1.clone();
        bad_v1_obrl.obrl[4..6].copy_from_slice(&1u16.to_le_bytes());
        assert!(verify_stage_b_chained_layer(
            &layer1.anchor,
            &layer1.context,
            &commit0,
            &wl0,
            &ws0,
            &bad_v1_obrl,
            &wl1,
            &ws1,
            &limits,
        )
        .is_err());

        // Downgrading embedded OBRB v2 header to v1 inside OBRL v2 MUST fail-closed!
        let obrb_hdr_off = 16 + 4 + 3 * dec1.x_grids.len() + 4;
        let mut bad_v1_inner = rec1.clone();
        bad_v1_inner.obrl[obrb_hdr_off + 4..obrb_hdr_off + 6].copy_from_slice(&1u16.to_le_bytes());
        assert!(verify_stage_b_chained_layer(
            &layer1.anchor,
            &layer1.context,
            &commit0,
            &wl0,
            &ws0,
            &bad_v1_inner,
            &wl1,
            &ws1,
            &limits,
        )
        .is_err());
    }
}
