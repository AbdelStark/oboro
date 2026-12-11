//! Mandatory constructive negative controls (`nc19_1`..`nc19_5`) for multi-tile `r_tile`
//! RFC-0015 Stage B chunk batching (`OBRC` v2 + `T` compact `OBPO` v3, `0 B` `OBRY`/`OBPC`).

#[cfg(feature = "proving")]
use oboro::core::{sha512, M31};
use oboro::core::{Ext16M31 as F, ExtensionField, RegimeFlags, WireLimits, M31_PRIME};
use oboro::public_bf16_projection::obrs_packed::EXT16_PACKED_BYTES;
use oboro::public_bf16_projection::stage_b::{decode_obrb_v1, decode_obrb_v2};
use oboro::public_bf16_projection::stage_b_batch::{
    decode_obrc_v1, decode_obrc_v2, MAX_STAGE_B_BATCH_TILES,
};
use oboro::{OboroError, VerifyError};

#[cfg(feature = "proving")]
struct TestBatchTile {
    anchor: oboro::public_bf16_projection::Bf16ProjectionAnchor,
    packed_weights: Vec<i8>,
    weight_tree: oboro::pcs::SaltedMerkleTree512,
    columns: Vec<Vec<M31>>,
    w_succ_salts: Vec<Vec<[u8; 64]>>,
    served_outputs: Vec<Vec<u16>>,
    diagonals: Vec<Vec<i32>>,
    activations: Vec<Vec<u16>>,
    context: oboro::public_bf16_projection::PublicProjectionContext,
}

#[cfg(feature = "proving")]
fn build_batch_tile(
    rows: usize,
    k: usize,
    low_output_bits: u32,
    w_words: &[u16],
    activations: Vec<Vec<u16>>,
    source_id: u32,
    slot: u32,
) -> TestBatchTile {
    use oboro::ir::native_fp::{bf16_dot, Bf16DigitGrid};
    use oboro::pcs::{CircleFftPlan, LigeritoLevelSpec, SaltedMerkleTree512};
    use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};

    let weight_grid = Bf16DigitGrid::from_words(w_words).unwrap();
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

    let mut served_outputs = Vec::with_capacity(activations.len());
    let mut diagonals = Vec::with_capacity(activations.len());
    for x in &activations {
        let xg = Bf16DigitGrid::from_words(x).unwrap();
        let dx = xg.len();
        let width = dw + dx - 1;
        let mut y = Vec::with_capacity(rows);
        let mut pos_d = vec![0i32; rows * width];
        let mut xd = vec![0i8; dx];
        for o in 0..rows {
            y.push(bf16_dot(&w_words[o * k..(o + 1) * k], x).unwrap().bits);
            for j in 0..k {
                weight_grid.digits(w_words[o * k + j], &mut wd).unwrap();
                xg.digits(x[j], &mut xd).unwrap();
                for a in 0..dw {
                    for b in 0..dx {
                        pos_d[o * width + a + b] += i32::from(wd[a]) * i32::from(xd[b]);
                    }
                }
            }
        }
        served_outputs.push(y);
        diagonals.push(pos_d);
    }

    TestBatchTile {
        anchor,
        packed_weights,
        weight_tree,
        columns,
        w_succ_salts,
        served_outputs,
        diagonals,
        activations,
        context: PublicProjectionContext {
            registry_sha512: [0x21; 64],
            request_sha512: [0x31; 64],
            source_slot: slot,
            output_row_offset: 0,
        },
    }
}

#[cfg(feature = "proving")]
fn prove_test_chunk(
    tiles: &[TestBatchTile],
    force_wide23: bool,
) -> (
    oboro::public_bf16_projection::stage_b_batch::StageBChunkReceipt,
    Vec<oboro::pcs::LigeritoLevelSpec>,
    Vec<u32>,
) {
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::carry_collapse::build_carry_collapse_witness;
    use oboro::ir::native_fp::Bf16DigitGrid;
    use oboro::public_bf16_projection::stage_b_batch::{
        prove_stage_b_chunk, StageBChunkTileProver,
    };
    use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;

    let positions = tiles[0].activations.len();
    let max_row_bits = tiles
        .iter()
        .map(|t| t.anchor.rows.next_power_of_two().ilog2())
        .max()
        .unwrap();
    let r_tile = 1usize << max_row_bits;
    let t_pow2 = tiles.len().next_power_of_two();
    let chunk_k = tiles.iter().map(|t| t.anchor.k).max().unwrap();

    let mut flat_words = Vec::new();
    let mut flat_diags = Vec::new();
    let mut flat_e0s = Vec::new();
    for p in 0..positions {
        let g0 = Bf16DigitGrid::from_words(&tiles[0].activations[p]).unwrap();
        let pad_e0 = tiles[0].anchor.weight_grid.exponent() + g0.exponent();
        let pad_w = tiles[0].anchor.weight_grid.len() + g0.len() - 1;
        for t in 0..t_pow2 {
            if t < tiles.len() {
                let tile = &tiles[t];
                let g = Bf16DigitGrid::from_words(&tile.activations[p]).unwrap();
                let w = tile.anchor.weight_grid.len() + g.len() - 1;
                let e0 = tile.anchor.weight_grid.exponent() + g.exponent();
                flat_words.extend_from_slice(&tile.served_outputs[p]);
                flat_words.resize(flat_words.len() + (r_tile - tile.anchor.rows), 0x0000);
                for d_row in tile.diagonals[p].chunks_exact(w) {
                    flat_diags.push(d_row.to_vec());
                }
                for _ in tile.anchor.rows..r_tile {
                    flat_diags.push(vec![0i32; w]);
                }
                flat_e0s.resize(flat_e0s.len() + r_tile, e0);
            } else {
                flat_words.resize(flat_words.len() + r_tile, 0x0000);
                for _ in 0..r_tile {
                    flat_diags.push(vec![0i32; pad_w]);
                }
                flat_e0s.resize(flat_e0s.len() + r_tile, pad_e0);
            }
        }
    }
    let probe =
        build_carry_collapse_witness(&flat_diags, &flat_e0s, chunk_k, &flat_words, force_wide23)
            .unwrap();
    let (wit_levels, wit_source_ids) =
        default_witness_pcs_schedule(probe.committed_column_count() + 1, probe.padded_rows, 900);
    let col_slices: Vec<&[Vec<M31>]> = tiles.iter().map(|t| t.columns.as_slice()).collect();
    let prover_tiles: Vec<StageBChunkTileProver<'_>> = tiles
        .iter()
        .zip(&col_slices)
        .map(|(t, col_slice)| StageBChunkTileProver {
            anchor: &t.anchor,
            context: t.context,
            activations: &t.activations,
            served_outputs: &t.served_outputs,
            diagonals_per_position: &t.diagonals,
            packed_weights: &t.packed_weights,
            weight_tree: &t.weight_tree,
            weight_source: col_slice,
            weight_successor_salts: t.w_succ_salts.clone(),
        })
        .collect();
    let wit_base_salts =
        vec![[0x91; 64]; 1usize << (wit_levels[0].log_cols + wit_levels[0].blowup_bits)];
    let wit_succ_salts: Vec<Vec<[u8; 64]>> = wit_levels[1..]
        .iter()
        .map(|l| vec![[0x92; 64]; 1usize << (l.log_cols + l.blowup_bits)])
        .collect();
    let limits = WireLimits::default();
    let receipt = prove_stage_b_chunk(
        &prover_tiles,
        &CpuReferenceGpuBackend,
        &wit_levels,
        &wit_source_ids,
        wit_base_salts,
        wit_succ_salts,
        force_wide23,
        &limits,
    )
    .unwrap();
    (receipt, wit_levels, wit_source_ids)
}

#[cfg(feature = "proving")]
fn build_3tile_heterogeneous_fixture() -> Vec<TestBatchTile> {
    // 3 heterogeneous tiles (rows = 3, 2, 4; k = 3, 4, 3) across 3 ragged positions with
    // distinct activation grids across positions and distinct weight grids across tiles!
    let acts_k3 = vec![
        vec![0x3f80u16, 0x4000, 0xbf80],
        vec![0x4300, 0x3f00, 0x0000],
        vec![0xbf80, 0x4040, 0x3f80],
    ];
    let acts_k4 = vec![
        vec![0x3f80u16, 0x3f80, 0x0000, 0x4000],
        vec![0x4300, 0x0000, 0x3f00, 0xbf80],
        vec![0x3f00, 0xbf80, 0x3f80, 0x4040],
    ];
    let w0 = [
        0x3f80u16, 0x4000, 0xbf80, // row 0
        0x4040, 0x0000, 0x3f00, // row 1
        0xc000, 0x3f80, 0x4080, // row 2
    ];
    let w1 = [
        0x3f80u16, 0x4300, 0x4040, 0x4080, // row 0
        0xbf80, 0x4000, 0xc300, 0x0000, // row 1
    ];
    let w2 = [
        0x3f80u16, 0xbf80, 0x4000, // row 0
        0x4000, 0x3f80, 0x0000, // row 1
        0xbf80, 0x3f00, 0x4040, // row 2
        0x0000, 0x4080, 0xc000, // row 3
    ];
    vec![
        build_batch_tile(3, 3, 1, &w0, acts_k3.clone(), 101, 0),
        build_batch_tile(2, 4, 1, &w1, acts_k4, 105, 1),
        build_batch_tile(4, 3, 1, &w2, acts_k3, 109, 2),
    ]
}

#[cfg(feature = "proving")]
#[test]
fn nc19_1_heterogeneous_ragged_3tile_stage_b_chunk_roundtrip_and_v_w_tamper_rejected() {
    use oboro::public_bf16_projection::stage_b_batch::{
        encode_obrc_v2, verify_stage_b_chunk, StageBChunkReceipt, StageBChunkTileVerifier,
    };

    let tiles = build_3tile_heterogeneous_fixture();
    let verifier_tiles: Vec<StageBChunkTileVerifier<'_>> = tiles
        .iter()
        .map(|t| StageBChunkTileVerifier {
            anchor: &t.anchor,
            context: t.context,
            activations: &t.activations,
        })
        .collect();
    let limits = WireLimits::default();

    // 1. Honest Narrow16 AND fixed-complete Wide23 3-tile heterogeneous ragged chunks pass.
    let (receipt, wit_levels, wit_source_ids) = prove_test_chunk(&tiles, false);
    let verified = verify_stage_b_chunk(
        &verifier_tiles,
        &receipt,
        &wit_levels,
        &wit_source_ids,
        &limits,
    )
    .unwrap();
    assert_eq!(verified.tile_count, 3);
    assert_eq!(verified.tile_bits, 2);
    assert_eq!(verified.row_bits, 2);
    assert_eq!(verified.positions, 3);
    assert_eq!(verified.live_rows, 3 * 4 * 4);
    assert_eq!(verified.padded_rows, 64);

    let (wide_receipt, wide_levels, wide_sids) = prove_test_chunk(&tiles, true);
    verify_stage_b_chunk(
        &verifier_tiles,
        &wide_receipt,
        &wide_levels,
        &wide_sids,
        &limits,
    )
    .unwrap();

    // 2. Single-tile v_w_tiles[0] tamper rejected (breaks V_W_chunk == sum eq(r_tile)*pad*V_W[t]).
    let (mut forged_vws, obrb_bytes) = decode_obrc_v2(&receipt.obrc, &limits).unwrap();
    forged_vws[0] += F::ONE;
    let bad_single = StageBChunkReceipt {
        obrc: encode_obrc_v2(&forged_vws, obrb_bytes, &limits).unwrap(),
        obpo_per_tile: receipt.obpo_per_tile.clone(),
    };
    assert!(verify_stage_b_chunk(
        &verifier_tiles,
        &bad_single,
        &wit_levels,
        &wit_source_ids,
        &limits,
    )
    .is_err());

    // 3. EXACT V_W_chunk-preserving cross-tile shift in v_w_tiles:
    //    Tile 0 (rows=3 -> rb=2, pad_scale=1) and Tile 2 (rows=4 -> rb=2, pad_scale=1)
    //    are shifted by (+1, -eq_tile[0]/eq_tile[2]) so that sum eq(r_tile)*pad*V_W[t]
    //    EQUALS v_w_chunk identically! Tile 0 / Tile 2 OBPO v3 openings MUST still reject!
    use oboro::ir::native_fp::carry_collapse::build_eq_table_lsb;
    let eq_tile = build_eq_table_lsb(&verified.r_idx[2..4]);
    let pad_scale_1 = F::ONE - verified.r_idx[1];
    let (v_w_orig, obrb_bytes) = decode_obrc_v2(&receipt.obrc, &limits).unwrap();
    let mut shifted_vws = v_w_orig.clone();
    shifted_vws[0] += F::ONE;
    shifted_vws[2] -= eq_tile[0] * eq_tile[2].inv().unwrap();
    let conserved = eq_tile[0] * shifted_vws[0]
        + eq_tile[1] * pad_scale_1 * shifted_vws[1]
        + eq_tile[2] * shifted_vws[2];
    assert_eq!(conserved, verified.v_w_chunk);
    let bad_shift = StageBChunkReceipt {
        obrc: encode_obrc_v2(&shifted_vws, obrb_bytes, &limits).unwrap(),
        obpo_per_tile: receipt.obpo_per_tile.clone(),
    };
    assert!(verify_stage_b_chunk(
        &verifier_tiles,
        &bad_shift,
        &wit_levels,
        &wit_source_ids,
        &limits,
    )
    .is_err());
}

#[cfg(feature = "proving")]
#[test]
fn nc19_2_cross_tile_obpo_swap_reorder_and_duplicate_rejected() {
    use oboro::public_bf16_projection::stage_b_batch::{
        verify_stage_b_chunk, StageBChunkTileVerifier,
    };

    let tiles = build_3tile_heterogeneous_fixture();
    let (receipt, wit_levels, wit_source_ids) = prove_test_chunk(&tiles, false);
    let verifier_tiles: Vec<StageBChunkTileVerifier<'_>> = tiles
        .iter()
        .map(|t| StageBChunkTileVerifier {
            anchor: &t.anchor,
            context: t.context,
            activations: &t.activations,
        })
        .collect();
    let limits = WireLimits::default();

    // 1. Swap OBPO v3 proofs between tile 0 and tile 2 -> rejected.
    let mut swapped_obpo = receipt.clone();
    swapped_obpo.obpo_per_tile.swap(0, 2);
    assert!(verify_stage_b_chunk(
        &verifier_tiles,
        &swapped_obpo,
        &wit_levels,
        &wit_source_ids,
        &limits,
    )
    .is_err());

    // 2. Duplicate tile 0's OBPO into slot 1 -> rejected.
    let mut dup_obpo = receipt.clone();
    dup_obpo.obpo_per_tile[1] = dup_obpo.obpo_per_tile[0].clone();
    assert!(verify_stage_b_chunk(
        &verifier_tiles,
        &dup_obpo,
        &wit_levels,
        &wit_source_ids,
        &limits,
    )
    .is_err());

    // 3. Reorder verifier tiles [tile2, tile1, tile0] -> rejected.
    let reordered = vec![
        StageBChunkTileVerifier {
            anchor: &tiles[2].anchor,
            context: tiles[2].context,
            activations: &tiles[2].activations,
        },
        StageBChunkTileVerifier {
            anchor: &tiles[1].anchor,
            context: tiles[1].context,
            activations: &tiles[1].activations,
        },
        StageBChunkTileVerifier {
            anchor: &tiles[0].anchor,
            context: tiles[0].context,
            activations: &tiles[0].activations,
        },
    ];
    assert!(
        verify_stage_b_chunk(&reordered, &receipt, &wit_levels, &wit_source_ids, &limits,).is_err()
    );

    // 4. Missing OBPO tile -> rejected.
    let mut missing_obpo = receipt.clone();
    missing_obpo.obpo_per_tile.pop();
    assert!(verify_stage_b_chunk(
        &verifier_tiles,
        &missing_obpo,
        &wit_levels,
        &wit_source_ids,
        &limits,
    )
    .is_err());

    // 5. Context tamper on ONE tile (tile 2) -> rejected.
    let mut bad_ctx_tiles: Vec<StageBChunkTileVerifier<'_>> = tiles
        .iter()
        .map(|t| StageBChunkTileVerifier {
            anchor: &t.anchor,
            context: t.context,
            activations: &t.activations,
        })
        .collect();
    bad_ctx_tiles[2].context.source_slot += 1;
    assert!(verify_stage_b_chunk(
        &bad_ctx_tiles,
        &receipt,
        &wit_levels,
        &wit_source_ids,
        &limits,
    )
    .is_err());
}

#[test]
fn nc19_3_obrc_wire_header_zk_flag_noncanonical_and_trailing_bytes_rejected() {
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

    // Valid synthetic embedded OBRB header carrying ZK_TV0 flag to verify rejection propagates.
    let mut zk_obrb_payload = vec![1u8, 4, 1, RegimeFlags::ZK_TV0];
    zk_obrb_payload.extend_from_slice(&2u32.to_le_bytes());
    zk_obrb_payload.extend_from_slice(&4u32.to_le_bytes());
    zk_obrb_payload.extend_from_slice(&[0u8; 64 * 3 + F::WIRE_BYTES + 12]);
    let zk_obrb = make_frame(*b"OBRB", 1, [0, 0], &zk_obrb_payload);

    let mut payload = Vec::new();
    payload.extend_from_slice(&1u16.to_le_bytes());
    payload.extend_from_slice(&[0u8; F::WIRE_BYTES]);
    payload.extend_from_slice(&(zk_obrb.len() as u32).to_le_bytes());
    payload.extend_from_slice(&zk_obrb);

    // 1. Wrong magic / version / reserved header bytes rejected.
    assert!(decode_obrc_v1(&make_frame(*b"OBRB", 1, [0, 0], &payload), &limits).is_err());
    assert!(decode_obrc_v1(&make_frame(*b"OBRC", 2, [0, 0], &payload), &limits).is_err());
    assert!(decode_obrc_v1(&make_frame(*b"OBRC", 1, [1, 0], &payload), &limits).is_err());

    // 2. tile_count == 0 and tile_count > MAX_STAGE_B_BATCH_TILES rejected.
    let mut tc0 = payload.clone();
    tc0[0..2].copy_from_slice(&0u16.to_le_bytes());
    assert!(decode_obrc_v1(&make_frame(*b"OBRC", 1, [0, 0], &tc0), &limits).is_err());
    let mut tc_big = payload.clone();
    tc_big[0..2].copy_from_slice(&((MAX_STAGE_B_BATCH_TILES + 1) as u16).to_le_bytes());
    assert!(decode_obrc_v1(&make_frame(*b"OBRC", 1, [0, 0], &tc_big), &limits).is_err());

    // 3. Noncanonical Ext16M31 limb (M31_PRIME) inside v_w_tiles[0] rejected.
    let mut bad_limb = payload.clone();
    bad_limb[2..6].copy_from_slice(&M31_PRIME.to_le_bytes());
    assert!(decode_obrc_v1(&make_frame(*b"OBRC", 1, [0, 0], &bad_limb), &limits).is_err());

    // 4. Trailing byte after embedded OBRB rejected.
    let mut trailing = payload.clone();
    trailing.push(0x00);
    assert!(decode_obrc_v1(&make_frame(*b"OBRC", 1, [0, 0], &trailing), &limits).is_err());

    // 5. Embedded OBRB with ZK_TV0 -> ConfidentialProfileUnavailable.
    let valid_obrc = make_frame(*b"OBRC", 1, [0, 0], &payload);
    let (_, inner_obrb) = decode_obrc_v1(&valid_obrc, &limits).unwrap();
    let err = decode_obrb_v1(inner_obrb, &limits).unwrap_err();
    assert!(matches!(
        err,
        OboroError::Verify(VerifyError::ConfidentialProfileUnavailable)
    ));
}

#[cfg(feature = "proving")]
#[test]
fn nc19_4_single_tile_and_4tile_batch_witness_amortization_sanity() {
    use oboro::public_bf16_projection::stage_b_batch::{
        verify_stage_b_chunk, StageBChunkTileVerifier,
    };

    let limits = WireLimits::default();
    let acts = vec![
        vec![0x3f80u16, 0x4000, 0xbf80, 0x3f80],
        vec![0x4040, 0xbf80, 0x3f00, 0x0000],
    ];
    let w_base = [
        0x3f80u16, 0x4300, 0x4040, 0x4080, // row 0
        0xbf80, 0x4000, 0xc300, 0x0000, // row 1
    ];

    // Singleton T = 1 chunk (tile_bits = 0).
    let t1 = vec![build_batch_tile(2, 4, 1, &w_base, acts.clone(), 201, 0)];
    let (r1, l1, s1) = prove_test_chunk(&t1, false);
    let v1: Vec<StageBChunkTileVerifier<'_>> = t1
        .iter()
        .map(|t| StageBChunkTileVerifier {
            anchor: &t.anchor,
            context: t.context,
            activations: &t.activations,
        })
        .collect();
    let c1 = verify_stage_b_chunk(&v1, &r1, &l1, &s1, &limits).unwrap();
    assert_eq!(c1.tile_count, 1);
    assert_eq!(c1.tile_bits, 0);

    // 4-tile batch (tile_bits = 2): ONE OBRC frame amortizes witness PCS across all 4 tiles!
    let t4: Vec<TestBatchTile> = (0..4)
        .map(|i| build_batch_tile(2, 4, 1, &w_base, acts.clone(), 210 + i * 2, i))
        .collect();
    let (r4, l4, s4) = prove_test_chunk(&t4, false);
    let v4: Vec<StageBChunkTileVerifier<'_>> = t4
        .iter()
        .map(|t| StageBChunkTileVerifier {
            anchor: &t.anchor,
            context: t.context,
            activations: &t.activations,
        })
        .collect();
    let c4 = verify_stage_b_chunk(&v4, &r4, &l4, &s4, &limits).unwrap();
    assert_eq!(c4.tile_count, 4);
    assert_eq!(c4.tile_bits, 2);
    assert_eq!(r4.obpo_per_tile.len(), 4);
    // 4-tile OBRC is strictly smaller than 4 separate single-tile OBRCs (witness PCS + pushforwards amortized!).
    assert!(r4.obrc.len() < 2 * r1.obrc.len());
}

#[test]
fn nc19_5_obrc_v2_version_separation_and_packed31_guards_rejected() {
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

    // Synthetic embedded OBRB v2 header carrying ZK_TV0 flag.
    let mut zk_obrb_v2_payload = vec![1u8, 4, 1, RegimeFlags::ZK_TV0];
    zk_obrb_v2_payload.extend_from_slice(&2u32.to_le_bytes());
    zk_obrb_v2_payload.extend_from_slice(&4u32.to_le_bytes());
    zk_obrb_v2_payload.extend_from_slice(&[0u8; 64 * 3 + EXT16_PACKED_BYTES + 8]);
    let zk_obrb_v2 = make_frame(*b"OBRB", 2, [0, 0], &zk_obrb_v2_payload);

    let mut payload = vec![1u8]; // tile_count = 1
    payload.extend_from_slice(&[0u8; EXT16_PACKED_BYTES]); // v_w_tiles[0] (zero, 31-bit packed)
    payload.extend_from_slice(&(zk_obrb_v2.len() as u32).to_le_bytes());
    payload.extend_from_slice(&zk_obrb_v2);
    let valid_obrc_v2 = make_frame(*b"OBRC", 2, [0, 0], &payload);

    // 1. Strict magic & version separation (v1/v3 rejected by decode_obrc_v2, v2 rejected by decode_obrc_v1).
    assert!(decode_obrc_v1(&valid_obrc_v2, &limits).is_err());
    assert!(decode_obrc_v2(&make_frame(*b"OBRB", 2, [0, 0], &payload), &limits).is_err());
    assert!(decode_obrc_v2(&make_frame(*b"OBRC", 1, [0, 0], &payload), &limits).is_err());
    assert!(decode_obrc_v2(&make_frame(*b"OBRC", 3, [0, 0], &payload), &limits).is_err());
    assert!(decode_obrc_v2(&make_frame(*b"OBRC", 2, [0, 1], &payload), &limits).is_err());

    // 2. tile_count == 0 and tile_count > MAX_STAGE_B_BATCH_TILES rejected.
    let mut tc0 = payload.clone();
    tc0[0] = 0;
    assert!(decode_obrc_v2(&make_frame(*b"OBRC", 2, [0, 0], &tc0), &limits).is_err());
    let mut tc_big = payload.clone();
    tc_big[0] = (MAX_STAGE_B_BATCH_TILES + 1) as u8;
    assert!(decode_obrc_v2(&make_frame(*b"OBRC", 2, [0, 0], &tc_big), &limits).is_err());

    // 3. Noncanonical M31_PRIME in packed 31-bit v_w_tiles[0] rejected (first 31 bits all 1s).
    let mut bad_limb = payload.clone();
    bad_limb[1] = 0xff;
    bad_limb[2] = 0xff;
    bad_limb[3] = 0xff;
    bad_limb[4] = 0x7f;
    assert!(decode_obrc_v2(&make_frame(*b"OBRC", 2, [0, 0], &bad_limb), &limits).is_err());

    // 4. Trailing byte & empty embedded OBRB rejected.
    let mut trailing = payload.clone();
    trailing.push(0x00);
    assert!(decode_obrc_v2(&make_frame(*b"OBRC", 2, [0, 0], &trailing), &limits).is_err());
    let mut zero_obrb = vec![1u8];
    zero_obrb.extend_from_slice(&[0u8; EXT16_PACKED_BYTES]);
    zero_obrb.extend_from_slice(&0u32.to_le_bytes());
    assert!(decode_obrc_v2(&make_frame(*b"OBRC", 2, [0, 0], &zero_obrb), &limits).is_err());

    // 5. Embedded OBRB v2 with ZK_TV0 -> ConfidentialProfileUnavailable.
    let (vws, inner_obrb) = decode_obrc_v2(&valid_obrc_v2, &limits).unwrap();
    assert_eq!(vws.len(), 1);
    let err = decode_obrb_v2(inner_obrb, &limits).unwrap_err();
    assert!(matches!(
        err,
        OboroError::Verify(VerifyError::ConfidentialProfileUnavailable)
    ));

    // 6. End-to-end version downgrade checks under `proving`.
    #[cfg(feature = "proving")]
    {
        use oboro::public_bf16_projection::stage_b_batch::{
            encode_obrc_v1, encode_obrc_v2, verify_stage_b_chunk, StageBChunkReceipt,
            StageBChunkTileVerifier,
        };
        let tiles = build_3tile_heterogeneous_fixture();
        let verifier_tiles: Vec<StageBChunkTileVerifier<'_>> = tiles
            .iter()
            .map(|t| StageBChunkTileVerifier {
                anchor: &t.anchor,
                context: t.context,
                activations: &t.activations,
            })
            .collect();
        let (receipt, wit_levels, wit_source_ids) = prove_test_chunk(&tiles, false);
        assert_eq!(u16::from_le_bytes([receipt.obrc[4], receipt.obrc[5]]), 2);
        let (v_w_tiles, inner_obrb_v2) = decode_obrc_v2(&receipt.obrc, &limits).unwrap();
        assert_eq!(u16::from_le_bytes([inner_obrb_v2[4], inner_obrb_v2[5]]), 2);

        // Wrapping the valid inner OBRB v2 inside OBRC v1 MUST reject!
        let downgraded_obrc = StageBChunkReceipt {
            obrc: encode_obrc_v1(&v_w_tiles, inner_obrb_v2, &limits).unwrap(),
            obpo_per_tile: receipt.obpo_per_tile.clone(),
        };
        assert!(verify_stage_b_chunk(
            &verifier_tiles,
            &downgraded_obrc,
            &wit_levels,
            &wit_source_ids,
            &limits,
        )
        .is_err());

        // Downgrading the embedded OBRB v2 version header to v1 inside OBRC v2 MUST reject!
        let mut bad_inner = inner_obrb_v2.to_vec();
        bad_inner[4..6].copy_from_slice(&1u16.to_le_bytes());
        let downgraded_inner = StageBChunkReceipt {
            obrc: encode_obrc_v2(&v_w_tiles, &bad_inner, &limits).unwrap(),
            obpo_per_tile: receipt.obpo_per_tile.clone(),
        };
        assert!(verify_stage_b_chunk(
            &verifier_tiles,
            &downgraded_inner,
            &wit_levels,
            &wit_source_ids,
            &limits,
        )
        .is_err());
    }
}
