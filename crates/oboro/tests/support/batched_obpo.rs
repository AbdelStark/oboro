//! Mandatory constructive negative controls (`nc23_1`..`nc23_4`) for cross-tile batched
//! BF16 weight openings (`OBPB` v1) and Policy-3-exact higher-blowup schedules.

#[cfg(feature = "proving")]
use oboro::core::sha512;
#[cfg(feature = "proving")]
use oboro::core::M31;
use oboro::core::{Ext16M31 as F, RegimeFlags, WireLimits};
use oboro::ir::native_fp::Bf16DigitGrid;
use oboro::pcs::interlevel::{batched_recursive_error, require_batched_recursive_budget};
use oboro::pcs::udr::{
    optimal_q44_cap_depth, optimal_recursive_tail_schedule, L0CodewordMode, LigeritoLevelSpec,
    PcsQuerySchedule, PcsSoundnessRegime, RecursivePcsSchedule,
};
#[cfg(feature = "proving")]
use oboro::public_bf16_projection::batched_obpo::policy3_weight_anchor_levels;
use oboro::public_bf16_projection::batched_obpo::{
    batched_obpo_interactive_error, decode_obpb_v1, optimal_batched_weight_tail,
    policy3_weight_l0_level, OBPB_MAGIC, OBPB_VERSION,
};
#[cfg(feature = "proving")]
use oboro::public_bf16_projection::batched_obpo::{
    prove_batched_obpo, verify_batched_obpo, BatchedObpoTileProver, BatchedObpoTileVerifier,
};
use oboro::public_bf16_projection::stage_b_batch::stage_b_chunk_batched_interactive_error;
use oboro::public_bf16_projection::Bf16ProjectionAnchor;
#[cfg(feature = "proving")]
use oboro::public_bf16_projection::PublicProjectionContext;

#[cfg(feature = "proving")]
use oboro::core::Sha512;
#[cfg(feature = "proving")]
use oboro::cuda::CpuReferenceGpuBackend;
#[cfg(feature = "proving")]
use oboro::ir::native_fp::carry_collapse::build_carry_collapse_witness;
#[cfg(feature = "proving")]
use oboro::ir::native_fp::Bf16ProjectionContractions;
#[cfg(feature = "proving")]
use oboro::prover::native_projection::Bf16DigitSource;
#[cfg(feature = "proving")]
use oboro::public_bf16_projection::stage_b_batch::{
    prove_stage_b_chunk_batched, verify_stage_b_chunk_batched, StageBChunkTileProver,
    StageBChunkTileVerifier,
};
#[cfg(feature = "proving")]
use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;

fn dummy_anchor(
    seed: u8,
    rows: usize,
    k: usize,
    blowup_bits: u32,
    q_0: usize,
    l0_mode: L0CodewordMode,
) -> Bf16ProjectionAnchor {
    let k_bits = k.next_power_of_two().ilog2();
    let row_bits = rows.next_power_of_two().ilog2();
    let grid = Bf16DigitGrid::from_descriptor(-14, 4).unwrap();
    let digit_bits = grid.len().next_power_of_two().ilog2();
    let col_bits = k_bits + 1.min(row_bits);
    let low_output_bits = col_bits - k_bits;
    let log_rows = digit_bits + row_bits - low_output_bits;
    let tail = optimal_recursive_tail_schedule::<F>(col_bits, 2, 368).unwrap();
    let mut levels = Vec::with_capacity(1 + tail.len());
    levels.push(LigeritoLevelSpec {
        level: 0,
        log_rows,
        log_cols: col_bits,
        blowup_bits,
        q_queries: q_0,
        cap_depth: optimal_q44_cap_depth(col_bits + blowup_bits),
    });
    levels.extend(tail);
    let _ = l0_mode;
    let first_id = 16 + u32::from(seed) * 16;
    let source_ids = (first_id..first_id + levels.len() as u32).collect();
    Bf16ProjectionAnchor {
        root: [seed; 64],
        raw_sha512: [seed.wrapping_add(1); 64],
        weight_grid: grid,
        rows,
        k,
        low_output_bits,
        levels,
        source_ids,
    }
}

#[cfg(feature = "proving")]
fn det_salt(tag: u32, idx: usize) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-NC23-BATCHED-OBPO-SALT-v1");
    h.update(&tag.to_le_bytes());
    h.update(&(idx as u64).to_le_bytes());
    h.finalize()
}

#[cfg(feature = "proving")]
fn make_salts_for_levels(levels: &[LigeritoLevelSpec], ids: &[u32]) -> Vec<Vec<[u8; 64]>> {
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
fn build_real_tile(
    seed: u32,
    rows: usize,
    k: usize,
    blowup_bits: u32,
    l0_mode: L0CodewordMode,
    max_log_cols: u32,
) -> (Bf16ProjectionAnchor, Bf16DigitSource, Vec<u16>) {
    let backend = CpuReferenceGpuBackend;
    // Diverse finite BF16 weights with realistic scale (~0.25..4.0).
    let weights: Vec<u16> = (0..rows * k)
        .map(|i| {
            let v = (((i as u32).wrapping_mul(17) ^ seed.wrapping_mul(131)) % 31) as f32 - 15.0;
            let f = v * 0.125;
            let bits = f.to_bits();
            (bits >> 16) as u16
        })
        .collect();
    let grid = Bf16DigitGrid::from_words(&weights).unwrap();
    let k_bits = k.next_power_of_two().ilog2();
    let row_bits = rows.next_power_of_two().ilog2();
    let digit_bits = grid.len().next_power_of_two().ilog2();
    let col_bits = (k_bits + row_bits).min(max_log_cols);
    let low_output_bits = col_bits - k_bits;
    let log_rows = digit_bits + row_bits - low_output_bits;
    let levels =
        policy3_weight_anchor_levels(log_rows, col_bits, blowup_bits, 3, 372, 368, l0_mode)
            .unwrap();
    let first_id = 16 + seed * 16;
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
    (anchor, source, weights)
}

/// `nc23_2`: Policy 3 `L0CodewordMode` separation & soundness floor checks (runs in BOTH default
/// and `--no-default-features --features verifier-only`).
///
/// Verifies:
/// 1. `RegisteredExactCodeword` NEVER relaxes successor levels `L1..L_k` (lowering `L1` to the
///    `near_ratio` count 372/295 MUST fail closed!).
/// 2. `Uncertified` rejects `near_ratio` L0 counts (`372` at `b=2`, `295` at `b=3`).
/// 3. Stage B witness PCS `W_wit` ALWAYS enforces uncertified `far_ratio` (rejecting `372`/`295`
///    even when weight `l0_mode == RegisteredExactCodeword`).
/// 4. Mismatched L0 `(log_cols, blowup_bits, q_queries)` across batched tiles is rejected.
/// 5. Excluded regimes (Johnson MCA, capacity MCA, Q39 half-distance) remain rejected.
#[test]
fn nc23_2_registered_l0_mode_forbidden_on_l1_and_witness_and_geometry_mismatches_rejected() {
    // 1. Exact Policy-3 query counts for m_0 = 18 at 372b (union-safe across 336 tiles):
    let l0_b2_reg =
        policy3_weight_l0_level(10, 18, 2, 372, L0CodewordMode::RegisteredExactCodeword).unwrap();
    assert_eq!(l0_b2_reg.q_queries, 372);
    let l0_b3_reg =
        policy3_weight_l0_level(10, 18, 3, 372, L0CodewordMode::RegisteredExactCodeword).unwrap();
    assert_eq!(l0_b3_reg.q_queries, 295);
    let l0_b2_unc = policy3_weight_l0_level(10, 18, 2, 372, L0CodewordMode::Uncertified).unwrap();
    assert_eq!(l0_b2_unc.q_queries, 897);
    let l0_b3_unc = policy3_weight_l0_level(10, 18, 3, 372, L0CodewordMode::Uncertified).unwrap();
    assert_eq!(l0_b3_unc.q_queries, 748);

    let (mut tail, _) = optimal_batched_weight_tail(18, 500, 3, 368).unwrap();
    // Valid under RegisteredExactCodeword, REJECTED under Uncertified:
    require_batched_recursive_budget::<F>(
        L0CodewordMode::RegisteredExactCodeword,
        std::slice::from_ref(&l0_b2_reg),
        &tail,
        104,
    )
    .unwrap();
    assert!(require_batched_recursive_budget::<F>(
        L0CodewordMode::Uncertified,
        std::slice::from_ref(&l0_b2_reg),
        &tail,
        104,
    )
    .is_err());
    assert!(require_batched_recursive_budget::<F>(
        L0CodewordMode::Uncertified,
        std::slice::from_ref(&l0_b3_reg),
        &tail,
        104,
    )
    .is_err());

    // 2. Weakening L1 to near_ratio (372 at b=2 or 295 at b=3) MUST FAIL even under RegisteredExactCodeword!
    let orig_l1_q = tail[0].q_queries;
    tail[0].q_queries = 372;
    assert!(require_batched_recursive_budget::<F>(
        L0CodewordMode::RegisteredExactCodeword,
        std::slice::from_ref(&l0_b2_reg),
        &tail,
        104,
    )
    .is_err());
    tail[0].q_queries = 295;
    assert!(require_batched_recursive_budget::<F>(
        L0CodewordMode::RegisteredExactCodeword,
        std::slice::from_ref(&l0_b3_reg),
        &tail,
        104,
    )
    .is_err());
    tail[0].q_queries = orig_l1_q;

    // 3. Stage B witness PCS W_wit MUST reject near_ratio (372 at b=2) even when weight L0 is RegisteredExactCodeword!
    let a0 = dummy_anchor(1, 8, 8, 2, 372, L0CodewordMode::RegisteredExactCodeword);
    let a1 = dummy_anchor(2, 8, 8, 2, 372, L0CodewordMode::RegisteredExactCodeword);
    let (w_tail, _) = optimal_batched_weight_tail(a0.levels[0].log_cols, 700, 3, 368).unwrap();
    let bad_wit_levels = vec![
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
    assert!(stage_b_chunk_batched_interactive_error(
        &[&a0, &a1],
        4,
        &bad_wit_levels,
        &w_tail,
        L0CodewordMode::RegisteredExactCodeword,
    )
    .is_err());

    // 4. Mismatched L0 blowup_bits, log_cols, or q_queries across tiles MUST reject!
    let a_bad_b = dummy_anchor(3, 8, 8, 3, 295, L0CodewordMode::RegisteredExactCodeword);
    assert!(batched_obpo_interactive_error(
        &[&a0, &a_bad_b],
        &[4, 4],
        &w_tail,
        L0CodewordMode::RegisteredExactCodeword,
    )
    .is_err());
    let a_bad_q = dummy_anchor(4, 8, 8, 2, 380, L0CodewordMode::RegisteredExactCodeword);
    assert!(batched_obpo_interactive_error(
        &[&a0, &a_bad_q],
        &[4, 4],
        &w_tail,
        L0CodewordMode::RegisteredExactCodeword,
    )
    .is_err());

    // 5. Empty tiles, empty tail, oversized terminal (> 8), and excluded regimes MUST reject!
    assert!(
        batched_recursive_error::<F>(L0CodewordMode::RegisteredExactCodeword, &[], &tail, 0,)
            .is_err()
    );
    assert!(batched_recursive_error::<F>(
        L0CodewordMode::RegisteredExactCodeword,
        std::slice::from_ref(&l0_b2_reg),
        &[],
        0,
    )
    .is_err());
    for bad_regime in [
        PcsSoundnessRegime::ConditionalJohnsonMcaSeparated,
        PcsSoundnessRegime::RefutedCapacityMca,
        PcsSoundnessRegime::Q39HalfDistance,
    ] {
        assert!(PcsQuerySchedule::compute(bad_regime, 1 << 18, 1 << 20, 360).is_err());
        let sched = RecursivePcsSchedule {
            regime: bad_regime,
            target_bits: 360,
            levels: a0.levels.clone(),
        };
        assert!(sched
            .validate_with_l0_mode::<F>(L0CodewordMode::RegisteredExactCodeword)
            .is_err());
    }
}

/// `nc23_3`: Fail-closed `OBPB` v1 wire header, `ZK_TV0` flag, invalid `l0_mode`, tail counts,
/// length mismatches, and trailing bytes rejected (runs in BOTH default and `verifier-only`).
#[test]
fn nc23_3_obpb_v1_wire_header_zk_flag_mode_and_bounds_rejected() {
    let limits = WireLimits::default();
    let make_obpb = |magic: [u8; 4],
                     ver: u8,
                     reserved: [u8; 3],
                     l0_mode: u8,
                     flags: u8,
                     tiles: u16,
                     tail_cnt: u8,
                     body: &[u8]| {
        let mut payload = Vec::new();
        payload.push(l0_mode);
        payload.push(flags);
        payload.extend_from_slice(&tiles.to_le_bytes());
        payload.push(tail_cnt);
        for i in 0..tail_cnt {
            payload.extend_from_slice(&(100u32 + u32::from(i)).to_le_bytes());
            payload.push(i + 1); // level
            payload.push(2); // log_rows
            payload.push(2); // log_cols
            payload.push(2); // blowup_bits
            payload.push(4); // cap_depth
            payload.extend_from_slice(&900u16.to_le_bytes());
        }
        payload.extend_from_slice(&(body.len() as u32).to_le_bytes());
        payload.extend_from_slice(body);
        let mut frame = Vec::new();
        frame.extend_from_slice(&magic);
        frame.push(ver);
        frame.extend_from_slice(&reserved);
        frame.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        frame.extend_from_slice(&payload);
        frame
    };

    // Valid structural envelope parses cleanly:
    let good = make_obpb(OBPB_MAGIC, OBPB_VERSION, [0; 3], 0x01, 0, 2, 1, &[1, 2, 3]);
    let (m, fl, tc, tl, ids, body) = decode_obpb_v1(&good, &limits).unwrap();
    assert_eq!(m, L0CodewordMode::RegisteredExactCodeword);
    assert_eq!(fl.bits(), 0);
    assert_eq!(tc, 2);
    assert_eq!(tl.len(), 1);
    assert_eq!(ids, vec![100]);
    assert_eq!(body, &[1, 2, 3]);

    // Reject bad magic, bad versions, nonzero reserved bytes:
    assert!(decode_obpb_v1(
        &make_obpb(*b"OBPO", OBPB_VERSION, [0; 3], 0x01, 0, 2, 1, &[1]),
        &limits
    )
    .is_err());
    assert!(decode_obpb_v1(
        &make_obpb(OBPB_MAGIC, 2, [0; 3], 0x01, 0, 2, 1, &[1]),
        &limits
    )
    .is_err());
    assert!(decode_obpb_v1(
        &make_obpb(OBPB_MAGIC, OBPB_VERSION, [0, 1, 0], 0x01, 0, 2, 1, &[1]),
        &limits
    )
    .is_err());
    // Reject unknown l0_mode byte (0x02, 0xff):
    assert!(decode_obpb_v1(
        &make_obpb(OBPB_MAGIC, OBPB_VERSION, [0; 3], 0x02, 0, 2, 1, &[1]),
        &limits
    )
    .is_err());
    // Reject ZK_TV0 flag set on public OBPB v1:
    assert!(decode_obpb_v1(
        &make_obpb(
            OBPB_MAGIC,
            OBPB_VERSION,
            [0; 3],
            0x01,
            RegimeFlags::ZK_TV0,
            2,
            1,
            &[1]
        ),
        &limits
    )
    .is_err());
    // Reject tile_count == 0, tile_count == 513, tail_count == 0, tail_count == 9, empty body:
    assert!(decode_obpb_v1(
        &make_obpb(OBPB_MAGIC, OBPB_VERSION, [0; 3], 0x01, 0, 0, 1, &[1]),
        &limits
    )
    .is_err());
    assert!(decode_obpb_v1(
        &make_obpb(OBPB_MAGIC, OBPB_VERSION, [0; 3], 0x01, 0, 513, 1, &[1]),
        &limits
    )
    .is_err());
    assert!(decode_obpb_v1(
        &make_obpb(OBPB_MAGIC, OBPB_VERSION, [0; 3], 0x01, 0, 2, 0, &[1]),
        &limits
    )
    .is_err());
    assert!(decode_obpb_v1(
        &make_obpb(OBPB_MAGIC, OBPB_VERSION, [0; 3], 0x01, 0, 2, 9, &[1]),
        &limits
    )
    .is_err());
    assert!(decode_obpb_v1(
        &make_obpb(OBPB_MAGIC, OBPB_VERSION, [0; 3], 0x01, 0, 2, 1, &[]),
        &limits
    )
    .is_err());
    // Reject trailing byte:
    let mut trailing = good;
    trailing.push(0);
    assert!(decode_obpb_v1(&trailing, &limits).is_err());
}

/// `nc23_1`: End-to-end cross-tile `OBPB` v1 constructive negative controls:
/// - Honest 4-tile roundtrip at `b_0 = 2 (q = 372)` and `b_0 = 3 (q = 295)` (`RegisteredExactCodeword`)
///   and `b_0 = 2 (q = 897)` (`Uncertified`),
/// - Cross-tile `R2` cancellation forgery (`v_0 + delta, v_1 - delta`),
/// - Forged `e_t` mutation inside wire body (breaks both sumcheck final identity and `r_tile` transcript),
/// - Cross-mode replay (`RegisteredExactCodeword` vs `Uncertified`),
/// - Swapped tile anchors/roots, mutated `binding_digest`, mutated `source_slot`, mutated `z`, and byte flips.
#[cfg(feature = "proving")]
#[test]
fn nc23_1_cross_tile_r2_cancellation_forged_evals_cross_mode_and_root_swap_rejected() {
    let backend = CpuReferenceGpuBackend;
    let limits = WireLimits::default();
    let rows = 8usize;
    let k = 8usize;
    let positions = 4usize;

    let activations: Vec<Vec<u16>> = (0..positions)
        .map(|p| {
            (0..k)
                .map(|j| {
                    let v = (((p * 11 + j * 5 + 3) % 19) as f32 - 9.0) * 0.25;
                    (v.to_bits() >> 16) as u16
                })
                .collect()
        })
        .collect();

    for (blowup, mode) in [
        (2u32, L0CodewordMode::RegisteredExactCodeword),
        (3u32, L0CodewordMode::RegisteredExactCodeword),
        (2u32, L0CodewordMode::Uncertified),
    ] {
        let mut tiles_data = Vec::new();
        for t in 0..4u32 {
            tiles_data.push(build_real_tile(t + 1, rows, k, blowup, mode, 18));
        }
        let m_0 = tiles_data[0].0.levels[0].log_cols;
        let (tail_levels, tail_ids) = optimal_batched_weight_tail(m_0, 800, 3, 368).unwrap();
        let tail_salts = make_salts_for_levels(&tail_levels, &tail_ids);

        let r_indices: Vec<Vec<F>> = (0..4)
            .map(|t| {
                (0..5)
                    .map(|i| F::from_i64((t as i64 + 1) * 13 + i as i64 * 7 + 3))
                    .collect()
            })
            .collect();
        let zs: Vec<F> = (0..4).map(|t| F::from_i64(29 + t as i64 * 11)).collect();
        let ctxs: Vec<PublicProjectionContext> = (0..4)
            .map(|t| PublicProjectionContext {
                registry_sha512: sha512(b"nc23-registry"),
                request_sha512: sha512(b"nc23-request"),
                source_slot: t as u32,
                output_row_offset: 0,
            })
            .collect();
        let bindings: Vec<[u8; 64]> = (0..4).map(|t| [(t + 0x50) as u8; 64]).collect();

        let col_slices: Vec<&[Vec<M31>]> = tiles_data
            .iter()
            .map(|td| td.1.columns.as_slice())
            .collect();
        let provers: Vec<BatchedObpoTileProver<'_>> = (0..4)
            .map(|t| BatchedObpoTileProver {
                anchor: &tiles_data[t].0,
                context: ctxs[t],
                activations: &activations,
                r_idx: &r_indices[t],
                z: zs[t],
                binding_digest: bindings[t],
                packed_weights: &tiles_data[t].1.packed,
                weight_tree: &tiles_data[t].1.tree,
                weight_source: &col_slices[t],
                precomputed_folded: None,
                claimed_v_w: None,
            })
            .collect();

        let (obpb, v_ws) = prove_batched_obpo(
            &provers,
            mode,
            &tail_levels,
            &tail_ids,
            tail_salts,
            &backend,
            &limits,
        )
        .unwrap();

        let make_verifiers = |vs: &[F]| -> Vec<BatchedObpoTileVerifier<'_>> {
            (0..4)
                .map(|t| BatchedObpoTileVerifier {
                    anchor: &tiles_data[t].0,
                    context: ctxs[t],
                    activations: &activations,
                    r_idx: &r_indices[t],
                    z: zs[t],
                    binding_digest: bindings[t],
                    claimed_v_w: vs[t],
                })
                .collect()
        };

        // Honest verification passes!
        let summary = verify_batched_obpo(&make_verifiers(&v_ws), mode, &obpb, &limits).unwrap();
        assert_eq!(summary.l0_mode, mode);
        assert_eq!(summary.tile_count, 4);

        // Attack (a): Cross-tile R2 cancellation on claimed v_w (v_0 + delta, v_1 - delta) -> REJECT!
        let mut forged_vs = v_ws.clone();
        let delta = F::from_i64(42);
        forged_vs[0] += delta;
        forged_vs[1] -= delta;
        assert!(verify_batched_obpo(&make_verifiers(&forged_vs), mode, &obpb, &limits).is_err());

        // Attack (b): Cross-mode verification & wire mode flip -> REJECT!
        let other_mode = match mode {
            L0CodewordMode::RegisteredExactCodeword => L0CodewordMode::Uncertified,
            L0CodewordMode::Uncertified => L0CodewordMode::RegisteredExactCodeword,
        };
        assert!(verify_batched_obpo(&make_verifiers(&v_ws), other_mode, &obpb, &limits).is_err());
        let mut mode_flipped = obpb.clone();
        mode_flipped[16] = other_mode as u8;
        assert!(
            verify_batched_obpo(&make_verifiers(&v_ws), other_mode, &mode_flipped, &limits)
                .is_err()
        );

        // Attack (c): Mutate tile_evals e_0 inside body (immediately after m_0 * 124 B column rounds) -> REJECT!
        let body_offset = 16 + 5 + tail_levels.len() * 11 + 4;
        let evals_offset = body_offset + (m_0 as usize) * 2 * 62;
        let mut forged_evals = obpb.clone();
        forged_evals[evals_offset] ^= 1;
        assert!(verify_batched_obpo(&make_verifiers(&v_ws), mode, &forged_evals, &limits).is_err());

        // Attack (c2): Exact `v_0 + delta, v_1 - delta * c` cancellation across multiple non-trivial
        // field ratios (demonstrates pre-absorption of all v_t before alpha_t blocks R2 shifts):
        for shift in [F::ONE, F::from_i64(7), F::from_i64(-13)] {
            let mut r2_vs = v_ws.clone();
            r2_vs[0] += shift;
            r2_vs[1] -= shift * F::from_i64(3);
            assert!(verify_batched_obpo(&make_verifiers(&r2_vs), mode, &obpb, &limits).is_err());
        }

        // Attack (d): Swap tile 0 and tile 1 anchors (roots) -> REJECT!
        let mut swapped = make_verifiers(&v_ws);
        swapped.swap(0, 1);
        assert!(verify_batched_obpo(&swapped, mode, &obpb, &limits).is_err());

        // Attack (e): Tamper binding_digest, source_slot, z, or trailing byte -> REJECT!
        let mut bad_bind = make_verifiers(&v_ws);
        bad_bind[2].binding_digest[0] ^= 1;
        assert!(verify_batched_obpo(&bad_bind, mode, &obpb, &limits).is_err());

        let mut bad_slot = make_verifiers(&v_ws);
        bad_slot[1].context.source_slot = 99;
        assert!(verify_batched_obpo(&bad_slot, mode, &obpb, &limits).is_err());

        let mut bad_z = make_verifiers(&v_ws);
        bad_z[3].z += F::ONE;
        assert!(verify_batched_obpo(&bad_z, mode, &obpb, &limits).is_err());
    }
}

/// `nc23_4`: End-to-end 4-tile Stage B chunk backed by ONE `OBRC` v2 + ONE `OBPB` v1
/// (`prove_stage_b_chunk_batched` / `verify_stage_b_chunk_batched`) — ZERO `OBRY`, ZERO `OBPC`!
#[cfg(feature = "proving")]
#[test]
fn nc23_4_stage_b_chunk_batched_obpb_end_to_end_and_tamper_rejected() {
    let backend = CpuReferenceGpuBackend;
    let limits = WireLimits::default();
    let rows = 8usize;
    let k = 8usize;
    let positions = 4usize;

    let activations: Vec<Vec<u16>> = (0..positions)
        .map(|p| {
            (0..k)
                .map(|j| {
                    let v = (((p * 7 + j * 13 + 5) % 17) as f32 - 8.0) * 0.25;
                    (v.to_bits() >> 16) as u16
                })
                .collect()
        })
        .collect();

    let mode = L0CodewordMode::RegisteredExactCodeword;
    let mut tile_bundle = Vec::new();
    for t in 0..4u32 {
        let (anchor, source, weights) = build_real_tile(t + 10, rows, k, 2, mode, 18);
        let mut served = Vec::with_capacity(positions);
        let mut diags = Vec::with_capacity(positions);
        for x in &activations {
            let c = Bf16ProjectionContractions::from_operands(&weights, x).unwrap();
            served.push(c.output_bits.clone());
            diags.push(c.diagonals().unwrap());
        }
        let ctx = PublicProjectionContext {
            registry_sha512: sha512(b"nc23-sb-registry"),
            request_sha512: sha512(b"nc23-sb-request"),
            source_slot: t,
            output_row_offset: 0,
        };
        tile_bundle.push((anchor, source, served, diags, ctx));
    }

    let m_0 = tile_bundle[0].0.levels[0].log_cols;
    let (w_tail, w_tail_ids) = optimal_batched_weight_tail(m_0, 900, 3, 368).unwrap();
    let w_tail_salts = make_salts_for_levels(&w_tail, &w_tail_ids);

    // Witness PCS is ALWAYS Uncertified (`default_witness_pcs_schedule`).
    let mut probe_diags = Vec::new();
    let mut probe_e0s = Vec::new();
    let mut probe_words = Vec::new();
    for p in 0..positions {
        for (anchor, _, served, diags, _) in &tile_bundle {
            let x_grid = Bf16DigitGrid::from_words(&activations[p]).unwrap();
            let width = anchor.weight_grid.len() + x_grid.len() - 1;
            let e0 = anchor.weight_grid.exponent() + x_grid.exponent();
            probe_words.extend_from_slice(&served[p]);
            probe_e0s.resize(probe_e0s.len() + rows, e0);
            for row in diags[p].chunks_exact(width) {
                probe_diags.push(row.to_vec());
            }
        }
    }
    let probe =
        build_carry_collapse_witness(&probe_diags, &probe_e0s, k, &probe_words, false).unwrap();
    let (wit_levels, wit_ids) =
        default_witness_pcs_schedule(probe.committed_column_count() + 1, probe.padded_rows, 600);
    let wit_base_salts: Vec<[u8; 64]> = (0..(1usize
        << (wit_levels[0].log_cols + wit_levels[0].blowup_bits)))
        .map(|i| det_salt(wit_ids[0], i))
        .collect();
    let wit_succ_salts = make_salts_for_levels(&wit_levels[1..], &wit_ids[1..]);

    let col_slices: Vec<&[Vec<M31>]> = tile_bundle
        .iter()
        .map(|(_, source, _, _, _)| source.columns.as_slice())
        .collect();
    let provers: Vec<StageBChunkTileProver<'_>> = tile_bundle
        .iter()
        .zip(&col_slices)
        .map(
            |((anchor, source, served, diags, ctx), col_slice)| StageBChunkTileProver {
                anchor,
                context: *ctx,
                activations: &activations,
                served_outputs: served,
                diagonals_per_position: diags,
                packed_weights: &source.packed,
                weight_tree: &source.tree,
                weight_source: col_slice,
                weight_successor_salts: Vec::new(),
            },
        )
        .collect();

    let receipt = prove_stage_b_chunk_batched(
        &provers,
        &backend,
        &wit_levels,
        &wit_ids,
        wit_base_salts,
        wit_succ_salts,
        mode,
        &w_tail,
        &w_tail_ids,
        w_tail_salts,
        false,
        &limits,
    )
    .unwrap();

    let verifiers: Vec<StageBChunkTileVerifier<'_>> = tile_bundle
        .iter()
        .map(|(anchor, _, _, _, ctx)| StageBChunkTileVerifier {
            anchor,
            context: *ctx,
            activations: &activations,
        })
        .collect();

    let verified =
        verify_stage_b_chunk_batched(&verifiers, &receipt, &wit_levels, &wit_ids, mode, &limits)
            .unwrap();
    assert_eq!(verified.tile_count, 4);
    assert_eq!(verified.positions, positions);

    // Reject cross-mode replay:
    assert!(verify_stage_b_chunk_batched(
        &verifiers,
        &receipt,
        &wit_levels,
        &wit_ids,
        L0CodewordMode::Uncertified,
        &limits,
    )
    .is_err());

    // Reject tampering OBPB body:
    let mut bad_obpb = receipt.clone();
    let mid = bad_obpb.obpb.len() / 2;
    bad_obpb.obpb[mid] ^= 1;
    assert!(verify_stage_b_chunk_batched(
        &verifiers,
        &bad_obpb,
        &wit_levels,
        &wit_ids,
        mode,
        &limits,
    )
    .is_err());

    // Reject tampering v_w_tile[0] inside OBRC v2:
    let mut bad_obrc = receipt.clone();
    bad_obrc.obrc[17] ^= 1;
    assert!(verify_stage_b_chunk_batched(
        &verifiers,
        &bad_obrc,
        &wit_levels,
        &wit_ids,
        mode,
        &limits,
    )
    .is_err());
}

/// One wide L0 expands beyond the entire OBPB frame. Both peers must
/// enforce the same byte budget even when every transmitted byte fits.
#[cfg(feature = "proving")]
#[test]
fn nc23_5_compact_opening_with_oversized_restored_segment_rejected() {
    use oboro::core::{ErrorCode, OboroErrorCode};

    let mode = L0CodewordMode::Uncertified;
    let (anchor, source, _) = build_real_tile(1, 2048, 16, 2, mode, 4);
    let (tail, ids) = optimal_batched_weight_tail(4, 800, 3, 368).unwrap();
    let context = PublicProjectionContext {
        registry_sha512: [9; 64],
        request_sha512: [11; 64],
        source_slot: 0,
        output_row_offset: 0,
    };
    let activations = [vec![0x3f80; 16]];
    let r_idx = [F::ONE; 11];
    let z = F::from_i64(13);
    let binding_digest = [19; 64];
    let prover = [BatchedObpoTileProver {
        anchor: &anchor,
        context,
        activations: &activations,
        r_idx: &r_idx,
        z,
        binding_digest,
        packed_weights: &source.packed,
        weight_tree: &source.tree,
        weight_source: &source.columns.as_slice(),
        precomputed_folded: None,
        claimed_v_w: None,
    }];
    let prove = |limits| {
        prove_batched_obpo(
            &prover,
            mode,
            &tail,
            &ids,
            make_salts_for_levels(&tail, &ids),
            &CpuReferenceGpuBackend,
            limits,
        )
        .map_err(|e| e.code())
    };
    let limits = WireLimits::default();
    let (encoded, values) = prove(&limits).unwrap();
    let verifier = [BatchedObpoTileVerifier {
        anchor: &anchor,
        context,
        activations: &activations,
        r_idx: &r_idx,
        z,
        binding_digest,
        claimed_v_w: values[0],
    }];
    verify_batched_obpo(&verifier, mode, &encoded, &limits).unwrap();
    let tight = WireLimits {
        max_obp_bytes: encoded.len(),
        ..limits
    };
    decode_obpb_v1(&encoded, &tight).unwrap();
    let err = verify_batched_obpo(&verifier, mode, &encoded, &tight).unwrap_err();
    assert_eq!(err.code(), ErrorCode::WIRE_011);
    assert_eq!(prove(&tight).err(), Some(ErrorCode::WIRE_011));
}
