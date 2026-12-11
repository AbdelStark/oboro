//! Live CPU-host surrogate benchmark comparing baseline `OBPO v3` (`3.56 MB`/tile) against
//! RFC-0016 cross-tile batched `OBPB v1` weight openings (`T = 1, 4, 10, 16, 32` tiles) and
//! 4-tile Stage B `OBRC v2 + OBPB v1` on Llama 3.1 8B-shaped `128 x 4096` tiles
//! (`docs/measurements/llama31-8b-layer0-q/input.bf16`).
//!
//! All local byte counts and wall-clock timings are measured on the local CPU host
//! (`evidence_class: "cpu_host_surrogate"`). Full 336-tile Llama 3.1 8B projections are tagged
//! `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

use oboro::core::{sha512, Ext16M31 as F, Sha512, WireLimits};
use oboro::cuda::CpuReferenceGpuBackend;
use oboro::ir::native_fp::carry_collapse::build_carry_collapse_witness;
use oboro::ir::native_fp::{Bf16DigitGrid, Bf16ProjectionContractions};
use oboro::pcs::udr::{L0CodewordMode, LigeritoLevelSpec};
use oboro::prover::native_projection::Bf16DigitSource;
use oboro::public_bf16_projection::batched_obpo::{
    optimal_batched_weight_tail, policy3_weight_anchor_levels, prove_batched_obpo,
    verify_batched_obpo, BatchedObpoTileProver, BatchedObpoTileVerifier,
};
use oboro::public_bf16_projection::stage_b_batch::{
    prove_stage_b_chunk, prove_stage_b_chunk_batched, verify_stage_b_chunk,
    verify_stage_b_chunk_batched, StageBChunkTileProver, StageBChunkTileVerifier,
};
use oboro::public_bf16_projection::succinct::default_witness_pcs_schedule;
use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

const ROWS: usize = 128;
const K: usize = 4096;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_normal(&mut self, sigma: f64) -> f64 {
        let mut sum = 0.0f64;
        for _ in 0..6 {
            sum += (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        }
        (sum - 3.0) * core::f64::consts::SQRT_2 * sigma
    }
}

fn f32_to_finite_bf16(value: f32) -> u16 {
    let bits = value.clamp(-3.3e38_f32, 3.3e38_f32).to_bits();
    let word = (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
    if (word & 0x7f80) == 0x7f80 {
        (word & 0x8000) | 0x7f7f
    } else {
        word
    }
}

fn deterministic_salt(tag: u32, index: usize) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-BATCHED-OBPO-BENCH-SALT-v1");
    h.update(&tag.to_le_bytes());
    h.update(&(index as u64).to_le_bytes());
    h.finalize()
}

fn make_level_salts(levels: &[LigeritoLevelSpec], ids: &[u32]) -> Vec<Vec<[u8; 64]>> {
    levels
        .iter()
        .zip(ids)
        .map(|(l, &id)| {
            (0..(1usize << (l.log_cols + l.blowup_bits)))
                .map(|i| deterministic_salt(id, i))
                .collect()
        })
        .collect()
}

fn build_activations(
    path: Option<&PathBuf>,
    positions: usize,
) -> Result<Vec<Vec<u16>>, Box<dyn Error>> {
    let base: Vec<u16> = match path {
        Some(p) => {
            let bytes = std::fs::read(p)?;
            if bytes.len() != K * 2 {
                return Err(format!("expected {} bytes in {}", K * 2, p.display()).into());
            }
            bytes
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        }
        None => {
            let mut rng = SplitMix64(0x0b07_0a17_2026_3001);
            (0..K)
                .map(|_| f32_to_finite_bf16(rng.next_normal(0.35) as f32))
                .collect()
        }
    };
    let mut rng = SplitMix64(0x0b07_0a17_2026_3002);
    let mut rows = Vec::with_capacity(positions);
    rows.push(base.clone());
    for pos in 1..positions {
        let shift = (pos * 131) % K;
        let mut row = Vec::with_capacity(K);
        for i in 0..K {
            let mut w = base[(i + shift) % K];
            if (rng.next_u64() & 1) == 1 && (w & 0x7fff) != 0 {
                w ^= 0x8000;
            }
            row.push(w);
        }
        rows.push(row);
    }
    Ok(rows)
}

fn build_baseline_anchor(
    weights: &[u16],
    weight_grid: Bf16DigitGrid,
    root: [u8; 64],
    first_id: u32,
) -> Bf16ProjectionAnchor {
    let k_bits = K.next_power_of_two().ilog2();
    let row_bits = ROWS.next_power_of_two().ilog2();
    let digit_bits = weight_grid.len().next_power_of_two().ilog2();
    let col_bits = 18.min(k_bits + row_bits);
    let low_output_bits = col_bits - k_bits;
    let make_level = |level: u8, log_rows: u32, log_cols: u32| LigeritoLevelSpec {
        level,
        log_rows,
        log_cols,
        q_queries: if level == 0 { 1500 } else { 1000 },
        blowup_bits: if level == 0 { 1 } else { 2 },
        cap_depth: 6.min(log_cols + 1),
    };
    let mut levels = vec![make_level(
        0,
        digit_bits + row_bits - low_output_bits,
        col_bits,
    )];
    let mut c = col_bits;
    while c > 8 {
        let r = 4.min(c - 6);
        c -= r;
        levels.push(make_level(levels.len() as u8, r, c));
    }
    let source_ids = (first_id..first_id + levels.len() as u32).collect();
    let raw_bytes: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
    Bf16ProjectionAnchor {
        root,
        raw_sha512: sha512(&raw_bytes),
        weight_grid,
        rows: ROWS,
        k: K,
        low_output_bits,
        levels,
        source_ids,
    }
}

struct RegisteredTile {
    anchor: Bf16ProjectionAnchor,
    source: Bf16DigitSource,
    context: PublicProjectionContext,
    weights: Vec<u16>,
}

fn build_policy3_tile(
    backend: &CpuReferenceGpuBackend,
    t: usize,
    blowup_bits: u32,
    mode: L0CodewordMode,
) -> Result<RegisteredTile, Box<dyn Error>> {
    let mut rng = SplitMix64(0x0b07_0a17_2026_4000 + t as u64);
    let weights: Vec<u16> = (0..ROWS * K)
        .map(|_| f32_to_finite_bf16(rng.next_normal(0.02) as f32))
        .collect();
    let weight_grid = Bf16DigitGrid::from_words(&weights)?;
    let k_bits = K.next_power_of_two().ilog2();
    let row_bits = ROWS.next_power_of_two().ilog2();
    let digit_bits = weight_grid.len().next_power_of_two().ilog2();
    let col_bits = 18.min(k_bits + row_bits);
    let low_output_bits = col_bits - k_bits;
    let log_rows = digit_bits + row_bits - low_output_bits;
    let levels = policy3_weight_anchor_levels(log_rows, col_bits, blowup_bits, 3, 372, 368, mode)?;
    let first_id = 16 + (t as u32) * 16;
    let source_ids: Vec<u32> = (first_id..first_id + levels.len() as u32).collect();
    let base_leaves = 1usize << (levels[0].log_cols + levels[0].blowup_bits);
    let base_salts: Vec<[u8; 64]> = (0..base_leaves)
        .map(|i| deterministic_salt(source_ids[0], i))
        .collect();
    let source = Bf16DigitSource::build(
        backend,
        &weights,
        K,
        weight_grid,
        &levels[0],
        source_ids[0],
        base_salts,
    )?;
    let raw_bytes: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
    let anchor = Bf16ProjectionAnchor {
        root: source.tree.root(),
        raw_sha512: sha512(&raw_bytes),
        weight_grid,
        rows: ROWS,
        k: K,
        low_output_bits,
        levels,
        source_ids,
    };
    Ok(RegisteredTile {
        anchor,
        source,
        context: PublicProjectionContext {
            registry_sha512: sha512(b"OBORO-BATCHED-OBPO-BENCH-REGISTRY-v1"),
            request_sha512: sha512(b"OBORO-BATCHED-OBPO-BENCH-REQUEST-v1"),
            source_slot: t as u32,
            output_row_offset: 0,
        },
        weights,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut fixture: Option<PathBuf> = None;
    let mut positions = 32usize;
    let mut max_tiles = 10usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--activation-fixture" => {
                fixture = Some(PathBuf::from(
                    args.next().ok_or("--activation-fixture requires a path")?,
                ));
            }
            "--positions" => {
                positions = args.next().ok_or("--positions requires a count")?.parse()?;
            }
            "--max-tiles" => {
                max_tiles = args.next().ok_or("--max-tiles requires a count")?.parse()?;
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    let activations = build_activations(fixture.as_ref(), positions)?;
    let backend = CpuReferenceGpuBackend;
    let limits = WireLimits::default();

    // 1. Measure baseline 4-tile Stage B chunk (`OBRC v2 + 4x OBPO v3`).
    let mut base_tiles = Vec::with_capacity(4);
    for t in 0..4 {
        let mut rng = SplitMix64(0x0b07_0a17_2026_4000 + t as u64);
        let weights: Vec<u16> = (0..ROWS * K)
            .map(|_| f32_to_finite_bf16(rng.next_normal(0.02) as f32))
            .collect();
        let weight_grid = Bf16DigitGrid::from_words(&weights)?;
        let tmpl = build_baseline_anchor(&weights, weight_grid, [0; 64], 16 + (t as u32) * 8);
        let base_leaves = 1usize << (tmpl.levels[0].log_cols + tmpl.levels[0].blowup_bits);
        let base_salts: Vec<[u8; 64]> = (0..base_leaves)
            .map(|i| deterministic_salt(tmpl.source_ids[0], i))
            .collect();
        let source = Bf16DigitSource::build(
            &backend,
            &weights,
            K,
            weight_grid,
            &tmpl.levels[0],
            tmpl.source_ids[0],
            base_salts,
        )?;
        let anchor = Bf16ProjectionAnchor {
            root: source.tree.root(),
            ..tmpl
        };
        let mut served = Vec::with_capacity(positions);
        let mut diags = Vec::with_capacity(positions);
        for x in &activations {
            let c = Bf16ProjectionContractions::from_operands(&weights, x)?;
            served.push(c.output_bits.clone());
            diags.push(c.diagonals()?);
        }
        base_tiles.push((
            anchor,
            source,
            served,
            diags,
            PublicProjectionContext {
                registry_sha512: sha512(b"OBORO-BATCHED-OBPO-BENCH-REGISTRY-v1"),
                request_sha512: sha512(b"OBORO-BATCHED-OBPO-BENCH-REQUEST-v1"),
                source_slot: t as u32,
                output_row_offset: 0,
            },
        ));
    }

    let mut probe_diags = Vec::new();
    let mut probe_e0s = Vec::new();
    let mut probe_words = Vec::new();
    for p in 0..positions {
        let x_grid = Bf16DigitGrid::from_words(&activations[p])?;
        for (anchor, _, served, diags, _) in &base_tiles {
            let width = anchor.weight_grid.len() + x_grid.len() - 1;
            let e0 = anchor.weight_grid.exponent() + x_grid.exponent();
            probe_words.extend_from_slice(&served[p]);
            probe_e0s.resize(probe_e0s.len() + ROWS, e0);
            for row in diags[p].chunks_exact(width) {
                probe_diags.push(row.to_vec());
            }
        }
    }
    let probe = build_carry_collapse_witness(&probe_diags, &probe_e0s, K, &probe_words, false)?;
    let (wit_levels, wit_ids) =
        default_witness_pcs_schedule(probe.committed_column_count() + 1, probe.padded_rows, 900);
    let wit_base_salts: Vec<[u8; 64]> = (0..(1usize
        << (wit_levels[0].log_cols + wit_levels[0].blowup_bits)))
        .map(|i| deterministic_salt(wit_ids[0], i))
        .collect();
    let wit_succ_salts = make_level_salts(&wit_levels[1..], &wit_ids[1..]);

    let base_col_slices: Vec<&[Vec<oboro::core::M31>]> = base_tiles
        .iter()
        .map(|(_, s, _, _, _)| s.columns.as_slice())
        .collect();
    let base_provers: Vec<StageBChunkTileProver<'_>> = base_tiles
        .iter()
        .zip(&base_col_slices)
        .map(|((a, s, y, d, ctx), cs)| StageBChunkTileProver {
            anchor: a,
            context: *ctx,
            activations: &activations,
            served_outputs: y,
            diagonals_per_position: d,
            packed_weights: &s.packed,
            weight_tree: &s.tree,
            weight_source: cs,
            weight_successor_salts: make_level_salts(&a.levels[1..], &a.source_ids[1..]),
        })
        .collect();
    let base_verifiers: Vec<StageBChunkTileVerifier<'_>> = base_tiles
        .iter()
        .map(|(a, _, _, _, ctx)| StageBChunkTileVerifier {
            anchor: a,
            context: *ctx,
            activations: &activations,
        })
        .collect();

    let t0 = Instant::now();
    let base_receipt = prove_stage_b_chunk(
        &base_provers,
        &backend,
        &wit_levels,
        &wit_ids,
        wit_base_salts.clone(),
        wit_succ_salts.clone(),
        false,
        &limits,
    )?;
    let base_prove_ms = t0.elapsed().as_secs_f64() * 1e3;
    let t1 = Instant::now();
    let _ = verify_stage_b_chunk(
        &base_verifiers,
        &base_receipt,
        &wit_levels,
        &wit_ids,
        &limits,
    )?;
    let base_verify_ms = t1.elapsed().as_secs_f64() * 1e3;
    let base_obpo_avg = base_receipt
        .obpo_per_tile
        .iter()
        .map(Vec::len)
        .sum::<usize>() as f64
        / 4.0;
    let base_total = base_receipt.obrc.len()
        + base_receipt
            .obpo_per_tile
            .iter()
            .map(Vec::len)
            .sum::<usize>();

    println!(
        "=== Oboro RFC-0016 Cross-Tile Batched OBPO (`OBPB` v1) CPU Host Surrogate Benchmark ==="
    );
    println!("evidence_class: cpu_host_surrogate (local CPU, NOT GPU wall-clock)");
    println!(
        "tile_shape: {ROWS} x {K} (m_0 = 18), positions = {positions}, max_tiles = {max_tiles}"
    );
    println!();
    println!(
        "Baseline 4-tile Stage B (OBRC v2 + 4x OBPO v3): total = {:.2} KB (OBRC = {:.2} KB, avg OBPO v3 = {:.2} KB/tile, prove = {:.1} ms, verify = {:.1} ms)",
        base_total as f64 / 1024.0,
        base_receipt.obrc.len() as f64 / 1024.0,
        base_obpo_avg / 1024.0,
        base_prove_ms,
        base_verify_ms,
    );
    println!();

    // 2. Sweep OBPB v1 across (blowup_bits, L0CodewordMode) and tile batch sizes.
    let (tail_levels, tail_ids) = optimal_batched_weight_tail(18, 2000, 3, 368)?;
    let tail_salts = make_level_salts(&tail_levels, &tail_ids);
    let r_bits =
        (ROWS.next_power_of_two().ilog2() + positions.next_power_of_two().ilog2()) as usize;
    let r_idx: Vec<F> = (0..r_bits)
        .map(|i| F::from_i64(17 + i as i64 * 11))
        .collect();
    let z = F::from_i64(41);

    let batch_sizes: Vec<usize> = [1, 4, 10, 16, 32]
        .into_iter()
        .filter(|&t| t <= max_tiles)
        .collect();

    for (label, blowup_bits, mode) in [
        (
            "b0=2 q=372 RegisteredExactCodeword",
            2u32,
            L0CodewordMode::RegisteredExactCodeword,
        ),
        (
            "b0=3 q=295 RegisteredExactCodeword",
            3u32,
            L0CodewordMode::RegisteredExactCodeword,
        ),
        ("b0=2 q=897 Uncertified", 2u32, L0CodewordMode::Uncertified),
    ] {
        println!(
            "--- Schedule: {label} (shared tail = {} levels, Policy 3 <= 2^-360) ---",
            tail_levels.len()
        );
        let mut tiles = Vec::with_capacity(max_tiles);
        for t in 0..max_tiles {
            tiles.push(build_policy3_tile(&backend, t, blowup_bits, mode)?);
        }
        let col_slices: Vec<&[Vec<oboro::core::M31>]> =
            tiles.iter().map(|t| t.source.columns.as_slice()).collect();

        for &batch_t in &batch_sizes {
            let provers: Vec<BatchedObpoTileProver<'_>> = (0..batch_t)
                .map(|t| BatchedObpoTileProver {
                    anchor: &tiles[t].anchor,
                    context: tiles[t].context,
                    activations: &activations,
                    r_idx: &r_idx,
                    z,
                    binding_digest: [(t as u8).wrapping_add(0x20); 64],
                    packed_weights: &tiles[t].source.packed,
                    weight_tree: &tiles[t].source.tree,
                    weight_source: &col_slices[t],
                    precomputed_folded: None,
                    claimed_v_w: None,
                })
                .collect();
            let tp0 = Instant::now();
            let (obpb, v_ws) = prove_batched_obpo(
                &provers,
                mode,
                &tail_levels,
                &tail_ids,
                tail_salts.clone(),
                &backend,
                &limits,
            )?;
            let prove_ms = tp0.elapsed().as_secs_f64() * 1e3;

            let verifiers: Vec<BatchedObpoTileVerifier<'_>> = (0..batch_t)
                .map(|t| BatchedObpoTileVerifier {
                    anchor: &tiles[t].anchor,
                    context: tiles[t].context,
                    activations: &activations,
                    r_idx: &r_idx,
                    z,
                    binding_digest: [(t as u8).wrapping_add(0x20); 64],
                    claimed_v_w: v_ws[t],
                })
                .collect();
            let tv0 = Instant::now();
            let _ = verify_batched_obpo(&verifiers, mode, &obpb, &limits)?;
            let verify_ms = tv0.elapsed().as_secs_f64() * 1e3;
            let per_tile_kb = (obpb.len() as f64 / batch_t as f64) / 1024.0;
            let shrink_x = base_obpo_avg / (obpb.len() as f64 / batch_t as f64);
            println!(
                "  T={batch_t:2}: OBPB = {:8.2} KB | {:7.2} KB/tile ({:5.2}x smaller vs OBPO v3) | prove = {:7.1} ms | verify = {:6.1} ms",
                obpb.len() as f64 / 1024.0,
                per_tile_kb,
                shrink_x,
                prove_ms,
                verify_ms,
            );
        }

        // Also benchmark 4-tile Stage B chunk (`OBRC v2 + ONE OBPB v1`) if max_tiles >= 4:
        if max_tiles >= 4 {
            let mut sb_served = Vec::with_capacity(4);
            let mut sb_diags = Vec::with_capacity(4);
            for tile in tiles.iter().take(4) {
                let mut s_p = Vec::with_capacity(positions);
                let mut d_p = Vec::with_capacity(positions);
                for x in &activations {
                    let c = Bf16ProjectionContractions::from_operands(&tile.weights, x)?;
                    s_p.push(c.output_bits.clone());
                    d_p.push(c.diagonals()?);
                }
                sb_served.push(s_p);
                sb_diags.push(d_p);
            }
            let sb_provers: Vec<StageBChunkTileProver<'_>> = (0..4)
                .map(|t| StageBChunkTileProver {
                    anchor: &tiles[t].anchor,
                    context: tiles[t].context,
                    activations: &activations,
                    served_outputs: &sb_served[t],
                    diagonals_per_position: &sb_diags[t],
                    packed_weights: &tiles[t].source.packed,
                    weight_tree: &tiles[t].source.tree,
                    weight_source: &col_slices[t],
                    weight_successor_salts: Vec::new(),
                })
                .collect();
            let sb_verifiers: Vec<StageBChunkTileVerifier<'_>> = (0..4)
                .map(|t| StageBChunkTileVerifier {
                    anchor: &tiles[t].anchor,
                    context: tiles[t].context,
                    activations: &activations,
                })
                .collect();
            let tp0 = Instant::now();
            let sb_receipt = prove_stage_b_chunk_batched(
                &sb_provers,
                &backend,
                &wit_levels,
                &wit_ids,
                wit_base_salts.clone(),
                wit_succ_salts.clone(),
                mode,
                &tail_levels,
                &tail_ids,
                tail_salts.clone(),
                false,
                &limits,
            )?;
            let sb_prove_ms = tp0.elapsed().as_secs_f64() * 1e3;
            let tv0 = Instant::now();
            let _ = verify_stage_b_chunk_batched(
                &sb_verifiers,
                &sb_receipt,
                &wit_levels,
                &wit_ids,
                mode,
                &limits,
            )?;
            let sb_verify_ms = tv0.elapsed().as_secs_f64() * 1e3;
            let sb_total = sb_receipt.obrc.len() + sb_receipt.obpb.len();
            println!(
                "  4-tile Stage B (OBRC v2 + OBPB v1): total = {:.2} KB ({:.2}x smaller vs baseline {:.2} KB) | OBRC = {:.2} KB, OBPB = {:.2} KB | prove = {:.1} ms, verify = {:.1} ms",
                sb_total as f64 / 1024.0,
                base_total as f64 / sb_total as f64,
                base_total as f64 / 1024.0,
                sb_receipt.obrc.len() as f64 / 1024.0,
                sb_receipt.obpb.len() as f64 / 1024.0,
                sb_prove_ms,
                sb_verify_ms,
            );
        }
        println!();
    }

    println!("=== Analytical 336-Tile Llama 3.1 8B Weight-Opening Projection ===");
    println!("evidence_class: DerivedRoofline {{ measured_hardware_claims_permitted: false }}");
    println!("Baseline 336x OBPO v3 (b0=1 q=1500, L1..L3 b=2 q=1000): 2,204 MB (1,303 MB L0 + 901 MB L1..L3)");
    println!("OBPB v1 (b0=2 q=372 RegisteredExactCodeword, 33 layer batches): 410 MB (5.38x smaller; 1 model-wide batch: 349 MB, 6.32x smaller)");
    println!("OBPB v1 (b0=3 q=295 RegisteredExactCodeword, 33 layer batches): 346 MB (6.37x smaller; 1 model-wide batch: 286 MB, 7.71x smaller)");

    Ok(())
}
