//! Live CPU-host surrogate A/B benchmark comparing RFC-0015 Stage B v2 (`OBRC` v2, 4 `Ext16`/key)
//! against Stage B v3 (`OBRC` v3, 1 `Ext16`/key `p_rs`-only + `g(1)`-omitted rounds + `b <= 3`
//! uncertified witness PCS) and combined `OBRC v3 + OBPB v1` across `T = 4, 8, 16` tiles at
//! `P = 256` on Llama 3.1 8B-shaped `128 x 4096` tiles
//! (`docs/measurements/llama31-8b-layer0-q/input.bf16`).
//!
//! All local byte counts and wall-clock timings are measured on the local CPU host
//! (`evidence_class: "cpu_host_surrogate"`). Full-model projections are tagged
//! `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }`.

use oboro::core::{sha512, Sha512, WireLimits, M31};
use oboro::cuda::CpuReferenceGpuBackend;
use oboro::ir::native_fp::carry_collapse::build_carry_collapse_witness;
use oboro::ir::native_fp::{Bf16DigitGrid, Bf16ProjectionContractions};
use oboro::pcs::udr::{L0CodewordMode, LigeritoLevelSpec};
use oboro::prover::native_projection::Bf16DigitSource;
use oboro::public_bf16_projection::batched_obpo::{
    optimal_batched_weight_tail, policy3_weight_anchor_levels,
};
use oboro::public_bf16_projection::obrs_packed::{
    stage_b_v3_witness_pcs_schedule, EXT16_PACKED_BYTES,
};
use oboro::public_bf16_projection::stage_b::{decode_obrb_v2, decode_obrb_v3};
use oboro::public_bf16_projection::stage_b_batch::{
    decode_obrc_v2, decode_obrc_v3, prove_stage_b_chunk, prove_stage_b_chunk_v3,
    prove_stage_b_chunk_v3_batched, verify_stage_b_chunk, verify_stage_b_chunk_v3,
    verify_stage_b_chunk_v3_batched, StageBChunkTileProver, StageBChunkTileVerifier,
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
    h.update(b"OBORO-STAGEB-V3-BENCH-SALT-v1");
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
            let mut rng = SplitMix64(0x0b07_0a17_2026_1001);
            (0..K)
                .map(|_| f32_to_finite_bf16(rng.next_normal(0.35) as f32))
                .collect()
        }
    };
    let mut rng = SplitMix64(0x0b07_0a17_2026_1002);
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

struct TileBundle {
    anchor: Bf16ProjectionAnchor,
    source: Bf16DigitSource,
    served: Vec<Vec<u16>>,
    diags: Vec<Vec<i32>>,
    context: PublicProjectionContext,
}

fn build_tile(
    backend: &CpuReferenceGpuBackend,
    t: usize,
    activations: &[Vec<u16>],
    blowup_bits: u32,
    l0_mode: L0CodewordMode,
) -> Result<TileBundle, Box<dyn Error>> {
    let mut rng = SplitMix64(0x0b07_0a17_2026_2000 + t as u64);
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
    let levels =
        policy3_weight_anchor_levels(log_rows, col_bits, blowup_bits, 3, 372, 368, l0_mode)?;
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
    let mut served = Vec::with_capacity(activations.len());
    let mut diags = Vec::with_capacity(activations.len());
    for x in activations {
        let c = Bf16ProjectionContractions::from_operands(&weights, x)?;
        served.push(c.output_bits.clone());
        diags.push(c.diagonals()?);
    }
    Ok(TileBundle {
        anchor,
        source,
        served,
        diags,
        context: PublicProjectionContext {
            registry_sha512: sha512(b"OBORO-STAGEB-V3-BENCH-REGISTRY-v1"),
            request_sha512: sha512(b"OBORO-STAGEB-V3-BENCH-REQUEST-v1"),
            source_slot: t as u32,
            output_row_offset: 0,
        },
    })
}

fn build_probe_cols_and_rows(
    tiles: &[TileBundle],
    activations: &[Vec<u16>],
) -> Result<(usize, usize), Box<dyn Error>> {
    let mut flat_diags = Vec::new();
    let mut flat_e0s = Vec::new();
    let mut flat_words = Vec::new();
    let t_pow2 = tiles.len().next_power_of_two();
    for (p, x) in activations.iter().enumerate() {
        let xg = Bf16DigitGrid::from_words(x)?;
        let pad_w = tiles[0].anchor.weight_grid.len() + xg.len() - 1;
        let pad_e0 = tiles[0].anchor.weight_grid.exponent() + xg.exponent();
        for t in 0..t_pow2 {
            if t < tiles.len() {
                let tile = &tiles[t];
                let w = tile.anchor.weight_grid.len() + xg.len() - 1;
                let e0 = tile.anchor.weight_grid.exponent() + xg.exponent();
                flat_words.extend_from_slice(&tile.served[p]);
                flat_e0s.resize(flat_e0s.len() + ROWS, e0);
                for row in tile.diags[p].chunks_exact(w) {
                    flat_diags.push(row.to_vec());
                }
            } else {
                flat_words.resize(flat_words.len() + ROWS, 0x0000);
                flat_e0s.resize(flat_e0s.len() + ROWS, pad_e0);
                for _ in 0..ROWS {
                    flat_diags.push(vec![0i32; pad_w]);
                }
            }
        }
    }
    let probe = build_carry_collapse_witness(&flat_diags, &flat_e0s, K, &flat_words, false)?;
    Ok((probe.committed_column_count(), probe.padded_rows))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut fixture: Option<PathBuf> = None;
    let mut positions = 256usize;
    let mut max_tiles = 4usize;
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

    println!("=== Oboro RFC-0015 Stage B v3 (`OBRC` v3, `p_rs`-only 4->1 collapse) CPU Host Surrogate Benchmark ===");
    println!("evidence_class: cpu_host_surrogate (local CPU, NOT GPU wall-clock)");
    println!("tile_shape: {ROWS} x {K}, positions = {positions}, max_tiles = {max_tiles}");
    println!();

    // 1. Direct A/B on 4 identical tiles: OBRC v2 vs OBRC v3 (+ OBPO v3).
    let mut ab_tiles = Vec::with_capacity(4);
    for t in 0..4 {
        ab_tiles.push(build_tile(
            &backend,
            t,
            &activations,
            2,
            L0CodewordMode::Uncertified,
        )?);
    }
    let (inner_cols_4, padded_4) = build_probe_cols_and_rows(&ab_tiles, &activations)?;
    let (wl_v2, ws_v2) = default_witness_pcs_schedule(inner_cols_4 + 1, padded_4, 500);
    let (wl_v3, ws_v3) = stage_b_v3_witness_pcs_schedule(inner_cols_4 + 2, padded_4, 600)?;

    let v2_base: Vec<[u8; 64]> = (0..(1usize << (wl_v2[0].log_cols + wl_v2[0].blowup_bits)))
        .map(|i| deterministic_salt(ws_v2[0], i))
        .collect();
    let v2_succ = make_level_salts(&wl_v2[1..], &ws_v2[1..]);
    let v3_base: Vec<[u8; 64]> = (0..(1usize << (wl_v3[0].log_cols + wl_v3[0].blowup_bits)))
        .map(|i| deterministic_salt(ws_v3[0], i))
        .collect();
    let v3_succ = make_level_salts(&wl_v3[1..], &ws_v3[1..]);

    let ab_cols: Vec<&[Vec<M31>]> = ab_tiles
        .iter()
        .map(|t| t.source.columns.as_slice())
        .collect();
    let ab_provers: Vec<StageBChunkTileProver<'_>> = ab_tiles
        .iter()
        .zip(&ab_cols)
        .map(|(t, cs)| StageBChunkTileProver {
            anchor: &t.anchor,
            context: t.context,
            activations: &activations,
            served_outputs: &t.served,
            diagonals_per_position: &t.diags,
            packed_weights: &t.source.packed,
            weight_tree: &t.source.tree,
            weight_source: cs,
            weight_successor_salts: make_level_salts(
                &t.anchor.levels[1..],
                &t.anchor.source_ids[1..],
            ),
        })
        .collect();
    let ab_verifiers: Vec<StageBChunkTileVerifier<'_>> = ab_tiles
        .iter()
        .map(|t| StageBChunkTileVerifier {
            anchor: &t.anchor,
            context: t.context,
            activations: &activations,
        })
        .collect();

    let tp2 = Instant::now();
    let r_v2 = prove_stage_b_chunk(
        &ab_provers,
        &backend,
        &wl_v2,
        &ws_v2,
        v2_base,
        v2_succ,
        false,
        &limits,
    )?;
    let prove_v2_ms = tp2.elapsed().as_secs_f64() * 1e3;
    let tv2 = Instant::now();
    let _ = verify_stage_b_chunk(&ab_verifiers, &r_v2, &wl_v2, &ws_v2, &limits)?;
    let verify_v2_ms = tv2.elapsed().as_secs_f64() * 1e3;
    let (_, obrb_v2_bytes) = decode_obrc_v2(&r_v2.obrc, &limits)?;
    let (_, _, p_v2, pcs_v2) = decode_obrb_v2(obrb_v2_bytes, &limits)?;
    let pf_v2_bytes = p_v2.pushforwards.len() * (1 + 4 * EXT16_PACKED_BYTES);

    let tp3 = Instant::now();
    let r_v3 = prove_stage_b_chunk_v3(
        &ab_provers,
        &backend,
        &wl_v3,
        &ws_v3,
        v3_base,
        v3_succ,
        false,
        &limits,
    )?;
    let prove_v3_ms = tp3.elapsed().as_secs_f64() * 1e3;
    let tv3 = Instant::now();
    let _ = verify_stage_b_chunk_v3(&ab_verifiers, &r_v3, &wl_v3, &ws_v3, &limits)?;
    let verify_v3_ms = tv3.elapsed().as_secs_f64() * 1e3;
    let (_, obrb_v3_bytes) = decode_obrc_v3(&r_v3.obrc, &limits)?;
    let (_, _, p_v3, pcs_v3) = decode_obrb_v3(obrb_v3_bytes, &limits)?;
    let pf_v3_bytes = p_v3.pushforwards.len() * (1 + EXT16_PACKED_BYTES);
    let other_v2 = r_v2.obrc.len().saturating_sub(pf_v2_bytes + pcs_v2.len());
    let other_v3 = r_v3.obrc.len().saturating_sub(pf_v3_bytes + pcs_v3.len());

    println!(
        "--- 4-Tile A/B (P = {positions}, {} outputs, {} active BF16 keys) ---",
        4 * ROWS * positions,
        p_v2.pushforwards.len()
    );
    println!(
        "  OBRC v2 (baseline): {:8.2} KB | pushforwards = {:7.2} KB | wit_pcs = {:7.2} KB | GKR/mu/hdr = {:6.2} KB | prove = {:7.1} ms | verify = {:6.1} ms",
        r_v2.obrc.len() as f64 / 1024.0,
        pf_v2_bytes as f64 / 1024.0,
        pcs_v2.len() as f64 / 1024.0,
        other_v2 as f64 / 1024.0,
        prove_v2_ms,
        verify_v2_ms,
    );
    println!(
        "  OBRC v3 (p_rs-only):{:8.2} KB | pushforwards = {:7.2} KB ({:.2}x) | wit_pcs = {:7.2} KB | GKR/mu/hdr = {:6.2} KB | prove = {:7.1} ms | verify = {:6.1} ms",
        r_v3.obrc.len() as f64 / 1024.0,
        pf_v3_bytes as f64 / 1024.0,
        pf_v2_bytes as f64 / pf_v3_bytes as f64,
        pcs_v3.len() as f64 / 1024.0,
        other_v3 as f64 / 1024.0,
        prove_v3_ms,
        verify_v3_ms,
    );
    println!(
        "  OBRC total shrink (4-tile standalone): {:.2}x smaller ({:.2} KB -> {:.2} KB)",
        r_v2.obrc.len() as f64 / r_v3.obrc.len() as f64,
        r_v2.obrc.len() as f64 / 1024.0,
        r_v3.obrc.len() as f64 / 1024.0,
    );
    println!();

    // 2. Combined OBRC v3 + OBPB v1 (`b_0 = 3, q = 295, RegisteredExactCodeword`) across T = 4, 8, 16.
    let mode = L0CodewordMode::RegisteredExactCodeword;
    let (w_tail, w_tail_ids) = optimal_batched_weight_tail(18, 2000, 3, 368)?;
    let w_tail_salts = make_level_salts(&w_tail, &w_tail_ids);
    let mut b3_tiles = Vec::with_capacity(max_tiles);
    for t in 0..max_tiles {
        b3_tiles.push(build_tile(&backend, t, &activations, 3, mode)?);
    }
    let b3_cols: Vec<&[Vec<M31>]> = b3_tiles
        .iter()
        .map(|t| t.source.columns.as_slice())
        .collect();

    println!(
        "--- Combined Stage B v3 (`OBRC v3` + `OBPB v1` b0=3 q=295) Scaling (P = {positions}) ---"
    );
    for &batch_t in &[4usize, 8, 16] {
        if batch_t > max_tiles {
            continue;
        }
        let slice = &b3_tiles[..batch_t];
        let (ic, pr) = build_probe_cols_and_rows(slice, &activations)?;
        let (wl, ws) = stage_b_v3_witness_pcs_schedule(ic + 2, pr, 700 + (batch_t as u32) * 16)?;
        let wb: Vec<[u8; 64]> = (0..(1usize << (wl[0].log_cols + wl[0].blowup_bits)))
            .map(|i| deterministic_salt(ws[0], i))
            .collect();
        let wsucc = make_level_salts(&wl[1..], &ws[1..]);
        let provers: Vec<StageBChunkTileProver<'_>> = slice
            .iter()
            .zip(&b3_cols[..batch_t])
            .map(|(t, cs)| StageBChunkTileProver {
                anchor: &t.anchor,
                context: t.context,
                activations: &activations,
                served_outputs: &t.served,
                diagonals_per_position: &t.diags,
                packed_weights: &t.source.packed,
                weight_tree: &t.source.tree,
                weight_source: cs,
                weight_successor_salts: Vec::new(),
            })
            .collect();
        let verifiers: Vec<StageBChunkTileVerifier<'_>> = slice
            .iter()
            .map(|t| StageBChunkTileVerifier {
                anchor: &t.anchor,
                context: t.context,
                activations: &activations,
            })
            .collect();
        let tp = Instant::now();
        let receipt = prove_stage_b_chunk_v3_batched(
            &provers,
            &backend,
            &wl,
            &ws,
            wb,
            wsucc,
            mode,
            &w_tail,
            &w_tail_ids,
            w_tail_salts.clone(),
            false,
            &limits,
        )?;
        let prove_ms = tp.elapsed().as_secs_f64() * 1e3;
        let tv = Instant::now();
        let _ = verify_stage_b_chunk_v3_batched(&verifiers, &receipt, &wl, &ws, mode, &limits)?;
        let verify_ms = tv.elapsed().as_secs_f64() * 1e3;
        let (_, obrb_b) = decode_obrc_v3(&receipt.obrc, &limits)?;
        let (_, _, p3, pcs3) = decode_obrb_v3(obrb_b, &limits)?;
        let pf3 = p3.pushforwards.len() * (1 + EXT16_PACKED_BYTES);
        let tot = receipt.obrc.len() + receipt.obpb.len();
        let obrc_per_4 = (receipt.obrc.len() as f64) * 4.0 / (batch_t as f64) / 1024.0;
        let tot_per_tile = (tot as f64) / (batch_t as f64) / 1024.0;
        println!(
            "  T={batch_t:2} ({:6} outs, {:5} keys): OBRC v3 = {:7.2} KB ({:6.2} KB per 4-tile eq, pf={:5.1} KB, pcs={:6.1} KB) + OBPB = {:7.2} KB | TOTAL = {:7.2} KB ({:6.2} KB/tile) | prove = {:7.1} ms | verify = {:6.1} ms",
            batch_t * ROWS * positions,
            p3.pushforwards.len(),
            receipt.obrc.len() as f64 / 1024.0,
            obrc_per_4,
            pf3 as f64 / 1024.0,
            pcs3.len() as f64 / 1024.0,
            receipt.obpb.len() as f64 / 1024.0,
            tot as f64 / 1024.0,
            tot_per_tile,
            prove_ms,
            verify_ms,
        );
    }

    Ok(())
}
