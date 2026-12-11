//! Repeatable CPU-host surrogate benchmark comparing `T` separate Stage B (`OBRB` v2) proofs
//! against **ONE** multi-tile `r_tile` batched Stage B (`OBRC` v2) proof on Llama 3.1 8B-shaped
//! `128 x 4096` tiles (`docs/measurements/llama31-8b-layer0-q/input.bf16`).
//!
//! All wall-clock timings are measured on the local CPU host (`evidence_class: "cpu_host_surrogate"`).
//! Session-scale projections are tagged `DerivedRoofline { measured_hardware_claims_permitted: false }`.

use oboro::core::{sha512, Sha512, WireLimits};
use oboro::cuda::CpuReferenceGpuBackend;
use oboro::ir::native_fp::carry_collapse::build_carry_collapse_witness;
use oboro::ir::native_fp::{Bf16DigitGrid, Bf16ProjectionContractions};
use oboro::pcs::LigeritoLevelSpec;
use oboro::prover::native_projection::Bf16DigitSource;
use oboro::public_bf16_projection::obrs_packed::EXT16_PACKED_BYTES;
use oboro::public_bf16_projection::stage_b::decode_obrb_v2;
use oboro::public_bf16_projection::stage_b_batch::{
    decode_obrc_v2, prove_stage_b_chunk, verify_stage_b_chunk, StageBChunkTileProver,
    StageBChunkTileVerifier,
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
    h.update(b"OBORO-STAGEB-CHUNK-BENCH-SALT-v1");
    h.update(&tag.to_le_bytes());
    h.update(&(index as u64).to_le_bytes());
    h.finalize()
}

fn make_salts(levels: &[LigeritoLevelSpec], source_ids: &[u32]) -> Vec<Vec<[u8; 64]>> {
    levels[1..]
        .iter()
        .zip(&source_ids[1..])
        .map(|(level, &id)| {
            (0..(1usize << (level.log_cols + level.blowup_bits)))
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

fn build_anchor(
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

fn main() -> Result<(), Box<dyn Error>> {
    let mut fixture: Option<PathBuf> = None;
    let mut positions = 256usize;
    let mut tile_count = 4usize;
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
            "--tiles" => {
                tile_count = args.next().ok_or("--tiles requires a count")?.parse()?;
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    let activations = build_activations(fixture.as_ref(), positions)?;
    let backend = CpuReferenceGpuBackend;
    let limits = WireLimits::default();

    struct TileData {
        anchor: Bf16ProjectionAnchor,
        source: Bf16DigitSource,
        served: Vec<Vec<u16>>,
        diags: Vec<Vec<i32>>,
        context: PublicProjectionContext,
    }

    let mut tile_data = Vec::with_capacity(tile_count);
    for t in 0..tile_count {
        let mut rng = SplitMix64(0x0b07_0a17_2026_2000 + t as u64);
        let weights: Vec<u16> = (0..ROWS * K)
            .map(|_| f32_to_finite_bf16(rng.next_normal(0.02) as f32))
            .collect();
        let weight_grid = Bf16DigitGrid::from_words(&weights)?;
        let template = build_anchor(&weights, weight_grid, [0; 64], 16 + (t as u32) * 8);
        let base_leaves = 1usize << (template.levels[0].log_cols + template.levels[0].blowup_bits);
        let base_salts: Vec<[u8; 64]> = (0..base_leaves)
            .map(|i| deterministic_salt(template.source_ids[0], i))
            .collect();
        let source = Bf16DigitSource::build(
            &backend,
            &weights,
            K,
            weight_grid,
            &template.levels[0],
            template.source_ids[0],
            base_salts,
        )?;
        let anchor = Bf16ProjectionAnchor {
            root: source.tree.root(),
            ..template
        };
        let mut served = Vec::with_capacity(positions);
        let mut diags = Vec::with_capacity(positions);
        for x in &activations {
            let c = Bf16ProjectionContractions::from_operands(&weights, x)?;
            served.push(c.output_bits.clone());
            diags.push(c.diagonals()?);
        }
        tile_data.push(TileData {
            anchor,
            source,
            served,
            diags,
            context: PublicProjectionContext {
                registry_sha512: sha512(b"OBORO-STAGEB-CHUNK-BENCH-REGISTRY-v1"),
                request_sha512: sha512(b"OBORO-STAGEB-CHUNK-BENCH-REQUEST-v1"),
                source_slot: t as u32,
                output_row_offset: 0,
            },
        });
    }

    // 1. Measure T separate single-tile Stage B (OBRB v2) proofs (summed across T tiles).
    let grids: Vec<Bf16DigitGrid> = activations
        .iter()
        .map(|x| Bf16DigitGrid::from_words(x))
        .collect::<Result<_, _>>()?;
    let mut single_obrb_sum = 0usize;
    let mut single_pf_sum = 0usize;
    let mut single_pcs_sum = 0usize;
    let mut single_prove_ms = 0.0f64;
    let mut single_verify_ms = 0.0f64;
    for (t, td) in tile_data.iter().enumerate() {
        let mut flat_d = Vec::with_capacity(positions * ROWS);
        let mut flat_w = Vec::with_capacity(positions * ROWS);
        let mut e0s = Vec::with_capacity(positions * ROWS);
        for ((d, y), &g) in td.diags.iter().zip(&td.served).zip(&grids) {
            let w = td.anchor.weight_grid.len() + g.len() - 1;
            let e0 = td.anchor.weight_grid.exponent() + g.exponent();
            for row in d.chunks_exact(w) {
                flat_d.push(row.to_vec());
            }
            flat_w.extend_from_slice(y);
            e0s.resize(e0s.len() + ROWS, e0);
        }
        let preview = build_carry_collapse_witness(&flat_d, &e0s, K, &flat_w, false)?;
        let (wl, ws) = default_witness_pcs_schedule(
            preview.committed_column_count() + 1,
            preview.padded_rows,
            600 + (t as u32) * 8,
        );
        let base_salts: Vec<[u8; 64]> = (0..(1usize << (wl[0].log_cols + wl[0].blowup_bits)))
            .map(|i| deterministic_salt(ws[0], i))
            .collect();
        let p0 = Instant::now();
        let rec = td.anchor.prove_stage_b_committed_projection(
            &td.context,
            &activations,
            &td.served,
            &td.diags,
            &backend,
            &td.source.packed,
            &td.source.tree,
            &td.source.columns.as_slice(),
            make_salts(&td.anchor.levels, &td.anchor.source_ids),
            &wl,
            &ws,
            base_salts,
            make_salts(&wl, &ws),
            false,
            &limits,
        )?;
        single_prove_ms += p0.elapsed().as_secs_f64() * 1e3;
        let v0 = Instant::now();
        td.anchor.verify_stage_b_committed_projection(
            &td.context,
            &activations,
            &rec,
            &wl,
            &ws,
            &limits,
        )?;
        single_verify_ms += v0.elapsed().as_secs_f64() * 1e3;
        let (_, _, dec, pcs) = decode_obrb_v2(&rec.obrb, &limits)?;
        single_obrb_sum += rec.obrb.len();
        let mut pf_key_bytes = 0usize;
        let mut prev_k: Option<u32> = None;
        for e in &dec.pushforwards {
            let mut gap = match prev_k {
                None => e.key,
                Some(prev) => e.key - prev - 1,
            };
            prev_k = Some(e.key);
            loop {
                pf_key_bytes += 1;
                gap >>= 7;
                if gap == 0 {
                    break;
                }
            }
        }
        single_pf_sum += pf_key_bytes + dec.pushforwards.len() * (4 * EXT16_PACKED_BYTES);
        single_pcs_sum += pcs.len();
    }

    // 2. Measure ONE batched T-tile Stage B chunk (OBRC v2 + T compact OBPO v3).
    let t_pow2 = tile_count.next_power_of_two();
    let mut chunk_d = Vec::with_capacity(positions * t_pow2 * ROWS);
    let mut chunk_w = Vec::with_capacity(positions * t_pow2 * ROWS);
    let mut chunk_e0 = Vec::with_capacity(positions * t_pow2 * ROWS);
    for (p, &g) in grids.iter().enumerate() {
        let pad_w = tile_data[0].anchor.weight_grid.len() + g.len() - 1;
        let pad_e0 = tile_data[0].anchor.weight_grid.exponent() + g.exponent();
        for t in 0..t_pow2 {
            if let Some(td) = tile_data.get(t) {
                let w = td.anchor.weight_grid.len() + g.len() - 1;
                let e0 = td.anchor.weight_grid.exponent() + g.exponent();
                for row in td.diags[p].chunks_exact(w) {
                    chunk_d.push(row.to_vec());
                }
                chunk_w.extend_from_slice(&td.served[p]);
                chunk_e0.resize(chunk_e0.len() + ROWS, e0);
            } else {
                for _ in 0..ROWS {
                    chunk_d.push(vec![0i32; pad_w]);
                }
                chunk_w.resize(chunk_w.len() + ROWS, 0x0000);
                chunk_e0.resize(chunk_e0.len() + ROWS, pad_e0);
            }
        }
    }
    let chunk_preview = build_carry_collapse_witness(&chunk_d, &chunk_e0, K, &chunk_w, false)?;
    let (c_wl, c_ws) = default_witness_pcs_schedule(
        chunk_preview.committed_column_count() + 1,
        chunk_preview.padded_rows,
        900,
    );
    let c_base_salts: Vec<[u8; 64]> = (0..(1usize << (c_wl[0].log_cols + c_wl[0].blowup_bits)))
        .map(|i| deterministic_salt(c_ws[0], i))
        .collect();
    let col_slices: Vec<&[Vec<oboro::M31>]> = tile_data
        .iter()
        .map(|td| td.source.columns.as_slice())
        .collect();
    let prover_tiles: Vec<StageBChunkTileProver<'_>> = tile_data
        .iter()
        .zip(&col_slices)
        .map(|(td, col_slice)| StageBChunkTileProver {
            anchor: &td.anchor,
            context: td.context,
            activations: &activations,
            served_outputs: &td.served,
            diagonals_per_position: &td.diags,
            packed_weights: &td.source.packed,
            weight_tree: &td.source.tree,
            weight_source: col_slice,
            weight_successor_salts: make_salts(&td.anchor.levels, &td.anchor.source_ids),
        })
        .collect();
    let verifier_tiles: Vec<StageBChunkTileVerifier<'_>> = tile_data
        .iter()
        .map(|td| StageBChunkTileVerifier {
            anchor: &td.anchor,
            context: td.context,
            activations: &activations,
        })
        .collect();

    let cp0 = Instant::now();
    let chunk_rec = prove_stage_b_chunk(
        &prover_tiles,
        &backend,
        &c_wl,
        &c_ws,
        c_base_salts,
        make_salts(&c_wl, &c_ws),
        false,
        &limits,
    )?;
    let chunk_prove_ms = cp0.elapsed().as_secs_f64() * 1e3;

    let cv0 = Instant::now();
    verify_stage_b_chunk(&verifier_tiles, &chunk_rec, &c_wl, &c_ws, &limits)?;
    let chunk_verify_ms = cv0.elapsed().as_secs_f64() * 1e3;

    let (_, inner_obrb) = decode_obrc_v2(&chunk_rec.obrc, &limits)?;
    let (_, _, c_dec, c_pcs) = decode_obrb_v2(inner_obrb, &limits)?;
    let mut c_pf_key_bytes = 0usize;
    let mut prev_ck: Option<u32> = None;
    for e in &c_dec.pushforwards {
        let mut gap = match prev_ck {
            None => e.key,
            Some(prev) => e.key - prev - 1,
        };
        prev_ck = Some(e.key);
        loop {
            c_pf_key_bytes += 1;
            gap >>= 7;
            if gap == 0 {
                break;
            }
        }
    }
    let chunk_pf_bytes = c_pf_key_bytes + c_dec.pushforwards.len() * (4 * EXT16_PACKED_BYTES);
    let chunk_pcs_bytes = c_pcs.len();

    println!(
        "{{\n  \"evidence_class\": \"cpu_host_surrogate\",\n  \"measured_hardware_claims_permitted\": false,\n  \"fixture\": {{\"tiles\": {tile_count}, \"rows_per_tile\": {ROWS}, \"k\": {K}, \"positions\": {positions}, \"total_outputs\": {}}},\n  \"separate_stage_b_obrb_sum\": {{\n    \"obrb_bytes\": {single_obrb_sum},\n    \"pushforwards_bytes\": {single_pf_sum},\n    \"wit_pcs_bytes\": {single_pcs_sum},\n    \"prove_wall_ms\": {:.3},\n    \"verify_wall_ms\": {:.3}\n  }},\n  \"batched_stage_b_obrc_v2\": {{\n    \"obrc_bytes\": {},\n    \"active_bf16_keys\": {},\n    \"pushforwards_bytes\": {chunk_pf_bytes},\n    \"wit_pcs_bytes\": {chunk_pcs_bytes},\n    \"obrc_cut_vs_separate_ratio\": {:.4},\n    \"pushforward_cut_ratio\": {:.4},\n    \"wit_pcs_cut_ratio\": {:.4},\n    \"prove_wall_ms\": {:.3},\n    \"verify_wall_ms\": {:.3}\n  }}\n}}",
        tile_count * ROWS * positions,
        single_prove_ms,
        single_verify_ms,
        chunk_rec.obrc.len(),
        c_dec.pushforwards.len(),
        single_obrb_sum as f64 / chunk_rec.obrc.len() as f64,
        single_pf_sum as f64 / chunk_pf_bytes as f64,
        single_pcs_sum as f64 / chunk_pcs_bytes as f64,
        chunk_prove_ms,
        chunk_verify_ms,
    );
    Ok(())
}
