//! Repeatable, deterministic CPU-host surrogate benchmark comparing Oboro's
//! `OBPC v3 + OBPO v2` baseline against RFC-0015 Stage A (`OBRY v2 + OBRS v2 + OBPO v3`)
//! on the exact Llama 3.1 8B layer-0-shaped BF16 fixture (`k = 4096`, `rows = 128`,
//! `docs/measurements/llama31-8b-layer0-q/input.bf16`).
//!
//! Pass `--window-log 16 --positions 2048` to compare four separate
//! RFC-0017/0018 receipts and a single stacked receipt over the same BF16 rows.
//! Pass `--session-rows 8192` for one full-width synthetic tile with
//! five groups of 1,023 positions and six-digit weights, using 20 windows.
//! Use `--session-digits 5|6|7` to match a weight grid. The 2048-row
//! down projection repeats the fixture up to the 14336 input width.
//! The fixed salts below are exclusively for reproducing this CPU fixture.
//!
//! All wall-clock timings are measured on the local CPU host and tagged
//! `evidence_class: "cpu_host_surrogate"`. Analytical 5-reply Llama 3.1 8B session
//! projections are tagged `DerivedRoofline` with `measured_hardware_claims_permitted: false`.

use oboro::core::{sha512, Sha512, WireLimits};
use oboro::cuda::CpuReferenceGpuBackend;
use oboro::ir::native_fp::carry_collapse::build_carry_collapse_witness;
use oboro::ir::native_fp::{Bf16DigitGrid, Bf16ProjectionContractions};
use oboro::pcs::LigeritoLevelSpec;
use oboro::prover::native_projection::Bf16DigitSource;
use oboro::public_bf16_projection::obrs_packed::EXT16_PACKED_BYTES;
use oboro::public_bf16_projection::obry_packed::obry_v2_frame_digest;
use oboro::public_bf16_projection::stage_b::decode_obrb_v2;
use oboro::public_bf16_projection::succinct::{
    default_witness_pcs_schedule, SuccinctSessionCohort, SuccinctVerifyCohort,
};
use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext, ReplyClaims};
use std::error::Error;
use std::path::PathBuf;
use std::time::Instant;

const ROWS: usize = 128;
const K: usize = 4096;

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_normal(&mut self, sigma: f64) -> f64 {
        let mut sum = 0.0f64;
        for _ in 0..6 {
            let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
            sum += u;
        }
        (sum - 3.0) * core::f64::consts::SQRT_2 * sigma
    }
}

fn f32_to_finite_bf16(value: f32) -> u16 {
    let clamped = value.clamp(-3.3e38_f32, 3.3e38_f32);
    let bits = clamped.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    let word = (rounded >> 16) as u16;
    if (word & 0x7f80) == 0x7f80 {
        (word & 0x8000) | 0x7f7f
    } else {
        word
    }
}

fn deterministic_salt(tag: u32, index: usize) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-SUCCINCT-BENCH-SALT-v1");
    h.update(&tag.to_le_bytes());
    h.update(&(index as u64).to_le_bytes());
    h.finalize()
}

fn read_bf16_file(path: &PathBuf) -> Result<Vec<u16>, Box<dyn Error>> {
    let bytes = std::fs::read(path)?;
    if bytes.len() != K * 2 {
        return Err(format!("expected {} bytes in {}", K * 2, path.display()).into());
    }
    Ok(bytes
        .chunks_exact(2)
        .map(|chunk| u16::from_le_bytes([chunk[0], chunk[1]]))
        .collect())
}

fn build_activations(
    fixture_path: Option<&PathBuf>,
    positions: usize,
    k: usize,
) -> Result<Vec<Vec<u16>>, Box<dyn Error>> {
    let base = match fixture_path {
        Some(path) => read_bf16_file(path)?,
        None => {
            let mut rng = SplitMix64::new(0x0b07_0a17_2026_0001);
            (0..K)
                .map(|_| f32_to_finite_bf16(rng.next_normal(0.35) as f32))
                .collect()
        }
    };
    let base: Vec<_> = base.into_iter().cycle().take(k).collect();
    let mut rng = SplitMix64::new(0x0b07_0a17_2026_0002);
    let mut rows = Vec::with_capacity(positions);
    rows.push(base.clone());
    for pos in 1..positions {
        let shift = (pos * 131) % k;
        let mut row = Vec::with_capacity(k);
        for i in 0..k {
            let mut w = base[(i + shift) % k];
            if (rng.next_u64() & 1) == 1 && (w & 0x7fff) != 0 {
                w ^= 0x8000;
            }
            row.push(w);
        }
        rows.push(row);
    }
    Ok(rows)
}

fn build_weights(rows: usize, k: usize) -> Vec<u16> {
    let mut rng = SplitMix64::new(0x0b07_0a17_2026_0003);
    (0..rows * k)
        .map(|_| f32_to_finite_bf16(rng.next_normal(0.02) as f32))
        .collect()
}

fn build_anchor(
    weights: &[u16],
    k: usize,
    weight_grid: Bf16DigitGrid,
    root: [u8; 64],
) -> Bf16ProjectionAnchor {
    let k_bits = k.next_power_of_two().ilog2();
    let rows = weights.len() / k;
    let row_bits = rows.next_power_of_two().ilog2();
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
    let first_id = 16u32;
    let source_ids = (first_id..first_id + levels.len() as u32).collect();
    let raw_bytes: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
    Bf16ProjectionAnchor {
        root,
        raw_sha512: sha512(&raw_bytes),
        weight_grid,
        rows,
        k,
        low_output_bits,
        levels,
        source_ids,
    }
}

fn make_salts(levels: &[LigeritoLevelSpec], source_ids: &[u32]) -> Vec<Vec<[u8; 64]>> {
    levels[1..]
        .iter()
        .zip(&source_ids[1..])
        .map(|(level, &id)| {
            let leaves = 1usize << (level.log_cols + level.blowup_bits);
            (0..leaves).map(|i| deterministic_salt(id, i)).collect()
        })
        .collect()
}

struct FixtureSalts(usize);

impl oboro::core::EntropySource for FixtureSalts {
    fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), oboro::core::EntropyError> {
        for leaf in dst.chunks_exact_mut(64) {
            leaf.copy_from_slice(&deterministic_salt(0x1700_0000, self.0));
            self.0 += 1;
        }
        assert_eq!(dst.len() % 64, 0);
        Ok(())
    }
}

fn bench_windows(
    anchor: &Bf16ProjectionAnchor,
    source: &Bf16DigitSource,
    cohorts: &[SuccinctSessionCohort<'_>],
    log: u8,
    single_session: bool,
) -> Result<(), Box<dyn Error>> {
    let limits = WireLimits::default();
    let positions: usize = cohorts.iter().map(|c| c.activations.len()).sum();
    let rows = anchor.rows;
    let k = anchor.k;
    let digits = anchor.weight_grid.len();
    let per_window = (1 << log) / (rows.next_power_of_two() * 32);
    if !single_session && (positions % 32 != 0 || cohorts.len() % per_window != 0) {
        return Err("select an integral number of full 32-position windows".into());
    }
    #[cfg(feature = "cuda")]
    let (backend, kind) = (
        oboro::cuda::CudaKernelBackend::open(0)?,
        "cuda_synthetic_tile",
    );
    #[cfg(not(feature = "cuda"))]
    let (backend, kind) = (CpuReferenceGpuBackend, "cpu_host_surrogate");
    let report = |mode: &str, batch: usize| -> Result<[u8; 64], Box<dyn Error>> {
        let mut salts = FixtureSalts(0);
        let mut output = Sha512::new();
        let mut digest = Sha512::new();
        let (mut obry, mut obrs, mut obpo) = (0, 0, 0);
        let mut prove = std::time::Duration::ZERO;
        let mut verify = std::time::Duration::ZERO;
        let mut budget =
            oboro::public_bf16_projection::succinct::windowed::WindowedBudget::default();
        for group in cohorts.chunks(batch) {
            use oboro::public_bf16_projection::profile;
            let replies = group.len().div_ceil(32);
            let before = profile::snapshot_us();
            let start = Instant::now();
            let receipt = anchor.prove_windowed_session_tile(
                group,
                replies,
                log,
                &backend,
                &source.packed,
                &source.tree,
                &source.columns.as_slice(),
                &mut salts,
                &limits,
            )?;
            prove += start.elapsed();
            if single_session {
                for ((name, after), (_, prior)) in profile::snapshot_us().into_iter().zip(before) {
                    if after > prior {
                        eprintln!("opening_us {name} {}", after - prior);
                    }
                }
            }
            let start = Instant::now();
            let pinned: Vec<_> = group
                .iter()
                .zip(&receipt.obry_frames)
                .map(|(c, frame)| SuccinctVerifyCohort {
                    context: c.context,
                    activations: c.activations,
                    obry: frame,
                    pinned_obry_digest: obry_v2_frame_digest(frame),
                })
                .collect();
            budget.include(anchor.verify_windowed_session_tile(
                &pinned,
                replies,
                &receipt.obrs,
                &receipt.obpo,
                &limits,
            )?)?;
            verify += start.elapsed();
            if single_session {
                let mut changed = receipt.obrs.clone();
                let last = changed.len() - 1;
                changed[last] ^= 1;
                assert!(anchor
                    .verify_windowed_session_tile(
                        &pinned,
                        replies,
                        &changed,
                        &receipt.obpo,
                        &limits
                    )
                    .is_err());
                eprintln!(
                    "paired opening: {} bytes, changed witness rejected",
                    receipt.obrs.len() + receipt.obpo.len()
                );
            }
            for frame in &receipt.obry_frames {
                output.update(frame);
                digest.update(frame);
                obry += frame.len();
            }
            digest.update(&receipt.obrs);
            digest.update(&receipt.obpo);
            obrs += receipt.obrs.len();
            obpo += receipt.obpo.len();
        }
        let output = output.finalize();
        let claims: String = output.iter().map(|b| format!("{b:02x}")).collect();
        let hash: String = digest
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        println!(
            r#"{{"evidence_class":"{kind}","measured_hardware_claims_permitted":false,"mode":"{mode}","positions":{positions},"rows":{rows},"k":{k},"digits":{digits},"window_log":{log},"windows":{},"prove_ms":{:.3},"verify_ms":{:.3},"obry":{obry},"obrs":{obrs},"obpo":{obpo},"bytes":{},"interactive_bits":{:.2},"obry_sha512":"{claims}","sha512":"{hash}"}}"#,
            budget.windows(),
            prove.as_secs_f64() * 1000.,
            verify.as_secs_f64() * 1000.,
            obry + obrs + obpo,
            budget.interactive_bits()
        );
        Ok(output)
    };
    let a = ("separate", per_window);
    let b = ("stacked", cohorts.len());
    if single_session {
        for _ in 0..if cfg!(feature = "cuda") { 3 } else { 1 } {
            report("synthetic_session_tile", cohorts.len())?;
        }
        return Ok(());
    }
    for [(m, n), (k, l)] in [[a, b], [b, a], [a, b], [b, a]] {
        assert_eq!(report(m, n)?, report(k, l)?);
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut fixture: Option<PathBuf> = None;
    let mut positions = 32usize;
    let mut window_log = None;
    let mut session_rows = None;
    let mut session_digits = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--activation-fixture" => {
                fixture = Some(PathBuf::from(
                    args.next().ok_or("--activation-fixture requires a path")?,
                ));
            }
            "--window-log" => {
                let w: u8 = args
                    .next()
                    .ok_or("--window-log requires a count")?
                    .parse()?;
                if !(12..=21).contains(&w) {
                    return Err("window log must lie in 12..=21 for 32-position cohorts".into());
                }
                window_log = Some(w);
            }
            "--session-rows" => {
                let rows = args
                    .next()
                    .ok_or("--session-rows requires a count")?
                    .parse::<usize>()?;
                if !matches!(rows, 128 | 1024 | 2048 | 4096 | 5376 | 6144 | 8192) {
                    return Err("unsupported synthetic tile row count".into());
                }
                session_rows = Some(rows);
            }
            "--session-digits" => {
                let digits: usize = args
                    .next()
                    .ok_or("--session-digits requires a count")?
                    .parse()?;
                if !(5..=7).contains(&digits) {
                    return Err("unsupported synthetic weight digit count".into());
                }
                session_digits = Some(digits);
            }
            "--positions" => {
                positions = args.next().ok_or("--positions requires a count")?.parse()?;
            }
            other => return Err(format!("unknown argument: {other}").into()),
        }
    }

    if session_rows.is_some() {
        if positions != 32 || window_log.is_some() {
            return Err("--session-rows selects its own positions and window log".into());
        }
        positions = 5 * 1023;
        window_log = Some(21);
    } else if session_digits.is_some() {
        return Err("--session-digits requires --session-rows".into());
    }
    if !(1..=5120).contains(&positions) {
        return Err("positions must lie in 1..=5120".into());
    }
    // Only the down projections use 2048-row tiles in the frozen inventory.
    let k = if session_rows == Some(2048) { 14336 } else { K };
    let activations = build_activations(fixture.as_ref(), positions, k)?;
    let mut weights = build_weights(session_rows.unwrap_or(ROWS), k);
    let digits = session_digits.unwrap_or(6);
    if session_rows.is_some() {
        // Pin the lowest occupied bit to -33, -40 or -47.
        let floor = [0x3281, 0x2f01, 0x2b81][digits - 5];
        for word in &mut weights {
            if *word & 0x7fff < floor {
                *word = 0;
            }
        }
        weights[0] = floor;
    }
    let weight_grid = Bf16DigitGrid::from_words(&weights)?;
    if let Some(rows) = session_rows {
        assert_eq!(weight_grid.len(), digits);
        eprintln!("registering {rows}x{k} synthetic tile with {digits} digits");
    }
    let template = build_anchor(&weights, k, weight_grid, [0; 64]);
    let base_leaves = 1usize << (template.levels[0].log_cols + template.levels[0].blowup_bits);
    let base_salts: Vec<[u8; 64]> = (0..base_leaves)
        .map(|i| deterministic_salt(template.source_ids[0], i))
        .collect();
    let backend = CpuReferenceGpuBackend;
    let source = Bf16DigitSource::build(
        &backend,
        &weights,
        k,
        weight_grid,
        &template.levels[0],
        template.source_ids[0],
        base_salts,
    )?;
    let anchor = Bf16ProjectionAnchor {
        root: source.tree.root(),
        ..template
    };

    let mut expected_outputs = Vec::with_capacity(positions);
    let mut diagonals = Vec::with_capacity(positions);
    if session_rows.is_some() {
        eprintln!("computing {positions} exact BF16 contractions");
    }
    let contract = |xs: &[Vec<u16>]| {
        xs.iter()
            .map(|x| {
                let c = Bf16ProjectionContractions::from_operands(&weights, x)?;
                let sums = c.diagonals()?;
                Ok((c.output_bits, sums))
            })
            .collect::<Result<Vec<_>, oboro::ir::native_fp::NativeFpError>>()
    };
    let workers = if session_rows.is_some() {
        std::thread::available_parallelism()?.get().min(16)
    } else {
        1
    };
    std::thread::scope(|scope| {
        let handles: Vec<_> = activations
            .chunks(positions.div_ceil(workers))
            .map(|xs| scope.spawn(move || contract(xs)))
            .collect();
        for h in handles {
            for (outputs, sums) in h.join().expect("contraction worker")? {
                expected_outputs.push(outputs);
                diagonals.push(sums);
            }
        }
        Ok::<_, oboro::ir::native_fp::NativeFpError>(())
    })?;
    drop(weights);

    let context = PublicProjectionContext {
        registry_sha512: sha512(b"OBORO-SUCCINCT-BENCH-REGISTRY-v1"),
        request_sha512: sha512(b"OBORO-SUCCINCT-BENCH-REQUEST-v1"),
        source_slot: 0,
        output_row_offset: 0,
    };
    let limits = WireLimits::default();

    if let Some(log) = window_log {
        let per_reply = if session_rows.is_some() {
            1023
        } else {
            positions
        };
        let mut cohorts = Vec::new();
        for (i, start) in (0..positions).step_by(per_reply).enumerate() {
            let end = start + per_reply;
            for g in (start..end).step_by(32) {
                let range = g..(g + 32).min(end);
                let mut ctx = context;
                if session_rows.is_some() {
                    ctx.request_sha512 = sha512(&[i as u8]);
                }
                cohorts.push(SuccinctSessionCohort {
                    context: ctx,
                    activations: &activations[range.clone()],
                    served_outputs: &expected_outputs[range.clone()],
                    diagonals: &diagonals[range],
                });
            }
        }
        if session_rows.is_some() {
            eprintln!("proving {} cohorts", cohorts.len());
        }
        return bench_windows(&anchor, &source, &cohorts, log, session_rows.is_some());
    }

    // Baseline OBPC v3 + compact OBPO v4/v5 (split into <=32-position cohorts, <=32 cohorts/reply).
    let cohort_chunks: Vec<_> = activations
        .chunks(32)
        .zip(expected_outputs.chunks(32))
        .zip(diagonals.chunks(32))
        .map(|((a, y), d)| (a.to_vec(), y.to_vec(), d.to_vec()))
        .collect();
    let replies = cohort_chunks.len().div_ceil(32);
    let cohorts: Vec<ReplyClaims<'_>> = cohort_chunks
        .iter()
        .map(|(a, _, d)| ReplyClaims {
            context,
            activations: a,
            diagonals: d,
        })
        .collect();
    let base_prove_start = Instant::now();
    let (obpc_frames, obpo_v2) = anchor.prove_session_opening(
        &cohorts,
        replies,
        &backend,
        &source.packed,
        &source.tree,
        &source.columns.as_slice(),
        make_salts(&anchor.levels, &anchor.source_ids),
        &limits,
        || {},
    )?;
    let base_prove_ms = base_prove_start.elapsed().as_secs_f64() * 1e3;
    let obpc_bytes: usize = obpc_frames.iter().map(Vec::len).sum();
    let obpo_v2_bytes = obpo_v2.len();

    let base_verify_start = Instant::now();
    let mut decoded_cohorts = Vec::with_capacity(obpc_frames.len());
    for (frame, (a, _, _)) in obpc_frames.iter().zip(&cohort_chunks) {
        decoded_cohorts.push(anchor.read_cohort_claims(a, frame, &limits)?);
    }
    let verify_cohorts: Vec<ReplyClaims<'_>> = decoded_cohorts
        .iter()
        .zip(&cohort_chunks)
        .map(|(d, (a, _, _))| ReplyClaims {
            context,
            activations: a,
            diagonals: d,
        })
        .collect();
    let _ = anchor.verify_session_opening(&verify_cohorts, replies, &obpo_v2, &limits)?;
    let base_verify_ms = base_verify_start.elapsed().as_secs_f64() * 1e3;

    // Preview witness geometry for default Policy-3 witness PCS schedule.
    let grids: Vec<Bf16DigitGrid> = activations
        .iter()
        .map(|x| Bf16DigitGrid::from_words(x))
        .collect::<Result<_, _>>()?;
    let mut flat_diags = Vec::with_capacity(positions * ROWS);
    let mut flat_words = Vec::with_capacity(positions * ROWS);
    let mut e0s = Vec::with_capacity(positions * ROWS);
    for ((d, y), &g) in diagonals.iter().zip(&expected_outputs).zip(&grids) {
        let width = weight_grid.len() + g.len() - 1;
        let e0 = weight_grid.exponent() + g.exponent();
        for row in d.chunks_exact(width) {
            flat_diags.push(row.to_vec());
        }
        flat_words.extend_from_slice(y);
        e0s.resize(e0s.len() + ROWS, e0);
    }
    let preview = build_carry_collapse_witness(&flat_diags, &e0s, K, &flat_words, false)?;
    let (wit_levels, wit_source_ids) =
        default_witness_pcs_schedule(preview.committed_column_count(), preview.padded_rows, 500);
    let wit_base_salts: Vec<[u8; 64]> = (0..(1usize
        << (wit_levels[0].log_cols + wit_levels[0].blowup_bits)))
        .map(|i| deterministic_salt(wit_source_ids[0], i))
        .collect();

    // RFC-0015 Stage A multi-cohort session tile: OBRY v2 per cohort + ONE compact OBRS v2 + ONE compact OBPO v3.
    let session_cohorts: Vec<SuccinctSessionCohort<'_>> = cohort_chunks
        .iter()
        .map(|(a, y, d)| SuccinctSessionCohort {
            context,
            activations: a,
            served_outputs: y,
            diagonals: d,
        })
        .collect();
    let stage_a_prove_start = Instant::now();
    let receipt = anchor.prove_session_succinct_tile(
        &session_cohorts,
        replies,
        &backend,
        &source.packed,
        &source.tree,
        &source.columns.as_slice(),
        make_salts(&anchor.levels, &anchor.source_ids),
        &wit_levels,
        &wit_source_ids,
        wit_base_salts,
        make_salts(&wit_levels, &wit_source_ids),
        false,
        &limits,
    )?;
    let stage_a_prove_ms = stage_a_prove_start.elapsed().as_secs_f64() * 1e3;

    let pins: Vec<[u8; 64]> = receipt
        .obry_frames
        .iter()
        .map(|f| obry_v2_frame_digest(f))
        .collect();
    let verify_succinct_cohorts: Vec<SuccinctVerifyCohort<'_>> = cohort_chunks
        .iter()
        .zip(&receipt.obry_frames)
        .zip(&pins)
        .map(|(((a, _, _), obry), &pinned)| SuccinctVerifyCohort {
            context,
            activations: a,
            obry,
            pinned_obry_digest: pinned,
        })
        .collect();
    let stage_a_verify_start = Instant::now();
    anchor.verify_session_succinct_tile(
        &verify_succinct_cohorts,
        replies,
        &receipt.obrs,
        &receipt.obpo,
        &wit_levels,
        &wit_source_ids,
        &limits,
    )?;
    let stage_a_verify_ms = stage_a_verify_start.elapsed().as_secs_f64() * 1e3;

    let obry_bytes: usize = receipt.obry_frames.iter().map(Vec::len).sum();

    // RFC-0015 Stage B committed-output proof: ZERO OBRY bytes + compact OBRB v2 + compact OBPO v3!
    let (sb_wit_levels, sb_wit_source_ids) = default_witness_pcs_schedule(
        preview.committed_column_count() + 1,
        preview.padded_rows,
        600,
    );
    let sb_wit_base_salts: Vec<[u8; 64]> = (0..(1usize
        << (sb_wit_levels[0].log_cols + sb_wit_levels[0].blowup_bits)))
        .map(|i| deterministic_salt(sb_wit_source_ids[0], i))
        .collect();
    let stage_b_prove_start = Instant::now();
    let sb_receipt = anchor.prove_stage_b_committed_projection(
        &context,
        &activations,
        &expected_outputs,
        &diagonals,
        &backend,
        &source.packed,
        &source.tree,
        &source.columns.as_slice(),
        make_salts(&anchor.levels, &anchor.source_ids),
        &sb_wit_levels,
        &sb_wit_source_ids,
        sb_wit_base_salts,
        make_salts(&sb_wit_levels, &sb_wit_source_ids),
        false,
        &limits,
    )?;
    let stage_b_prove_ms = stage_b_prove_start.elapsed().as_secs_f64() * 1e3;

    let stage_b_verify_start = Instant::now();
    let sb_verified = anchor.verify_stage_b_committed_projection(
        &context,
        &activations,
        &sb_receipt,
        &sb_wit_levels,
        &sb_wit_source_ids,
        &limits,
    )?;
    let stage_b_verify_ms = stage_b_verify_start.elapsed().as_secs_f64() * 1e3;
    let (_, _, sb_decoded, sb_pcs_body) = decode_obrb_v2(&sb_receipt.obrb, &limits)?;
    let sb_active_keys = sb_decoded.pushforwards.len();
    let mut sb_pf_key_bytes = 0usize;
    let mut prev_pf_key: Option<u32> = None;
    for e in &sb_decoded.pushforwards {
        let mut gap = match prev_pf_key {
            None => e.key,
            Some(prev) => e.key - prev - 1,
        };
        prev_pf_key = Some(e.key);
        loop {
            sb_pf_key_bytes += 1;
            gap >>= 7;
            if gap == 0 {
                break;
            }
        }
    }
    let sb_pushforward_bytes = sb_pf_key_bytes + sb_active_keys * (4 * EXT16_PACKED_BYTES);
    let sb_wit_pcs_bytes = sb_pcs_body.len();
    let sb_total_bytes = sb_receipt.obrb.len() + sb_receipt.obpo.len();
    let total_outputs = positions * ROWS;
    let claims_cut_ratio = obpc_bytes as f64 / obry_bytes as f64;
    let stage_b_total_cut_ratio = (obpc_bytes + obpo_v2_bytes) as f64 / sb_total_bytes as f64;
    // Exact Llama 3.1 8B 5-reply session geometry (AGENTS.md §6 / RFC-0015):
    // 5 replies * 1,023 positions = 5,115 positions; 1,504,512 outputs/pos = 7,695,578,880 outputs.
    const LLAMA31_SESSION_OUTPUTS: f64 = 7_695_578_880.0;
    let obpc_b_per_out = obpc_bytes as f64 / total_outputs as f64;
    let obry_b_per_out = obry_bytes as f64 / total_outputs as f64;
    let derived_obpc_session_gb = (obpc_b_per_out * LLAMA31_SESSION_OUTPUTS) / 1e9;
    let derived_obry_session_gb = (obry_b_per_out * LLAMA31_SESSION_OUTPUTS) / 1e9;
    println!(
        "{{\n  \"evidence_class\": \"cpu_host_surrogate\",\n  \"fixture\": {{\"rows\": {ROWS}, \"k\": {K}, \"positions\": {positions}, \"replies\": {replies}, \"total_outputs\": {total_outputs}, \"regime\": \"{:?}\", \"carry_depth\": {}, \"u_limbs\": {}, \"committed_cols_stage_a\": {}, \"committed_cols_stage_b\": {}}},\n  \"baseline_obpc_v3_compact_obpo\": {{\n    \"claims_bytes\": {obpc_bytes},\n    \"claims_bytes_per_output\": {:.4},\n    \"obpo_bytes\": {obpo_v2_bytes},\n    \"total_bytes\": {},\n    \"prove_wall_ms\": {:.3},\n    \"verify_wall_ms\": {:.3}\n  }},\n  \"rfc0015_stage_a_compact\": {{\n    \"obry_v2_bytes\": {obry_bytes},\n    \"obry_bytes_per_output\": {:.4},\n    \"claims_frame_cut_ratio\": {:.4},\n    \"obrs_v2_bytes\": {},\n    \"obpo_v3_bytes\": {},\n    \"total_bytes\": {},\n    \"prove_wall_ms\": {:.3},\n    \"verify_wall_ms\": {:.3}\n  }},\n  \"rfc0015_stage_b_committed_y\": {{\n    \"obry_bytes\": 0,\n    \"y_col_index\": {},\n    \"active_bf16_keys\": {sb_active_keys},\n    \"pushforwards_bytes\": {sb_pushforward_bytes},\n    \"wit_pcs_bytes\": {sb_wit_pcs_bytes},\n    \"obrb_v2_bytes\": {},\n    \"obpo_v3_bytes\": {},\n    \"total_bytes\": {sb_total_bytes},\n    \"total_cut_vs_baseline\": {:.4},\n    \"prove_wall_ms\": {:.3},\n    \"verify_wall_ms\": {:.3}\n  }},\n  \"derived_roofline\": {{\n    \"evidence_class\": \"DerivedRoofline\",\n    \"measured_hardware_claims_permitted\": false,\n    \"llama31_8b_5reply_outputs\": 7695578880,\n    \"projected_obpc_v3_claims_gb\": {:.2},\n    \"projected_obry_v2_served_gb\": {:.2},\n    \"projected_stage_b_served_gb\": 0.00,\n    \"projected_stage_a_claims_savings_gb\": {:.2},\n    \"projected_stage_b_claims_savings_gb\": {:.2}\n  }}\n}}",
        preview.regime,
        preview.carry_depth,
        preview.u_limbs,
        preview.committed_column_count(),
        preview.committed_column_count() + 1,
        obpc_b_per_out,
        obpc_bytes + obpo_v2_bytes,
        base_prove_ms,
        base_verify_ms,
        obry_b_per_out,
        claims_cut_ratio,
        receipt.obrs.len(),
        receipt.obpo.len(),
        obry_bytes + receipt.obrs.len() + receipt.obpo.len(),
        stage_a_prove_ms,
        stage_a_verify_ms,
        sb_verified.y_col_index,
        sb_receipt.obrb.len(),
        sb_receipt.obpo.len(),
        stage_b_total_cut_ratio,
        stage_b_prove_ms,
        stage_b_verify_ms,
        derived_obpc_session_gb,
        derived_obry_session_gb,
        derived_obpc_session_gb - derived_obry_session_gb,
        derived_obpc_session_gb,
    );
    Ok(())
}
