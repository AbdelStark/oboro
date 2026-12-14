//! Pass --selected first to read the public selector frames instead of the oracle.
//! Pass --reply to reissue and pair all 32 groups of one frozen request.
//! Pass --indexed on both sides to replay complete products into
//! RFC 0023 frames. The issuer reports encoding microseconds, raw
//! product bytes and the component clocks of the indexed opening.
//! For fresh products, add --diagonals-first or --indexed-first
//! on the issuer. indexed.txt appends the number of device-packed
//! frames and successful device submissions to the grouped.txt columns.
//! Indexed retains the product panels. Opening includes borrowing
//! their positions in cohort order.
//! Pass --grouped on both sides to replay complete diagonal products
//! into RFC 0022 claims, then prove and verify both openings. Only
//! the issuer writes the 32 .obdc frames and grouped.obdo.
//! The grouped line reports packing microseconds starting from decoded
//! diagonal products and the number of retained i32 coefficient bytes.
//! For fresh grouped products, pass --grouped followed by --diagonals-first
//! or --grouped-first on the issuer. The receiver still uses --grouped.
//! grouped.txt gives first cohort, positions, raw i32 bytes, retained
//! bytes, OBDC bytes, contraction microseconds and total issue microseconds.
//! The grouped total includes returning the raw sums and hashing the frames.
//! Audit all raw sums against the complete inputs after the timed call.
//! Only the slice comparison has a setup line in diagonals.txt.
//! On the issuer, --diagonals-first or --slices-first in place of --reply
//! reissues both formats in that order for every panel and both openings.
//! diagonals.txt records slice_setup_us on the first line. Each subsequent
//! line gives first group, groups, positions, device-packed flag, bytes and
//! elapsed microseconds including the diagonal frame hashes.
//! With CUDA, stream the source and use the device for both openings.
//! Product timings cover selection, byte products, retries and OBPX encoding.
//! The source timer includes CUDA setup when enabled.
//! OBORO_SLICE_COHORTS sets the number of frames per call (1 through 8).
//! products.txt columns are first group, positions, rows, K, total lanes,
//! correction lanes, elapsed microseconds, retries, weight bytes, lane
//! bytes, result bytes, largest combined call bytes and backend nanoseconds.
//! Buffer sizes are logical byte counts. Timers include the call overhead.
//! Pair the original OBPC and proposed OBPX claims on one public tile.
//! Build once with proving, once with verifier-only. Read the registration
//! pins through the caller, never from proofs. The issuer alone also
//! receives the private level-zero salt file for this tile.
//! This diagnostic trusts prepared local fixture files and runs no session.
use oboro::core::{sha512, WireLimits};
use oboro::public_bf16_model::{projection_role, ModelRegistry, MAX_REGISTRY_BYTES};
use oboro::public_bf16_projection::{
    slices::{Cohort, RegisteredTile},
    Bf16ProjectionAnchor, PublicProjectionContext,
};
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "proving")]
#[path = "support/slice_comparison.rs"]
mod comparison;
#[cfg(feature = "proving")]
use comparison::{claim_panel, diagonal_panel, Order, PositionSums};
#[path = "support/public_files.rs"]
mod public_files;
#[path = "support/sha512_pin.rs"]
mod sha512_pin;

fn hex(bytes: &[u8]) -> String {
    let mut out = String::new();
    for x in bytes {
        write!(out, "{x:02x}").unwrap();
    }
    out
}
fn decode(bytes: &[u8]) -> Vec<u16> {
    assert_eq!(bytes.len() % 2, 0);
    bytes
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Format {
    Slices,
    Grouped,
    Indexed,
}

impl Format {
    fn file(self, i: usize) -> String {
        match self {
            Self::Grouped => format!("{i:02}.obdc"),
            Self::Indexed => format!("{i:02}.obic"),
            Self::Slices => format!("{i:02}.obpx"),
        }
    }
}

struct Fixture {
    anchor: Bf16ProjectionAnchor,
    slot: usize,
    offset: usize,
    dir: PathBuf,
    groups: Vec<Group>,
    format: Format,
}

struct Group {
    activations: Vec<Vec<u16>>,
    original: Vec<u8>,
    alternative: Vec<u8>,
    request: [u8; 64],
}

impl Fixture {
    fn load(
        registry: &ModelRegistry,
        slot: usize,
        offset: usize,
        dir: PathBuf,
        claims: Option<&Path>,
        format: Format,
    ) -> Self {
        let mut at = 0;
        let anchor = registry
            .tiles(projection_role(slot).unwrap())
            .unwrap()
            .iter()
            .find(|a| {
                let matched = at == offset;
                at += a.rows;
                matched
            })
            .unwrap()
            .clone();
        let src = Path::new("diagonal-scope/all");
        let name = format!("{slot:03}-{offset:06}");
        let mut metadata = b"OBORO-32-public-slice-check-v1".to_vec();
        metadata.extend(registry.digest());
        metadata.extend(sha512(&fs::read("gen/00/request.bin").unwrap()));
        metadata.extend((slot as u32).to_le_bytes());
        metadata.extend((offset as u32).to_le_bytes());
        let prefix = fs::read(src.join(format!("{slot}.u16"))).unwrap();
        assert_eq!(prefix.len(), 2 * 32 * anchor.k);
        let inputs = if claims.is_some() {
            prefix
        } else {
            let role = if slot == 1 { 0 } else { slot };
            let full = fs::read(format!("lanes/{role}.u16")).unwrap();
            assert_eq!(full.len(), 2 * 1023 * anchor.k);
            assert!(full.starts_with(&prefix));
            full
        };
        let groups = inputs
            .chunks(2 * 32 * anchor.k)
            .enumerate()
            .map(|(i, words)| {
                let activations = words.chunks_exact(2 * anchor.k).map(decode).collect();
                let (original, sliced, request) = if let Some(claims) = claims {
                    (
                        src.join(format!("{name}.obpr")),
                        claims.join(format!("{name}.obpx")),
                        sha512(&metadata),
                    )
                } else {
                    let root = Path::new("diagonal-scope/complete").join(&name);
                    let mut binding = metadata.clone();
                    binding.extend(b"full-reply");
                    binding.extend((i as u32).to_le_bytes());
                    (
                        root.join(format!("{i:02}.obpr")),
                        root.join(format.file(i)),
                        sha512(&binding),
                    )
                };
                Group {
                    activations,
                    original: fs::read(original).unwrap(),
                    alternative: if format != Format::Slices {
                        #[cfg(feature = "proving")]
                        {
                            Vec::new()
                        }
                        #[cfg(not(feature = "proving"))]
                        {
                            public_files::read_bounded(
                                &dir.join(format.file(i)),
                                WireLimits::default().max_obp_bytes,
                            )
                            .unwrap()
                        }
                    } else {
                        fs::read(sliced).unwrap()
                    },
                    request,
                }
            })
            .collect();
        Self {
            anchor,
            slot,
            offset,
            dir,
            groups,
            format,
        }
    }

    fn opening_name(&self) -> &'static str {
        match self.format {
            Format::Indexed => "indexed.obio",
            Format::Grouped => "grouped.obdo",
            Format::Slices => "sliced.obxo",
        }
    }

    fn cohorts(&self, tile: &RegisteredTile<'_>) -> Vec<Cohort<'_>> {
        let (registry_sha512, source_slot, output_row_offset) = tile.location();
        self.groups
            .iter()
            .map(|g| Cohort {
                context: PublicProjectionContext {
                    registry_sha512,
                    source_slot,
                    output_row_offset,
                    request_sha512: g.request,
                },
                activations: &g.activations,
                frame: &g.alternative,
            })
            .collect()
    }
}

#[cfg(feature = "proving")]
mod meter {
    use oboro::core::{Ext12M31, M31};
    use oboro::cuda::{CudaError, GpuKernelBackend};
    use std::{cell::Cell, time::Instant};

    #[derive(Default, Clone, Copy)]
    pub struct Totals {
        pub calls: usize,
        pub weight_bytes: usize,
        pub lane_bytes: usize,
        pub result_bytes: usize,
        pub max_call_bytes: usize,
        pub backend_ns: u128,
    }

    pub struct Meter<'a>(pub &'a dyn GpuKernelBackend, pub Cell<Totals>);

    impl GpuKernelBackend for Meter<'_> {
        fn int8_gemm(&self, weights: &[i8], lanes: &[u8], k: usize) -> Result<Vec<i32>, CudaError> {
            let start = Instant::now();
            let out = self.0.int8_gemm(weights, lanes, k)?;
            let mut t = self.1.get();
            t.backend_ns += start.elapsed().as_nanos();
            t.calls += 1;
            t.weight_bytes += weights.len();
            t.lane_bytes += lanes.len();
            t.result_bytes += 4 * out.len();
            t.max_call_bytes = t
                .max_call_bytes
                .max(weights.len() + lanes.len() + 4 * out.len());
            self.1.set(t);
            Ok(out)
        }

        fn tensor_core_split_gemv_ext12(
            &self,
            x: &[Ext12M31],
            w: &[i8],
            cols: usize,
        ) -> Result<Vec<Ext12M31>, CudaError> {
            self.0.tensor_core_split_gemv_ext12(x, w, cols)
        }
        fn lazy_dot_m31(&self, x: &[M31], w: &[M31]) -> M31 {
            self.0.lazy_dot_m31(x, w)
        }
    }
}

#[cfg(feature = "proving")]
fn issue(
    mut x: Fixture,
    tile: &RegisteredTile<'_>,
    salt_path: &Path,
    order: Order,
) -> Result<(), Box<dyn std::error::Error>> {
    use oboro::core::secret::OsCsprng;
    use oboro::ir::native_fp::Bf16DigitGrid;
    use oboro::prover::certify::Llama31Bf16Checkpoint;
    #[cfg(not(feature = "cuda"))]
    use oboro::prover::native_projection::Bf16DigitSource as Source;
    #[cfg(feature = "cuda")]
    use oboro::prover::native_projection::Bf16ResidentSource as Source;
    use oboro::prover::sample_salt_levels;
    use oboro::public_bf16_model::{projection_name, projection_shape};
    use std::io::Read;

    let limits = WireLimits::default();
    let a = &x.anchor;
    let shards: Vec<_> = (1..=4)
        .map(|i| format!("model/model-{i:05}-of-00004.safetensors"))
        .collect();
    let role = projection_role(x.slot)?;
    let (rows, k) = projection_shape(role)?;
    let mut cp = Llama31Bf16Checkpoint::open(&shards, 64 << 20)?;
    let (words, digest) = cp.read_bf16_words(&projection_name(role), rows * k)?;
    if digest != a.raw_sha512 || Bf16DigitGrid::from_words(&words)? != a.weight_grid {
        return Err("unregistered projection tensor".into());
    }
    let tile_words = &words[x.offset * a.k..(x.offset + a.rows) * a.k];
    let start = Instant::now();
    let count =
        |level: &oboro::pcs::LigeritoLevelSpec| 1usize << (level.log_cols + level.blowup_bits);
    let mut f = fs::File::open(salt_path)?;
    let mut salts = oboro::core::Redacted::new(vec![[0u8; 64]; count(&a.levels[0])]);
    f.read_exact(salts.expose_secret_mut().as_flattened_mut())?;
    if f.read(&mut [0u8; 1])? != 0 {
        return Err("trailing registration salt bytes".into());
    }
    #[cfg(feature = "cuda")]
    let backend = oboro::cuda::CudaKernelBackend::open(0)?;
    #[cfg(not(feature = "cuda"))]
    let backend = oboro::cuda::CpuReferenceGpuBackend;
    let src = Source::build(
        &backend,
        tile_words,
        a.k,
        a.weight_grid,
        &a.levels[0],
        a.source_ids[0],
        std::mem::take(salts.expose_secret_mut()),
    )?;
    let build_us = start.elapsed().as_micros();
    if src.tree.root() != a.root {
        return Err("reconstructed root differs from registry".into());
    }
    fs::create_dir(&x.dir)?;
    println!(
        "reconstructed {} {} {} {build_us}",
        x.slot,
        x.offset,
        hex(&a.root)
    );
    // The full-reply corpus uses the public selector. Reissue it
    // through the byte backend before authenticating the same bytes.
    // The shorter oracle corpus may use a different schedule.
    let mut digests = Vec::new();
    let mut retained = Vec::new();
    let mut indexed = Vec::new();
    if x.format != Format::Slices && order == Order::ReplayDiagonals {
        let mut pack_us = 0;
        for (i, g) in x.groups.iter_mut().enumerate() {
            let full = a.read_cohort_claims(&g.activations, &g.original, &limits)?;
            let start = Instant::now();
            if x.format == Format::Indexed {
                g.alternative = tile.indexed_claims(&g.activations, &full, &limits)?;
                indexed.push(PositionSums::Joined(full));
            } else {
                let (frame, cells) = tile.retain_grouped_claims(&g.activations, &full, &limits)?;
                g.alternative = frame;
                retained.push(cells);
            }
            pack_us += start.elapsed().as_micros();
            fs::write(x.dir.join(x.format.file(i)), &g.alternative)?;
        }
        if x.format == Format::Indexed {
            let raw: usize = indexed
                .iter()
                .flat_map(PositionSums::slices)
                .map(std::mem::size_of_val)
                .sum();
            println!("indexed {pack_us} {raw}");
        } else {
            let saved: usize = retained.iter().map(|g| g.coefficient_bytes()).sum();
            println!("grouped {pack_us} {saved}");
        }
    } else if x.groups.len() == 32 {
        use oboro::ir::native_fp::Bf16ProjectionContractions;
        use oboro::public_bf16_projection::slices::CohortInputs;
        let width: usize = std::env::var("OBORO_SLICE_COHORTS")
            .unwrap_or_else(|_| "8".into())
            .parse()
            .unwrap();
        assert!((1..=8).contains(&width));
        let mut counters = String::new();
        let mut direct = String::new();
        let mut pack_us = 0;
        let mut raw = 0;
        let issuer = if x.format != Format::Slices {
            None
        } else {
            let start = Instant::now();
            #[cfg(feature = "cuda")]
            let issuer = tile.streamed_issuer(&src)?;
            #[cfg(not(feature = "cuda"))]
            let issuer = tile.issuer(&src)?;
            writeln!(direct, "slice_setup_us {}", start.elapsed().as_micros())?;
            Some(issuer)
        };
        for (i, panel) in x.groups.chunks_mut(width).enumerate() {
            let expected: Vec<Vec<Vec<u16>>> = panel
                .iter()
                .map(|g| {
                    let raw = a
                        .read_cohort_claims(&g.activations, &g.original, &limits)
                        .unwrap();
                    raw.iter()
                        .zip(&g.activations)
                        .map(|(d, x)| {
                            Bf16ProjectionContractions::diagonal_outputs(
                                a.weight_grid,
                                Bf16DigitGrid::from_words(x).unwrap(),
                                a.k,
                                a.rows,
                                d,
                            )
                            .unwrap()
                        })
                        .collect()
                })
                .collect();
            let inputs = panel
                .iter()
                .zip(&expected)
                .map(|(g, e)| CohortInputs {
                    activations: &g.activations,
                    expected: e,
                })
                .collect::<Vec<_>>();
            let measure_diagonal = || {
                if order == Order::ReplayDiagonals {
                    return Ok(());
                }
                let start = Instant::now();
                let result = diagonal_panel(&backend, a, &src.packed, &inputs, &limits)?;
                let us = start.elapsed().as_micros();
                assert_eq!(result.frames.len(), panel.len());
                let mut bytes = 0;
                for ((frame, digest), g) in result.frames.into_iter().zip(panel.iter()) {
                    if frame != g.original {
                        return Err("reissued diagonal differs from the original frame".into());
                    }
                    bytes += frame.len();
                    digests.push(digest);
                }
                writeln!(
                    direct,
                    "{} {} {} {} {bytes} {us}",
                    i * width,
                    panel.len(),
                    panel.iter().map(|g| g.activations.len()).sum::<usize>(),
                    u8::from(result.device_packed)
                )?;
                Ok(())
            };
            let measure_alternative = || {
                let Some(issuer) = &issuer else {
                    let start = Instant::now();
                    let result =
                        claim_panel(&backend, a, tile, &src.packed, &inputs, &limits, x.format)?;
                    let us = start.elapsed().as_micros();
                    return Ok(Some((result, us)));
                };
                let m = meter::Meter(&backend, Default::default());
                let start = Instant::now();
                let issued = issuer.issue_cohorts(&m, &inputs, &limits)?;
                let us = start.elapsed().as_micros();
                let measured = m.1.get();
                assert_eq!(measured.calls, issued.correction_lanes);
                assert_eq!(
                    measured.weight_bytes,
                    measured.calls * a.rows * a.k.next_power_of_two()
                );
                assert_eq!(
                    measured.lane_bytes,
                    issued.byte_lanes * a.k.next_power_of_two()
                );
                assert_eq!(measured.result_bytes, 4 * a.rows * issued.byte_lanes);
                assert_eq!(issued.frames.len(), panel.len());
                for (j, (f, g)) in issued.frames.iter().zip(panel.iter()).enumerate() {
                    assert!(f == &g.alternative, "noncanonical group {}", i * width + j);
                }
                writeln!(
                    counters,
                    "{} {} {} {} {} {} {us} {} {} {} {} {} {}",
                    i * width,
                    panel.iter().map(|g| g.activations.len()).sum::<usize>(),
                    a.rows,
                    a.k,
                    issued.byte_lanes,
                    issued.correction_lanes,
                    issued.retries,
                    measured.weight_bytes,
                    measured.lane_bytes,
                    measured.result_bytes,
                    measured.max_call_bytes,
                    measured.backend_ns
                )?;
                Ok(None)
            };
            let (_, alternative) = order.run(measure_diagonal, measure_alternative)?;
            if let Some((mut result, us)) = alternative {
                let (positions, raw_bytes) = result.audit(a, panel, &limits)?;
                let saved = if x.format == Format::Indexed {
                    pack_us += us - result.contraction_us;
                    raw += raw_bytes;
                    raw_bytes
                } else {
                    result.retained.iter().map(|r| r.coefficient_bytes()).sum()
                };
                write!(
                    counters,
                    "{} {positions} {raw_bytes} {saved} {} {} {us}",
                    i * width,
                    result.frames.iter().map(Vec::len).sum::<usize>(),
                    result.contraction_us,
                )?;
                if x.format == Format::Indexed {
                    write!(
                        counters,
                        " {} {}",
                        result.device_frames, result.device_submissions
                    )?;
                }
                writeln!(counters)?;
                for (j, (g, frame)) in panel.iter_mut().zip(result.frames.drain(..)).enumerate() {
                    fs::write(x.dir.join(x.format.file(i * width + j)), &frame)?;
                    g.alternative = frame;
                }
                if x.format == Format::Indexed {
                    indexed.push(result.products);
                } else {
                    retained.extend(result.retained);
                }
            }
        }
        if order != Order::ReplayDiagonals {
            fs::write(x.dir.join("diagonals.txt"), direct)?;
        }
        let file = match x.format {
            Format::Grouped => "grouped.txt",
            Format::Indexed => {
                println!("indexed {pack_us} {raw}");
                "indexed.txt"
            }
            Format::Slices => "products.txt",
        };
        fs::write(x.dir.join(file), counters)?;
    }
    let groups = x.cohorts(tile);
    let mut contexts = Vec::new();
    for (i, (g, c)) in x.groups.iter().zip(&groups).enumerate() {
        let diagonals = a.read_cohort_claims(c.activations, &g.original, &limits)?;
        let (frame, digest) = a.claims_frame(c.activations, &diagonals, &limits)?;
        assert_eq!(frame, g.original);
        if order == Order::ReplayDiagonals {
            digests.push(digest);
        } else if digests.get(i) != Some(&digest) {
            return Err("reissued diagonal digest mismatch".into());
        }
        contexts.push((c.context, c.activations));
    }
    let fresh = || sample_salt_levels(&mut OsCsprng::new()?, a.levels[1..].iter().map(count));
    let ((old, old_us), (new, new_us)) = order.run(
        || {
            let diagonal_salts = fresh()?;
            let start = Instant::now();
            #[cfg(feature = "cuda")]
            let columns = (&src, &backend as &dyn oboro::cuda::GpuKernelBackend);
            #[cfg(not(feature = "cuda"))]
            let columns = src.columns.as_slice();
            let old = a.prove_session_opening_from(
                &contexts,
                &digests,
                1,
                &backend,
                &src.packed,
                &src.tree,
                &columns,
                diagonal_salts,
                &limits,
                || {},
            )?;
            Ok((old, start.elapsed().as_micros()))
        },
        || {
            let slice_salts = fresh()?;
            let start = Instant::now();
            if x.format != Format::Slices {
                use oboro::public_bf16_projection::{profile, slices::TileSource};
                #[cfg(feature = "cuda")]
                let source = TileSource::Streamed(&src);
                #[cfg(not(feature = "cuda"))]
                let source = TileSource::Materialized(&src);
                if x.format == Format::Indexed {
                    let before = profile::snapshot_us();
                    let products: Vec<_> = indexed.iter().flat_map(PositionSums::slices).collect();
                    let proof = tile.prove_indexed_opening(
                        &[&groups],
                        &products,
                        &backend,
                        source,
                        slice_salts,
                        &limits,
                    )?;
                    let elapsed = start.elapsed().as_micros();
                    let after = profile::snapshot_us();
                    for i in [
                        profile::ROW_FOLD,
                        profile::ROUNDING_PROOF,
                        profile::ACTIVATION_FOLD,
                        profile::WEIGHT_GEMV,
                        profile::LIGERITO,
                    ] {
                        println!("component {} {}", after[i].0, after[i].1 - before[i].1);
                    }
                    return Ok((proof, elapsed));
                }
                let proof = tile.prove_retained_grouped_opening(
                    &[&groups],
                    retained,
                    &backend,
                    source,
                    slice_salts,
                    &limits,
                )?;
                return Ok((proof, start.elapsed().as_micros()));
            }
            #[cfg(feature = "cuda")]
            let new =
                tile.prove_streamed_opening(&[&groups], &backend, &src, slice_salts, &limits)?;
            #[cfg(not(feature = "cuda"))]
            let new = tile.prove_opening(&[&groups], &backend, &src, slice_salts, &limits)?;
            Ok((new, start.elapsed().as_micros()))
        },
    )?;
    fs::write(x.dir.join("original.obpo"), &old)?;
    fs::write(x.dir.join(x.opening_name()), &new)?;
    println!(
        "issued {} {} {} {} {} {} {} {} {old_us} {new_us}",
        x.slot,
        x.offset,
        x.groups.iter().map(|g| g.original.len()).sum::<usize>(),
        x.groups.iter().map(|g| g.alternative.len()).sum::<usize>(),
        old.len(),
        new.len(),
        hex(&sha512(&old)),
        hex(&sha512(&new))
    );
    Ok(())
}

#[cfg(not(feature = "proving"))]
fn verify(x: &Fixture, tile: &RegisteredTile<'_>) -> Result<(), Box<dyn std::error::Error>> {
    use oboro::public_bf16_projection::ReplyClaims;
    let limits = WireLimits::default();
    let a = &x.anchor;
    let old = public_files::read_bounded(&x.dir.join("original.obpo"), limits.max_obp_bytes)?;
    let new = public_files::read_bounded(&x.dir.join(x.opening_name()), limits.max_obp_bytes)?;
    let verify_opening = match x.format {
        Format::Indexed => RegisteredTile::verify_indexed_opening,
        Format::Grouped => RegisteredTile::verify_grouped_opening,
        Format::Slices => RegisteredTile::verify_opening,
    };
    let start = Instant::now();
    let alternative = x.cohorts(tile);
    let diagonals: Vec<_> = x
        .groups
        .iter()
        .map(|g| {
            a.read_cohort_claims(&g.activations, &g.original, &limits)
                .unwrap()
        })
        .collect();
    let original: Vec<_> = alternative
        .iter()
        .zip(&diagonals)
        .map(|(c, diag)| ReplyClaims {
            context: c.context,
            activations: c.activations,
            diagonals: diag,
        })
        .collect();
    let direct = a.verify_session_opening(&original, 1, &old, &limits)?;
    let old_us = start.elapsed().as_micros();
    let start = Instant::now();
    let actual = verify_opening(tile, &[&alternative], &new, &limits)?;
    let new_us = start.elapsed().as_micros();
    assert_eq!(actual, [direct]);
    let result: Vec<_> = actual
        .iter()
        .flatten()
        .flatten()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
    assert_eq!(
        result.len(),
        2 * a.rows * if alternative.len() == 1 { 32 } else { 1023 }
    );
    let reject = |p: &[u8]| assert!(verify_opening(tile, &[&alternative], p, &limits).is_err());
    reject(&old);
    assert!(a
        .verify_session_opening(&original, 1, &new, &limits)
        .is_err());
    for at in [16, new.len() - 1] {
        let mut bad = new.clone();
        bad[at] ^= 1;
        reject(&bad);
    }
    let mut changed = x.cohorts(tile);
    let last = changed.last_mut().unwrap();
    let mut altered = last.frame.to_vec();
    *altered.last_mut().unwrap() ^= 1;
    last.frame = &altered;
    assert!(verify_opening(tile, &[&changed], &new, &limits).is_err());
    let mut changed = x.cohorts(tile);
    changed.last_mut().unwrap().context.request_sha512[0] ^= 1;
    assert!(verify_opening(tile, &[&changed], &new, &limits).is_err());
    let mut moved = x.cohorts(tile);
    moved[0].context.source_slot ^= 1;
    assert!(verify_opening(tile, &[&moved], &new, &limits).is_err());
    let mut moved = x.cohorts(tile);
    moved[0].context.output_row_offset ^= 1;
    assert!(verify_opening(tile, &[&moved], &new, &limits).is_err());
    let mut rejected = 8;
    if x.format == Format::Indexed {
        let positions: usize = alternative.iter().map(|g| g.activations.len()).sum();
        let rounds = a.rows.next_power_of_two().ilog2() + positions.next_power_of_two().ilog2();
        let terminal = 29 + 2 * rounds as usize;
        // OBIO version, middle coefficient, first round, terminal and nested PCS.
        for at in [
            4,
            16 + 64 * 14,
            16 + 64 * 29,
            16 + 64 * terminal,
            16 + 64 * (terminal + 1),
        ] {
            let mut bad = new.clone();
            bad[at] ^= 1;
            reject(&bad);
            rejected += 1;
        }
        let mut changed = x.cohorts(tile);
        let mut ranks = changed[0].frame.to_vec();
        ranks[16] ^= 1;
        changed[0].frame = &ranks;
        assert!(verify_opening(tile, &[&changed], &new, &limits).is_err());
        rejected += 1;
    }
    if alternative.len() > 1 {
        assert_eq!(alternative.len(), 32);
        assert_eq!(alternative[31].activations.len(), 31);
        let mut swapped = x.cohorts(tile);
        swapped.swap(0, 30);
        assert!(verify_opening(tile, &[&swapped], &new, &limits).is_err());
        assert!(verify_opening(
            tile,
            &[&alternative[..16], &alternative[16..]],
            &new,
            &limits
        )
        .is_err());
        rejected += 2;
    }
    println!(
        "verified {} {} {} {} {old_us} {new_us} {rejected}",
        x.slot,
        x.offset,
        result.len() / 2,
        hex(&sha512(&result))
    );
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let argv: Vec<_> = std::env::args().skip(1).collect();
    #[cfg(feature = "proving")]
    let mut order = Order::ReplayDiagonals;
    let format = match argv.first().map(String::as_str) {
        Some("--grouped") => Format::Grouped,
        Some("--indexed") => Format::Indexed,
        _ => Format::Slices,
    };
    let argv = &argv[usize::from(format != Format::Slices)..];
    #[cfg(feature = "proving")]
    let first = match format {
        Format::Grouped => "--grouped-first",
        Format::Indexed => "--indexed-first",
        Format::Slices => "--slices-first",
    };
    let (claims, args) = match argv.split_first() {
        #[cfg(feature = "proving")]
        Some((flag, rest)) if flag == "--diagonals-first" || flag == first => {
            order = if flag == "--diagonals-first" {
                Order::DiagonalsFirst
            } else {
                Order::AlternativeFirst
            };
            (None, rest)
        }
        _ if format != Format::Slices => (None, argv),
        Some((flag, rest)) if flag == "--selected" => {
            (Some(Path::new("diagonal-scope/selected")), rest)
        }
        Some((flag, rest)) if flag == "--reply" => (None, rest),
        _ => (Some(Path::new("diagonal-scope/replay")), argv),
    };
    if args.len() != if cfg!(feature = "proving") { 8 } else { 7 } {
        return Err("expected REGISTRY REGISTRY_PIN CATALOG CATALOG_PIN SLOT OFFSET OUT and (issuer only) SALTS".into());
    }
    let limits = WireLimits::default();
    let registry = ModelRegistry::decode(
        &public_files::read_bounded(Path::new(&args[0]), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(&args[1])?,
    )?;
    let catalog = public_files::read_bounded(
        Path::new(&args[2]),
        limits.max_obm_bytes.min(limits.max_obp_bytes),
    )?;
    let pin = sha512_pin::parse_digest(&args[3])?;
    let tiles = RegisteredTile::from_registry(&registry, &pin, &catalog, &limits)?;
    let slot: u32 = args[4].parse()?;
    let offset: u32 = args[5].parse()?;
    let tile = tiles
        .iter()
        .find(|t| t.location() == (registry.digest(), slot, offset))
        .ok_or("unregistered slice location")?;
    let x = Fixture::load(
        &registry,
        slot as usize,
        offset as usize,
        PathBuf::from(&args[6]),
        claims,
        format,
    );
    #[cfg(feature = "proving")]
    issue(x, tile, Path::new(&args[7]), order)?;
    #[cfg(not(feature = "proving"))]
    verify(&x, tile)?;
    Ok(())
}
