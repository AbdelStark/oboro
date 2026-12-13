//! Pass --selected first to read the public selector frames instead of the oracle.
//! Pass --reply to reissue and pair all 32 groups of one frozen request.
//! With proving and cuda, only the reissue uses CUDA. Timings include
//! selection, byte products, retries and OBPX encoding, without registration.
//! OBORO_SLICE_COHORTS sets the number of frames per call (1 through 8).
//! products.txt columns are first group, positions, rows, K, total lanes,
//! correction lanes, elapsed microseconds, retries, weight bytes, lane
//! bytes, result bytes, largest combined call bytes and backend nanoseconds.
//! Buffer sizes are logical byte counts. Timers include the call overhead.
//! Pair the original OBPC and proposed OBPX claims on one public tile.
//! Build once with proving, once with verifier-only. Read the registration
//! pins from the registrar's output through the caller, never from proofs.
//! This diagnostic trusts prepared local fixture files and runs no session.
use oboro::core::{sha512, WireLimits};
use oboro::public_bf16_model::{projection_role, ModelRegistry};
use oboro::public_bf16_projection::{
    slices::{Cohort, RegisteredTile},
    Bf16ProjectionAnchor, PublicProjectionContext,
};
use std::fmt::Write;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn pin(s: &str) -> [u8; 64] {
    assert!(s.is_ascii() && s.len() == 128);
    std::array::from_fn(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
}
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

struct Fixture {
    prior: Bf16ProjectionAnchor,
    slot: usize,
    offset: usize,
    dir: PathBuf,
    groups: Vec<Group>,
}

struct Group {
    activations: Vec<Vec<u16>>,
    original: Vec<u8>,
    sliced: Vec<u8>,
    request: [u8; 64],
}

impl Fixture {
    fn load(
        registry: [u8; 64],
        slot: usize,
        offset: usize,
        dir: PathBuf,
        claims: Option<&Path>,
    ) -> Self {
        let r = ModelRegistry::decode(&fs::read("embedding-archives/prior.bin").unwrap(), registry)
            .unwrap();
        let mut at = 0;
        let prior = r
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
        metadata.extend(registry);
        metadata.extend(sha512(&fs::read("gen/00/request.bin").unwrap()));
        metadata.extend((slot as u32).to_le_bytes());
        metadata.extend((offset as u32).to_le_bytes());
        let prefix = fs::read(src.join(format!("{slot}.u16"))).unwrap();
        assert_eq!(prefix.len(), 2 * 32 * prior.k);
        let inputs = if claims.is_some() {
            prefix
        } else {
            let role = if slot == 1 { 0 } else { slot };
            let full = fs::read(format!("lanes/{role}.u16")).unwrap();
            assert_eq!(full.len(), 2 * 1023 * prior.k);
            assert!(full.starts_with(&prefix));
            full
        };
        let groups = inputs
            .chunks(2 * 32 * prior.k)
            .enumerate()
            .map(|(i, words)| {
                let activations = words.chunks_exact(2 * prior.k).map(decode).collect();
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
                        root.join(format!("{i:02}.obpx")),
                        sha512(&binding),
                    )
                };
                Group {
                    activations,
                    original: fs::read(original).unwrap(),
                    sliced: fs::read(sliced).unwrap(),
                    request,
                }
            })
            .collect();
        Self {
            prior,
            slot,
            offset,
            dir,
            groups,
        }
    }

    fn cohorts(&self, registry_sha512: [u8; 64]) -> Vec<Cohort<'_>> {
        // The standalone location is zero. The prior slot, offset and
        // group index are bound into each request digest above.
        self.groups
            .iter()
            .map(|g| Cohort {
                context: PublicProjectionContext {
                    registry_sha512,
                    source_slot: 0,
                    output_row_offset: 0,
                    request_sha512: g.request,
                },
                activations: &g.activations,
                frame: &g.sliced,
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
fn issue(x: &Fixture) {
    use oboro::core::secret::OsCsprng;
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::{input_slices::PlaneNorm, Bf16DigitGrid};
    use oboro::prover::{native_projection::Bf16DigitSource, sample_salt_levels};
    use std::io::{Read, Seek, SeekFrom};

    let limits = WireLimits::default();
    let mut a = x.prior.clone();
    let layout = fs::read_to_string("diagonal-scope/all/layout").unwrap();
    let fields: Vec<_> = layout
        .lines()
        .nth(x.slot)
        .unwrap()
        .split_whitespace()
        .collect();
    let n = |j: usize| fields[j].parse::<usize>().unwrap();
    assert_eq!((n(0), n(3), pin(fields[5])), (x.slot, a.k, a.raw_sha512));
    let mut f = fs::File::open(format!("model/model-{:05}-of-00004.safetensors", n(6))).unwrap();
    f.seek(SeekFrom::Start(n(1) as u64)).unwrap();
    let mut bytes = vec![0; 2 * n(2) * a.k];
    f.read_exact(&mut bytes).unwrap();
    assert_eq!(sha512(&bytes), a.raw_sha512);
    let words = decode(&bytes);
    drop(bytes);
    assert_eq!(Bf16DigitGrid::from_words(&words).unwrap(), a.weight_grid);
    let tile_words = &words[x.offset * a.k..(x.offset + a.rows) * a.k];
    let norms = PlaneNorm::from_tile(a.weight_grid, tile_words, a.k).unwrap();
    let mut rng = OsCsprng::new().unwrap();
    let start = Instant::now();
    let count =
        |level: &oboro::pcs::LigeritoLevelSpec| 1usize << (level.log_cols + level.blowup_bits);
    let salts = sample_salt_levels(&mut rng, [count(&a.levels[0])])
        .unwrap()
        .pop()
        .unwrap();
    let backend = CpuReferenceGpuBackend;
    let src = Bf16DigitSource::build(
        &backend,
        tile_words,
        a.k,
        a.weight_grid,
        &a.levels[0],
        a.source_ids[0],
        salts,
    )
    .unwrap();
    let build_us = start.elapsed().as_micros();
    a.root = src.tree.root();
    assert_ne!(a.root, x.prior.root);
    let anchor = a.encode(&limits).unwrap();
    let id = sha512(&anchor);
    let mut catalog = b"OBNX\x01\0\0\0".to_vec();
    catalog.extend(((64 + 9 * norms.len()) as u64).to_le_bytes());
    catalog.extend(id);
    for n in norms {
        catalog.push(n.max);
        catalog.extend(n.one.to_le_bytes());
        catalog.extend(n.squared.to_le_bytes());
    }
    let catalog_pin = sha512(&catalog);
    let t = RegisteredTile::single(&a, &catalog_pin, &catalog, &limits).unwrap();
    fs::create_dir(&x.dir).unwrap();
    fs::write(x.dir.join("anchor.obpa"), anchor).unwrap();
    fs::write(x.dir.join("norms.obnx"), catalog).unwrap();
    println!(
        "registered {} {} {} {} {build_us}",
        x.slot,
        x.offset,
        hex(&id),
        hex(&catalog_pin)
    );
    // The full-reply corpus uses the public selector. Reissue it
    // through the byte backend before authenticating the same bytes.
    // The shorter oracle corpus may use a different schedule.
    if x.groups.len() == 32 {
        use oboro::ir::native_fp::Bf16ProjectionContractions;
        #[cfg(feature = "cuda")]
        let product_backend = oboro::cuda::CudaKernelBackend::open(0).unwrap();
        #[cfg(not(feature = "cuda"))]
        let product_backend = CpuReferenceGpuBackend;
        use oboro::public_bf16_projection::slices::CohortInputs;
        let width: usize = std::env::var("OBORO_SLICE_COHORTS")
            .unwrap_or_else(|_| "8".into())
            .parse()
            .unwrap();
        assert!((1..=8).contains(&width));
        let issuer = t.issuer(&src).unwrap();
        let mut counters = String::new();
        for (i, panel) in x.groups.chunks(width).enumerate() {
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
            let m = meter::Meter(&product_backend, Default::default());
            let start = Instant::now();
            let issued = issuer.issue_cohorts(&m, &inputs, &limits).unwrap();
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
            for (j, (f, g)) in issued.frames.iter().zip(panel).enumerate() {
                assert!(f == &g.sliced, "noncanonical group {}", i * width + j);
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
            )
            .unwrap();
        }
        fs::write(x.dir.join("products.txt"), counters).unwrap();
    }
    let groups = x.cohorts(id);
    let mut contexts = Vec::new();
    let mut digests = Vec::new();
    for (g, c) in x.groups.iter().zip(&groups) {
        let diagonals = a
            .read_cohort_claims(c.activations, &g.original, &limits)
            .unwrap();
        let (frame, digest) = a.claims_frame(c.activations, &diagonals, &limits).unwrap();
        assert_eq!(frame, g.original);
        digests.push(digest);
        contexts.push((c.context, c.activations));
    }
    let mut fresh = || sample_salt_levels(&mut rng, a.levels[1..].iter().map(count)).unwrap();
    let salts = fresh();
    let start = Instant::now();
    let old = a
        .prove_session_opening_from(
            &contexts,
            &digests,
            1,
            &backend,
            &src.packed,
            &src.tree,
            &src.columns.as_slice(),
            salts,
            &limits,
            || {},
        )
        .unwrap();
    let old_us = start.elapsed().as_micros();
    let salts = fresh();
    let start = Instant::now();
    let new = t
        .prove_opening(&[&groups], &backend, &src, salts, &limits)
        .unwrap();
    let new_us = start.elapsed().as_micros();
    fs::write(x.dir.join("original.obpo"), &old).unwrap();
    fs::write(x.dir.join("sliced.obxo"), &new).unwrap();
    println!(
        "issued {} {} {} {} {} {} {} {} {old_us} {new_us}",
        x.slot,
        x.offset,
        x.groups.iter().map(|g| g.original.len()).sum::<usize>(),
        x.groups.iter().map(|g| g.sliced.len()).sum::<usize>(),
        old.len(),
        new.len(),
        hex(&sha512(&old)),
        hex(&sha512(&new))
    );
}

#[cfg(not(feature = "proving"))]
fn verify(x: &Fixture, id: [u8; 64], catalog_pin: [u8; 64]) {
    use oboro::public_bf16_projection::ReplyClaims;
    let limits = WireLimits::default();
    let descriptor = fs::read(x.dir.join("anchor.obpa")).unwrap();
    assert_eq!(sha512(&descriptor), id);
    let a = Bf16ProjectionAnchor::decode(&descriptor, &limits).unwrap();
    let mut expected = x.prior.clone();
    assert_ne!(a.root, expected.root);
    expected.root = a.root;
    assert_eq!(expected.encode(&limits).unwrap(), descriptor);
    let catalog = fs::read(x.dir.join("norms.obnx")).unwrap();
    let tile = RegisteredTile::single(&a, &catalog_pin, &catalog, &limits).unwrap();
    let old = fs::read(x.dir.join("original.obpo")).unwrap();
    let new = fs::read(x.dir.join("sliced.obxo")).unwrap();
    let start = Instant::now();
    let sliced = x.cohorts(id);
    let diagonals: Vec<_> = x
        .groups
        .iter()
        .map(|g| {
            a.read_cohort_claims(&g.activations, &g.original, &limits)
                .unwrap()
        })
        .collect();
    let original: Vec<_> = sliced
        .iter()
        .zip(&diagonals)
        .map(|(c, diag)| ReplyClaims {
            context: c.context,
            activations: c.activations,
            diagonals: diag,
        })
        .collect();
    let direct = a
        .verify_session_opening(&original, 1, &old, &limits)
        .unwrap();
    let old_us = start.elapsed().as_micros();
    let start = Instant::now();
    let actual = tile.verify_opening(&[&sliced], &new, &limits).unwrap();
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
        2 * a.rows * if sliced.len() == 1 { 32 } else { 1023 }
    );
    let reject = |p: &[u8]| assert!(tile.verify_opening(&[&sliced], p, &limits).is_err());
    reject(&old);
    assert!(a
        .verify_session_opening(&original, 1, &new, &limits)
        .is_err());
    for at in [16, new.len() - 1] {
        let mut bad = new.clone();
        bad[at] ^= 1;
        reject(&bad);
    }
    let mut changed = x.cohorts(id);
    let last = changed.last_mut().unwrap();
    let mut altered = last.frame.to_vec();
    *altered.last_mut().unwrap() ^= 1;
    last.frame = &altered;
    assert!(tile.verify_opening(&[&changed], &new, &limits).is_err());
    let mut changed = x.cohorts(id);
    changed.last_mut().unwrap().context.request_sha512[0] ^= 1;
    assert!(tile.verify_opening(&[&changed], &new, &limits).is_err());
    let mut rejected = 6;
    if sliced.len() > 1 {
        assert_eq!(sliced.len(), 32);
        assert_eq!(sliced[31].activations.len(), 31);
        let mut swapped = x.cohorts(id);
        swapped.swap(0, 30);
        assert!(tile.verify_opening(&[&swapped], &new, &limits).is_err());
        assert!(tile
            .verify_opening(&[&sliced[..16], &sliced[16..]], &new, &limits)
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
}

fn main() {
    let argv: Vec<_> = std::env::args().skip(1).collect();
    let (claims, args) = match argv.split_first() {
        Some((flag, rest)) if flag == "--selected" => {
            (Some(Path::new("diagonal-scope/selected")), rest)
        }
        Some((flag, rest)) if flag == "--reply" => (None, rest),
        _ => (Some(Path::new("diagonal-scope/replay")), argv.as_slice()),
    };
    assert_eq!(args.len(),if cfg!(feature="proving"){4}else{6},
        "expected prior registry SHA-512, slot, offset, fresh directory and (receiver only) independently pinned OBPA and OBNX hashes");
    let x = Fixture::load(
        pin(&args[0]),
        args[1].parse().unwrap(),
        args[2].parse().unwrap(),
        PathBuf::from(&args[3]),
        claims,
    );
    #[cfg(feature = "proving")]
    issue(&x);
    #[cfg(not(feature = "proving"))]
    verify(&x, pin(&args[4]), pin(&args[5]));
}
