//! Pass --selected first to read the public selector frames instead of the oracle.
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
    activations: Vec<Vec<u16>>,
    original: Vec<u8>,
    sliced: Vec<u8>,
    request: [u8; 64],
}
impl Fixture {
    fn load(registry: [u8; 64], slot: usize, offset: usize, dir: PathBuf, claims: &Path) -> Self {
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
        let words = decode(&fs::read(src.join(format!("{slot}.u16"))).unwrap());
        assert_eq!(words.len(), 32 * prior.k);
        let activations = words
            .chunks_exact(prior.k)
            .map(|row| row.to_vec())
            .collect();
        let original = fs::read(src.join(format!("{name}.obpr"))).unwrap();
        let sliced = fs::read(claims.join(format!("{name}.obpx"))).unwrap();
        let mut metadata = b"OBORO-32-public-slice-check-v1".to_vec();
        metadata.extend(registry);
        metadata.extend(sha512(&fs::read("gen/00/request.bin").unwrap()));
        metadata.extend((slot as u32).to_le_bytes());
        metadata.extend((offset as u32).to_le_bytes());
        let request = sha512(&metadata);
        Self {
            prior,
            slot,
            offset,
            dir,
            activations,
            original,
            sliced,
            request,
        }
    }
    fn context(&self, registry_sha512: [u8; 64]) -> PublicProjectionContext {
        // Slot and offset of a standalone projection are always zero.
        // The real location in the prior model belongs in the context.
        PublicProjectionContext {
            registry_sha512,
            source_slot: 0,
            output_row_offset: 0,
            request_sha512: self.request,
        }
    }
    fn cohort(&self, context: PublicProjectionContext) -> Cohort<'_> {
        Cohort {
            context,
            activations: &self.activations,
            frame: &self.sliced,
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
    let ctx = x.context(id);
    let diagonals = a
        .read_cohort_claims(&x.activations, &x.original, &limits)
        .unwrap();
    let (frame, digest) = a.claims_frame(&x.activations, &diagonals, &limits).unwrap();
    assert_eq!(frame, x.original);
    let mut fresh = || sample_salt_levels(&mut rng, a.levels[1..].iter().map(count)).unwrap();
    let salts = fresh();
    let start = Instant::now();
    let old = a
        .prove_session_opening_from(
            &[(ctx, &x.activations)],
            &[digest],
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
        .prove_opening(&[&[x.cohort(ctx)]], &backend, &src, salts, &limits)
        .unwrap();
    let new_us = start.elapsed().as_micros();
    fs::write(x.dir.join("original.obpo"), &old).unwrap();
    fs::write(x.dir.join("sliced.obxo"), &new).unwrap();
    println!(
        "issued {} {} {} {} {} {} {} {} {old_us} {new_us}",
        x.slot,
        x.offset,
        x.original.len(),
        x.sliced.len(),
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
    let ctx = x.context(id);
    let old = fs::read(x.dir.join("original.obpo")).unwrap();
    let new = fs::read(x.dir.join("sliced.obxo")).unwrap();
    let start = Instant::now();
    let diagonals = a
        .read_cohort_claims(&x.activations, &x.original, &limits)
        .unwrap();
    let original = [ReplyClaims {
        context: ctx,
        activations: &x.activations,
        diagonals: &diagonals,
    }];
    let direct = a
        .verify_session_opening(&original, 1, &old, &limits)
        .unwrap();
    let old_us = start.elapsed().as_micros();
    let start = Instant::now();
    let sliced = [x.cohort(ctx)];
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
    assert_eq!(result.len(), 64 * a.rows);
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
    let mut bad = x.sliced.clone();
    let last = bad.last_mut().unwrap();
    *last ^= 1;
    let changed = [Cohort {
        context: ctx,
        activations: &x.activations,
        frame: &bad,
    }];
    assert!(tile.verify_opening(&[&changed], &new, &limits).is_err());
    let mut other = ctx;
    other.request_sha512[0] ^= 1;
    assert!(tile
        .verify_opening(&[&[x.cohort(other)]], &new, &limits)
        .is_err());
    println!(
        "verified {} {} {} {} {old_us} {new_us} 6",
        x.slot,
        x.offset,
        result.len() / 2,
        hex(&sha512(&result))
    );
}

fn main() {
    let argv: Vec<_> = std::env::args().skip(1).collect();
    let (claims, args) = match argv.split_first() {
        Some((flag, rest)) if flag == "--selected" => (Path::new("diagonal-scope/selected"), rest),
        _ => (Path::new("diagonal-scope/replay"), argv.as_slice()),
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
