use oboro::core::secret::{EntropySource, OsCsprng};
use oboro::core::{Redacted, WireLimits};
use oboro::cuda::{CpuReferenceGpuBackend, GpuKernelBackend};
use oboro::prover::native_projection::{
    project_bf16_tile_with_backend, Bf16DigitSource, Bf16ResidentSource,
};
use oboro::public_bf16_projection::{
    Bf16ProjectionAnchor, PublicBf16Projection, PublicProjectionContext,
};
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn count(level: &oboro::pcs::LigeritoLevelSpec) -> usize {
    1usize << (level.log_cols + level.blowup_bits)
}

pub(super) fn salt_rng() -> Result<impl EntropySource> {
    #[cfg(not(feature = "simd-sha512"))]
    use oboro::core::sha512::ScalarSha512 as Compressor;
    #[cfg(feature = "simd-sha512")]
    use oboro_sha512_simd::RuntimeSha512 as Compressor;
    Ok(OsCsprng::parallel_with_trusted_compressor::<Compressor>()?)
}

pub(super) fn successor_salts(anchor: &Bf16ProjectionAnchor) -> Result<Vec<Vec<[u8; 64]>>> {
    Ok(oboro::prover::sample_salt_levels(
        &mut salt_rng()?,
        anchor.levels[1..].iter().map(count),
    )?)
}

fn registered_salts(mut file: File, leaves: usize) -> Result<Vec<[u8; 64]>> {
    if file.metadata()?.len() != leaves as u64 * 64 {
        return Err("incorrect registered BF16 salt extent".into());
    }
    let mut salts = Redacted::new(vec![[0u8; 64]; leaves]);
    file.read_exact(salts.expose_secret_mut().as_flattened_mut())?;
    if file.read(&mut [0u8; 1])? != 0 {
        return Err("trailing registered BF16 salt bytes".into());
    }
    Ok(std::mem::take(salts.expose_secret_mut()))
}

fn persist_salts(path: &Path, salts: &[[u8; 64]]) -> Result<()> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    file.write_all(salts.as_flattened())?;
    file.sync_data()?;
    Ok(())
}

fn check_tile(a: &Bf16ProjectionAnchor, words: &[u16]) -> Result<()> {
    a.encode(&WireLimits::default())?;
    if a.rows.checked_mul(a.k) != Some(words.len()) {
        return Err("BF16 tile size differs from registered geometry".into());
    }
    Ok(())
}

/// Persist raw 64-byte CSPRNG salts in natural leaf order. The caller publishes
/// the registry only after all of its salt files have been written successfully.
pub(super) fn register_tile(
    backend: &dyn GpuKernelBackend,
    raw_tile: &[u16],
    mut template: Bf16ProjectionAnchor,
    salt_path: &Path,
) -> Result<(Bf16ProjectionAnchor, Bf16ResidentSource)> {
    check_tile(&template, raw_tile)?;
    let mut salts = Redacted::new(oboro::prover::sample_leaf_salts(
        &mut salt_rng()?,
        count(&template.levels[0]),
    )?);
    persist_salts(salt_path, salts.expose_secret())?;
    let source = Bf16ResidentSource::build(
        backend,
        raw_tile,
        template.k,
        template.weight_grid,
        &template.levels[0],
        template.source_ids[0],
        std::mem::take(salts.expose_secret_mut()),
    )?;
    template.root = source.tree.root();
    Ok((template, source))
}

/// The persisted leaf salts of a tile whose words fit its registered geometry.
pub(super) fn tile_salts(
    anchor: &Bf16ProjectionAnchor,
    raw_tile: &[u16],
    salt_path: &Path,
) -> Result<Vec<[u8; 64]>> {
    check_tile(anchor, raw_tile)?;
    registered_salts(File::open(salt_path)?, count(&anchor.levels[0]))
}

pub(super) fn reconstruct(
    backend: &dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    raw_tile: &[u16],
    salt_path: &Path,
) -> Result<Bf16DigitSource> {
    let salts = tile_salts(anchor, raw_tile, salt_path)?;
    let source = Bf16DigitSource::build(
        backend,
        raw_tile,
        anchor.k,
        anchor.weight_grid,
        &anchor.levels[0],
        anchor.source_ids[0],
        salts,
    )?;
    if source.tree.root() != anchor.root {
        return Err("reconstructed BF16 source root differs from registry".into());
    }
    Ok(source)
}

/// Independently recompute the complete codeword and SHA-512 root on the CPU
/// using the same raw tile and persisted leaf salts as device registration.
pub(super) fn check_cpu_registration(
    anchor: &Bf16ProjectionAnchor,
    raw_tile: &[u16],
    salt_path: &Path,
) -> Result<()> {
    reconstruct(&CpuReferenceGpuBackend, anchor, raw_tile, salt_path)?;
    Ok(())
}

/// One authenticated base codeword, restricted to the registered role and row interval.
/// Each call to `prove` constructs its own claims, transcript and successor trees.
pub(super) struct AuthenticatedTile<'a> {
    anchor: &'a Bf16ProjectionAnchor,
    words: &'a [u16],
    context: PublicProjectionContext,
    source: Bf16DigitSource,
}

#[derive(Default, Debug, Eq, PartialEq)]
pub(super) struct TileTimings {
    pub contractions: Duration,
    pub openings: Duration,
    pub encoding: Duration,
}

impl<'a> AuthenticatedTile<'a> {
    pub(super) fn open(
        backend: &dyn GpuKernelBackend,
        context: PublicProjectionContext,
        anchor: &'a Bf16ProjectionAnchor,
        words: &'a [u16],
        salt_path: &Path,
    ) -> Result<Self> {
        let source = reconstruct(backend, anchor, words, salt_path)?;
        Ok(Self {
            anchor,
            words,
            context,
            source,
        })
    }

    pub(super) fn prove_timed(
        &self,
        backend: &dyn GpuKernelBackend,
        context: &PublicProjectionContext,
        activation: &[u16],
        timings: &mut TileTimings,
    ) -> Result<(Vec<u16>, Vec<u8>)> {
        // Only the request may vary across uses of this particular authenticated tile.
        if self.context.registry_sha512 != context.registry_sha512
            || self.context.source_slot != context.source_slot
            || self.context.output_row_offset != context.output_row_offset
            || activation.len() != self.anchor.k
        {
            return Err("projection context or activation differs from registered tile".into());
        }
        let start = Instant::now();
        let claims = project_bf16_tile_with_backend(
            backend,
            self.words,
            activation,
            self.anchor.weight_grid,
        )?;
        timings.contractions += start.elapsed();
        let start = Instant::now();
        let successor_salts = successor_salts(self.anchor)?;
        let statement = PublicBf16Projection {
            anchor: self.anchor,
            activation,
            output_bits: &claims.output_bits,
            pair_sums: &claims.sums,
        };
        let mut encoding_start = start;
        let receipt = statement.prove_receipt_with_encoding_hook(
            context,
            backend,
            &self.source.packed,
            &self.source.tree,
            &self.source.columns,
            successor_salts,
            &WireLimits::default(),
            || encoding_start = Instant::now(),
        )?;
        timings.openings += encoding_start.duration_since(start);
        timings.encoding += encoding_start.elapsed();
        Ok((claims.output_bits, receipt))
    }
    #[cfg(test)]
    pub(super) fn prove(
        &self,
        backend: &dyn GpuKernelBackend,
        context: &PublicProjectionContext,
        activation: &[u16],
    ) -> Result<(Vec<u16>, Vec<u8>)> {
        self.prove_timed(backend, context, activation, &mut TileTimings::default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro::core::sha512;
    use oboro::ir::native_fp::Bf16DigitGrid;
    use oboro::pcs::LigeritoLevelSpec;
    use std::fs;

    #[test]
    fn persists_reopens_and_authenticates_the_same_ragged_tile() {
        let backend = CpuReferenceGpuBackend;
        let raw: Vec<u16> = (0..9)
            .map(|i| if i % 2 == 0 { 0x3f80 } else { 0xbf80 })
            .collect();
        let level = |level, log_rows, log_cols| LigeritoLevelSpec {
            level,
            log_rows,
            log_cols,
            blowup_bits: 1,
            cap_depth: 2,
            q_queries: 1800,
        };
        let anchor = Bf16ProjectionAnchor {
            root: [0; 64],
            raw_sha512: sha512(b"whole registered source"),
            weight_grid: Bf16DigitGrid::from_descriptor(-7, 3).unwrap(),
            k: 3,
            rows: 3,
            low_output_bits: 1,
            levels: vec![level(0, 3, 3), level(1, 2, 1)],
            source_ids: vec![42, 43],
        };
        let dir = std::env::temp_dir().join(format!("oboro-bf16-tile-test-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let salts = dir.join("salts");
        let (a, _) = register_tile(&backend, &raw, anchor.clone(), &salts).unwrap();
        check_cpu_registration(&a, &raw, &salts).unwrap();
        let context = PublicProjectionContext {
            registry_sha512: [2; 64],
            request_sha512: [3; 64],
            source_slot: 5,
            output_row_offset: 2048,
        };
        let x = [0x3f80, 0x3f80, 0x3f80];
        let tile = AuthenticatedTile::open(&backend, context, &a, &raw, &salts).unwrap();
        let (output, bytes) = tile.prove(&backend, &context, &x).unwrap();
        let other_request = PublicProjectionContext {
            request_sha512: [8; 64],
            ..context
        };
        let (_, second) = tile.prove(&backend, &other_request, &x).unwrap();
        assert_eq!(
            a.verify_receipt(&other_request, &x, &second, &WireLimits::default())
                .unwrap(),
            output
        );
        assert!(a
            .verify_receipt(&context, &x, &second, &WireLimits::default())
            .is_err());
        let (_, fresh) = tile.prove(&backend, &context, &x).unwrap();
        assert_ne!(bytes, fresh);
        for stale_context in [
            PublicProjectionContext {
                registry_sha512: [0; 64],
                ..context
            },
            PublicProjectionContext {
                source_slot: 0,
                ..context
            },
            PublicProjectionContext {
                output_row_offset: 0,
                ..context
            },
        ] {
            assert!(tile.prove(&backend, &stale_context, &x).is_err());
        }
        let mut wrong_words = raw.clone();
        wrong_words[0] = 0xbf80;
        assert!(AuthenticatedTile::open(&backend, context, &a, &wrong_words, &salts).is_err());
        let mut wrong = a.clone();
        wrong.root[0] ^= 1;
        assert!(AuthenticatedTile::open(&backend, context, &wrong, &raw, &salts).is_err());
        let mut wrong = a.clone();
        wrong.source_ids[0] += 3;
        assert!(AuthenticatedTile::open(&backend, context, &wrong, &raw, &salts).is_err());
        assert_eq!(
            a.verify_receipt(&context, &x, &bytes, &WireLimits::default())
                .unwrap(),
            output
        );
        let mut forged = fs::read(&salts).unwrap();
        assert_eq!(forged.len(), 16 * 64);
        forged[64] ^= 1;
        fs::write(&salts, &forged).unwrap();
        assert!(AuthenticatedTile::open(&backend, context, &a, &raw, &salts).is_err());
        fs::write(&salts, &forged[1..]).unwrap();
        assert!(AuthenticatedTile::open(&backend, context, &a, &raw, &salts).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
