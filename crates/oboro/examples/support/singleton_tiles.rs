use oboro::core::secret::{EntropySource, OsCsprng};
use oboro::core::WireLimits;
use oboro::cuda::{CpuReferenceGpuBackend, GpuKernelBackend};
use oboro::prover::native_projection::{project_bf16_tile_with_backend, Bf16DigitSource};
use oboro::public_bf16_projection::{
    Bf16ProjectionAnchor, PublicBf16Projection, PublicProjectionContext,
};
use std::error::Error;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn count(level: &oboro::pcs::LigeritoLevelSpec) -> usize {
    1usize << (level.log_cols + level.blowup_bits)
}

fn fresh_salts(rng: &mut OsCsprng, leaves: usize) -> Result<Vec<[u8; 64]>> {
    let mut salts = vec![[0u8; 64]; leaves];
    rng.fill_bytes(salts.as_flattened_mut())?;
    Ok(salts)
}

fn registered_salts(mut file: File, leaves: usize) -> Result<Vec<[u8; 64]>> {
    if file.metadata()?.len() != leaves as u64 * 64 {
        return Err("incorrect registered BF16 salt extent".into());
    }
    let mut salts = vec![[0u8; 64]; leaves];
    file.read_exact(salts.as_flattened_mut())?;
    if file.read(&mut [0u8; 1])? != 0 {
        return Err("trailing registered BF16 salt bytes".into());
    }
    Ok(salts)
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
) -> Result<Bf16ProjectionAnchor> {
    check_tile(&template, raw_tile)?;
    let salts = fresh_salts(&mut OsCsprng::new()?, count(&template.levels[0]))?;
    persist_salts(salt_path, &salts)?;
    let source = Bf16DigitSource::build(
        backend,
        raw_tile,
        template.k,
        template.weight_grid,
        &template.levels[0],
        template.source_ids[0],
        salts,
    )?;
    template.root = source.tree.root();
    Ok(template)
}

fn reconstruct(
    backend: &dyn GpuKernelBackend,
    anchor: &Bf16ProjectionAnchor,
    raw_tile: &[u16],
    salt_path: &Path,
) -> Result<Bf16DigitSource> {
    let leaves = count(&anchor.levels[0]);
    let salts = registered_salts(File::open(salt_path)?, leaves)?;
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
    check_tile(anchor, raw_tile)?;
    reconstruct(&CpuReferenceGpuBackend, anchor, raw_tile, salt_path)?;
    Ok(())
}

/// Reconstruct the registered codeword from the raw tile and persisted salts,
/// then prove every pair sum under the authorized request and output interval.
pub(super) fn prove_tile(
    backend: &dyn GpuKernelBackend,
    context: &PublicProjectionContext,
    anchor: &Bf16ProjectionAnchor,
    raw_tile: &[u16],
    activation: &[u16],
    salt_path: &Path,
) -> Result<(Vec<u16>, Vec<u8>)> {
    check_tile(anchor, raw_tile)?;
    if activation.len() != anchor.k {
        return Err("BF16 activation width differs from registered tile".into());
    }
    let source = reconstruct(backend, anchor, raw_tile, salt_path)?;
    let claims = project_bf16_tile_with_backend(backend, raw_tile, activation, anchor.weight_grid)?;
    let mut rng = OsCsprng::new()?;
    let successor_salts = anchor.levels[1..]
        .iter()
        .map(|l| fresh_salts(&mut rng, count(l)))
        .collect::<Result<Vec<_>>>()?;
    let statement = PublicBf16Projection {
        anchor,
        activation,
        output_bits: &claims.output_bits,
        pair_sums: &claims.sums,
    };
    let receipt = statement.prove_receipt(
        context,
        backend,
        &source.packed,
        &source.tree,
        &source.columns,
        successor_salts,
        &WireLimits::default(),
    )?;
    Ok((claims.output_bits, receipt))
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
        let a = register_tile(&backend, &raw, anchor.clone(), &salts).unwrap();
        check_cpu_registration(&a, &raw, &salts).unwrap();
        let context = PublicProjectionContext {
            registry_sha512: [2; 64],
            request_sha512: [3; 64],
            source_slot: 5,
            output_row_offset: 2048,
        };
        let x = [0x3f80, 0x3f80, 0x3f80];
        let (output, bytes) = prove_tile(&backend, &context, &a, &raw, &x, &salts).unwrap();
        assert_eq!(
            a.verify_receipt(&context, &x, &bytes, &WireLimits::default())
                .unwrap(),
            output
        );
        let mut forged = fs::read(&salts).unwrap();
        assert_eq!(forged.len(), 16 * 64);
        forged[64] ^= 1;
        fs::write(&salts, &forged).unwrap();
        assert!(prove_tile(&backend, &context, &a, &raw, &x, &salts).is_err());
        fs::write(&salts, &forged[1..]).unwrap();
        assert!(prove_tile(&backend, &context, &a, &raw, &x, &salts).is_err());
        fs::remove_dir_all(dir).unwrap();
    }
}
