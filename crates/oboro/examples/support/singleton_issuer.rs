use super::public_files::read_bounded;
use super::singleton_files::{receipt_name, Result};
use super::singleton_tiles::{check_cpu_registration, prove_tile, register_tile};
use oboro::core::WireLimits;
use oboro::cuda::GpuKernelBackend;
use oboro::ir::native_fp::Bf16DigitGrid;
use oboro::pcs::MerkleAuthPath512;
use oboro::prover::certify::PublicEmbeddingRow;
use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
const ANCHOR_CAP: usize = 1024;

pub(super) fn slot_dir(dir: &Path, slot: usize) -> PathBuf {
    dir.join("registration").join(format!("{slot:03}"))
}

pub(super) fn word_bytes(words: &[u16]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

pub(super) fn words(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|p| u16::from_le_bytes([p[0], p[1]]))
        .collect()
}

// Concurrent retries may publish identical data. A conflicting existing
// artifact always requires a fresh run directory.
pub(super) fn publish(path: &Path, bytes: &[u8]) -> Result<()> {
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut f = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)?;
    let result = (|| -> Result<()> {
        f.write_all(bytes)?;
        f.sync_all()?;
        match fs::hard_link(&temporary, path) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                if read_bounded(path, bytes.len())? == bytes {
                    Ok(())
                } else {
                    Err("existing artifact has different content".into())
                }
            }
            Err(e) => Err(e.into()),
        }
    })();
    fs::remove_file(temporary)?;
    result
}

pub(super) fn read_exact_file(path: &Path, size: usize) -> Result<Vec<u8>> {
    let bytes = read_bounded(path, size)?;
    if bytes.len() != size {
        return Err(format!("incorrect extent for {}", path.display()).into());
    }
    Ok(bytes)
}

pub(super) fn read_anchor(dir: &Path, offset: usize) -> Result<Bf16ProjectionAnchor> {
    let raw = read_bounded(&dir.join(format!("{offset}.obpa")), ANCHOR_CAP)?;
    Ok(Bf16ProjectionAnchor::decode(&raw, &WireLimits::default())?)
}

pub(super) fn embedding_opening(
    token: u32,
    words: &[u16],
    path: &MerkleAuthPath512,
) -> Result<Vec<u8>> {
    if path.leaf_index != token as usize {
        return Err("registered embedding selects wrong token".into());
    }
    let mut opening = token.to_le_bytes().to_vec();
    opening.extend(word_bytes(words));
    opening.extend(path.salt);
    for sibling in &path.siblings {
        opening.extend(sibling);
    }
    Ok(opening)
}

pub(super) fn write_embedding(dir: &Path, token: u32, row: PublicEmbeddingRow) -> Result<()> {
    fs::write(
        dir.join("embedding.bin"),
        embedding_opening(token, &row.words, &row.path)?,
    )?;
    let mut info = row.raw_sha512.to_vec();
    info.extend(row.root);
    fs::write(dir.join("embedding-root.bin"), info)?;
    Ok(())
}

pub(super) fn register_tiles(
    backend: &dyn GpuKernelBackend,
    stage: &Path,
    weights: &[u16],
    k: usize,
    templates: Vec<Bf16ProjectionAnchor>,
    check_first: bool,
) -> Result<()> {
    let mut row = 0;
    for t in templates {
        if t.k != k {
            return Err("logical and tile widths differ".into());
        }
        let end = row + t.rows;
        let tile = weights
            .get(row * k..end * k)
            .ok_or("tile rows exceed matrix")?;
        let salts = stage.join(format!("{row}.salts"));
        let anchor = register_tile(backend, tile, t, &salts)?;
        if check_first && row == 0 {
            let time = std::time::Instant::now();
            check_cpu_registration(&anchor, tile, &salts)?;
            eprintln!(
                "layer-zero Q CPU and GPU registration roots match, CPU check {:.2} s",
                time.elapsed().as_secs_f64()
            );
        }
        fs::write(
            stage.join(format!("{row}.obpa")),
            anchor.encode(&WireLimits::default())?,
        )?;
        row = end;
    }
    if row * k != weights.len() {
        return Err("incomplete projection registration".into());
    }
    Ok(())
}

pub(super) fn registered_anchors(
    dir: &Path,
    templates: impl FnOnce(Bf16DigitGrid, [u8; 64]) -> Result<Vec<Bf16ProjectionAnchor>>,
) -> Result<Vec<Bf16ProjectionAnchor>> {
    let first = read_anchor(dir, 0)?;
    let templates = templates(first.weight_grid, first.raw_sha512)?;
    let mut others = templates.into_iter();
    let mut offset = others
        .next()
        .ok_or("projection has no registered tiles")?
        .rows;
    let mut anchors = vec![first];
    for t in others {
        anchors.push(read_anchor(dir, offset)?);
        offset += t.rows;
    }
    Ok(anchors)
}

pub(super) fn load_capture(
    dir: &Path,
    token: u32,
    slot: usize,
    rows: usize,
    k: usize,
) -> Result<(Vec<u16>, Vec<u16>)> {
    let data = read_exact_file(
        &dir.join(format!("captures-{token}/{slot:03}.bf16")),
        2 * (rows + k),
    )?;
    Ok((words(&data[..2 * k]), words(&data[2 * k..])))
}

pub(super) struct CapturedSlot<'a> {
    pub slot: usize,
    pub input: &'a [u16],
    pub outputs: &'a [u16],
    pub weights: &'a [u16],
    pub logical_sha512: [u8; 64],
}

impl CapturedSlot<'_> {
    pub(super) fn prove(
        &self,
        backend: &dyn GpuKernelBackend,
        dir: &Path,
        anchors: &[Bf16ProjectionAnchor],
        context: impl Fn(u32) -> PublicProjectionContext,
    ) -> Result<()> {
        let limits = WireLimits::default();
        let k = self.input.len();
        if self.outputs.len().checked_mul(k) != Some(self.weights.len()) {
            return Err("captured projection dimensions differ from checkpoint".into());
        }
        let mut row = 0usize;
        for anchor in anchors {
            if anchor.raw_sha512 != self.logical_sha512 || anchor.k != k {
                return Err("checkpoint weight differs from sealed source".into());
            }
            let end = row
                .checked_add(anchor.rows)
                .filter(|n| *n <= self.outputs.len())
                .ok_or("tile exceeds capture")?;
            let ctx = context(u32::try_from(row)?);
            let dest = dir
                .join("public/receipts")
                .join(receipt_name(self.slot as u32, row as u32));
            let expected = &self.outputs[row..end];
            if dest.try_exists()? {
                let b = read_bounded(&dest, limits.max_obp_bytes)?;
                if anchor.verify_receipt(&ctx, self.input, &b, &limits)? != expected {
                    return Err("existing receipt conflicts with capture".into());
                }
            } else {
                let salts = slot_dir(dir, self.slot).join(format!("{row}.salts"));
                let (out, receipt) = prove_tile(
                    backend,
                    &ctx,
                    anchor,
                    &self.weights[row * k..end * k],
                    self.input,
                    &salts,
                )?;
                if out != expected {
                    return Err("proved tile conflicts with capture".into());
                }
                publish(&dest, &receipt)?;
            }
            row = end;
        }
        if row != self.outputs.len() {
            return Err("registered tiles do not cover captured outputs".into());
        }
        Ok(())
    }
}
