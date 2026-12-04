use super::public_files::read_bounded;
use super::singleton_files::{receipt_name, Result};
use super::singleton_tiles::{check_cpu_registration, register_tile, AuthenticatedTile};
use oboro::core::WireLimits;
use oboro::cuda::GpuKernelBackend;
use oboro::ir::native_fp::Bf16DigitGrid;
use oboro::pcs::MerkleAuthPath512;
use oboro::prover::certify::PublicEmbeddingRow;
use oboro::public_bf16_projection::{Bf16ProjectionAnchor, PublicProjectionContext};
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};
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
    directory: &Path,
    slot: usize,
    rows: usize,
    k: usize,
) -> Result<(Vec<u16>, Vec<u16>)> {
    let data = read_exact_file(&directory.join(format!("{slot:03}.bf16")), 2 * (rows + k))?;
    Ok((words(&data[..2 * k]), words(&data[2 * k..])))
}

pub(super) struct CapturedSlot<'a> {
    pub input: &'a [u16],
    pub outputs: &'a [u16],
    pub weights: &'a [u16],
    pub logical_sha512: [u8; 64],
}

impl CapturedSlot<'_> {
    pub(super) fn prove(
        &self,
        backend: &dyn GpuKernelBackend,
        registered_slot: &Path,
        receipt_directory: &Path,
        anchors: &[Bf16ProjectionAnchor],
        context: PublicProjectionContext,
    ) -> Result<()> {
        // Singleton and Maverick issuers publish into RUN/public/receipts.
        let run = receipt_directory
            .parent()
            .and_then(Path::parent)
            .ok_or("missing run directory")?;
        RegisteredSlot {
            directory: registered_slot,
            anchors,
            weights: self.weights,
            logical_sha512: self.logical_sha512,
        }
        .prove(
            backend,
            &run.join(".receipt-staging"),
            &[CapturedPosition {
                input: self.input,
                outputs: self.outputs,
                receipt_directory: receipt_directory.to_owned(),
                context,
            }],
            &mut IssuanceCounts::default(),
        )
    }
}

pub(super) struct CapturedPosition<'a> {
    pub input: &'a [u16],
    pub outputs: &'a [u16],
    pub receipt_directory: PathBuf,
    pub context: PublicProjectionContext,
}

fn verify_saved_receipt(
    dest: &Path,
    anchor: &Bf16ProjectionAnchor,
    context: &PublicProjectionContext,
    input: &[u16],
    expected: &[u16],
) -> Result<()> {
    let limits = WireLimits::default();
    let bytes = read_bounded(dest, limits.max_obp_bytes)?;
    if anchor.verify_receipt(context, input, &bytes, &limits)? != expected {
        return Err("existing receipt conflicts with capture".into());
    }
    Ok(())
}

/// Counts actual operations within one worker attempt. Concurrent issuers may
/// generate two proofs while publishing only one of them.
#[derive(Default, Debug, PartialEq, Eq)]
pub(super) struct IssuanceCounts {
    pub reconstruct: Duration,
    pub publish: Duration,
    pub tile_timings: super::singleton_tiles::TileTimings,
    pub base_source_builds: usize,
    pub receipts_generated: usize,
    pub receipts_published: usize,
    pub receipts_reused: usize,
}

pub(super) struct RegisteredSlot<'a> {
    pub directory: &'a Path,
    pub anchors: &'a [Bf16ProjectionAnchor],
    pub weights: &'a [u16],
    pub logical_sha512: [u8; 64],
}

impl RegisteredSlot<'_> {
    pub(super) fn prove(
        &self,
        backend: &dyn GpuKernelBackend,
        staging: &Path,
        positions: &[CapturedPosition<'_>],
        counts: &mut IssuanceCounts,
    ) -> Result<()> {
        let first = positions.first().ok_or("missing capture")?;
        let k = first.input.len();
        let rows = first.outputs.len();
        if self.anchors.is_empty()
            || rows.checked_mul(k) != Some(self.weights.len())
            || positions.iter().any(|p| {
                p.input.len() != k
                    || p.outputs.len() != rows
                    || p.context.registry_sha512 != first.context.registry_sha512
                    || p.context.source_slot != first.context.source_slot
            })
        {
            return Err("captured projection dimensions or source identity differ".into());
        }
        let mut row = 0usize;
        for anchor in self.anchors {
            if anchor.raw_sha512 != self.logical_sha512 || anchor.k != k {
                return Err("checkpoint weight differs from sealed source".into());
            }
            let end = row
                .checked_add(anchor.rows)
                .filter(|n| *n <= rows)
                .ok_or("tile exceeds capture")?;
            // This tile is opened lazily after checking for existing receipts and
            // dropped before the next tile. No activation or successor is cached.
            let mut source = None;
            for position in positions {
                let context = PublicProjectionContext {
                    output_row_offset: u32::try_from(row)?,
                    ..position.context
                };
                let expected = &position.outputs[row..end];
                let dest = position
                    .receipt_directory
                    .join(receipt_name(context.source_slot, context.output_row_offset));
                let verify_existing =
                    || verify_saved_receipt(&dest, anchor, &context, position.input, expected);
                if dest.try_exists()? {
                    verify_existing()?;
                    counts.receipts_reused += 1;
                    continue;
                }
                if source.is_none() {
                    let salts = self.directory.join(format!("{row}.salts"));
                    let started = Instant::now();
                    source = Some(AuthenticatedTile::open(
                        backend,
                        context,
                        anchor,
                        &self.weights[row * k..end * k],
                        &salts,
                    )?);
                    counts.reconstruct += started.elapsed();
                    counts.base_source_builds += 1;
                    eprintln!(
                        "authenticated base source for slot {} row {row}",
                        context.source_slot
                    );
                }
                let (out, receipt) = source.as_ref().expect("authenticated above").prove_timed(
                    backend,
                    &context,
                    position.input,
                    &mut counts.tile_timings,
                )?;
                counts.receipts_generated += 1;
                if out != expected {
                    return Err("proved tile conflicts with capture".into());
                }
                let started = Instant::now();
                let published = publish_receipt(staging, &dest, &receipt, verify_existing)?;
                counts.publish += started.elapsed();
                if published {
                    counts.receipts_published += 1;
                } else {
                    counts.receipts_reused += 1;
                }
            }
            row = end;
        }
        if row != rows {
            return Err("registered tiles do not cover captured outputs".into());
        }
        Ok(())
    }
}

/// A worker killed during publication leaves only a private staging file. A
/// competing proof can have different salts, so authenticate the winning file.
pub(super) fn publish_receipt(
    staging: &Path,
    dest: &Path,
    bytes: &[u8],
    verify_existing: impl FnOnce() -> Result<()>,
) -> Result<bool> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    fs::create_dir_all(staging)?;
    let (temp, mut file) = loop {
        let serial = NEXT.fetch_add(1, Ordering::Relaxed);
        let temp = staging.join(format!("receipt-{}-{serial}", std::process::id()));
        match OpenOptions::new().create_new(true).write(true).open(&temp) {
            Ok(f) => break (temp, f),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let written = (|| -> Result<bool> {
        file.write_all(bytes)?;
        file.sync_all()?;
        match fs::hard_link(&temp, dest) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                verify_existing()?;
                Ok(false)
            }
            Err(e) => Err(e.into()),
        }
    })();
    drop(file);
    fs::remove_file(temp)?;
    written
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::pcs::LigeritoLevelSpec;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn two_positions_resume_and_authenticate_each_winning_receipt() {
        let backend = CpuReferenceGpuBackend;
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let run = std::env::temp_dir().join(format!("oboro-pair-{}-{stamp}", std::process::id()));
        let reg = run.join("registration");
        let staging = run.join(".receipt-staging");
        fs::create_dir_all(&reg).unwrap();
        fs::create_dir(&staging).unwrap();
        fs::write(staging.join("interrupted-worker"), b"incomplete").unwrap();
        let weights = [[0x3f80; 9], [0xbf80; 9]].concat();
        let digest = super::super::singleton_files::words_sha512(&weights);
        let level = |level, log_rows, log_cols| LigeritoLevelSpec {
            level,
            log_rows,
            log_cols,
            blowup_bits: 1,
            cap_depth: 2,
            q_queries: 1800,
        };
        let mut anchors = Vec::new();
        for (i, words) in weights.chunks_exact(9).enumerate() {
            let anchor = Bf16ProjectionAnchor {
                root: [0; 64],
                raw_sha512: digest,
                weight_grid: Bf16DigitGrid::from_descriptor(-7, 3).unwrap(),
                k: 3,
                rows: 3,
                low_output_bits: 1,
                levels: vec![level(0, 3, 3), level(1, 2, 1)],
                source_ids: vec![64 + i as u32 * 2, 65 + i as u32 * 2],
            };
            anchors.push(
                register_tile(
                    &backend,
                    words,
                    anchor,
                    &reg.join(format!("{}.salts", i * 3)),
                )
                .unwrap(),
            );
        }
        let slot = RegisteredSlot {
            directory: &reg,
            anchors: &anchors,
            weights: &weights,
            logical_sha512: digest,
        };
        let inputs = [[0x3f80; 3], [0x3f80, 0xbf80, 0x3f80]];
        let outputs = [
            [0x4040, 0x4040, 0x4040, 0xc040, 0xc040, 0xc040],
            [0x3f80, 0x3f80, 0x3f80, 0xbf80, 0xbf80, 0xbf80],
        ];
        let mut positions = [0, 1].map(|p| CapturedPosition {
            input: &inputs[p],
            outputs: &outputs[p],
            receipt_directory: run.join("public").join(p.to_string()).join("receipts"),
            context: PublicProjectionContext {
                registry_sha512: [1; 64],
                request_sha512: [p as u8; 64],
                source_slot: 7,
                output_row_offset: 0,
            },
        });
        for pos in &positions {
            fs::create_dir_all(&pos.receipt_directory).unwrap();
        }
        let issue = |positions: &[CapturedPosition<'_>]| {
            let mut counts = IssuanceCounts::default();
            let result = slot.prove(&backend, &staging, positions, &mut counts);
            (
                result,
                [
                    counts.base_source_builds,
                    counts.receipts_generated,
                    counts.receipts_published,
                    counts.receipts_reused,
                ],
            )
        };
        let (r, counts) = issue(&positions);
        r.unwrap();
        assert_eq!(counts, [2, 4, 4, 0]);
        let dest = positions[0].receipt_directory.join(receipt_name(7, 0));
        let other = positions[1].receipt_directory.join(receipt_name(7, 0));
        let original = fs::read(&dest).unwrap();
        // Skip a fully published pair only after checking both captures. A partial
        // retry uses fresh randomness for the missing position and keeps the other.
        let (r, counts) = issue(&positions);
        r.unwrap();
        assert_eq!(counts, [0, 0, 0, 4]);
        fs::remove_file(&other).unwrap();
        let (r, counts) = issue(&positions);
        r.unwrap();
        assert_eq!(counts, [1, 1, 1, 3]);
        assert_eq!(fs::read(&dest).unwrap(), original);
        // An overlapping worker generated a different valid receipt before losing
        // the hard-link race. Accept the first publisher's bytes only after replay.
        let ctx = &positions[0].context;
        let source = AuthenticatedTile::open(
            &backend,
            *ctx,
            &anchors[0],
            &weights[..9],
            &reg.join("0.salts"),
        )
        .unwrap();
        let (_, candidate) = source.prove(&backend, ctx, &inputs[0]).unwrap();
        assert_ne!(candidate, original);
        let verify = || verify_saved_receipt(&dest, &anchors[0], ctx, &inputs[0], &outputs[0][..3]);
        assert!(!publish_receipt(&staging, &dest, &candidate, verify).unwrap());
        assert_eq!(fs::read(&dest).unwrap(), original);
        fs::write(&dest, b"invalid").unwrap();
        assert!(publish_receipt(&staging, &dest, &candidate, verify).is_err());
        assert!(issue(&positions).0.is_err());
        fs::write(&dest, &original).unwrap();
        // A genuine receipt from the other position, or stale capture from the
        // checkpoint, cannot be reused even when the shape and weights agree.
        fs::copy(&dest, &other).unwrap();
        assert!(issue(&positions).0.is_err());
        fs::remove_file(&other).unwrap();
        positions[1].outputs = &outputs[0];
        let (r, counts) = issue(&positions);
        assert!(r.is_err());
        assert_eq!(counts, [1, 1, 0, 1]);
        assert!(!other.try_exists().unwrap());
        positions[1].outputs = &outputs[1];
        issue(&positions).0.unwrap();
        positions[1].outputs = &outputs[0];
        assert!(issue(&positions).0.is_err());
        assert!(RegisteredSlot {
            logical_sha512: [0; 64],
            ..slot
        }
        .prove(
            &backend,
            &staging,
            &positions,
            &mut IssuanceCounts::default()
        )
        .is_err());
        for pos in &positions {
            assert_eq!(fs::read_dir(&pos.receipt_directory).unwrap().count(), 2);
        }
        fs::remove_dir_all(run).unwrap();
    }
}
