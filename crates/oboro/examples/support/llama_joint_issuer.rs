//! Issue one OBPR v2 per registered layer-zero tile for all positions in a pinned OBBI.
use super::*;
use oboro::core::WireLimits;
use oboro::prover::native_projection::Bf16ResidentSource;
use oboro::public_bf16_model::{
    BlockInputs, ReplyRequest, MAX_BLOCK_INPUT_BYTES, MAX_REPLY_REQUEST_BYTES,
    REPLY_GROUP_POSITIONS,
};
use oboro::public_bf16_projection::{
    Bf16ProjectionAnchor, PublicProjectionContext, ReplyClaimsEncoding, ReplyCohort,
};
use singleton_files::receipt_name;
use singleton_issuer::{publish_receipt, IssuanceCounts, RegisteredSlot};
use std::time::{Duration, Instant};

/// One cohort's rows for a single projection slot, and where its receipts go.
struct JointCohort<'a> {
    receipts: &'a Path,
    context: PublicProjectionContext,
    activations: Vec<Vec<u16>>,
    outputs: Vec<Vec<u16>>,
}

impl RegisteredSlot<'_> {
    /// Issue every cohort's receipt for each registered tile of this slot. The
    /// registered source of a tile depends only on the weights and salts, so it
    /// is reconstructed at most once and opened for every cohort in turn.
    fn prove_joint(
        &self,
        gpu: &dyn GpuKernelBackend,
        staging: &Path,
        cohorts: &[JointCohort],
        counts: &mut IssuanceCounts,
    ) -> Result<()> {
        let limits = WireLimits::default();
        let (rows, k) = self.joint_shape(cohorts)?;
        let mut offset = 0usize;
        for anchor in self.anchors {
            let end = self.tile_end(anchor, offset, rows, k)?;
            let mut source = None;
            for cohort in cohorts {
                let activations = &cohort.activations;
                anchor.joint_receipt_prefix_bytes(activations)?;
                let context = PublicProjectionContext {
                    output_row_offset: u32::try_from(offset)?,
                    ..cohort.context
                };
                let dest = cohort
                    .receipts
                    .join(receipt_name(context.source_slot, context.output_row_offset));
                let expected: Vec<_> = cohort
                    .outputs
                    .iter()
                    .map(|r| r[offset..end].to_vec())
                    .collect();
                let verify_saved = || -> Result<()> {
                    let bytes = read_bounded(&dest, limits.max_obp_bytes)?;
                    if anchor.verify_joint_receipt(&context, activations, &bytes, &limits)?
                        != expected
                    {
                        return Err("existing joint receipt conflicts with capture".into());
                    }
                    Ok(())
                };
                if dest.try_exists()? {
                    verify_saved()?;
                    counts.receipts_reused += 1;
                    continue;
                }
                if source.is_none() {
                    let start = Instant::now();
                    source = Some(singleton_tiles::reconstruct(
                        gpu,
                        anchor,
                        &self.weights[offset * k..end * k],
                        &self.directory.join(format!("{offset}.salts")),
                    )?);
                    counts.reconstruct += start.elapsed();
                    counts.base_source_builds += 1;
                }
                let source = source.as_ref().expect("reconstructed above");
                let start = Instant::now();
                let diagonals = joint_contractions::check_cohort(
                    gpu,
                    anchor,
                    &source.packed,
                    activations,
                    &expected,
                )?;
                counts.tile_timings.contractions += start.elapsed();
                let start = Instant::now();
                let mut encoding = start;
                let frame = anchor.prove_joint_receipt(
                    &context,
                    activations,
                    &expected,
                    &diagonals,
                    gpu,
                    &source.packed,
                    &source.tree,
                    &source.columns,
                    singleton_tiles::successor_salts(anchor)?,
                    &limits,
                    || encoding = Instant::now(),
                )?;
                counts.tile_timings.openings += encoding.duration_since(start);
                counts.tile_timings.encoding += encoding.elapsed();
                counts.receipts_generated += 1;
                let start = Instant::now();
                if publish_receipt(staging, &dest, &frame, verify_saved)? {
                    counts.receipts_published += 1;
                } else {
                    counts.receipts_reused += 1;
                }
                counts.publish += start.elapsed();
            }
            offset = end;
        }
        if offset != rows {
            return Err("joint tile inventory does not cover captured outputs".into());
        }
        Ok(())
    }
}

/// Every cohort's statement for the tile that starts at `row_offset`.
fn reply_view<'a>(
    cohorts: &'a [JointCohort<'a>],
    row_offset: u32,
    outputs: &'a [Vec<Vec<u16>>],
    diagonals: &'a [Vec<Vec<i32>>],
) -> Vec<ReplyCohort<'a>> {
    cohorts
        .iter()
        .zip(outputs)
        .zip(diagonals)
        .map(|((c, outputs), diagonals)| ReplyCohort {
            context: PublicProjectionContext {
                output_row_offset: row_offset,
                ..c.context
            },
            activations: &c.activations,
            outputs,
            diagonals,
        })
        .collect()
}

impl RegisteredSlot<'_> {
    /// Output rows and input width shared by every cohort of this slot.
    fn joint_shape(&self, cohorts: &[JointCohort]) -> Result<(usize, usize)> {
        let first = cohorts.first().ok_or("missing joint cohort")?;
        let k = first
            .activations
            .first()
            .ok_or("missing joint activations")?
            .len();
        let rows = first.outputs.first().ok_or("missing joint outputs")?.len();
        if rows.checked_mul(k) != Some(self.weights.len())
            || cohorts.iter().any(|c| {
                c.activations.is_empty()
                    || c.activations.len() != c.outputs.len()
                    || c.activations.iter().any(|x| x.len() != k)
                    || c.outputs.iter().any(|r| r.len() != rows)
            })
        {
            return Err("joint capture has inconsistent dimensions".into());
        }
        Ok((rows, k))
    }

    fn tile_end(
        &self,
        anchor: &Bf16ProjectionAnchor,
        offset: usize,
        rows: usize,
        k: usize,
    ) -> Result<usize> {
        if anchor.k != k || anchor.raw_sha512 != self.logical_sha512 {
            return Err("checkpoint weight differs from sealed joint source".into());
        }
        Ok(offset
            .checked_add(anchor.rows)
            .filter(|n| *n <= rows)
            .ok_or("joint tile exceeds output extent")?)
    }

    /// The registered tiles of this slot as `(anchor, first row, end row)`.
    fn reply_tiles(
        &self,
        cohorts: &[JointCohort],
    ) -> Result<Vec<(&Bf16ProjectionAnchor, usize, usize)>> {
        let (rows, k) = self.joint_shape(cohorts)?;
        let mut tiles = Vec::with_capacity(self.anchors.len());
        let mut offset = 0usize;
        for anchor in self.anchors {
            let end = self.tile_end(anchor, offset, rows, k)?;
            tiles.push((anchor, offset, end));
            offset = end;
        }
        if offset != rows {
            return Err("joint tile inventory does not cover captured outputs".into());
        }
        Ok(tiles)
    }

    #[allow(clippy::too_many_arguments)]
    fn prove_reply_tile(
        &self,
        gpu: &dyn GpuKernelBackend,
        staging: &Path,
        cohorts: &[JointCohort],
        openings: &Path,
        anchor: &Bf16ProjectionAnchor,
        tile: std::ops::Range<usize>,
        counts: &mut IssuanceCounts,
    ) -> Result<()> {
        let limits = WireLimits::default();
        let (_, k) = self.joint_shape(cohorts)?;
        let (offset, end) = (tile.start, tile.end);
        let row_offset = u32::try_from(offset)?;
        let name = receipt_name(cohorts[0].context.source_slot, row_offset);
        let dest = openings.join(&name);
        let expected: Vec<Vec<Vec<u16>>> = cohorts
            .iter()
            .map(|c| c.outputs.iter().map(|r| r[offset..end].to_vec()).collect())
            .collect();
        let context = |c: &JointCohort| PublicProjectionContext {
            output_row_offset: row_offset,
            ..c.context
        };
        let verify_saved = || -> Result<()> {
            let mut diagonals = Vec::with_capacity(cohorts.len());
            for (c, expected) in cohorts.iter().zip(&expected) {
                let bytes = read_bounded(&c.receipts.join(&name), limits.max_obp_bytes)?;
                let (outputs, sums) =
                    anchor.read_cohort_claims(&context(c), &c.activations, &bytes, &limits)?;
                if outputs != *expected {
                    return Err("existing reply claims conflict with capture".into());
                }
                diagonals.push(sums);
            }
            let opening = read_bounded(&dest, limits.max_obp_bytes)?;
            let view = reply_view(cohorts, row_offset, &expected, &diagonals);
            Ok(anchor.verify_reply_opening(&view, &opening, &limits)?)
        };
        if dest.try_exists()? {
            verify_saved()?;
            counts.receipts_reused += 1;
            return Ok(());
        }
        let start = Instant::now();
        // The backend keeps the codeword. Only its leaf hashes come back here,
        // and later the columns this tile's opening names.
        let words = &self.weights[offset * k..end * k];
        let salts = singleton_tiles::tile_salts(
            anchor,
            words,
            &self.directory.join(format!("{offset}.salts")),
        )?;
        let source = Bf16ResidentSource::build(
            gpu,
            words,
            k,
            anchor.weight_grid,
            &anchor.levels[0],
            anchor.source_ids[0],
            salts,
        )?;
        if source.tree.root() != anchor.root {
            return Err("reconstructed BF16 source root differs from registry".into());
        }
        counts.reconstruct += start.elapsed();
        counts.base_source_builds += 1;
        let start = Instant::now();
        let pairs: Vec<_> = cohorts
            .iter()
            .zip(&expected)
            .map(|(c, expected)| (&c.activations[..], &expected[..]))
            .collect();
        let diagonals = joint_contractions::check_cohorts(gpu, anchor, &source.packed, &pairs)?;
        counts.tile_timings.contractions += start.elapsed();
        let start = Instant::now();
        let mut encoding_start = start;
        let encoding = match std::env::var("OBORO_PACKED_CLAIMS").as_deref() {
            Ok("1") => ReplyClaimsEncoding::Packed,
            Ok("0") | Err(std::env::VarError::NotPresent) => ReplyClaimsEncoding::Raw,
            _ => return Err("OBORO_PACKED_CLAIMS must be 0 or 1".into()),
        };
        let (frames, opening) = anchor.prove_reply_opening_with_encoding(
            &reply_view(cohorts, row_offset, &expected, &diagonals),
            gpu,
            &source.packed,
            &source.tree,
            &(&source, gpu),
            singleton_tiles::successor_salts(anchor)?,
            &limits,
            encoding,
            || encoding_start = Instant::now(),
        )?;
        counts.tile_timings.openings += encoding_start.duration_since(start);
        counts.tile_timings.encoding += encoding_start.elapsed();
        counts.receipts_generated += 1;
        let start = Instant::now();
        for (cohort, frame) in cohorts.iter().zip(&frames) {
            let path = cohort.receipts.join(&name);
            publish_receipt(staging, &path, frame, || {
                if read_bounded(&path, limits.max_obp_bytes)? != *frame {
                    return Err("existing reply claims conflict with capture".into());
                }
                Ok(())
            })?;
        }
        if publish_receipt(staging, &dest, &opening, verify_saved)? {
            counts.receipts_published += 1;
        } else {
            counts.receipts_reused += 1;
        }
        counts.publish += start.elapsed();
        Ok(())
    }
}

/// Issue one claims frame per cohort and a single opening for each registered
/// tile of every given slot. An opening is published last: where it exists, every
/// cohort's claims for that tile exist and verify with it. Tiles are independent,
/// and `workers` threads each take the next one not yet started, across slots.
fn prove_reply(
    slots: &[(RegisteredSlot, &[JointCohort])],
    gpu: &(dyn GpuKernelBackend + Sync),
    staging: &Path,
    openings: &Path,
    workers: usize,
    counts: &mut IssuanceCounts,
) -> Result<()> {
    let mut tiles = Vec::new();
    for (slot, cohorts) in slots {
        for (anchor, offset, end) in slot.reply_tiles(cohorts)? {
            tiles.push((slot, *cohorts, anchor, offset..end));
        }
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let work = || {
        let mut counts = IssuanceCounts::default();
        while let Some((slot, cohorts, anchor, tile)) =
            tiles.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
        {
            slot.prove_reply_tile(
                gpu,
                staging,
                cohorts,
                openings,
                anchor,
                tile.clone(),
                &mut counts,
            )
            .map_err(|e| e.to_string())?;
        }
        Ok::<_, String>(counts)
    };
    let parts = std::thread::scope(|scope| {
        let spawned: Vec<_> = (1..workers.min(tiles.len()))
            .map(|_| scope.spawn(work))
            .collect();
        let mut parts = vec![work()];
        parts.extend(spawned.into_iter().map(|w| w.join().expect("tile worker")));
        parts
    });
    for part in parts {
        let part = part?;
        counts.reconstruct += part.reconstruct;
        counts.publish += part.publish;
        counts.tile_timings.contractions += part.tile_timings.contractions;
        counts.tile_timings.openings += part.tile_timings.openings;
        counts.tile_timings.encoding += part.tile_timings.encoding;
        counts.base_source_builds += part.base_source_builds;
        counts.receipts_generated += part.receipts_generated;
        counts.receipts_published += part.receipts_published;
        counts.receipts_reused += part.receipts_reused;
    }
    Ok(())
}

/// Byte offset of one slot's input/output pair inside a position of the
/// single-file capture written by scripts/llama31-l1-numeric.py.
fn stream_offset(slot: usize) -> Result<u64> {
    let mut offset = 0;
    for s in 0..slot {
        let (rows, k) = projection_shape(projection_role(s)?)?;
        offset += 2 * (rows + k) as u64;
    }
    Ok(offset)
}

pub(super) fn load_stream(
    file: &mut File,
    position: usize,
    slot: usize,
) -> Result<(Vec<u16>, Vec<u16>)> {
    use std::io::{Read, Seek, SeekFrom};
    let (rows, k) = projection_shape(projection_role(slot)?)?;
    let stride = stream_offset(PROJECTION_COUNT)?;
    file.seek(SeekFrom::Start(
        position as u64 * stride + stream_offset(slot)?,
    ))?;
    let mut data = vec![0; 2 * (rows + k)];
    file.read_exact(&mut data)?;
    Ok((words(&data[..2 * k]), words(&data[2 * k..])))
}

pub(super) fn run(args: &[String], stage: &str) -> Result<()> {
    let [run, private, captures, registry_pin, rest @ ..] = args else {
        return Err("expected RUN REGISTRATION CAPTURES REGISTRY_PIN and request arguments".into());
    };
    // `generation` takes the requested reply length here. `reply-group` takes one
    // group index G with its package in RUN/public, or a half-open range G0:G1
    // with one package per group in RUN/GG/public. `reply` takes every group, in
    // RUN/GG/public, and opens each tile once for all of them in RUN/openings.
    let whole = stage == "reply";
    let (count, rest) = if stage == "block-joint" || whole {
        (None, rest)
    } else {
        let (count, rest) = rest.split_first().ok_or("missing reply length or group")?;
        (Some(count.as_str()), rest)
    };
    let [input_pin, s0, s1, shards @ ..] = rest else {
        return Err("expected INPUT_PIN SLOT_FIRST SLOT_END SHARDS...".into());
    };
    let run = Path::new(run);
    let staging = run.join(".receipt-staging");
    let groups = match count.filter(|_| stage == "reply-group") {
        Some(text) => Some(match text.split_once(':') {
            Some((a, b)) => (a.parse::<usize>()?..b.parse::<usize>()?, true),
            None => (text.parse::<usize>()?..text.parse::<usize>()? + 1, false),
        }),
        None if whole => Some((0..usize::MAX, true)),
        None => None,
    };
    let public_of = |group: usize| match &groups {
        Some((_, true)) => run.join(format!("{group:02}")).join("public"),
        _ => run.join("public"),
    };
    let first_group = groups.as_ref().map_or(0, |g| g.0.start);
    let public = public_of(first_group);
    let registry = ModelRegistry::decode(
        &read_bounded(&public.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(registry_pin)?,
    )?;
    enum Cohort {
        Block(BlockInputs),
        Generation(oboro::public_bf16_model::GenerationRequest),
        Reply(ReplyRequest),
    }
    // Each target is one cohort: its public directory, group, first position and length.
    let mut targets = vec![(public.clone(), 0, 0, 0)];
    let (request, last_slot, kind) = match (&groups, count) {
        (Some((range, _)), _) => {
            let r = ReplyRequest::decode(
                &read_bounded(&public.join("request.bin"), MAX_REPLY_REQUEST_BYTES)?,
                sha512_pin::parse_digest(input_pin)?,
            )?;
            let range = if whole {
                registry.reply_wide_interactive_bits(&r)?;
                0..r.groups()
            } else {
                registry.reply_interactive_bits(&r)?;
                range.clone()
            };
            if range.is_empty() || range.end > r.groups() {
                return Err("reply group outside the request".into());
            }
            targets = range
                .map(|g| {
                    let first = g * REPLY_GROUP_POSITIONS;
                    let n = REPLY_GROUP_POSITIONS.min(r.inputs().len() - first);
                    (public_of(g), g, first, n)
                })
                .collect();
            let kind = if whole {
                "llama31_public_reply_issuance"
            } else {
                "llama31_public_reply_group_issuance"
            };
            (Cohort::Reply(r), PROJECTION_COUNT, kind)
        }
        (None, Some(count)) => {
            let r =
                super::generation::request(&public.join("request.bin"), count.parse()?, input_pin)?;
            targets[0].3 = r.inputs().len();
            registry.generation_interactive_bits(targets[0].3)?;
            (
                Cohort::Generation(r),
                PROJECTION_COUNT,
                "llama31_public_joint_generation_issuance",
            )
        }
        (None, None) => {
            let r = BlockInputs::decode(
                &read_bounded(&public.join("input.bin"), MAX_BLOCK_INPUT_BYTES)?,
                sha512_pin::parse_digest(input_pin)?,
            )?;
            targets[0].3 = r.tokens().len();
            registry.first_block_joint_interactive_bits(targets[0].3)?;
            (Cohort::Block(r), 7, "llama31_public_joint_block_issuance")
        }
    };
    // A linked reply reads every position from one capture file.
    let mut stream = match &request {
        Cohort::Reply(..) => Some(File::open(captures)?),
        _ => None,
    };
    let slots = s0.parse::<usize>()?..s1.parse::<usize>()?;
    if slots.is_empty() || slots.end > last_slot {
        return Err("joint worker slot outside the request's graph".into());
    }
    for (public, ..) in &targets {
        fs::create_dir_all(public.join("receipts"))?;
        fs::create_dir_all(public.join("activations"))?;
    }
    let receipt_dirs: Vec<_> = targets.iter().map(|t| t.0.join("receipts")).collect();
    let openings = run.join("openings");
    if whole {
        fs::create_dir_all(&openings)?;
    }
    // A whole reply may open several tiles at once.
    let workers = match std::env::var("OBORO_TILE_WORKERS") {
        Ok(text) => text.parse()?,
        Err(_) => 1,
    };
    let gpu = CudaKernelBackend::open(0)?;
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let mut counts = IssuanceCounts::default();
    let mut source_read = Duration::ZERO;
    let mut capture_read = Duration::ZERO;
    let started = Instant::now();
    let publish_activations = |slot: usize, cohorts: &[JointCohort]| -> Result<()> {
        for ((public, ..), cohort) in targets.iter().zip(cohorts) {
            let path = public.join("activations").join(format!("{slot:03}.bf16"));
            let bytes: Vec<_> = cohort
                .activations
                .iter()
                .flatten()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            publish_receipt(&staging, &path, &bytes, || {
                if read_exact_file(&path, bytes.len())? != bytes {
                    return Err("existing public activation conflicts with the capture".into());
                }
                Ok(())
            })?;
        }
        Ok(())
    };
    // A whole reply holds every slot of this worker and opens their tiles from one queue.
    let mut held = Vec::new();
    for slot in slots.clone() {
        let role = projection_role(slot)?;
        let (rows, k) = projection_shape(role)?;
        let t = Instant::now();
        let (weights, logical_sha512) = cp.read_bf16_words(&projection_name(role), rows * k)?;
        source_read += t.elapsed();
        let t = Instant::now();
        let mut cohorts = Vec::with_capacity(targets.len());
        for ((_, group, first, n), receipts) in targets.iter().zip(&receipt_dirs) {
            let (activations, outputs) = (0..*n)
                .map(|p| match &mut stream {
                    Some(file) => load_stream(file, first + p, slot),
                    None => load_capture(&Path::new(captures).join(p.to_string()), slot, rows, k),
                })
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .unzip();
            cohorts.push(JointCohort {
                receipts,
                context: match &request {
                    Cohort::Block(r) => r.joint_context(&registry, slot as u32, 0)?,
                    Cohort::Generation(r) => registry.generation_context(r, slot as u32, 0)?,
                    Cohort::Reply(r) => registry.reply_group_context(r, *group, slot as u32, 0)?,
                },
                activations,
                outputs,
            });
        }
        capture_read += t.elapsed();
        let directory = Path::new(private).join(format!("{slot:03}"));
        if whole {
            held.push((slot, directory, weights, logical_sha512, cohorts));
            continue;
        }
        let registered = RegisteredSlot {
            directory: &directory,
            anchors: registry.tiles(role)?,
            weights: &weights,
            logical_sha512,
        };
        registered.prove_joint(&gpu, &staging, &cohorts, &mut counts)?;
        let t = Instant::now();
        publish_activations(slot, &cohorts)?;
        counts.publish += t.elapsed();
    }
    if whole {
        let registered = held
            .iter()
            .map(|(slot, directory, weights, logical_sha512, cohorts)| {
                let slot = RegisteredSlot {
                    directory,
                    anchors: registry.tiles(projection_role(*slot)?)?,
                    weights,
                    logical_sha512: *logical_sha512,
                };
                Ok((slot, &cohorts[..]))
            })
            .collect::<Result<Vec<_>>>()?;
        prove_reply(&registered, &gpu, &staging, &openings, workers, &mut counts)?;
        let t = Instant::now();
        for (slot, .., cohorts) in &held {
            publish_activations(*slot, cohorts)?;
        }
        counts.publish += t.elapsed();
    }
    let (first_position, end) = (targets[0].2, targets.last().map_or(0, |t| t.2 + t.3));
    println!(
        r#"{{"schema_version":1,"kind":"{kind}","cohorts":{},"positions":{},"position_range":[{first_position},{end}],"slot_range":[{},{}],"base_source_builds":{},"receipts_generated":{},"receipts_published":{},"receipts_reused":{},"worker_us":{},"weight_read_us":{},"capture_read_us":{},"base_reconstruction_us":{},"contractions_us":{},"openings_us":{},"encoding_us":{},"publication_us":{},"opening_parts_us":{{{}}}}}"#,
        targets.len(),
        end - first_position,
        slots.start,
        slots.end,
        counts.base_source_builds,
        counts.receipts_generated,
        counts.receipts_published,
        counts.receipts_reused,
        started.elapsed().as_micros(),
        source_read.as_micros(),
        capture_read.as_micros(),
        counts.reconstruct.as_micros(),
        counts.tile_timings.contractions.as_micros(),
        counts.tile_timings.openings.as_micros(),
        counts.tile_timings.encoding.as_micros(),
        counts.publish.as_micros(),
        oboro::public_bf16_projection::profile::snapshot_us()
            .map(|(name, us)| format!(r#""{name}":{us}"#))
            .join(","),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::Bf16ProjectionContractions;
    use oboro::pcs::LigeritoLevelSpec;
    use oboro::public_bf16_projection::Bf16ProjectionAnchor;

    #[test]
    fn stream_capture_layout_matches_the_numerical_generator() {
        // scripts/llama31_l1_capture.py: 5,507,584 bytes per position, head last.
        assert_eq!(stream_offset(PROJECTION_COUNT).unwrap(), 5_507_584);
        assert_eq!(stream_offset(1).unwrap(), 2 * (4096 + 4096));
        assert_eq!(
            stream_offset(224).unwrap(),
            5_507_584 - 2 * (4096 + 128_256)
        );
        let path = std::env::temp_dir().join(format!("oboro-stream-{}", std::process::id()));
        let mut bytes = vec![0u8; 2 * 5_507_584];
        let at = 5_507_584 + stream_offset(2).unwrap() as usize;
        bytes[at..at + 2].copy_from_slice(&7u16.to_le_bytes());
        bytes[at + 2 * 4096..at + 2 * 4096 + 2].copy_from_slice(&9u16.to_le_bytes());
        fs::write(&path, bytes).unwrap();
        let (x, y) = load_stream(&mut File::open(&path).unwrap(), 1, 2).unwrap();
        assert_eq!((x.len(), y.len(), x[0], y[0]), (4096, 1024, 7, 9));
        assert!(load_stream(&mut File::open(&path).unwrap(), 2, 0).is_err());
        fs::remove_file(path).unwrap();
    }

    #[test]
    fn published_joint_frame_replays_on_retry_before_any_reconstruction() {
        let gpu = CpuReferenceGpuBackend;
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("oboro-joint-{}-{stamp}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let level = |level, log_rows, log_cols| LigeritoLevelSpec {
            level,
            log_rows,
            log_cols,
            blowup_bits: 1,
            cap_depth: 2,
            q_queries: 1800,
        };
        let w = [0x3f80, 0x4300, 0x4040, 0x4080, 0xbf80, 0x4000, 0xc300, 0];
        let raw_sha512 = words_sha512(&w);
        let anchor = Bf16ProjectionAnchor {
            root: [0; 64],
            raw_sha512,
            weight_grid: Bf16DigitGrid::from_words(&w).unwrap(),
            rows: 2,
            k: 4,
            low_output_bits: 1,
            levels: vec![level(0, 1, 3), level(1, 1, 2)],
            source_ids: vec![19, 20],
        };
        let a = singleton_tiles::register_tile(&gpu, &w, anchor, &dir.join("0.salts")).unwrap();
        let anchors = [a];
        let slot = RegisteredSlot {
            directory: &dir,
            anchors: &anchors,
            weights: &w,
            logical_sha512: raw_sha512,
        };
        let ctx = PublicProjectionContext {
            registry_sha512: [5; 64],
            request_sha512: [7; 64],
            source_slot: 2,
            output_row_offset: 0,
        };
        let x = vec![
            vec![0x3f80, 0x3f80, 0, 0x3f80],
            vec![0x4300, 0, 0x3f00, 0xbf80],
        ];
        let expected: Vec<_> = x
            .iter()
            .map(|x| {
                Bf16ProjectionContractions::from_operands(&w, x)
                    .unwrap()
                    .output_bits
            })
            .collect();
        let staging = dir.join("staging");
        let mut counts = IssuanceCounts::default();
        let cohort = |receipts, context, outputs: &Vec<Vec<u16>>| JointCohort {
            receipts,
            context,
            activations: x.clone(),
            outputs: outputs.clone(),
        };
        let one = [cohort(&dir, ctx, &expected)];
        slot.prove_joint(&gpu, &staging, &one, &mut counts).unwrap();
        assert_eq!(
            (counts.base_source_builds, counts.receipts_published),
            (1, 1)
        );
        fs::rename(dir.join("0.salts"), dir.join("offline-base")).unwrap();
        slot.prove_joint(&gpu, &staging, &one, &mut counts).unwrap();
        assert_eq!((counts.base_source_builds, counts.receipts_reused), (1, 1));
        let other_ctx = PublicProjectionContext {
            request_sha512: [8; 64],
            ..ctx
        };
        let other = [cohort(&dir, other_ctx, &expected)];
        assert!(slot
            .prove_joint(&gpu, &staging, &other, &mut counts)
            .is_err());
        let mut wrong = expected.clone();
        wrong[1][0] ^= 1;
        let bad = [cohort(&dir, ctx, &wrong)];
        assert!(slot.prove_joint(&gpu, &staging, &bad, &mut counts).is_err());

        // Two cohorts with their own contexts share one reconstruction of the tile,
        // and each published receipt verifies only in its own directory and context.
        fs::rename(dir.join("offline-base"), dir.join("0.salts")).unwrap();
        let (a, b) = (dir.join("a"), dir.join("b"));
        fs::create_dir(&a).unwrap();
        fs::create_dir(&b).unwrap();
        let both = [cohort(&a, ctx, &expected), cohort(&b, other_ctx, &expected)];
        let mut counts = IssuanceCounts::default();
        slot.prove_joint(&gpu, &staging, &both, &mut counts)
            .unwrap();
        assert_eq!(
            (counts.base_source_builds, counts.receipts_published),
            (1, 2)
        );
        fs::rename(dir.join("0.salts"), dir.join("offline-base")).unwrap();
        slot.prove_joint(&gpu, &staging, &both, &mut counts)
            .unwrap();
        assert_eq!((counts.base_source_builds, counts.receipts_reused), (1, 2));
        let crossed = [cohort(&a, other_ctx, &expected)];
        assert!(slot
            .prove_joint(&gpu, &staging, &crossed, &mut counts)
            .is_err());

        // A whole reply: one claims frame per cohort and one opening for the tile.
        fs::rename(dir.join("offline-base"), dir.join("0.salts")).unwrap();
        let (c, d, openings) = (dir.join("c"), dir.join("d"), dir.join("openings"));
        for folder in [&c, &d, &openings] {
            fs::create_dir(folder).unwrap();
        }
        let reply = [cohort(&c, ctx, &expected), cohort(&d, other_ctx, &expected)];
        let mut counts = IssuanceCounts::default();
        let open = |cohorts: &[JointCohort], workers, counts: &mut IssuanceCounts| {
            prove_reply(
                &[(slot, cohorts)],
                &gpu,
                &staging,
                &openings,
                workers,
                counts,
            )
        };
        open(&reply, 2, &mut counts).unwrap();
        assert_eq!(
            (counts.base_source_builds, counts.receipts_published),
            (1, 1)
        );
        let name = receipt_name(2, 0);
        let frame = |folder: &Path| fs::read(folder.join(&name)).unwrap();
        assert_eq!(&frame(&c)[..4], b"OBPC");
        assert_eq!(&frame(&openings)[..4], b"OBPO");
        assert_ne!(frame(&c), frame(&d));
        // A retry replays the saved frames without the registered source.
        fs::rename(dir.join("0.salts"), dir.join("offline-base")).unwrap();
        open(&reply, 2, &mut counts).unwrap();
        assert_eq!((counts.base_source_builds, counts.receipts_reused), (1, 1));
        // The opening covers both cohorts in order and the captured outputs only.
        let reordered = [cohort(&d, other_ctx, &expected), cohort(&c, ctx, &expected)];
        let short = [cohort(&c, ctx, &expected)];
        let changed = [cohort(&c, ctx, &expected), cohort(&d, other_ctx, &wrong)];
        for other in [&reordered[..], &short, &changed] {
            assert!(open(other, 1, &mut counts).is_err());
        }
        fs::remove_dir_all(dir).unwrap();
    }
}
