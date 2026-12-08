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

    /// Open one tile for every cohort of the session. Each cohort's claims frame
    /// goes to that cohort's archive and the opening to the openings archive.
    fn prove_reply_tile(
        &self,
        gpu: &dyn GpuKernelBackend,
        cohorts: &[JointCohort],
        session: &Session,
        anchor: &Bf16ProjectionAnchor,
        tile: std::ops::Range<usize>,
        counts: &mut IssuanceCounts,
    ) -> Result<()> {
        let limits = WireLimits::default();
        let (_, k) = self.joint_shape(cohorts)?;
        let (offset, end) = (tile.start, tile.end);
        let row_offset = u32::try_from(offset)?;
        let name = receipt_name(cohorts[0].context.source_slot, row_offset);
        let expected: Vec<Vec<Vec<u16>>> = cohorts
            .iter()
            .map(|c| c.outputs.iter().map(|r| r[offset..end].to_vec()).collect())
            .collect();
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
            session.replies,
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
        for (part, frame) in session.parts.iter().zip(&frames) {
            append_member(part, &name, frame)?;
        }
        append_member(&session.openings, &name, &opening)?;
        counts.receipts_published += 1;
        counts.publish += start.elapsed();
        Ok(())
    }
}

/// The archives a session's workers append to, and how many replies it holds.
struct Session {
    /// One archive per cohort, in cohort order: every group of every reply.
    parts: Vec<File>,
    openings: File,
    replies: usize,
}

/// The header Python's `tarfile.TarInfo(name).tobuf(USTAR_FORMAT)` gives a
/// regular member of this size: mode 0644, owner 0, time 0.
fn ustar_header(name: &str, size: usize) -> Result<[u8; 512]> {
    if name.is_empty() || name.len() > 99 || !name.is_ascii() || size > 32 << 20 {
        return Err("invalid archive member name or size".into());
    }
    let mut header = [0u8; 512];
    header[..name.len()].copy_from_slice(name.as_bytes());
    header[100..108].copy_from_slice(b"0000644\0");
    header[108..116].copy_from_slice(b"0000000\0");
    header[116..124].copy_from_slice(b"0000000\0");
    header[124..136].copy_from_slice(format!("{size:011o}\0").as_bytes());
    header[136..148].copy_from_slice(b"00000000000\0");
    header[148..156].copy_from_slice(b"        ");
    header[156] = b'0';
    header[257..265].copy_from_slice(b"ustar\x0000");
    let sum: u32 = header.iter().map(|&b| u32::from(b)).sum();
    header[148..155].copy_from_slice(format!("{sum:06o}\0").as_bytes());
    Ok(header)
}

/// Append one member with a single write. Workers in other processes append to
/// the same archive, and an append-mode write lands whole at the end of the file.
fn append_member(mut part: &File, name: &str, bytes: &[u8]) -> Result<()> {
    use std::io::IoSlice;
    let header = ustar_header(name, bytes.len())?;
    let padding = &[0u8; 512][..bytes.len().next_multiple_of(512) - bytes.len()];
    let slices = [
        IoSlice::new(&header),
        IoSlice::new(bytes),
        IoSlice::new(padding),
    ];
    // A short write leaves a torn member that no later append can repair.
    if part.write_vectored(&slices)? != 512 + bytes.len() + padding.len() {
        return Err("short archive append".into());
    }
    Ok(())
}

/// Issue one claims frame per cohort and a single opening for each registered
/// tile of every given slot. Tiles are independent, and `workers` threads each
/// take the next one not yet started, across slots.
fn prove_reply(
    slots: &[(RegisteredSlot, &[JointCohort])],
    gpu: &(dyn GpuKernelBackend + Sync),
    session: &Session,
    workers: usize,
    counts: &mut IssuanceCounts,
) -> Result<()> {
    let mut tiles = Vec::new();
    for (slot, cohorts) in slots {
        if cohorts.len() != session.parts.len() {
            return Err("expected one archive per cohort".into());
        }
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
            slot.prove_reply_tile(gpu, cohorts, session, anchor, tile.clone(), &mut counts)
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
    // with one package per group in RUN/GG/public.
    let (count, rest) = if stage == "block-joint" {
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
            registry.reply_interactive_bits(&r)?;
            if range.is_empty() || range.end > r.groups() {
                return Err("reply group outside the request".into());
            }
            targets = range
                .clone()
                .map(|g| {
                    let first = g * REPLY_GROUP_POSITIONS;
                    let n = REPLY_GROUP_POSITIONS.min(r.inputs().len() - first);
                    (public_of(g), g, first, n)
                })
                .collect();
            (
                Cohort::Reply(r),
                PROJECTION_COUNT,
                "llama31_public_reply_group_issuance",
            )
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
    let gpu = CudaKernelBackend::open(0)?;
    let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
    let mut counts = IssuanceCounts::default();
    let mut source_read = Duration::ZERO;
    let mut capture_read = Duration::ZERO;
    let started = Instant::now();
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
        let registered = RegisteredSlot {
            directory: &directory,
            anchors: registry.tiles(role)?,
            weights: &weights,
            logical_sha512,
        };
        registered.prove_joint(&gpu, &staging, &cohorts, &mut counts)?;
        let t = Instant::now();
        for ((public, ..), cohort) in targets.iter().zip(&cohorts) {
            let path = public.join("activations").join(format!("{slot:03}.bf16"));
            let bytes = activation_bytes(cohort);
            publish_receipt(&staging, &path, &bytes, || {
                if read_exact_file(&path, bytes.len())? != bytes {
                    return Err("existing public activation conflicts with the capture".into());
                }
                Ok(())
            })?;
        }
        counts.publish += t.elapsed();
    }
    let (first_position, end) = (targets[0].2, targets.last().map_or(0, |t| t.2 + t.3));
    report(
        kind,
        (targets.len(), first_position..end),
        &slots,
        &counts,
        [started.elapsed(), source_read, capture_read],
    );
    Ok(())
}

fn activation_bytes(cohort: &JointCohort) -> Vec<u8> {
    let rows = cohort.activations.iter().flatten();
    rows.flat_map(|w| w.to_le_bytes()).collect()
}

/// One JSON line: what a worker issued and where its time went.
fn report(
    kind: &str,
    (cohorts, positions): (usize, std::ops::Range<usize>),
    slots: &std::ops::Range<usize>,
    counts: &IssuanceCounts,
    [worker, weight_read, capture_read]: [Duration; 3],
) {
    println!(
        r#"{{"schema_version":1,"kind":"{kind}","cohorts":{cohorts},"positions":{},"position_range":[{},{}],"slot_range":[{},{}],"base_source_builds":{},"receipts_generated":{},"receipts_published":{},"receipts_reused":{},"worker_us":{},"weight_read_us":{},"capture_read_us":{},"base_reconstruction_us":{},"contractions_us":{},"openings_us":{},"encoding_us":{},"publication_us":{},"opening_parts_us":{{{}}}}}"#,
        positions.len(),
        positions.start,
        positions.end,
        slots.start,
        slots.end,
        counts.base_source_builds,
        counts.receipts_generated,
        counts.receipts_published,
        counts.receipts_reused,
        worker.as_micros(),
        weight_read.as_micros(),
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
}

/// `reply RUN REGISTRATION CAPTURES REGISTRY_PIN REQUEST_PINS SLOT_FIRST SLOT_END SHARDS...`
///
/// Issue the given slots for every reply of a session and open each of their
/// tiles once for all of them. CAPTURES and REQUEST_PINS name one capture file
/// and one request pin per reply, comma-separated, in session order. RUN holds
/// `registry.bin`, each reply's `BB/request.bin` and the archives this worker
/// appends to: `BB/group-GG.tar` for every group of reply `BB`, and
/// `openings.tar`. The caller creates them, with the embedding members, and
/// writes their trailers once every worker has finished.
pub(super) fn run_session(args: &[String]) -> Result<()> {
    let [run, private, captures, registry_pin, pins, s0, s1, shards @ ..] = args else {
        return Err(
            "expected RUN REGISTRATION CAPTURES REGISTRY_PIN REQUEST_PINS SLOT_FIRST SLOT_END SHARDS..."
                .into(),
        );
    };
    let run = Path::new(run);
    let registry = ModelRegistry::decode(
        &read_bounded(&run.join("registry.bin"), MAX_REGISTRY_BYTES)?,
        sha512_pin::parse_digest(registry_pin)?,
    )?;
    let captures: Vec<_> = captures.split(',').collect();
    let pins: Vec<_> = pins.split(',').collect();
    if captures.len() != pins.len() {
        return Err("expected one capture and one request pin per reply".into());
    }
    let append = |path: PathBuf| fs::OpenOptions::new().append(true).open(path);
    let mut requests = Vec::with_capacity(pins.len());
    // Each target is one cohort: its reply, group, first position and length.
    let mut targets = Vec::new();
    let mut parts = Vec::new();
    for (b, pin) in pins.iter().enumerate() {
        let directory = run.join(format!("{b:02}"));
        let r = ReplyRequest::decode(
            &read_bounded(&directory.join("request.bin"), MAX_REPLY_REQUEST_BYTES)?,
            sha512_pin::parse_digest(pin)?,
        )?;
        for g in 0..r.groups() {
            let first = g * REPLY_GROUP_POSITIONS;
            let n = REPLY_GROUP_POSITIONS.min(r.inputs().len() - first);
            targets.push((b, g, first, n));
            parts.push(append(directory.join(format!("group-{g:02}.tar")))?);
        }
        requests.push(r);
    }
    registry.session_interactive_bits(&requests.iter().collect::<Vec<_>>())?;
    let session = Session {
        parts,
        openings: append(run.join("openings.tar"))?,
        replies: requests.len(),
    };
    let mut streams = captures
        .iter()
        .map(File::open)
        .collect::<std::io::Result<Vec<_>>>()?;
    let slots = s0.parse::<usize>()?..s1.parse::<usize>()?;
    if slots.is_empty() || slots.end > PROJECTION_COUNT {
        return Err("joint worker slot outside the request's graph".into());
    }
    // Several tiles may be open at once.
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
    // Hold every slot of this worker and open their tiles from one queue.
    let mut held = Vec::new();
    for slot in slots.clone() {
        let role = projection_role(slot)?;
        let (rows, k) = projection_shape(role)?;
        let t = Instant::now();
        let (weights, logical_sha512) = cp.read_bf16_words(&projection_name(role), rows * k)?;
        source_read += t.elapsed();
        let t = Instant::now();
        let mut cohorts = Vec::with_capacity(targets.len());
        for &(b, g, first, n) in &targets {
            let (activations, outputs) = (0..n)
                .map(|p| load_stream(&mut streams[b], first + p, slot))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .unzip();
            cohorts.push(JointCohort {
                receipts: run,
                context: registry.reply_group_context(&requests[b], g, slot as u32, 0)?,
                activations,
                outputs,
            });
        }
        capture_read += t.elapsed();
        let directory = Path::new(private).join(format!("{slot:03}"));
        held.push((slot, directory, weights, logical_sha512, cohorts));
    }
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
    prove_reply(&registered, &gpu, &session, workers, &mut counts)?;
    let t = Instant::now();
    for (slot, .., cohorts) in &held {
        for (part, cohort) in session.parts.iter().zip(cohorts) {
            append_member(part, &format!("{slot:03}.bf16"), &activation_bytes(cohort))?;
        }
    }
    counts.publish += t.elapsed();
    report(
        "llama31_public_reply_issuance",
        (targets.len(), 0..targets.iter().map(|t| t.3).sum()),
        &slots,
        &counts,
        [started.elapsed(), source_read, capture_read],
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
    fn archive_member_headers_match_python_tarfile() {
        // tarfile.TarInfo("003-000512.obpr") of size 33,554,431, tobuf(USTAR_FORMAT),
        // with the non-device fields CPython has written since 3.9.
        let header = ustar_header("003-000512.obpr", (32 << 20) - 1).unwrap();
        assert_eq!(&header[..16], b"003-000512.obpr\0");
        assert_eq!(
            &header[100..157],
            b"0000644\x000000000\x000000000\x0000177777777\x0000000000000\x00007737\x00 0"
        );
        assert_eq!(
            oboro::core::sha512(&header)[..16],
            [
                0xa4, 0x88, 0x73, 0xaf, 0x9a, 0x69, 0x41, 0xd8, 0x3d, 0x7f, 0x49, 0x0b, 0xe0, 0xaf,
                0x9c, 0x13
            ]
        );
        for (name, size) in [("", 1), ("é", 1), ("a", (32 << 20) + 1)] {
            assert!(ustar_header(name, size).is_err());
        }
        assert!(ustar_header(&"a".repeat(100), 1).is_err());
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

        // A session of two replies with one cohort each: a claims member in each
        // cohort's archive and one opening of the tile for both.
        fs::rename(dir.join("offline-base"), dir.join("0.salts")).unwrap();
        let archive = |name: &str| {
            File::create(dir.join(name)).unwrap();
            let mut options = fs::OpenOptions::new();
            options.append(true).open(dir.join(name)).unwrap()
        };
        let session = Session {
            parts: vec![archive("c.tar"), archive("d.tar")],
            openings: archive("openings.tar"),
            replies: 2,
        };
        let reply = [
            cohort(&dir, ctx, &expected),
            cohort(&dir, other_ctx, &expected),
        ];
        let mut counts = IssuanceCounts::default();
        prove_reply(&[(slot, &reply[..])], &gpu, &session, 2, &mut counts).unwrap();
        assert_eq!(
            (counts.base_source_builds, counts.receipts_published),
            (1, 1)
        );
        append_member(&session.parts[0], "002.bf16", &activation_bytes(&reply[0])).unwrap();
        // Every member is whole: canonical header, payload, zeros to the next block.
        let members = |file: &str| {
            let bytes = fs::read(dir.join(file)).unwrap();
            let mut out = Vec::new();
            let mut at = 0;
            while at < bytes.len() {
                let name = bytes[at..at + 100].split(|&b| b == 0).next().unwrap();
                let name = String::from_utf8(name.to_vec()).unwrap();
                let size = std::str::from_utf8(&bytes[at + 124..at + 135]).unwrap();
                let size = usize::from_str_radix(size, 8).unwrap();
                assert_eq!(bytes[at..at + 512], ustar_header(&name, size).unwrap());
                let end = at + 512 + size;
                at = end.next_multiple_of(512);
                assert!(bytes[end..at].iter().all(|&b| b == 0));
                out.push((name, bytes[end - size..end].to_vec()));
            }
            out
        };
        let name = receipt_name(2, 0);
        let (c, d, o) = (members("c.tar"), members("d.tar"), members("openings.tar"));
        assert_eq!(
            (c[0].0.as_str(), c[1].0.as_str()),
            (name.as_str(), "002.bf16")
        );
        assert_eq!((c.len(), d.len(), o.len()), (2, 1, 1));
        assert_eq!(
            (&c[0].1[..4], &o[0].1[..5]),
            (&b"OBPC"[..], &b"OBPO\x02"[..])
        );
        assert_eq!(c[1].1, activation_bytes(&reply[0]));
        assert_ne!(c[0].1, d[0].1);
        // The opening covers both replies' claims, in session order.
        let limits = WireLimits::default();
        let read = |context, frame: &[u8]| {
            anchors[0]
                .read_cohort_claims(&context, &x, frame, &limits)
                .unwrap()
        };
        let claims = [
            (ctx, read(ctx, &c[0].1)),
            (other_ctx, read(other_ctx, &d[0].1)),
        ];
        let verify = |order: [usize; 2], replies| {
            let view = order.map(|i| ReplyCohort {
                context: claims[i].0,
                activations: &x,
                outputs: &claims[i].1 .0,
                diagonals: &claims[i].1 .1,
            });
            anchors[0].verify_session_opening(&view, replies, &o[0].1, &limits)
        };
        verify([0, 1], 2).unwrap();
        assert!(verify([1, 0], 2).is_err());
        // Captured outputs only, and one archive per cohort.
        let changed = [
            cohort(&dir, ctx, &expected),
            cohort(&dir, other_ctx, &wrong),
        ];
        for other in [&changed[..], &reply[..1]] {
            assert!(prove_reply(&[(slot, other)], &gpu, &session, 1, &mut counts).is_err());
        }
        assert_eq!(members("openings.tar").len(), 1);
        fs::remove_dir_all(dir).unwrap();
    }
}
