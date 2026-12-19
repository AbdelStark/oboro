//! Issue one OBPR v2 per registered layer-zero tile for all positions in a pinned OBBI.
use super::*;
use oboro::core::WireLimits;
use oboro::prover::native_projection::Bf16ResidentSource;
use oboro::public_bf16_model::{
    activation_member, BlockInputs, ReplyRequest, MAX_BLOCK_INPUT_BYTES, MAX_REPLY_REQUEST_BYTES,
    REPLY_GROUP_POSITIONS,
};
use oboro::public_bf16_projection::slices::{
    Cohort, IndexedActivationCache, RegisteredTile, RetainedIndexed, TileSource,
};
use oboro::public_bf16_projection::{
    profile, Bf16ProjectionAnchor, PublicProjectionContext, MAX_SESSION_REPLIES,
};
use singleton_files::receipt_name;
use singleton_issuer::{publish_receipt, IssuanceCounts, RegisteredSlot};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// One cohort's rows for a single projection slot, and where its receipts go.
/// A session issuer claims some cohorts before their request, so their context.
struct JointCohort<'a> {
    receipts: &'a Path,
    context: Option<PublicProjectionContext>,
    activations: Vec<Vec<u16>>,
    outputs: Vec<Vec<u16>>,
}

impl JointCohort<'_> {
    fn tile_outputs(&self, tile: &std::ops::Range<usize>) -> Vec<&[u16]> {
        self.outputs.iter().map(|r| &r[tile.clone()]).collect()
    }
}

enum IndexedTile<'a, 'd> {
    Host(Arc<[Vec<u8>]>, joint_contractions::PositionSums),
    Device(RetainedIndexed<'a, 'd>),
}

fn pack_indexed<'a, 'd>(
    gpu: &dyn GpuKernelBackend,
    registered: &'a RegisteredTile<'a>,
    plan: &joint_contractions::Contraction<'d>,
    prepared: &IndexedActivationCache<'a, 'a>,
    inputs: &'a [(PublicProjectionContext, &'a [Vec<u16>])],
    limits: &WireLimits,
    counts: &mut IssuanceCounts,
) -> Result<IndexedTile<'a, 'd>> {
    let start = Instant::now();
    let resident = plan.try_indexed()?;
    counts.tile_timings.contractions += start.elapsed();
    if let Some(session) = resident {
        let start = Instant::now();
        let started = profile::start();
        let tile = registered.try_shared_indexed_claims(session, inputs, prepared, limits)?;
        profile::add(profile::CLAIMS_ENCODE, started);
        counts.tile_timings.encoding += start.elapsed();
        if let Some(tile) = tile {
            counts.indexed_device_frames += tile.frames().len();
            counts.indexed_resident_frames += tile.frames().len();
            return Ok(IndexedTile::Device(tile));
        }
    }
    let mut frames = Vec::with_capacity(inputs.len());
    let start = Instant::now();
    let products = plan.sums()?;
    counts.tile_timings.contractions += start.elapsed();
    let start = Instant::now();
    let started = profile::start();
    let positions = products.slices();
    let mut raw = positions.as_slice();
    for (_, activations) in inputs {
        let (sums, tail) = raw
            .split_at_checked(activations.len())
            .ok_or("missing indexed projection position")?;
        let frame = match registered.try_indexed_claims(gpu, activations, sums, limits)? {
            Some(frame) => {
                counts.indexed_device_frames += 1;
                frame
            }
            None => registered.indexed_claims(activations, sums, limits)?,
        };
        frames.push(frame);
        raw = tail;
    }
    if !raw.is_empty() {
        return Err("wrong indexed position count".into());
    }
    profile::add(profile::CLAIMS_ENCODE, started);
    counts.tile_timings.encoding += start.elapsed();
    Ok(IndexedTile::Host(frames.into(), products))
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
                    ..cohort.context.ok_or("joint cohort without its request")?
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

    /// Append the claims frame of every cohort that `issued` holds no digest for,
    /// contracted against the tile's digit planes, to that cohort's archive.
    /// Returns every cohort's frame digest, in cohort order.
    #[allow(clippy::too_many_arguments)]
    fn claim_tile(
        &self,
        gpu: &dyn GpuKernelBackend,
        cohorts: &[JointCohort],
        issued: &[Option<[u8; 64]>],
        parts: &[File],
        (name, anchor, planes): (&str, &Bf16ProjectionAnchor, &[i8]),
        tile: std::ops::Range<usize>,
        counts: &mut IssuanceCounts,
    ) -> Result<Vec<[u8; 64]>> {
        if parts.len() != cohorts.len() {
            return Err("expected one archive per cohort".into());
        }
        let limits = WireLimits::default();
        let mut claims: Vec<_> = (0..cohorts.len())
            .map(|i| issued.get(i).copied().flatten())
            .collect();
        let pending: Vec<_> = (0..cohorts.len())
            .filter(|&i| claims[i].is_none())
            .collect();
        let expected: Vec<Vec<&[u16]>> = pending
            .iter()
            .map(|&i| cohorts[i].tile_outputs(&tile))
            .collect();
        let pairs: Vec<_> = pending
            .iter()
            .zip(&expected)
            .map(|(&i, expected)| (&cohorts[i].activations[..], &expected[..]))
            .collect();
        let start = Instant::now();
        let plan = joint_contractions::prepare(gpu, anchor, planes, &pairs, None)?;
        let packed = plan.try_pack()?;
        let sums;
        let diagonals = if packed.is_none() {
            sums = plan.sums()?;
            sums.slices()
        } else {
            Vec::new()
        };
        drop(plan);
        let mut first = 0;
        counts.tile_timings.contractions += start.elapsed();
        let mut frame = Vec::new();
        for &i in &pending {
            let start = Instant::now();
            let inputs = &cohorts[i].activations;
            let end = first + inputs.len();
            let digest = if let Some(encoded) = &packed {
                let blocks = encoded
                    .get(first..end)
                    .ok_or("missing joint projection block")?;
                anchor.packed_claims_frame_into(inputs, blocks, &limits, &mut frame)?
            } else {
                let rows = diagonals
                    .get(first..end)
                    .ok_or("missing joint projection position")?;
                anchor.claims_frame_slices_into(inputs, rows, &limits, &mut frame)?
            };
            first = end;
            counts.tile_timings.openings += start.elapsed();
            let start = Instant::now();
            append_member(&parts[i], name, &frame)?;
            counts.publish += start.elapsed();
            claims[i] = Some(digest);
        }
        if first != packed.as_ref().map_or(diagonals.len(), Vec::len) {
            return Err("unexpected joint projection position".into());
        }
        Ok(claims.into_iter().flatten().collect())
    }

    /// Open one tile for every cohort of the session, after claiming each cohort
    /// that `issued` holds no frame digest for. Frames go to the cohorts' archives
    /// and the opening to the openings archive.
    #[allow(clippy::too_many_arguments)]
    fn prove_reply_tile(
        &self,
        gpu: &dyn GpuKernelBackend,
        cohorts: &[JointCohort],
        issued: &[Option<[u8; 64]>],
        session: &Session,
        (slot, anchor): (u32, &Bf16ProjectionAnchor),
        tile: std::ops::Range<usize>,
        planes: Option<Vec<i8>>,
        indexed: Option<&IndexedActivationCache<'_, '_>>,
        product: &Mutex<()>,
        counts: &mut IssuanceCounts,
    ) -> Result<()> {
        let limits = WireLimits::default();
        let (_, k) = self.joint_shape(cohorts)?;
        static CLOCK: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
        let origin = *CLOCK.get_or_init(Instant::now);
        let now = || origin.elapsed().as_nanos();
        #[cfg(feature = "cuda")]
        oboro::cuda::driver_profile::begin(origin);
        let (mut wait, mut acquired, mut released) = (0, 0, 0);
        profile::take();
        let begin = now();
        let scope = profile::start();
        let row_offset = u32::try_from(tile.start)?;
        let name = receipt_name(slot, row_offset);
        let inputs = cohorts
            .iter()
            .map(|c| {
                let context = c.context.ok_or("joint cohort opened before its request")?;
                let context = PublicProjectionContext {
                    output_row_offset: row_offset,
                    ..context
                };
                Ok((context, &c.activations[..]))
            })
            .collect::<Result<Vec<_>>>()?;
        let start = Instant::now();
        // The device wipes the codeword after hashing and re-encodes the
        // packed planes when this tile's opening names its columns.
        let words = &self.weights[tile.start * k..tile.end * k];
        let (level, id) = (&anchor.levels[0], anchor.source_ids[0]);
        let built;
        let source = if let SessionFormat::Indexed(_, Some(held)) = &session.format {
            counts.retained_sources += 1;
            held.get(&(slot as usize, tile.start))
                .ok_or("missing retained source")?
        } else {
            let packed = match planes {
                Some(packed) => packed,
                None => {
                    let started = profile::start();
                    let packed = Bf16ResidentSource::planes(words, k, anchor.weight_grid, level)?;
                    profile::add(profile::PLANES, started);
                    packed
                }
            };
            let salts = singleton_tiles::tile_salts(
                anchor,
                words,
                &self.directory.join(format!("{}.salts", tile.start)),
            )?;
            let started = profile::start();
            built = Bf16ResidentSource::from_planes(gpu, packed, level, id, salts)?;
            profile::add(profile::SOURCE_TREE, started);
            counts.base_source_builds += 1;
            counts.reconstruct += start.elapsed();
            &built
        };
        if source.tree.root() != anchor.root || source.tree.source_id() != id {
            return Err("BF16 source differs from registered tile".into());
        }
        let prepare = |counts: &mut IssuanceCounts| -> Result<_> {
            if issued.iter().any(Option::is_some) {
                return Err("cannot mix preissued OBPC and whole-session receipts".into());
            }
            let expected: Vec<_> = cohorts.iter().map(|c| c.tile_outputs(&tile)).collect();
            let pairs: Vec<_> = inputs
                .iter()
                .zip(&expected)
                .map(|((_, x), y)| (*x, y.as_slice()))
                .collect();
            let start = Instant::now();
            let plan = joint_contractions::prepare(
                gpu,
                anchor,
                &source.packed,
                &pairs,
                indexed.map(IndexedActivationCache::inputs),
            )?;
            counts.tile_timings.contractions += start.elapsed();
            Ok((expected, plan))
        };
        let opening = if let SessionFormat::Indexed(tiles, _) = &session.format {
            let registered = tiles
                .iter()
                .find(|t| {
                    let (_, s, o) = t.location();
                    (s, o) == (slot, row_offset)
                })
                .ok_or("missing registered indexed tile")?;
            let prepared = indexed.ok_or("missing indexed inputs")?;
            // The permit can be shared across different activation groups.
            wait = now();
            let mut permit = Some(product.lock().map_err(|_| "product worker panicked")?);
            acquired = now();
            let (_, plan) = prepare(counts)?;
            let products =
                pack_indexed(gpu, registered, &plan, prepared, &inputs, &limits, counts)?;
            let frames = Arc::clone(match &products {
                IndexedTile::Device(tile) => tile.frames(),
                IndexedTile::Host(frames, _) => frames,
            });
            append_during_opening(&session.parts, &name, &frames, counts, || {
                let salts =
                    profile::timed(profile::SALTS, || singleton_tiles::successor_salts(anchor))?;
                let tree = TileSource::Streamed(source);
                Ok(match products {
                    IndexedTile::Device(tile) => {
                        tile.prove_releasing(&session.groups, gpu, tree, salts, || {
                            released = now();
                            drop(permit.take())
                        })?
                    }
                    IndexedTile::Host(frames, sums) => {
                        let cohorts: Vec<_> = inputs
                            .iter()
                            .zip(frames.iter())
                            .map(|(&(context, activations), frame)| Cohort {
                                context,
                                activations,
                                frame,
                            })
                            .collect();
                        let replies = Cohort::split_replies(&cohorts, &session.groups)?;
                        registered.prove_indexed_opening(
                            &replies,
                            &sums.slices(),
                            gpu,
                            tree,
                            salts,
                            &limits,
                        )?
                    }
                })
            })?
        } else if matches!(session.format, SessionFormat::Windowed) {
            let (expected, plan) = prepare(counts)?;
            let start = Instant::now();
            let sums = plan.sums()?;
            counts.tile_timings.contractions += start.elapsed();
            let start = Instant::now();
            let positions = sums.slices();
            let mut remaining = positions.as_slice();
            let mut view = Vec::with_capacity(inputs.len());
            for ((context, activations), served_outputs) in inputs.into_iter().zip(&expected) {
                let (diagonals, rest) = remaining
                    .split_at_checked(activations.len())
                    .ok_or("missing joint projection position")?;
                remaining = rest;
                view.push(
                    oboro::public_bf16_projection::succinct::SuccinctSessionCohort {
                        context,
                        activations,
                        served_outputs,
                        diagonals,
                    },
                );
            }
            if !remaining.is_empty() {
                return Err("unexpected joint projection position".into());
            }
            let receipt = anchor.prove_windowed_session_tile(
                &view,
                session.groups.len(),
                21,
                gpu,
                &source.packed,
                &source.tree,
                &(source, gpu),
                &mut singleton_tiles::salt_rng()?,
                &limits,
            )?;
            counts.tile_timings.openings += start.elapsed();
            let start = Instant::now();
            let mut opening = receipt.obrs;
            opening.extend_from_slice(&receipt.obpo);
            counts.tile_timings.encoding += start.elapsed();
            if receipt.obry_frames.len() != session.parts.len() {
                return Err("expected one served frame per cohort".into());
            }
            let start = Instant::now();
            for (file, frame) in session.parts.iter().zip(receipt.obry_frames) {
                append_member(file, &name, &frame)?;
            }
            counts.publish += start.elapsed();
            opening
        } else {
            let planes = (name.as_str(), anchor, &source.packed[..]);
            let claims =
                self.claim_tile(gpu, cohorts, issued, &session.parts, planes, tile, counts)?;
            let start = Instant::now();
            let mut encoding_start = start;
            let opening = anchor.prove_session_opening_from(
                &inputs,
                &claims,
                session.groups.len(),
                gpu,
                &source.packed,
                &source.tree,
                &(source, gpu),
                singleton_tiles::successor_salts(anchor)?,
                &limits,
                || encoding_start = Instant::now(),
            )?;
            counts.tile_timings.openings += encoding_start.duration_since(start);
            counts.tile_timings.encoding += encoding_start.elapsed();
            opening
        };
        counts.receipts_generated += 1;
        let start = Instant::now();
        append_member(&session.openings, &name, &opening)?;
        counts.receipts_published += 1;
        counts.publish += start.elapsed();
        profile::add(profile::TILE, scope);
        let end = now();
        let trace = profile::take();
        #[cfg(feature = "cuda")]
        let events = oboro::cuda::driver_profile::finish();
        if released > 0 {
            #[cfg(feature = "cuda")]
            {
                use std::fmt::Write as _;
                let mut line = format!("driver {slot} {row_offset} {}", events.len());
                for [op, request, locked, done] in events {
                    write!(&mut line, " {op}/{request}/{locked}/{done}").unwrap();
                }
                eprintln!("{line}");
            }
            let measures = profile::names()
                .iter()
                .enumerate()
                .map(|(i, name)| format!("{name}={}/{}", trace[0][i], trace[1][i]))
                .collect::<Vec<_>>()
                .join(" ");
            eprintln!(
                "timing {slot} {row_offset} {begin} {wait} {acquired} {released} {end} {measures}"
            );
        }
        Ok(())
    }
}

pub(super) type Sources = std::collections::BTreeMap<(usize, usize), Bf16ResidentSource>;

/// Model-only registration results for one immutable range. No codewords or receipts.
pub(super) struct RegisteredRange {
    pub slots: Range<usize>,
    pub weights: Vec<(Vec<u16>, [u8; 64])>,
    pub sources: Sources,
}

#[cfg(any(feature = "cuda", test))]
fn indexed_scratch_bytes(sm: u32, slots: usize) -> usize {
    // At most four disjoint ranges this wide. The largest base fetch
    // needs 2,424,166,400 aligned bytes, including the FFT workspace.
    if matches!(sm, 90 | 103) && slots > PROJECTION_COUNT / 5 {
        3 << 30
    } else if sm == 90 && (1..=5).contains(&slots) {
        // One 128-row base transform with 1,500 requested columns.
        292 << 20
    } else {
        // A 32-position OBIC frame needs at most 32,529,152 aligned bytes.
        32 << 20
    }
}

#[cfg(any(feature = "cuda", test))]
fn ready_to_wait(reserved: u64, live: u64, unconfirmed: u64) -> Result<()> {
    if reserved != 0 || live != 0 || unconfirmed != 0 {
        return Err("unreleased device buffers".into());
    }
    Ok(())
}

impl RegisteredRange {
    pub(super) fn serve(&self, gpu: Backend) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            let usage = gpu.hbm_arena().usage();
            ready_to_wait(
                usage.reserved_bytes,
                usage.live_bytes,
                usage.unconfirmed_bytes,
            )?;
        }
        // Only the first wave keeps the idle handle. Drop the others before waiting.
        let saved = (std::env::var_os("OBORO_KEEP_DEVICE").as_deref()
            == Some(std::ffi::OsStr::new("1")))
        .then_some(gpu);
        use std::io::Read;
        let words: usize = self.weights.iter().map(|(w, _)| w.len()).sum();
        let planes: usize = self.sources.values().map(|s| s.packed.len()).sum();
        let leaves: usize = self
            .sources
            .values()
            .map(|s| 1usize << s.tree.depth())
            .sum();
        println!(
            "registered {} {} {} {} {} {}",
            self.slots.start,
            self.slots.end,
            self.sources.len(),
            words * 2,
            planes,
            leaves
        );
        std::io::stdout().flush()?;
        // An empty pipe cancels the worker without allocating any session buffers.
        let mut handoff = String::new();
        std::io::stdin().take(65537).read_to_string(&mut handoff)?;
        if handoff.is_empty() {
            return Ok(());
        }
        let args: Vec<_> = handoff.splitn(10, '\0').map(String::from).collect();
        if handoff.len() > 65536 || args.len() != 9 || args.iter().any(String::is_empty) {
            return Err("invalid registration handoff".into());
        }
        run_session(&args, "reply-indexed", Some(self), saved)
    }
}

enum SessionFormat<'a> {
    Complete,
    Windowed,
    Indexed(Vec<RegisteredTile<'a>>, Option<&'a Sources>),
}

/// The archives a session's workers append to, and the number of groups per reply.
struct Session<'a> {
    format: SessionFormat<'a>,
    /// One archive per cohort, in cohort order: every group of every reply.
    parts: Vec<File>,
    openings: File,
    groups: Vec<usize>,
}

/// Format `value` as zero-padded ASCII octal followed by NUL without heap allocation.
fn write_octal(dst: &mut [u8], mut value: u64) {
    let digits = dst.len() - 1;
    for byte in dst[..digits].iter_mut().rev() {
        *byte = b'0' + (value & 7) as u8;
        value >>= 3;
    }
    dst[digits] = 0;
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
    write_octal(&mut header[124..136], size as u64);
    header[136..148].copy_from_slice(b"00000000000\0");
    header[148..156].copy_from_slice(b"        ");
    header[156] = b'0';
    header[257..265].copy_from_slice(b"ustar\x0000");
    let sum: u32 = header.iter().map(|&b| u32::from(b)).sum();
    write_octal(&mut header[148..155], u64::from(sum));
    Ok(header)
}

/// The opening can only be published after all its staged members were written.
fn append_during_opening(
    parts: &[File],
    name: &str,
    frames: &[Vec<u8>],
    counts: &mut IssuanceCounts,
    open: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<Vec<u8>> {
    if frames.len() != parts.len() {
        return Err("wrong indexed frame count".into());
    }
    std::thread::scope(|scope| {
        let start = Instant::now();
        let writer = std::thread::Builder::new().spawn_scoped(scope, || {
            let written = parts.iter().zip(frames).try_for_each(|(part, frame)| {
                append_member(part, name, frame).map_err(|e| e.to_string())
            });
            (written, profile::take())
        })?;
        // APPEND records the whole write. Charge only launch and join here.
        counts.publish += start.elapsed();
        let start = Instant::now();
        let opening = open();
        counts.tile_timings.openings += start.elapsed();
        let start = Instant::now();
        let (written, trace) = writer
            .join()
            .map_err(|_| "indexed archive writer panicked")?;
        profile::merge(trace);
        written?;
        counts.publish += start.elapsed();
        opening
    })
}

/// Append one member with a single write. Workers in other processes append to
/// the same archive, and an append-mode write lands whole at the end of the file.
pub(super) fn append_member(mut part: &File, name: &str, bytes: &[u8]) -> Result<()> {
    use std::io::IoSlice;
    let started = profile::start();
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
    profile::add(profile::APPEND, started);
    Ok(())
}

/// One registered slot of a session lane: its index, its tiles and its cohorts.
type LaneSlot<'a> = (u32, RegisteredSlot<'a>, &'a [JointCohort<'a>]);

/// A lane's digit planes by slot and tile: built by the first pass that claims
/// the tile, reused by the later passes and taken by the tile's opening.
type Planes = Vec<Vec<Mutex<Option<Vec<i8>>>>>;

/// One empty plane cell per tile of each slot of a lane.
fn plane_cells(slots: &[LaneSlot]) -> Planes {
    let cells = |r: &RegisteredSlot| r.anchors.iter().map(|_| Mutex::new(None)).collect();
    slots
        .iter()
        .map(|(_, registered, _)| cells(registered))
        .collect()
}

// Here rather than beside the type: only the joint issuer's examples merge workers.
impl IssuanceCounts {
    /// Add the counts of another worker.
    fn absorb(&mut self, other: Self) {
        self.reconstruct += other.reconstruct;
        self.publish += other.publish;
        self.tile_timings.contractions += other.tile_timings.contractions;
        self.tile_timings.openings += other.tile_timings.openings;
        self.tile_timings.encoding += other.tile_timings.encoding;
        self.base_source_builds += other.base_source_builds;
        self.retained_sources += other.retained_sources;
        self.receipts_generated += other.receipts_generated;
        self.receipts_published += other.receipts_published;
        self.receipts_reused += other.receipts_reused;
        self.indexed_device_frames += other.indexed_device_frames;
        self.indexed_resident_frames += other.indexed_resident_frames;
    }
}

/// Run `job` on every item with `workers` threads, each taking the next item not
/// yet started. Results come back in item order.
fn each_item<T: Sync, R: Send>(
    items: &[T],
    workers: usize,
    counts: &mut IssuanceCounts,
    job: impl Fn(&T, &mut IssuanceCounts) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let next = AtomicUsize::new(0);
    let work = || {
        let mut counts = IssuanceCounts::default();
        let mut done = Vec::new();
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            let Some(item) = items.get(i) else { break };
            done.push((i, job(item, &mut counts).map_err(|e| e.to_string())?));
        }
        Ok::<_, String>((counts, done))
    };
    let parts = std::thread::scope(|scope| {
        let spawned: Vec<_> = (1..workers.min(items.len()))
            .map(|_| scope.spawn(work))
            .collect();
        let mut parts = vec![work()];
        parts.extend(spawned.into_iter().map(|w| w.join().expect("tile worker")));
        parts
    });
    let mut results: Vec<Option<R>> = items.iter().map(|_| None).collect();
    for part in parts {
        let (part, done) = part?;
        counts.absorb(part);
        for (i, r) in done {
            results[i] = Some(r);
        }
    }
    Ok(results.into_iter().flatten().collect())
}

/// Claim the given cohorts of every registered tile of every given slot before
/// their requests exist, from the tiles' digit planes alone. Returns each tile's
/// frame digests, by slot and then tile.
fn claim_early(
    slots: &[LaneSlot],
    planes: &[Vec<Mutex<Option<Vec<i8>>>>],
    gpu: &(dyn GpuKernelBackend + Sync),
    parts: &[File],
    workers: usize,
    counts: &mut IssuanceCounts,
) -> Result<Vec<Vec<Vec<[u8; 64]>>>> {
    let mut tiles = Vec::new();
    for (i, (slot, registered, cohorts)) in slots.iter().enumerate() {
        let (_, k) = registered.joint_shape(cohorts)?;
        for (t, (anchor, offset, end)) in registered.reply_tiles(cohorts)?.into_iter().enumerate() {
            let cell = planes
                .get(i)
                .and_then(|s| s.get(t))
                .ok_or("no plane cell")?;
            tiles.push((i, *slot, registered, *cohorts, anchor, k, offset..end, cell));
        }
    }
    let claims = each_item(&tiles, workers, counts, |tile, counts| {
        let (_, slot, registered, cohorts, anchor, k, rows, cell) = tile;
        let mut cell = cell.lock().expect("tile planes");
        if cell.is_none() {
            let start = Instant::now();
            let started = profile::start();
            let words = &registered.weights[rows.start * k..rows.end * k];
            let level = &anchor.levels[0];
            *cell = Some(Bf16ResidentSource::planes(
                words,
                *k,
                anchor.weight_grid,
                level,
            )?);
            profile::add(profile::PLANES, started);
            counts.reconstruct += start.elapsed();
        }
        let name = receipt_name(*slot, u32::try_from(rows.start)?);
        let tile = (name.as_str(), *anchor, cell.as_deref().unwrap_or_default());
        registered.claim_tile(gpu, cohorts, &[], parts, tile, rows.clone(), counts)
    })?;
    let mut out = vec![Vec::new(); slots.len()];
    for (tile, claims) in tiles.iter().zip(claims) {
        out[tile.0].push(claims);
    }
    Ok(out)
}

// A retained worker budget counts live product tables. With one budget,
// put the two tile workers in separate groups when possible. Each keeps
// its own activation cache and may finish its opening after releasing the permit.
fn issue_groups<T: Sync>(
    groups: &[T],
    retained: bool,
    workers: usize,
    counts: &mut IssuanceCounts,
    issue: impl Fn(&T, usize, &Mutex<()>, &mut IssuanceCounts) -> Result<()> + Sync,
) -> Result<()> {
    if retained && workers == 1 && groups.len() > 1 {
        let permit = Mutex::new(());
        each_item(groups, 2, counts, |group, counts| {
            issue(group, 1, &permit, counts)
        })?;
    } else {
        let (outer, inner) = if retained {
            if !(1..=3).contains(&workers) {
                return Err("expected one to three retained activation groups".into());
            }
            (workers, 2)
        } else {
            (1, workers)
        };
        each_item(groups, outer, counts, |group, counts| {
            issue(group, inner, &Mutex::new(()), counts)
        })?;
    }
    Ok(())
}

/// Issue one claims frame per cohort and a single opening for each registered
/// tile of every given slot. `issued` holds, by slot, tile and cohort, the
/// digests of frames already published. Tiles are independent, and `workers`
/// threads each take the next one not yet started, across slots.
fn prove_reply(
    slots: &[LaneSlot],
    issued: &[Vec<Vec<Option<[u8; 64]>>>],
    planes: &[Vec<Mutex<Option<Vec<i8>>>>],
    gpu: &(dyn GpuKernelBackend + Sync),
    session: &Session,
    workers: usize,
    counts: &mut IssuanceCounts,
) -> Result<()> {
    let mut tiles = Vec::new();
    for (i, (slot, registered, cohorts)) in slots.iter().enumerate() {
        if cohorts.len() != session.parts.len() {
            return Err("expected one archive per cohort".into());
        }
        let member = if matches!(session.format, SessionFormat::Indexed(..)) {
            Some(activation_member(*slot as usize)?)
        } else {
            None
        };
        for (t, (anchor, offset, end)) in registered.reply_tiles(cohorts)?.into_iter().enumerate() {
            let issued = issued
                .get(i)
                .and_then(|s| s.get(t))
                .map_or(&[][..], Vec::as_slice);
            let cell = planes.get(i).and_then(|s| s.get(t));
            tiles.push((
                member,
                *slot,
                registered,
                *cohorts,
                issued,
                anchor,
                offset..end,
                cell,
            ));
        }
    }
    let groups: Vec<_> = tiles.chunk_by(|a, b| a.0 == b.0).collect();
    let retained = matches!(session.format, SessionFormat::Indexed(_, Some(_)));
    issue_groups(
        &groups,
        retained,
        workers,
        counts,
        |group, tile_workers, product, counts| {
            let (member, _, _, cohorts, _, anchor, _, _) = &group[0];
            let indexed = if member.is_some() {
                let start = Instant::now();
                let inputs = joint_contractions::indexed_inputs(
                    anchor,
                    cohorts.iter().map(|c| c.activations.as_slice()),
                )?;
                counts.tile_timings.contractions += start.elapsed();
                Some(inputs)
            } else {
                None
            };
            let cached = indexed.as_ref().map(IndexedActivationCache::new);
            each_item(group, tile_workers, counts, |tile, counts| {
                let (_, slot, registered, cohorts, issued, anchor, rows, cell) = tile;
                let planes = cell.and_then(|c| c.lock().expect("tile planes").take());
                let at = (*slot, *anchor);
                registered.prove_reply_tile(
                    gpu,
                    cohorts,
                    issued,
                    session,
                    at,
                    rows.clone(),
                    planes,
                    cached.as_ref(),
                    product,
                    counts,
                )
            })?;
            Ok(())
        },
    )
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

type StreamRow = (Vec<u16>, Vec<u16>);

/// Resolve the layout once per projection. Each call rereads one complete row.
fn stream_reader(slot: usize) -> Result<impl FnMut(&mut File, usize) -> Result<StreamRow>> {
    let (rows, k) = projection_shape(projection_role(slot)?)?;
    let stride = stream_offset(PROJECTION_COUNT)?;
    let offset = stream_offset(slot)?;
    let mut data = vec![0; 2 * (rows + k)];
    Ok(move |file: &mut File, position: usize| {
        let start = (position as u64)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(offset))
            .ok_or("capture position overflow")?;
        #[cfg(unix)]
        std::os::unix::fs::FileExt::read_exact_at(file, &mut data, start)?;
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            file.seek(SeekFrom::Start(start))?;
            file.read_exact(&mut data)?;
        }
        Ok((words(&data[..2 * k]), words(&data[2 * k..])))
    })
}

pub(super) fn load_stream(file: &mut File, position: usize, slot: usize) -> Result<StreamRow> {
    stream_reader(slot)?(file, position)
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
    let gpu = open_backend()?;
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
        let mut reader = match &mut stream {
            Some(file) => Some((file, stream_reader(slot)?)),
            None => None,
        };
        for ((_, group, first, n), receipts) in targets.iter().zip(&receipt_dirs) {
            let (activations, outputs) = (0..*n)
                .map(|p| match &mut reader {
                    Some((file, read)) => read(file, first + p),
                    None => load_capture(&Path::new(captures).join(p.to_string()), slot, rows, k),
                })
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .unzip();
            cohorts.push(JointCohort {
                receipts,
                context: Some(match &request {
                    Cohort::Block(r) => r.joint_context(&registry, slot as u32, 0)?,
                    Cohort::Generation(r) => registry.generation_context(r, slot as u32, 0)?,
                    Cohort::Reply(r) => registry.reply_group_context(r, *group, slot as u32, 0)?,
                }),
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
        [
            started.elapsed(),
            source_read,
            capture_read,
            Duration::ZERO,
            Duration::ZERO,
        ],
        [Duration::ZERO; 3],
        false,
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
    [worker, weight_read, capture_read, early, waited]: [Duration; 5],
    [registry, backend_open, backend_close]: [Duration; 3],
    retained_backend: bool,
) {
    println!(
        r#"{{"schema_version":1,"kind":"{kind}","cohorts":{cohorts},"positions":{},"position_range":[{},{}],"slot_range":[{},{}],"base_source_builds":{},"retained_sources":{},"receipts_generated":{},"receipts_published":{},"receipts_reused":{},"indexed_device_frames":{},"indexed_resident_frames":{},"worker_us":{},"registry_us":{},"retained_backend":{retained_backend},"backend_open_us":{},"backend_close_us":{},"early_claims_wall_us":{},"request_wait_us":{},"weight_read_us":{},"capture_read_us":{},"base_reconstruction_us":{},"contractions_us":{},"openings_us":{},"encoding_us":{},"publication_us":{},"opening_parts_us":{{{}}},"opening_parts_cpu_us":{{{}}}}}"#,
        positions.len(),
        positions.start,
        positions.end,
        slots.start,
        slots.end,
        counts.base_source_builds,
        counts.retained_sources,
        counts.receipts_generated,
        counts.receipts_published,
        counts.receipts_reused,
        counts.indexed_device_frames,
        counts.indexed_resident_frames,
        worker.as_micros(),
        registry.as_micros(),
        backend_open.as_micros(),
        backend_close.as_micros(),
        early.as_micros(),
        waited.as_micros(),
        weight_read.as_micros(),
        capture_read.as_micros(),
        counts.reconstruct.as_micros(),
        counts.tile_timings.contractions.as_micros(),
        counts.tile_timings.openings.as_micros(),
        counts.tile_timings.encoding.as_micros(),
        counts.publish.as_micros(),
        profile::snapshot_us()
            .map(|(name, us)| format!(r#""{name}":{us}"#))
            .join(","),
        profile::snapshot_cpu_us()
            .map(|(name, us)| format!(r#""{name}":{us}"#))
            .join(","),
    );
}

/// Poll `ready` until it holds. The session driver stops a worker it no longer
/// needs; half an hour bounds one it could not.
fn wait_for(mut ready: impl FnMut() -> bool) -> Result<()> {
    let start = Instant::now();
    while !ready() {
        if start.elapsed() > Duration::from_secs(1800) {
            return Err("timed out waiting for the session driver".into());
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    Ok(())
}

/// Target group count for the next early-claim pass: `first_groups` on pass 0
/// (e.g. 1 group when the generator's first prefill chunk is 32 positions), then
/// `batch_groups` (default 4, i.e. 128 positions) per subsequent pass.
fn next_early_target(done: usize, early: usize, first_groups: usize, batch_groups: usize) -> usize {
    let step = if done == 0 {
        first_groups
    } else {
        batch_groups
    }
    .max(1);
    early.min(done.saturating_add(step))
}

/// `reply RUN REGISTRATION CAPTURES REGISTRY_PIN REQUEST_PINS SLOT_FIRST SLOT_END SHARDS...`
///
/// Issue the given slots for every reply of a session and open each of their
/// tiles once for all of them. CAPTURES and REQUEST_PINS name one capture file
/// and one request pin per reply, comma-separated, in session order; `@PATH`
/// in place of the pins waits for the file PATH that holds them. With
/// `OBORO_EARLY_GROUPS=E` the worker first claims groups 0 to E - 1 of every
/// reply, as soon as the captures hold them and before any request exists: a
/// claims frame depends on the rows alone. RUN holds `registry.bin`, each
/// reply's `BB/request.bin` and the archives this worker appends to:
/// `BB/group-GG.tar` for every group of reply `BB`, and `openings.tar`. The
/// caller creates them, with the embedding members, and writes their trailers
/// once every worker has finished.
pub(super) fn run_session(
    args: &[String],
    stage: &str,
    held: Option<&RegisteredRange>,
    saved: Option<Backend>,
) -> Result<()> {
    let entered = Instant::now();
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
    let limits = WireLimits::default();
    let (format, shards) = match (stage, shards) {
        ("reply", _) => (SessionFormat::Complete, shards),
        ("reply-windowed", _) => (SessionFormat::Windowed, shards),
        ("reply-indexed", [path, pin, rest @ ..]) => {
            let cap = limits.max_obm_bytes.min(limits.max_obp_bytes).min(32 << 20);
            let bytes = read_bounded(Path::new(path), cap)?;
            let tiles = RegisteredTile::from_registry(
                &registry,
                &sha512_pin::parse_digest(pin)?,
                &bytes,
                &limits,
            )?;
            (
                SessionFormat::Indexed(tiles, held.map(|h| &h.sources)),
                rest,
            )
        }
        _ => return Err("unsupported session format or missing indexed catalog".into()),
    };
    let captures: Vec<_> = captures.split(',').take(MAX_SESSION_REPLIES + 1).collect();
    if captures.len() > MAX_SESSION_REPLIES {
        return Err("unsupported session reply count".into());
    }
    let slots = s0.parse::<usize>()?..s1.parse::<usize>()?;
    if slots.is_empty() || slots.end > PROJECTION_COUNT {
        return Err("joint worker slot outside the request's graph".into());
    }
    let env = |name: &str, default: usize| match std::env::var(name) {
        Ok(text) => text.parse::<usize>(),
        Err(_) => Ok(default),
    };
    // Each retained budget permits one live product table.
    let (workers, early) = if matches!(format, SessionFormat::Indexed(_, Some(_))) {
        (env("OBORO_TILE_WORKERS", 1)?, 0)
    } else if !matches!(format, SessionFormat::Complete) {
        (1, 0)
    } else {
        (env("OBORO_TILE_WORKERS", 1)?, env("OBORO_EARLY_GROUPS", 0)?)
    };
    let early_batch = env("OBORO_EARLY_BATCH", 4)?.max(1);
    let early_first = env("OBORO_EARLY_FIRST_GROUPS", early_batch)?.max(1);
    let append = |path: PathBuf| fs::OpenOptions::new().append(true).open(path);
    let opening = Instant::now();
    let retained_backend = saved.is_some();
    let gpu = match saved {
        Some(gpu) => gpu,
        None => open_backend()?,
    };
    let mut counts = IssuanceCounts::default();
    let mut source_read = Duration::ZERO;
    let mut capture_read = Duration::ZERO;
    let started = Instant::now();
    let mut loaded = Vec::with_capacity(slots.len());
    let weights = if let Some(held) = held {
        if stage != "reply-indexed"
            || !shards.is_empty()
            || slots != held.slots
            || slots.len() != held.weights.len()
        {
            return Err("wrong retained registration range".into());
        }
        let mut count = 0;
        for slot in slots.clone() {
            count += registry.tiles(projection_role(slot)?)?.len();
        }
        if held.sources.len() != count {
            return Err("wrong retained source count".into());
        }
        &held.weights
    } else {
        let mut cp = Llama31Bf16Checkpoint::open(shards, 64 << 20)?;
        for slot in slots.clone() {
            let role = projection_role(slot)?;
            let (rows, k) = projection_shape(role)?;
            let t = Instant::now();
            loaded.push(cp.read_bf16_words(&projection_name(role), rows * k)?);
            source_read += t.elapsed();
        }
        &loaded
    };
    let directories: Vec<_> = slots
        .clone()
        .map(|slot| Path::new(private).join(format!("{slot:03}")))
        .collect();
    let registered = |slot: usize, i: usize| -> Result<RegisteredSlot> {
        Ok(RegisteredSlot {
            directory: &directories[i],
            anchors: registry.tiles(projection_role(slot)?)?,
            weights: &weights[i].0,
            logical_sha512: weights[i].1,
        })
    };

    // The early groups of every reply, claimed in passes while the replies grow.
    // Each pass waits for four more groups in every capture, or for the pins file,
    // with which the driver also stops a lane: an empty one.
    let stride = stream_offset(PROJECTION_COUNT)?;
    let go = pins.strip_prefix('@').map(Path::new);
    let groups = || {
        let len = |path| fs::metadata(path).map_or(0, |m| m.len());
        let held = captures.iter().map(|path| len(path) / stride).min();
        early.min(held.unwrap_or(0) as usize / REPLY_GROUP_POSITIONS)
    };
    let replies = captures.len();
    let open = || {
        captures
            .iter()
            .map(File::open)
            .collect::<std::io::Result<Vec<_>>>()
    };
    let mut streams = Vec::new();
    // Each slot's early cohorts, and their digests by tile, at index b * early + g.
    let mut cohorts: Vec<Vec<Option<JointCohort>>> = slots
        .clone()
        .map(|_| (0..replies * early).map(|_| None).collect())
        .collect();
    let mut claimed = vec![Vec::new(); slots.len()];
    let mut planes = None;
    let mut done = 0;
    while done < early {
        let target = next_early_target(done, early, early_first, early_batch);
        wait_for(|| groups() >= target || go.is_some_and(Path::exists))?;
        let upto = groups();
        if upto <= done {
            return Err("stopped before the captures held the early groups".into());
        }
        if streams.is_empty() {
            streams = open()?;
        }
        let index: Vec<_> = (0..replies)
            .flat_map(|b| (done..upto).map(move |g| (b, g)))
            .collect();
        let t = Instant::now();
        let mut pass = Vec::with_capacity(slots.len());
        for slot in slots.clone() {
            let mut rows = Vec::with_capacity(index.len());
            let mut read = stream_reader(slot)?;
            for &(b, g) in &index {
                let first = g * REPLY_GROUP_POSITIONS;
                let (activations, outputs) = (first..first + REPLY_GROUP_POSITIONS)
                    .map(|p| read(&mut streams[b], p))
                    .collect::<Result<Vec<_>>>()?
                    .into_iter()
                    .unzip();
                rows.push(JointCohort {
                    receipts: run,
                    context: None,
                    activations,
                    outputs,
                });
            }
            pass.push(rows);
        }
        capture_read += t.elapsed();
        let parts = index
            .iter()
            .map(|(b, g)| append(run.join(format!("{b:02}/group-{g:02}.tar"))))
            .collect::<std::io::Result<Vec<_>>>()?;
        let lane = slots
            .clone()
            .enumerate()
            .zip(&pass)
            .map(|((i, slot), c)| Ok((u32::try_from(slot)?, registered(slot, i)?, &c[..])))
            .collect::<Result<Vec<_>>>()?;
        let kept = planes.get_or_insert_with(|| plane_cells(&lane));
        let digests = claim_early(&lane, kept, &gpu, &parts, workers, &mut counts)?;
        drop(lane);
        for (s, (tiles, rows)) in digests.into_iter().zip(pass).enumerate() {
            claimed[s].resize(tiles.len(), vec![None; replies * early]);
            for (t, digests) in tiles.into_iter().enumerate() {
                for (&(b, g), digest) in index.iter().zip(digests) {
                    claimed[s][t][b * early + g] = Some(digest);
                }
            }
            for (&(b, g), cohort) in index.iter().zip(rows) {
                cohorts[s][b * early + g] = Some(cohort);
            }
        }
        done = upto;
    }
    let early_wall = if early == 0 {
        Duration::ZERO
    } else {
        started.elapsed()
    };

    // The rest once the requests exist.
    let t = Instant::now();
    let pins = match go {
        Some(path) => {
            wait_for(|| path.exists())?;
            fs::read_to_string(path)?
        }
        None => pins.clone(),
    };
    let waited = t.elapsed();
    let pins: Vec<_> = pins.trim().split(',').collect();
    if captures.len() != pins.len() {
        return Err("expected one capture and one request pin per reply".into());
    }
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
        if r.inputs().len() < early * REPLY_GROUP_POSITIONS {
            return Err("a reply is shorter than the groups claimed before it".into());
        }
        for g in 0..r.groups() {
            let first = g * REPLY_GROUP_POSITIONS;
            let n = REPLY_GROUP_POSITIONS.min(r.inputs().len() - first);
            targets.push((b, g, first, n));
            parts.push(append(directory.join(format!("group-{g:02}.tar")))?);
        }
        requests.push(r);
    }
    let refs = requests.iter().collect::<Vec<_>>();
    match &format {
        SessionFormat::Complete => {
            registry.session_interactive_bits(&refs)?;
        }
        SessionFormat::Indexed(..) => {
            registry.indexed_session_interactive_bits(&refs, &limits)?;
        }
        SessionFormat::Windowed => {}
    }
    let session = Session {
        format,
        parts,
        openings: append(run.join("openings.tar"))?,
        groups: requests.iter().map(ReplyRequest::groups).collect(),
    };
    if streams.is_empty() {
        streams = open()?;
    }
    let t = Instant::now();
    let mut session_cohorts = Vec::with_capacity(slots.len());
    for (slot, early_cohorts) in slots.clone().zip(&mut cohorts) {
        let mut all = Vec::with_capacity(targets.len());
        let mut read = stream_reader(slot)?;
        for &(b, g, first, n) in &targets {
            let context = Some(registry.reply_group_context(&requests[b], g, slot as u32, 0)?);
            if g < early {
                let early_cohort = early_cohorts[b * early + g].take();
                let mut cohort = early_cohort.ok_or("missing early cohort")?;
                cohort.context = context;
                all.push(cohort);
                continue;
            }
            let (activations, outputs) = (0..n)
                .map(|p| read(&mut streams[b], first + p))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .unzip();
            all.push(JointCohort {
                receipts: run,
                context,
                activations,
                outputs,
            });
        }
        session_cohorts.push(all);
    }
    capture_read += t.elapsed();
    // Each tile's digests by cohort, in session order: an early group's is known.
    let issued: Vec<Vec<Vec<_>>> = claimed
        .iter()
        .map(|tiles| {
            let tiles = tiles.iter().map(|claims: &Vec<Option<[u8; 64]>>| {
                let each = |&(b, g, ..): &(usize, usize, usize, usize)| {
                    (g < early).then(|| claims[b * early + g]).flatten()
                };
                targets.iter().map(each).collect()
            });
            tiles.collect()
        })
        .collect();
    let lane = slots
        .clone()
        .enumerate()
        .zip(&session_cohorts)
        .map(|((i, slot), c)| Ok((u32::try_from(slot)?, registered(slot, i)?, &c[..])))
        .collect::<Result<Vec<_>>>()?;
    // The session driver appends each group's activations, while the replies generate.
    let planes = planes.as_deref().unwrap_or_default();
    #[cfg(feature = "cuda")]
    if matches!(session.format, SessionFormat::Indexed(..)) {
        gpu.enable_scratch_arena(indexed_scratch_bytes(gpu.sm(), slots.len()))?;
    }
    let result = prove_reply(&lane, &issued, planes, &gpu, &session, workers, &mut counts);
    #[cfg(feature = "cuda")]
    if matches!(session.format, SessionFormat::Indexed(..)) {
        let capacity = gpu.scratch_arena_bytes();
        gpu.release_scratch_arena()?;
        let usage = gpu.hbm_arena().usage();
        ready_to_wait(
            usage.reserved_bytes,
            usage.live_bytes,
            usage.unconfirmed_bytes,
        )?;
        eprintln!(
            "scratch {} {} {capacity} {} {}",
            slots.start, slots.end, usage.peak_reserved_bytes, usage.peak_live_bytes
        );
    }
    result?;
    let closing = Instant::now();
    #[cfg(feature = "cuda")]
    drop(gpu);
    let closed = closing.elapsed();
    report(
        "llama31_public_reply_issuance",
        (targets.len(), 0..targets.iter().map(|t| t.3).sum()),
        &slots,
        &counts,
        [
            closing.duration_since(started),
            source_read,
            capture_read,
            early_wall,
            waited,
        ],
        [
            opening.duration_since(entered),
            started.duration_since(opening),
            closed,
        ],
        retained_backend,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro::cuda::CpuReferenceGpuBackend;
    use oboro::ir::native_fp::Bf16ProjectionContractions;
    use oboro::pcs::LigeritoLevelSpec;
    use oboro::public_bf16_projection::{Bf16ProjectionAnchor, ReplyClaims};

    #[test]
    fn retained_groups_share_a_single_permit_until_the_product_is_released() {
        use std::sync::mpsc::channel;
        let (ready, wait) = channel();
        let (done, ack) = channel();
        let (wait, ack) = (Mutex::new(wait), Mutex::new(ack));
        let timeout = Duration::from_secs(5);
        let mut counts = IssuanceCounts::default();
        issue_groups(
            &[0, 1],
            true,
            1,
            &mut counts,
            |group, tiles, permit, local| {
                assert_eq!(tiles, 1);
                if *group == 0 {
                    let held = permit.lock().unwrap();
                    ready.send(()).unwrap();
                    ack.lock().unwrap().recv_timeout(timeout).unwrap();
                    drop(held);
                    // Remain in the opening tail until the next product has started.
                    ack.lock().unwrap().recv_timeout(timeout).unwrap();
                } else {
                    wait.lock().unwrap().recv_timeout(timeout).unwrap();
                    assert!(matches!(
                        permit.try_lock(),
                        Err(std::sync::TryLockError::WouldBlock)
                    ));
                    done.send(()).unwrap();
                    let _held = permit.lock().unwrap();
                    done.send(()).unwrap();
                }
                local.receipts_published += 1;
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(counts.receipts_published, 2);
    }

    #[test]
    fn retained_backend_must_have_reclaimed_all_buffers() {
        ready_to_wait(0, 0, 0).unwrap();
        assert!(ready_to_wait(1, 0, 0).is_err());
        assert!(ready_to_wait(0, 1, 0).is_err());
        assert!(ready_to_wait(0, 0, 1).is_err());
    }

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
    fn stream_reader_rereads_and_rejects_short_or_wrapped_positions() {
        let path = std::env::temp_dir().join(format!("oboro-stream-short-{}", std::process::id()));
        let mut bytes = vec![0u8; 2 * (4096 + 4096)];
        bytes[..2].copy_from_slice(&0x45abu16.to_le_bytes());
        bytes[2 * (4096 + 4096) - 2..].copy_from_slice(&0x8000u16.to_le_bytes());
        fs::write(&path, &bytes).unwrap();
        let mut file = File::open(&path).unwrap();
        let mut read = stream_reader(0).unwrap();
        let (x, y) = read(&mut file, 0).unwrap();
        assert_eq!((x[0], y[4095]), (0x45ab, 0x8000));
        assert!(read(&mut file, usize::MAX).is_err());
        #[cfg(target_pointer_width = "64")]
        {
            let position = 1usize << 55;
            assert_eq!(
                stream_offset(PROJECTION_COUNT)
                    .unwrap()
                    .wrapping_mul(position as u64),
                0
            );
            assert!(read(&mut file, position).is_err());
        }
        assert!(stream_reader(PROJECTION_COUNT).is_err());
        fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        assert!(read(&mut file, 0).is_err());
        fs::write(&path, vec![0; bytes.len()]).unwrap();
        let (x, y) = read(&mut File::open(&path).unwrap(), 0).unwrap();
        assert!(x.into_iter().chain(y).all(|v| v == 0));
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
        let (a, original) =
            singleton_tiles::register_tile(&gpu, &w, anchor, &dir.join("0.salts")).unwrap();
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
            context: Some(context),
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
            format: SessionFormat::Complete,
            parts: vec![archive("c.tar"), archive("d.tar")],
            openings: archive("openings.tar"),
            groups: vec![1, 1],
        };
        let reply = [
            cohort(&dir, ctx, &expected),
            cohort(&dir, other_ctx, &expected),
        ];
        let mut counts = IssuanceCounts::default();
        prove_reply(
            &[(2, slot, &reply[..])],
            &[],
            &[],
            &gpu,
            &session,
            2,
            &mut counts,
        )
        .unwrap();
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
            (&b"OBPC"[..], &b"OBPO\x05"[..])
        );
        assert_eq!(c[1].1, activation_bytes(&reply[0]));
        // A frame names no context: equal inputs give equal claims frames.
        assert_eq!(c[0].1, d[0].1);
        // The opening covers both replies' claims, in session order.
        let limits = WireLimits::default();
        let read = |frame: &[u8]| anchors[0].read_cohort_claims(&x, frame, &limits).unwrap();
        let claims = [(ctx, read(&c[0].1)), (other_ctx, read(&d[0].1))];
        let verify = |order: [usize; 2], replies| {
            let view = order.map(|i| ReplyClaims {
                context: claims[i].0,
                activations: &x,
                diagonals: &claims[i].1,
            });
            anchors[0].verify_session_opening(&view, replies, &o[0].1, &limits)
        };
        verify([0, 1], 2).unwrap();
        assert!(verify([1, 0], 2).is_err());
        // One archive per cohort.
        assert!(prove_reply(
            &[(2, slot, &reply[..1])],
            &[],
            &[],
            &gpu,
            &session,
            1,
            &mut counts
        )
        .is_err());
        assert_eq!(members("openings.tar").len(), 1);

        // RFC 0024. Replay the emitted archives with unequal reply lengths
        // and a short final cohort, against an independently pinned catalog.
        {
            use oboro::core::sha512;
            use oboro::ir::native_fp::input_slices::PlaneNorm;
            let anchor = &anchors[0];
            let registry_sha512 = sha512(&anchor.encode(&limits).unwrap());
            let mut catalog = b"OBNX\x01\0\0\0".to_vec();
            catalog.extend(((64 + 9 * anchor.weight_grid.len()) as u64).to_le_bytes());
            catalog.extend(registry_sha512);
            for n in PlaneNorm::from_tile(anchor.weight_grid, &w, anchor.k).unwrap() {
                catalog.push(n.max);
                catalog.extend(n.one.to_le_bytes());
                catalog.extend(n.squared.to_le_bytes());
            }
            let pin = sha512(&catalog);
            let enrolled = || RegisteredTile::single(anchor, &pin, &catalog, &limits).unwrap();
            let indexed = Session {
                format: SessionFormat::Indexed(vec![enrolled()], None),
                parts: vec![archive("i0.tar"), archive("i1.tar"), archive("i2.tar")],
                openings: archive("indexed.tar"),
                groups: vec![1, 2],
            };
            let mut groups = [0, 1, 2].map(|i| {
                cohort(
                    &dir,
                    PublicProjectionContext {
                        registry_sha512,
                        request_sha512: [10 + i; 64],
                        source_slot: 0,
                        output_row_offset: 0,
                    },
                    &expected,
                )
            });
            groups[2].activations.truncate(1);
            groups[2].outputs.truncate(1);
            let lane = [(0, slot, &groups[..])];
            let early = vec![vec![vec![Some([0; 64])]]];
            assert!(prove_reply(&lane, &early, &[], &gpu, &indexed, 1, &mut counts).is_err());
            assert!(members("i0.tar").is_empty() && members("indexed.tar").is_empty());
            prove_reply(&lane, &[], &[], &gpu, &indexed, 1, &mut counts).unwrap();
            let frames = ["i0.tar", "i1.tar", "i2.tar"].map(members);
            let proof = members("indexed.tar");
            assert_eq!(proof.len(), 1);

            // A read-only second part must suppress even a valid opening.
            let broken = Session {
                format: SessionFormat::Indexed(vec![enrolled()], None),
                parts: vec![
                    archive("partial.tar"),
                    File::open(dir.join("i1.tar")).unwrap(),
                    archive("unreached.tar"),
                ],
                openings: archive("failed.tar"),
                groups: vec![1, 2],
            };
            let mut failed = IssuanceCounts::default();
            assert!(prove_reply(&lane, &[], &[], &gpu, &broken, 1, &mut failed).is_err());
            assert_eq!(members("partial.tar"), frames[0]);
            assert_eq!(members("i1.tar"), frames[1]);
            assert!(members("unreached.tar").is_empty() && members("failed.tar").is_empty());
            assert_eq!(failed.receipts_published, 0);

            // Even when proving fails first, join the writer before returning.
            let error = append_during_opening(
                &[archive("orphan.tar")],
                &frames[0][0].0,
                std::slice::from_ref(&frames[0][0].1),
                &mut failed,
                || Err("opening failed".into()),
            )
            .unwrap_err();
            assert_eq!(error.to_string(), "opening failed");
            assert_eq!(members("orphan.tar"), frames[0]);
            assert_eq!(&proof[0].1[..4], b"OBIO");
            let mut views = [0, 1, 2].map(|i| {
                assert_eq!(frames[i].len(), 1);
                assert_eq!(&frames[i][0].1[..4], b"OBIC");
                Cohort {
                    context: groups[i].context.unwrap(),
                    activations: &groups[i].activations,
                    frame: &frames[i][0].1,
                }
            });
            let verify = |views: &[Cohort<'_>], sizes: &[usize]| {
                let batch = Cohort::split_replies(views, sizes).unwrap();
                enrolled()
                    .verify_indexed_opening(&batch, &proof[0].1, &limits)
                    .map_err(Box::new)
            };
            let got = verify(&views, &[1, 2]).unwrap();
            assert_eq!(
                got,
                [
                    vec![expected.clone()],
                    vec![expected.clone(), expected[..1].to_vec()]
                ]
            );
            // The very source retained at registration must suffice without the salt file.
            let keep = dir.join("held-salts");
            fs::rename(dir.join("0.salts"), &keep).unwrap();
            let saved = Sources::from([((0, 0), original)]);
            let wrong = Bf16ResidentSource::build(
                &gpu,
                &w,
                anchor.k,
                anchor.weight_grid,
                &anchor.levels[0],
                anchor.source_ids[0],
                vec![[42; 64]; 16],
            )
            .unwrap();
            let mut used = IssuanceCounts::default();
            let retained = |sources| Session {
                format: SessionFormat::Indexed(vec![enrolled()], Some(sources)),
                parts: vec![archive("r0.tar"), archive("r1.tar"), archive("r2.tar")],
                openings: archive("retained.tar"),
                groups: vec![1, 2],
            };
            let empty = Sources::new();
            let fresh = Sources::from([((0, 0), wrong)]);
            for bad in [&empty, &fresh] {
                assert!(prove_reply(&lane, &[], &[], &gpu, &retained(bad), 1, &mut used).is_err());
                assert!(members("r0.tar").is_empty() && members("retained.tar").is_empty());
            }
            for n in [0, 4] {
                assert!(
                    prove_reply(&lane, &[], &[], &gpu, &retained(&saved), n, &mut used).is_err()
                );
                assert!(members("r0.tar").is_empty() && members("retained.tar").is_empty());
            }
            prove_reply(&lane, &[], &[], &gpu, &retained(&saved), 3, &mut used).unwrap();
            assert_eq!((used.base_source_builds, used.retained_sources), (0, 1));
            assert_eq!(["r0.tar", "r1.tar", "r2.tar"].map(members), frames);
            let held_proof = members("retained.tar");
            assert_eq!(held_proof.len(), 1);
            let batch = Cohort::split_replies(&views, &[1, 2]).unwrap();
            assert_eq!(
                enrolled()
                    .verify_indexed_opening(&batch, &held_proof[0].1, &limits)
                    .unwrap(),
                got
            );
            fs::rename(keep, dir.join("0.salts")).unwrap();
            assert!(verify(&views, &[2, 1]).is_err());
            for wrong in [&[0, 3][..], &[1, 1], &[1, 3], &[3, 0]] {
                assert!(Cohort::split_replies(&views, wrong).is_err());
            }
            views[2].frame = &c[0].1;
            assert!(verify(&views, &[1, 2]).is_err());
        }

        // RFC-0017 keeps the same inventory, with served values and a paired opening.
        use oboro::public_bf16_projection::{
            obry_v2_frame_digest,
            succinct::{windowed::split_windowed_opening, SuccinctVerifyCohort},
        };
        let session = Session {
            format: SessionFormat::Windowed,
            parts: vec![archive("r0.tar"), archive("r1.tar")],
            openings: archive("paired.tar"),
            groups: vec![1, 1],
        };
        let lane = [(2, slot, &reply[..])];
        let old = vec![vec![vec![Some([0; 64]), None]]];
        assert!(prove_reply(&lane, &old, &[], &gpu, &session, 1, &mut counts).is_err());
        assert!(members("paired.tar").is_empty());
        prove_reply(&lane, &[], &[], &gpu, &session, 1, &mut counts).unwrap();
        let frames = [members("r0.tar"), members("r1.tar")];
        let views = [0, 1].map(|i| {
            assert_eq!(frames[i].len(), 1);
            let (path, obry) = &frames[i][0];
            assert_eq!(path, &name);
            assert_eq!(&obry[..4], b"OBRY");
            SuccinctVerifyCohort {
                context: claims[i].0,
                activations: &x,
                obry,
                pinned_obry_digest: obry_v2_frame_digest(obry),
            }
        });
        let paired = members("paired.tar");
        assert_eq!(paired.len(), 1);
        assert_eq!(paired[0].0, name);
        let (r, p) = split_windowed_opening(&paired[0].1, &limits).unwrap();
        let budget = anchors[0]
            .verify_windowed_session_tile(&views, 2, r, p, &limits)
            .unwrap();
        assert_eq!(budget.windows(), 1);
        assert!(budget.interactive_bits() >= 360.);
        // The first reply's cohort claimed before either request exists: the same
        // frames, and an opening that covers both replies' claims.
        let session = Session {
            format: SessionFormat::Complete,
            parts: vec![archive("e.tar"), archive("f.tar")],
            openings: archive("later.tar"),
            groups: vec![1, 1],
        };
        let unbound = [JointCohort {
            context: None,
            ..cohort(&dir, ctx, &expected)
        }];
        let lane = [(2, slot, &unbound[..])];
        let planes = plane_cells(&lane);
        let early = claim_early(&lane, &planes, &gpu, &session.parts[..1], 2, &mut counts).unwrap();
        assert_eq!(early.len(), 1);
        assert_eq!(members("e.tar"), c[..1]);
        assert!(planes[0][0].lock().unwrap().is_some());
        // No cohort is opened before its request.
        let unbound_session = Session {
            format: SessionFormat::Complete,
            parts: vec![archive("u.tar")],
            openings: archive("unbound.tar"),
            groups: vec![1],
        };
        assert!(prove_reply(&lane, &[], &[], &gpu, &unbound_session, 1, &mut counts).is_err());
        assert!(members("u.tar").is_empty() && members("unbound.tar").is_empty());
        let issued = vec![vec![vec![Some(early[0][0][0]), None]]];
        let mut counts = IssuanceCounts::default();
        // The opening takes the planes the early claims built.
        prove_reply(
            &[(2, slot, &reply[..])],
            &issued,
            &planes,
            &gpu,
            &session,
            2,
            &mut counts,
        )
        .unwrap();
        assert!(planes[0][0].lock().unwrap().is_none());
        assert_eq!((members("e.tar"), members("f.tar")), (c[..1].to_vec(), d));
        let later = members("later.tar");
        let view = |i: usize| ReplyClaims {
            context: claims[i].0,
            activations: &x,
            diagonals: &claims[i].1,
        };
        anchors[0]
            .verify_session_opening(&[view(0), view(1)], 2, &later[0].1, &limits)
            .unwrap();
        // A digest the frames do not carry fails the opening.
        let mut wrong = issued.clone();
        wrong[0][0][0] = Some([0; 64]);
        let session = Session {
            format: SessionFormat::Complete,
            parts: vec![archive("g.tar"), archive("h.tar")],
            openings: archive("wrong.tar"),
            groups: vec![1, 1],
        };
        prove_reply(
            &[(2, slot, &reply[..])],
            &wrong,
            &[],
            &gpu,
            &session,
            2,
            &mut counts,
        )
        .unwrap();
        let wrong = members("wrong.tar");
        assert!(anchors[0]
            .verify_session_opening(&[view(0), view(1)], 2, &wrong[0].1, &limits)
            .is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn hopper_strip_scratch_is_limited_to_short_ranges() {
        for slots in 0..=PROJECTION_COUNT {
            let expected = if slots > PROJECTION_COUNT / 5 {
                3 << 30
            } else if (1..=5).contains(&slots) {
                292 << 20
            } else {
                32 << 20
            };
            assert_eq!(indexed_scratch_bytes(90, slots), expected);
        }
    }

    #[test]
    fn large_scratch_is_limited_to_four_disjoint_hopper_or_blackwell_ranges() {
        for slots in 1..=PROJECTION_COUNT {
            let large = PROJECTION_COUNT / slots <= 4;
            for sm in [90, 103] {
                assert_eq!(indexed_scratch_bytes(sm, slots) == 3 << 30, large);
            }
            for sm in [100, 120] {
                assert_eq!(indexed_scratch_bytes(sm, slots), 32 << 20);
            }
        }
        for sm in [90, 103] {
            for slots in [60, 59, 60, 46] {
                assert_eq!(indexed_scratch_bytes(sm, slots), 3 << 30);
            }
        }
    }

    #[test]
    fn early_group_targets_support_smaller_first_prefill_chunk() {
        let trace = |early, first, batch| {
            let mut targets = Vec::new();
            let mut done = 0;
            while done < early {
                let target = next_early_target(done, early, first, batch);
                targets.push(target);
                done = target;
            }
            targets
        };
        assert_eq!(trace(16, 4, 4), vec![4, 8, 12, 16]);
        assert_eq!(trace(16, 1, 4), vec![1, 5, 9, 13, 16]);
        assert_eq!(trace(16, 2, 4), vec![2, 6, 10, 14, 16]);
        assert_eq!(trace(16, 16, 16), vec![16]);
        assert_eq!(next_early_target(0, 16, 0, 0), 1);
    }
}
