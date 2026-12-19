//! OBIC v1. A position has one packed rank per live output row, then
//! one mask and one packed matrix per rank, in order of original rows.
use super::*;
#[cfg(feature = "proving")]
use oboro_cuda::INDEXED_RANKS;
#[cfg(feature = "proving")]
use oboro_ir::native_fp::input_slices::{GroupedInput, IndexedInputs};
use std::cmp::Reverse;
use std::collections::BTreeSet;

/// Hashes only the original public activation words. Each tile still
/// validates those words and binds its own context and frame.
#[cfg(feature = "proving")]
pub struct IndexedActivationCache<'a, 'w> {
    inputs: &'a IndexedInputs<'w>,
    groups: Vec<std::sync::OnceLock<(usize, Vec<[u8; 64]>)>>,
}

#[cfg(feature = "proving")]
impl<'a, 'w> IndexedActivationCache<'a, 'w> {
    pub fn new(inputs: &'a IndexedInputs<'w>) -> Self {
        let n = inputs
            .rows()
            .len()
            .min(MAX_SESSION_REPLIES * MAX_REPLY_COHORTS);
        Self {
            inputs,
            groups: (0..n).map(|_| std::sync::OnceLock::new()).collect(),
        }
    }

    pub fn inputs(&self) -> &'a IndexedInputs<'w> {
        self.inputs
    }

    // indexed_plans compared every word to the packed rows before emit.
    // The same flat input may have different cohort cuts on another call.
    fn hashes(
        &self,
        group: usize,
        first: usize,
        xs: &[Vec<u16>],
    ) -> Result<std::borrow::Cow<'_, [[u8; 64]]>, OboroError> {
        let cell = self
            .groups
            .get(group)
            .ok_or_else(|| invalid("missing indexed group"))?;
        let compute = || row_digests(xs, u16::to_le_bytes);
        let (start, hashes) = cell.get_or_init(|| (first, compute()));
        Ok(if *start == first && hashes.len() == xs.len() {
            std::borrow::Cow::Borrowed(hashes)
        } else {
            std::borrow::Cow::Owned(compute())
        })
    }
}

/// Freshly encoded public frames. Only the issuer can use their retained
/// values. Untrusted frames always go through the full independent decoder.
#[cfg(feature = "proving")]
pub struct RetainedIndexed<'a, 'd> {
    pub(super) tile: &'a RegisteredTile<'a>,
    pub(super) inputs: &'a [(PublicProjectionContext, &'a [Vec<u16>])],
    pub(super) session: oboro_cuda::IndexedSession<'d>,
    pub(super) lanes: &'a [u8],
    pub(super) frames: std::sync::Arc<[Vec<u8>]>,
    pub(super) digests: Vec<CohortDigests>,
    pub(super) positions: Vec<Position<'a>>,
    pub(super) schedules: Schedules,
    pub(super) limits: WireLimits,
}

#[cfg(feature = "proving")]
struct PackedFrame<'a> {
    inputs: &'a [Vec<u16>],
    rows: &'a [GroupedInput<'a>],
    plans: Vec<GroupedDiagonals>,
    layout: Vec<[u32; INDEXED_RANKS + 1]>,
    bytes: Vec<u8>,
}

#[cfg(feature = "proving")]
type Emit<'s, T> = dyn FnMut(T) -> Result<(), OboroError> + Send + 's;

#[cfg(feature = "proving")]
fn stream<T: Send>(
    depth: usize,
    produce: impl FnOnce(&mut Emit<'_, T>) -> Result<bool, OboroError>,
    mut consume: impl FnMut(T) -> Result<(), OboroError> + Send,
) -> Result<bool, OboroError> {
    if depth == 0 {
        return produce(&mut consume);
    }
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel(depth);
        let worker = std::thread::Builder::new()
            .spawn_scoped(scope, move || {
                (rx.into_iter().try_for_each(consume), profile::take())
            })
            .map_err(|_| invalid("cannot start indexed frame worker"))?;
        let result = produce(&mut |part| {
            tx.send(part)
                .map_err(|_| invalid("indexed frame worker stopped"))
        });
        drop(tx);
        let (consumed, trace) = worker
            .join()
            .map_err(|_| invalid("indexed frame worker panicked"))?;
        profile::merge(trace);
        consumed?;
        result
    })
}

#[cfg(feature = "proving")]
impl RegisteredTile<'_> {
    fn indexed_plans(
        &self,
        activations: &[Vec<u16>],
        prepared: Option<&[GroupedInput<'_>]>,
        limits: &WireLimits,
    ) -> Result<(Vec<GroupedDiagonals>, usize), OboroError> {
        let a = self.anchor;
        check_cohort(activations, a.k, limits)?;
        let mut expanded = HEADER_BYTES;
        let mut plans = Vec::with_capacity(activations.len());
        for (i, x) in activations.iter().enumerate() {
            let plan = if let Some(rows) = prepared {
                let row = rows
                    .get(i)
                    .filter(|r| r.matches(x))
                    .ok_or_else(|| invalid("indexed activation changed"))?;
                row.plan(a.weight_grid, &self.norms)?
            } else {
                GroupedDiagonals::new(a.weight_grid, &self.norms, x)?
            };
            // One rank, at most one mask per row and at most d sums.
            expanded += a.rows * (6 + 4 * plan.encoding_bounds().0.len());
            plans.push(plan);
        }
        Ok((plans, expanded))
    }

    /// Keep the exact, immutable issuer buffers together with their row
    /// assignments. Do not publish a partial tile if a cohort needs a retry.
    pub fn try_resident_indexed_claims<'a, 'd>(
        &'a self,
        session: oboro_cuda::IndexedSession<'d>,
        inputs: &'a [(PublicProjectionContext, &'a [Vec<u16>])],
        activations: &'a IndexedInputs<'_>,
        limits: &WireLimits,
    ) -> Result<Option<RetainedIndexed<'a, 'd>>, OboroError> {
        self.try_shared_indexed_claims(
            session,
            inputs,
            &IndexedActivationCache::new(activations),
            limits,
        )
    }

    /// Issue against a shared activation member. Claims and all transcript
    /// challenges remain scoped to this tile.
    pub fn try_shared_indexed_claims<'a, 'd>(
        &'a self,
        mut session: oboro_cuda::IndexedSession<'d>,
        inputs: &'a [(PublicProjectionContext, &'a [Vec<u16>])],
        cache: &IndexedActivationCache<'a, '_>,
        limits: &WireLimits,
    ) -> Result<Option<RetainedIndexed<'a, 'd>>, OboroError> {
        let activations = cache.inputs;
        if !(1..=MAX_SESSION_REPLIES * MAX_REPLY_COHORTS).contains(&inputs.len()) {
            return Err(invalid("wrong indexed group count"));
        }
        let limits = opening_limits(limits)?;
        let mut frames = Vec::with_capacity(inputs.len());
        let mut positions = Vec::new();
        let mut schedules = Schedules::default();
        let mut unpack = |part: PackedFrame<'a>| {
            let unpack_clock = profile::start();
            let mut remaining = &part.bytes[HEADER_BYTES..];
            for (((input, plan), meta), row) in part
                .inputs
                .iter()
                .zip(&part.plans)
                .zip(&part.layout)
                .zip(part.rows)
            {
                let (encoded, rest) = remaining
                    .split_at_checked(meta[0] as usize)
                    .ok_or_else(|| invalid("wrong resident position length"))?;
                remaining = rest;
                let (ranks, ids) =
                    read_layout(encoded, &meta[1..], self.anchor.rows, plan, &mut schedules)?;
                positions.push(Position {
                    input,
                    grid: row.grid(),
                    ranks,
                    ids,
                    lambda: F::ZERO,
                });
            }
            if !remaining.is_empty() {
                return Err(invalid("trailing resident claims"));
            }
            profile::add(profile::UNPACK, unpack_clock);
            Ok::<_, OboroError>((part.bytes, part.rows))
        };

        // Keep CUDA on the caller. Only immutable final frames cross the queue.
        let cohorts = (session.pack_limit() / MAX_POSITIONS).clamp(1, 8);
        let pack = |emit: &mut Emit<'_, PackedFrame<'a>>| {
            let mut prepared = activations.rows();
            let cap = cap(&limits);
            for chunk in inputs.chunks(cohorts) {
                let setup_clock = profile::start();
                let mut panel = Vec::with_capacity(chunk.len());
                for &(_, xs) in chunk {
                    let (rows, rest) = prepared
                        .split_at_checked(xs.len())
                        .ok_or_else(|| invalid("missing indexed activation"))?;
                    prepared = rest;
                    let (plans, expanded) = self.indexed_plans(xs, Some(rows), &limits)?;
                    if expanded > cap {
                        return Ok(false);
                    }
                    panel.push((xs, rows, plans));
                }
                let bounds: Vec<_> = panel
                    .iter()
                    .flat_map(|(_, _, plans)| plans.iter().map(GroupedDiagonals::encoding_bounds))
                    .collect();
                let mut layout = [[0; INDEXED_RANKS + 1]; 8 * MAX_POSITIONS];
                let mut layout = &mut layout[..bounds.len()];
                profile::add(profile::BOUNDS, setup_clock);
                let Some(mut remaining) = profile::timed(profile::PACK_CALL, || {
                    session.pack(self.anchor.rows, &bounds, layout)
                })?
                else {
                    return Ok(false);
                };
                let copy_clock = profile::start();
                for (xs, rows, plans) in panel {
                    let (frame_layout, next) = layout.split_at_mut(xs.len());
                    layout = next;
                    let start = remaining;
                    for meta in frame_layout.iter() {
                        remaining = remaining
                            .get(meta[0] as usize..)
                            .ok_or_else(|| invalid("wrong resident position length"))?;
                    }
                    let len = start.len() - remaining.len();
                    let mut bytes = wire::begin_frame(CLAIMS, VERSION, len, cap)?;
                    bytes.extend_from_slice(&start[..len]);
                    emit(PackedFrame {
                        inputs: xs,
                        rows,
                        plans,
                        layout: frame_layout.to_vec(),
                        bytes,
                    })?;
                }
                profile::add(profile::COPY_EMIT, copy_clock);
                if !remaining.is_empty() {
                    return Err(invalid("trailing resident claims"));
                }
            }
            if !prepared.is_empty() {
                return Err(invalid("extra indexed activation"));
            }
            Ok(true)
        };
        // Hash only the immutable final buffers. Each complete quartet
        // has independent SHA-512 padding, including a short last cohort.
        let depth = if inputs.len() <= cohorts { 0 } else { cohorts };
        let mut digests = Vec::with_capacity(inputs.len());
        let mut contexts = Vec::with_capacity(4);
        let anchor = sha512(&self.anchor.canonical_payload());
        let mut first = 0;
        let digest = |(bytes, rows): (Vec<u8>, &[GroupedInput<'_>])| {
            let digest_clock = profile::start();
            let (ctx, words) = &inputs[frames.len()];
            self.check_location(ctx)?;
            open_frame(&bytes, CLAIMS, VERSION, cap(&limits))?;
            let grids = rows.iter().map(GroupedInput::grid).collect::<Vec<_>>();
            let hashes = cache.hashes(frames.len(), first, words)?;
            first += words.len();
            contexts.push(
                self.anchor
                    .joint_context_with_digests(ctx, &anchor, &hashes, &grids),
            );
            frames.push(bytes);
            if contexts.len() == 4 || frames.len() == inputs.len() {
                let hashes = frame_digests(&frames[digests.len()..], Vec::as_slice);
                digests.extend(contexts.drain(..).zip(hashes));
            }
            profile::add(profile::DIGEST, digest_clock);
            Ok(())
        };
        let complete = stream(
            depth,
            |push| stream(depth, pack, |part| push(unpack(part)?)),
            digest,
        )?;
        if !complete {
            session.close()?;
            return Ok(None);
        }
        Ok(Some(RetainedIndexed {
            tile: self,
            inputs,
            session,
            lanes: activations.lanes(),
            frames: frames.into(),
            digests,
            positions,
            schedules,
            limits,
        }))
    }

    /// Try the device encoder. On an unsupported layout or a tight
    /// restored budget the caller can retry with `indexed_claims`.
    pub fn try_indexed_claims(
        &self,
        backend: &dyn GpuKernelBackend,
        activations: &[Vec<u16>],
        diagonals: &[impl AsRef<[i32]>],
        limits: &WireLimits,
    ) -> Result<Option<Vec<u8>>, OboroError> {
        let a = self.anchor;
        let (plans, expanded) = self.indexed_plans(activations, None, limits)?;
        if plans.len() != diagonals.len() {
            return Err(invalid("wrong indexed position count"));
        }
        let mut positions = Vec::with_capacity(plans.len());
        for (plan, full) in plans.iter().zip(diagonals) {
            let (bounds, exponent) = plan.encoding_bounds();
            let products = full.as_ref();
            if products.len() != a.rows * bounds.len() {
                return Err(invalid("wrong indexed diagonal extent"));
            }
            positions.push(oboro_cuda::IndexedClaimPosition {
                bounds,
                exponent,
                products,
            });
        }
        let cap = cap(limits);
        if expanded > cap {
            return Ok(None);
        }
        let Some(payload) = backend.try_pack_indexed(a.rows, &positions)? else {
            return Ok(None);
        };
        let mut out = wire::begin_frame(CLAIMS, VERSION, payload.len(), cap)?;
        out.extend_from_slice(&payload);
        Ok(Some(out))
    }

    /// Issue a public frame with an independent grouping per output.
    /// Keep the complete products for the later indexed opening.
    pub fn indexed_claims(
        &self,
        activations: &[Vec<u16>],
        diagonals: &[impl AsRef<[i32]>],
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        let a = self.anchor;
        check_cohort(activations, a.k, limits)?;
        if activations.len() != diagonals.len() {
            return Err(invalid("wrong indexed position count"));
        }
        let cap = cap(limits);
        let mut out = wire::begin_frame(CLAIMS, VERSION, 0, cap)?;
        let mut remaining = cap - HEADER_BYTES;
        for (x, cells) in activations.iter().zip(diagonals) {
            let plan = GroupedDiagonals::new(a.weight_grid, &self.norms, x)?;
            let d = a.weight_grid.len() + Bf16DigitGrid::from_words(x)?.len() - 1;
            let cells = cells.as_ref();
            if cells.len() != a.rows * d {
                return Err(invalid("wrong indexed diagonal extent"));
            }
            charge_ranks(&mut remaining, a.rows)?;
            let mut buckets = BTreeMap::new();
            plan.group_rows(a.rows, cells, |o, s, claims| {
                let (rows, sums) = buckets.entry(s).or_insert_with(|| (Vec::new(), Vec::new()));
                rows.push(o);
                sums.extend_from_slice(claims);
            })?;
            let mut groups: Vec<_> = buckets.into_iter().collect();
            // The stable sort preserves mask order on ties.
            groups.sort_by_key(|(_, (rows, _))| Reverse(rows.len()));
            let mut ranks = vec![0; a.rows];
            for (rank, (_, (rows, _))) in groups.iter().enumerate() {
                let rank = rank as i32;
                for &o in rows {
                    ranks[o] = (rank >> 1) ^ -(rank & 1);
                }
            }
            if !packed::write(&mut out, &ranks, 1, cap + 1) {
                return Err(invalid("packed indexed ranks exceed limit"));
            }
            for (schedule, (_, sums)) in groups {
                charge_position(&mut remaining, 0, sums.len())?;
                check_size(out.len() + 2, cap)?;
                out.extend(schedule.mask().to_le_bytes());
                let width = schedule.mask().count_ones() as usize;
                if !packed::write(&mut out, &sums, width, cap + 1) {
                    return Err(invalid("packed indexed sums exceed limit"));
                }
            }
        }
        let size = (out.len() - HEADER_BYTES) as u64;
        out[8..16].copy_from_slice(&size.to_le_bytes());
        Ok(out)
    }
}

#[cfg(feature = "proving")]
fn read_rank_prefix(
    prefix: &[u8],
    rows: usize,
) -> Result<(Vec<u16>, [usize; INDEXED_RANKS]), OboroError> {
    let mut r = WireCursor::new(prefix);
    let mut ranks = vec![0; rows];
    let mut counts = [0; INDEXED_RANKS];
    let mut tmp = Vec::new();
    for block in ranks.chunks_mut(packed::BLOCK_ROWS) {
        if let Some(ones) = packed::read_binary(&mut r, block)? {
            counts[0] += block.len() - ones;
            counts[1] += ones;
        } else {
            packed::read_into(&mut r, block.len(), 1, &mut tmp)?;
            for (dst, &v) in block.iter_mut().zip(&tmp) {
                let rank = ((v << 1) ^ (v >> 31)) as u32 as usize;
                *counts
                    .get_mut(rank)
                    .ok_or_else(|| invalid("invalid resident mask directory"))? += 1;
                *dst = rank as u16;
            }
        }
    }
    if r.remaining() != 0 {
        return Err(invalid("invalid resident mask directory"));
    }
    Ok((ranks, counts))
}

#[cfg(all(test, feature = "proving"))]
#[test]
fn retained_ranks_match_the_canonical_decoder() {
    fn compare(prefix: &[u8], rows: usize) {
        let mut r = WireCursor::new(prefix);
        let reference = packed::read(&mut r, rows, 1).ok().and_then(|v| {
            let mut counts = [0; INDEXED_RANKS];
            let mut ranks = Vec::new();
            for x in v {
                let rank = ((x << 1) ^ (x >> 31)) as u32 as usize;
                *counts.get_mut(rank)? += 1;
                ranks.push(rank as u16);
            }
            (r.remaining() == 0).then_some((ranks, counts))
        });
        assert_eq!(
            read_rank_prefix(prefix, rows).ok(),
            reference,
            "{rows} rows, {prefix:?}"
        );
    }
    for rows in [1, 7, 8, 24, 31, 32, 63, 64, 255, 256, 257, 512, 8192] {
        let mut bytes = Vec::new();
        for m in 1..=INDEXED_RANKS + 1 {
            let ranks: Vec<_> = (0..rows)
                .map(|i| {
                    let r = ((i * 17 + 3) % m) as i32;
                    (r >> 1) ^ -(r & 1)
                })
                .collect();
            bytes.clear();
            assert!(packed::write(&mut bytes, &ranks, 1, 1 << 20));
            compare(&bytes, rows);
            compare(&bytes[..bytes.len() - 1], rows);
            bytes.push(0);
            compare(&bytes, rows);
        }
    }
    for n in 0..=256 {
        let mut raw = vec![1; 33];
        raw[1..].fill(0);
        let mut sparse = vec![33, n as u8, 0];
        for i in 0..n {
            let index = (i * 113) % 256;
            raw[1 + index / 8] |= 1 << (index % 8);
            sparse.push(index as u8);
        }
        sparse[3..].sort_unstable();
        compare(&raw, 256);
        compare(&sparse, 256);
        if n == 29 || n == 30 {
            for bytes in [&mut raw, &mut sparse] {
                for j in 0..bytes.len() {
                    compare(&bytes[..j], 256);
                    for i in 0..8 {
                        bytes[j] ^= 1 << i;
                        compare(bytes, 256);
                        bytes[j] ^= 1 << i;
                    }
                }
            }
        }
    }
}

// Only for device-issued bytes. Read the actual rank prefix and masks
// for the terminal relation, without reconstructing the signed sums.
#[cfg(feature = "proving")]
fn read_layout(
    encoded: &[u8],
    offsets: &[u32],
    rows: usize,
    plan: &GroupedDiagonals,
    schedules: &mut Schedules,
) -> Result<(Vec<u16>, Vec<u16>), OboroError> {
    let bad = || invalid("invalid resident mask directory");
    let prefix = encoded.get(..offsets[0] as usize).ok_or_else(bad)?;
    let (ranks, counts) = read_rank_prefix(prefix, rows)?;
    let used = counts.iter().rposition(|&n| n != 0).ok_or_else(bad)? + 1;
    if offsets[used..].iter().any(|&v| v != 0) {
        return Err(bad());
    }
    let mut ids = Vec::with_capacity(used);
    let mut previous = None;
    for (rank, &n) in counts[..used].iter().enumerate() {
        let end = if rank + 1 < used {
            offsets[rank + 1] as usize
        } else {
            encoded.len()
        };
        let group = encoded.get(offsets[rank] as usize..end).ok_or_else(bad)?;
        let mask = WireCursor::new(group).read_u16()?;
        let key = (Reverse(n), mask);
        let id = schedules.intern(plan.schedule(mask)?)?;
        if n == 0
            || previous.is_some_and(|p| p >= key)
            || ids.contains(&id)
            || group.len() < 2 + n.div_ceil(packed::BLOCK_ROWS) * mask.count_ones() as usize
        {
            return Err(bad());
        }
        previous = Some(key);
        ids.push(id);
    }
    Ok((ranks, ids))
}

fn charge_ranks(remaining: &mut usize, rows: usize) -> Result<(), OboroError> {
    *remaining = remaining
        .checked_sub(4 * rows)
        .ok_or_else(|| invalid("restored indexed ranks exceed limit"))?;
    Ok(())
}

pub(super) fn read_position(
    r: &mut WireCursor<'_>,
    remaining: &mut usize,
    plan: &GroupedDiagonals,
    rows: usize,
    mut visit: impl FnMut(DiagonalGroups, &[usize], &[i32]) -> Result<(), OboroError>,
) -> Result<Vec<u16>, OboroError> {
    charge_ranks(remaining, rows)?;
    check_size(rows.div_ceil(packed::BLOCK_ROWS), r.remaining())?;
    let ranks = packed::read(r, rows, 1)?;
    let mut groups = Vec::new();
    for (o, v) in ranks.into_iter().enumerate() {
        let rank = ((v << 1) ^ (v >> 31)) as u32 as usize;
        if rank >= rows {
            return Err(invalid("indexed rank outside tile"));
        }
        if groups.len() <= rank {
            groups.resize_with(rank + 1, Vec::new);
        }
        groups[rank].push(o);
    }
    let mut seen = BTreeSet::new();
    let mut previous = None;
    let mut words = vec![0; rows];
    let mut sums = Vec::new();
    for members in groups {
        let s = plan.schedule(r.read_u16()?)?;
        let key = (Reverse(members.len()), s.mask());
        if members.is_empty() || previous.is_some_and(|p| p >= key) || !seen.insert(s.mask()) {
            return Err(invalid("invalid indexed mask order or membership"));
        }
        previous = Some(key);
        let n = members.len();
        let width = s.mask().count_ones() as usize;
        charge_position(remaining, 0, n * width)?;
        check_size(width * n.div_ceil(packed::BLOCK_ROWS), r.remaining())?;
        packed::read_into(r, n, width, &mut sums)?;
        let rounded = plan.unverified_outputs(n, s, &sums)?;
        for (&o, y) in members.iter().zip(rounded) {
            words[o] = y;
        }
        visit(s, &members, &sums)?;
    }
    Ok(words)
}

#[cfg(all(test, feature = "proving"))]
#[test]
fn shared_row_hashes_respect_recuts_and_concurrent_readers() {
    use std::borrow::Cow;
    let rows = [0, 0x8000, 0x3f80, 0xbf80, 0x4100].map(|w| vec![w; 7]);
    let data = IndexedInputs::pack(&rows.each_ref().map(Vec::as_slice)).unwrap();
    let cache = IndexedActivationCache::new(&data);
    let at = |first: usize, count: usize| {
        let slice = &rows[first..first + count];
        let cached = cache.hashes(0, first, slice).unwrap();
        assert_eq!(cached.as_ref(), row_digests(slice, u16::to_le_bytes));
        cached
    };
    std::thread::scope(|s| {
        let left = s.spawn(|| at(0, 4));
        let right = at(0, 4);
        let other = left.join().unwrap();
        assert!(std::ptr::eq(other.as_ref(), right.as_ref()));
    });
    assert!(matches!(at(1, 4), Cow::Owned(_)));
    assert!(matches!(at(0, 3), Cow::Owned(_)));
    assert!(matches!(at(0, 4), Cow::Borrowed(_)));
    assert!(cache.hashes(5, 0, &rows).is_err());
}
