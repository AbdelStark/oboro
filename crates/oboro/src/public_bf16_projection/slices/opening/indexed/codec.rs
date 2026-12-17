//! OBIC v1. A position has one packed rank per live output row, then
//! one mask and one packed matrix per rank, in order of original rows.
use super::*;
#[cfg(feature = "proving")]
use oboro_cuda::INDEXED_RANKS;
#[cfg(feature = "proving")]
use oboro_ir::native_fp::input_slices::{GroupedInput, IndexedInputs};
use std::cmp::Reverse;
use std::collections::BTreeSet;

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
            .spawn_scoped(scope, move || rx.into_iter().try_for_each(consume))
            .map_err(|_| invalid("cannot start indexed frame worker"))?;
        let result = produce(&mut |part| {
            tx.send(part)
                .map_err(|_| invalid("indexed frame worker stopped"))
        });
        drop(tx);
        worker
            .join()
            .map_err(|_| invalid("indexed frame worker panicked"))??;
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
        self.try_resident_indexed_claims_into(session, inputs, activations, limits, &mut [])
    }

    /// Take spare public frame storage in cohort order. The encoder ignores
    /// previous contents and may consume buffers even on retry or error.
    pub fn try_resident_indexed_claims_into<'a, 'd>(
        &'a self,
        mut session: oboro_cuda::IndexedSession<'d>,
        inputs: &'a [(PublicProjectionContext, &'a [Vec<u16>])],
        activations: &'a IndexedInputs<'_>,
        limits: &WireLimits,
        storage: &mut [Vec<u8>],
    ) -> Result<Option<RetainedIndexed<'a, 'd>>, OboroError> {
        if !(1..=MAX_SESSION_REPLIES * MAX_REPLY_COHORTS).contains(&inputs.len()) {
            return Err(invalid("wrong indexed group count"));
        }
        let limits = opening_limits(limits)?;
        let mut frames = Vec::with_capacity(inputs.len());
        let mut positions = Vec::new();
        let mut schedules = Schedules::default();
        let mut unpack = |part: PackedFrame<'a>| {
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
            Ok::<_, OboroError>((part.bytes, part.rows))
        };

        // Keep CUDA on the caller. Only immutable final frames cross the queue.
        let cohorts = (session.pack_limit() / MAX_POSITIONS).clamp(1, 8);
        let pack = |emit: &mut Emit<'_, PackedFrame<'a>>| {
            let mut spare = storage.iter_mut();
            let mut prepared = activations.rows();
            let cap = cap(&limits);
            for chunk in inputs.chunks(cohorts) {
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
                let Some(mut remaining) = session.pack(self.anchor.rows, &bounds, layout)? else {
                    return Ok(false);
                };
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
                    let buffer = spare.next().map(std::mem::take).unwrap_or_default();
                    let mut bytes = wire::begin_frame_into(buffer, CLAIMS, VERSION, len, cap)?;
                    bytes.extend_from_slice(&start[..len]);
                    emit(PackedFrame {
                        inputs: xs,
                        rows,
                        plans,
                        layout: frame_layout.to_vec(),
                        bytes,
                    })?;
                }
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
        let digest = |(bytes, rows): (Vec<u8>, &[GroupedInput<'_>])| {
            let (ctx, words) = &inputs[frames.len()];
            self.check_location(ctx)?;
            open_frame(&bytes, CLAIMS, VERSION, cap(&limits))?;
            let grids = rows.iter().map(GroupedInput::grid).collect::<Vec<_>>();
            contexts.push(self.anchor.joint_context(ctx, words, &grids));
            frames.push(bytes);
            if contexts.len() == 4 || frames.len() == inputs.len() {
                let hashes = frame_digests(&frames[digests.len()..], Vec::as_slice);
                digests.extend(contexts.drain(..).zip(hashes));
            }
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
    let mut r = WireCursor::new(prefix);
    let mut ranks = Vec::with_capacity(rows);
    let mut counts = [0usize; INDEXED_RANKS];
    let mut used = 0;
    for v in packed::read(&mut r, rows, 1)? {
        let rank = ((v << 1) ^ (v >> 31)) as u32 as usize;
        *counts.get_mut(rank).ok_or_else(bad)? += 1;
        used = used.max(rank + 1);
        ranks.push(rank as u16);
    }
    if r.remaining() != 0 || offsets[used..].iter().any(|&v| v != 0) {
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
