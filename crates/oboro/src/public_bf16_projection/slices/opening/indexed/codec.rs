//! OBIC v1. A position has one packed rank per live output row, then
//! one mask and one packed matrix per rank, in order of original rows.
use super::*;
use std::cmp::Reverse;
use std::collections::BTreeSet;

#[cfg(feature = "proving")]
impl RegisteredTile<'_> {
    fn indexed_plans(
        &self,
        activations: &[Vec<u16>],
        limits: &WireLimits,
    ) -> Result<(Vec<GroupedDiagonals>, usize), OboroError> {
        let a = self.anchor;
        check_cohort(activations, a.k, limits)?;
        let mut expanded = HEADER_BYTES;
        let mut plans = Vec::with_capacity(activations.len());
        for x in activations {
            let plan = GroupedDiagonals::new(a.weight_grid, &self.norms, x)?;
            // One rank, at most one mask per row and at most d sums.
            expanded += a.rows * (6 + 4 * plan.encoding_bounds().0.len());
            plans.push(plan);
        }
        Ok((plans, expanded))
    }

    /// Pack the next cohort from the same resident tile. Nothing may be
    /// published until every cohort fits this route.
    pub fn try_resident_indexed_claims(
        &self,
        session: &mut dyn oboro_cuda::IndexedProducts<'_>,
        activations: &[Vec<u16>],
        limits: &WireLimits,
    ) -> Result<Option<Vec<u8>>, OboroError> {
        let (plans, expanded) = self.indexed_plans(activations, limits)?;
        let cap = cap(limits);
        if expanded > cap {
            return Ok(None);
        }
        let positions: Vec<_> = plans
            .iter()
            .map(GroupedDiagonals::encoding_bounds)
            .collect();
        let Some(payload) = session.pack(self.anchor.rows, &positions)? else {
            return Ok(None);
        };
        let mut out = wire::begin_frame(CLAIMS, VERSION, payload.len(), cap)?;
        out.extend_from_slice(payload);
        Ok(Some(out))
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
        let (plans, expanded) = self.indexed_plans(activations, limits)?;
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
