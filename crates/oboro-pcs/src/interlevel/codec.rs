//! The enclosing statement supplies the message counts, field and source
//! geometry. A Q44 opening is parsed only after its challenge barrier.
pub(super) mod batched;
use super::*;
use crate::merkle_q44::{CompactL0Layout, Q44VerificationPlan};
use oboro_core::wire::{WireCursor, WireError};

pub(super) fn check_size(size: u64, limits: &WireLimits) -> Result<usize, VerifyError> {
    if size > limits.max_obp_bytes as u64 {
        return Err(WireError::PayloadExceedsMaxSize {
            declared: size,
            max_allowed: limits.max_obp_bytes,
        }
        .into());
    }
    Ok(size as usize)
}

/// Validate an independently registered recursive source's level schedule,
/// field budget and minimum compact segment extents before preparing its opening claim.
/// This preflight counts transmitted bytes. Replay separately bounds the restored segments.
///
/// `l0_layout` may be supplied only for public `SourceKind::M31` sources (`ZK_TV0 == 0`).
pub fn validate_recursive_geometry_compact<F: ExtensionField>(
    levels: &[LigeritoLevelSpec],
    source_ids: &[u32],
    source_kind: SourceKind,
    l0_layout: Option<CompactL0Layout>,
    limits: &WireLimits,
) -> Result<(), VerifyError> {
    if l0_layout.is_some() && source_kind != SourceKind::M31 {
        return Err(invalid(
            "compact L0 zero-row omission requires public M31 source",
        ));
    }
    let geometry = segment_geometries::<F>(levels, source_ids, source_kind, limits)?;
    let last = &levels[levels.len() - 1];
    let mut total = (1u64 << last.log_cols) * F::WIRE_BYTES as u64;
    for (i, segment) in geometry.iter().enumerate() {
        let layout = if i == 0 { l0_layout } else { None };
        total += segment.compact_minimum_extent(layout, limits)? as u64;
        if i > 0 {
            total += 64 + 3 * u64::from(levels[i].log_rows) * F::WIRE_BYTES as u64;
        }
    }
    check_size(total, limits).map(|_| ())
}

/// Validate an independently registered recursive source's level schedule,
/// field budget and minimum segment extents before preparing its opening claim.
pub fn validate_recursive_geometry<F: ExtensionField>(
    levels: &[LigeritoLevelSpec],
    source_ids: &[u32],
    source_kind: SourceKind,
    limits: &WireLimits,
) -> Result<(), VerifyError> {
    let geometry = segment_geometries::<F>(levels, source_ids, source_kind, limits)?;
    // A nonempty leaf set and its missing siblings cover at least one path.
    // Include all scalar messages, before allocating enclosing public claims.
    let last = &levels[levels.len() - 1];
    let mut total = (1u64 << last.log_cols) * F::WIRE_BYTES as u64;
    for (i, segment) in geometry.iter().enumerate() {
        total += segment.minimum_extent(limits)? as u64;
        if i > 0 {
            total += 64 + 3 * u64::from(levels[i].log_rows) * F::WIRE_BYTES as u64;
        }
    }
    check_size(total, limits).map(|_| ())
}

pub(super) fn segment_geometries<F: ExtensionField>(
    levels: &[LigeritoLevelSpec],
    source_ids: &[u32],
    source_kind: SourceKind,
    limits: &WireLimits,
) -> Result<Vec<Q44SegmentGeometry>, VerifyError> {
    if levels.len() != source_ids.len()
        || levels.len().saturating_sub(1) > limits.max_sumcheck_blocks
    {
        return Err(invalid("invalid number of recursive levels or source IDs"));
    }
    require_composed_recursive_budget::<F>(levels, 0)?;
    levels
        .iter()
        .zip(source_ids)
        .enumerate()
        .map(|(i, (l, &id))| {
            let limbs = if i == 0 && source_kind == SourceKind::M31 {
                1
            } else {
                F::DEGREE
            };
            let rows = (1usize << l.log_rows)
                .checked_mul(limbs)
                .filter(|&n| n <= limits.max_active_rows as usize)
                .ok_or_else(|| invalid("too many physical rows"))?;
            if l.q_queries > MAX_OPENINGS
                || (i > 0 && l.log_rows > u32::from(limits.max_sumcheck_rounds))
            {
                return Err(invalid("recursive query or round count exceeds limits"));
            }
            let g = Q44SegmentGeometry {
                source_id: id,
                active_rows: rows as u32,
                tree_depth: (l.log_cols + l.blowup_bits) as u8,
                cap_depth: l.cap_depth as u8,
            };
            Ok(g)
        })
        .collect()
}

type ReductionRef<'a, F> = (&'a [u8; 64], &'a Q44OpeningBundle, &'a [[F; 3]]);

pub(super) enum ProofBody<'a, F> {
    Typed {
        reductions: Vec<ReductionRef<'a, F>>,
        terminal: &'a [F],
        terminal_opening: &'a Q44OpeningBundle,
    },
    Encoded(WireCursor<'a>),
    EncodedCompact {
        cur: WireCursor<'a>,
        l0_layout: Option<CompactL0Layout>,
    },
}

fn scalar<F: ExtensionField>(cursor: &mut WireCursor<'_>) -> Result<F, VerifyError> {
    F::read_le_bytes(cursor.read_exact(F::WIRE_BYTES)?)
        .ok_or_else(|| invalid("noncanonical recursive extension scalar"))
}

impl<'a, F: ExtensionField> ProofBody<'a, F> {
    pub(super) fn validate_typed_dimensions(
        &self,
        levels: &[LigeritoLevelSpec],
    ) -> Result<(), VerifyError> {
        if let Self::Typed {
            reductions,
            terminal,
            ..
        } = self
        {
            if terminal.len() != 1usize << levels[reductions.len()].log_cols
                || reductions
                    .iter()
                    .zip(&levels[1..])
                    .any(|(r, l)| r.2.len() != l.log_rows as usize)
            {
                return Err(invalid("recursive proof dimensions differ from schedule"));
            }
        }
        Ok(())
    }
    pub(super) fn root(&mut self, i: usize) -> Result<[u8; 64], VerifyError> {
        match self {
            Self::Typed { reductions, .. } => Ok(*reductions[i].0),
            Self::Encoded(c) | Self::EncodedCompact { cur: c, .. } => Ok(c.read_digest512()?),
        }
    }
    pub(super) fn opening(
        &mut self,
        i: usize,
        g: Q44SegmentGeometry,
        draws: &[usize],
        limits: &WireLimits,
    ) -> Result<(Cow<'a, Q44OpeningBundle>, Q44VerificationPlan), VerifyError> {
        match self {
            Self::Typed {
                reductions,
                terminal_opening,
                ..
            } => {
                let bundle = reductions.get(i).map_or(*terminal_opening, |r| r.1);
                Ok((
                    Cow::Borrowed(bundle),
                    Q44VerificationPlan::new(g.tree_depth, g.cap_depth, draws)?,
                ))
            }
            Self::Encoded(c) => {
                let (bundle, plan) = Q44OpeningBundle::decode_planned(c, g, draws, limits)?;
                Ok((Cow::Owned(bundle), plan))
            }
            Self::EncodedCompact { cur, l0_layout } => {
                let layout = if i == 0 { *l0_layout } else { None };
                let (bundle, plan) =
                    Q44OpeningBundle::decode_planned_compact(cur, g, draws, layout, limits)?;
                Ok((Cow::Owned(bundle), plan))
            }
        }
    }
    pub(super) fn rounds(
        &mut self,
        i: usize,
        count: usize,
    ) -> Result<Cow<'a, [[F; 3]]>, VerifyError> {
        match self {
            Self::Typed { reductions, .. } => Ok(Cow::Borrowed(reductions[i].2)),
            Self::Encoded(c) | Self::EncodedCompact { cur: c, .. } => {
                let rows = (0..count)
                    .map(|_| Ok([scalar(c)?, scalar(c)?, scalar(c)?]))
                    .collect::<Result<Vec<_>, VerifyError>>()?;
                Ok(Cow::Owned(rows))
            }
        }
    }
    pub(super) fn terminal(&mut self, count: usize) -> Result<Cow<'a, [F]>, VerifyError> {
        match self {
            Self::Typed { terminal, .. } => Ok(Cow::Borrowed(terminal)),
            Self::Encoded(c) | Self::EncodedCompact { cur: c, .. } => Ok(Cow::Owned(
                (0..count).map(|_| scalar(c)).collect::<Result<_, _>>()?,
            )),
        }
    }
    pub(super) fn finish(self) -> Result<(), VerifyError> {
        match self {
            Self::Encoded(c) | Self::EncodedCompact { cur: c, .. } => c.ensure_empty(None)?,
            Self::Typed { .. } => {}
        }
        Ok(())
    }
}

impl<F: ExtensionField> PublicRecursiveProof<F> {
    /// Encode a public recursive component body in protocol order. The
    /// registered schedule determines every scalar count and segment geometry.
    /// The receiver authenticates the canonical Q44 frontiers during replay.
    pub fn encode(
        &self,
        levels: &[LigeritoLevelSpec],
        source_ids: &[u32],
        source_kind: SourceKind,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, VerifyError> {
        let geometries = segment_geometries::<F>(levels, source_ids, source_kind, limits)?;
        let last = levels.len() - 1;
        if self.reductions.len() != last || self.terminal.len() != 1usize << levels[last].log_cols {
            return Err(invalid("recursive proof dimensions differ from schedule"));
        }
        let mut bytes = (self.terminal.len() * F::WIRE_BYTES) as u64;
        for (i, r) in self.reductions.iter().enumerate() {
            if r.rounds.len() != levels[i + 1].log_rows as usize {
                return Err(invalid("recursive round count differs from schedule"));
            }
            bytes += 64 + (r.rounds.len() * 3 * F::WIRE_BYTES) as u64;
        }
        // Check the whole wire extent before reserving or writing any body.
        for (segment, &g) in self
            .reductions
            .iter()
            .map(|r| &r.predecessor_opening)
            .chain(std::iter::once(&self.terminal_opening))
            .zip(&geometries)
        {
            if Q44SegmentGeometry::from_bundle(segment) != g {
                return Err(invalid("opening metadata differs from registered level"));
            }
            bytes = bytes.saturating_add(segment.structural_bytes(limits)? as u64);
        }
        let mut out = Vec::with_capacity(check_size(bytes, limits)?);
        for r in &self.reductions {
            out.extend_from_slice(&r.successor_root);
            r.predecessor_opening.write_segment(&mut out);
            for &v in r.rounds.iter().flatten() {
                v.write_le_bytes(&mut out);
            }
        }
        for &v in &self.terminal {
            v.write_le_bytes(&mut out);
        }
        self.terminal_opening.write_segment(&mut out);
        debug_assert_eq!(out.len() as u64, bytes);
        Ok(out)
    }

    /// Append a compact lossless recursive component body directly into `out`.
    ///
    /// Compact segments omit derivable Q44 metadata/frontiers, pack canonical
    /// `M31` cells at 31 bits/cell, and (for public `SourceKind::M31` sources
    /// with `Some(l0_layout)`) omit known-zero level-zero padding rows. Every
    /// omitted row is verified to be `M31::ZERO` fail-closed before emission.
    pub fn encode_compact_into(
        &self,
        levels: &[LigeritoLevelSpec],
        source_ids: &[u32],
        source_kind: SourceKind,
        l0_layout: Option<CompactL0Layout>,
        limits: &WireLimits,
        out: &mut Vec<u8>,
    ) -> Result<(), VerifyError> {
        if l0_layout.is_some() && source_kind != SourceKind::M31 {
            return Err(invalid(
                "compact L0 zero-row omission requires public M31 source",
            ));
        }
        let geometries = segment_geometries::<F>(levels, source_ids, source_kind, limits)?;
        let last = levels.len() - 1;
        if self.reductions.len() != last || self.terminal.len() != 1usize << levels[last].log_cols {
            return Err(invalid("recursive proof dimensions differ from schedule"));
        }
        let mut bytes = (self.terminal.len() * F::WIRE_BYTES) as u64;
        for (i, r) in self.reductions.iter().enumerate() {
            if r.rounds.len() != levels[i + 1].log_rows as usize {
                return Err(invalid("recursive round count differs from schedule"));
            }
            bytes += 64 + (r.rounds.len() * 3 * F::WIRE_BYTES) as u64;
        }
        for (i, (segment, &g)) in self
            .reductions
            .iter()
            .map(|r| &r.predecessor_opening)
            .chain(std::iter::once(&self.terminal_opening))
            .zip(&geometries)
            .enumerate()
        {
            if Q44SegmentGeometry::from_bundle(segment) != g {
                return Err(invalid("opening metadata differs from registered level"));
            }
            let layout = if i == 0 { l0_layout } else { None };
            bytes = bytes.saturating_add(segment.compact_structural_bytes(layout, limits)? as u64);
        }
        let start = out.len();
        out.reserve(check_size(bytes, limits)?);
        for (i, r) in self.reductions.iter().enumerate() {
            out.extend_from_slice(&r.successor_root);
            let layout = if i == 0 { l0_layout } else { None };
            r.predecessor_opening.write_segment_compact(layout, out);
            for &v in r.rounds.iter().flatten() {
                v.write_le_bytes(out);
            }
        }
        for &v in &self.terminal {
            v.write_le_bytes(out);
        }
        self.terminal_opening.write_segment_compact(None, out);
        debug_assert_eq!((out.len() - start) as u64, bytes);
        Ok(())
    }

    /// Encode a compact lossless recursive component body into a fresh buffer.
    pub fn encode_compact(
        &self,
        levels: &[LigeritoLevelSpec],
        source_ids: &[u32],
        source_kind: SourceKind,
        l0_layout: Option<CompactL0Layout>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, VerifyError> {
        let mut out = Vec::new();
        self.encode_compact_into(levels, source_ids, source_kind, l0_layout, limits, &mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
mod tests;
