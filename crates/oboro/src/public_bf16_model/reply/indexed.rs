//! Experimental RFC 0024 session admission. No format detection from proof bytes.
use super::*;
use crate::public_bf16_projection::slices::{Cohort, RegisteredTile};

pub(super) struct IndexedSession<'a> {
    pub(super) slots: Vec<Vec<RegisteredTile<'a>>>,
    groups: Vec<usize>,
}

impl ModelRegistry {
    /// Union bound in bits for a public indexed session, conditional on
    /// valid public registration and the caller's independent catalog pin.
    pub fn indexed_session_interactive_bits(
        &self,
        requests: &[&ReplyRequest],
        limits: &WireLimits,
    ) -> Result<f64, OboroError> {
        self.session_bound(requests, |tile, count| {
            tile.indexed_interactive_error(count, limits)
        })
    }

    /// Verify a public RFC 0024 experiment, returning all replies and the
    /// interactive bit bound conditional on registration and binding.
    /// Independently trust both this registry and the norm registrar's SHA-512
    /// pin. Never take the pin from the supplied catalog or proof.
    pub fn verify_indexed_session<S: SingletonReceipts + Send>(
        &self,
        replies: &[SessionReply],
        trusted_pin: &[u8; 64],
        catalog: &[u8],
        open: impl FnMut(usize, usize) -> Result<S, Box<OboroError>>,
        openings: &mut impl SingletonReceipts,
        limits: &WireLimits,
    ) -> Result<(Vec<Vec<SingletonResult>>, f64), OboroError> {
        if !(1..=MAX_SESSION_REPLIES).contains(&replies.len()) {
            return Err(invalid("unsupported indexed session reply count"));
        }
        let mut slots: Vec<Vec<_>> = (0..PROJECTION_COUNT).map(|_| Vec::new()).collect();
        // from_registry walks these very slots and offsets in canonical order.
        for tile in RegisteredTile::from_registry(self, trusted_pin, catalog, limits)? {
            slots[tile.location().1 as usize].push(tile);
        }
        let indexed = IndexedSession {
            slots,
            groups: replies.iter().map(|(r, _)| r.groups()).collect(),
        };
        self.verify_session_inner(replies, open, openings, limits, Some(&indexed))
    }
}

impl IndexedSession<'_> {
    // The first projection depends only on the already authenticated embeddings.
    // Check both reads and its opening before replaying any dependent projection.
    pub(super) fn verify_entry<S: SingletonReceipts>(
        &self,
        registry: &ModelRegistry,
        replies: &[SessionReply<'_>],
        work: &mut [Vec<ReplayGroup<'_, S>>],
        sources: &mut [S],
        openings: &mut impl SingletonReceipts,
        limits: &WireLimits,
    ) -> Result<Vec<Vec<Vec<u16>>>, OboroError> {
        use crate::public_bf16_singleton::arithmetic::norm;

        // The 4096 x 4096 Query with at most eight digits fits a single tile.
        let [tile] = registry.tiles(ProjectionRole::Query(0))? else {
            return Err(invalid("wrong indexed entry tile count"));
        };
        let gamma = registry.gamma(NormRole::Input(0))?;
        let mut activations = Vec::with_capacity(sources.len());
        let mut frames = Vec::with_capacity(sources.len());
        let mut sources = sources.iter_mut();
        for ((request, embeddings), groups) in replies.iter().zip(work) {
            let mut remaining = Some(CLAIM_BYTES);
            for (g, group) in groups.iter_mut().enumerate() {
                let start = g * REPLY_GROUP_POSITIONS;
                let n = group.tokens.len();
                let rows = embeddings[start..start + n]
                    .iter()
                    .map(|(row, _)| norm(row, gamma, EPSILON_BITS))
                    .collect::<Result<Vec<_>, _>>()?;
                activations.push(rows);
                let first = read_claims(
                    &mut group.source,
                    0,
                    0,
                    n,
                    tile.rows,
                    limits,
                    &mut Some(CLAIM_BYTES),
                )?;
                let digest = raw_claims_frame_digest(&first);
                group.entry = Some((first, digest));
                let source = sources
                    .next()
                    .ok_or_else(|| invalid("missing entry group"))?;
                let bytes = read_claims(source, 0, 0, n, tile.rows, limits, &mut remaining)?;
                let context = registry.registered_tile_context(
                    request.group_sha512(registry.digest(), g)?,
                    0,
                    0,
                )?;
                frames.push((context, bytes, digest));
            }
        }
        let opening = openings.next_bounded_tile(0, 0, limits.max_obp_bytes.min(32 << 20))?;
        let shared = SharedCohortActivations::new(activations)?;
        self.verify_frames((0, 0), &shared, &frames, &opening, limits)?;
        Ok(shared.into_activations())
    }

    pub(super) fn verify_frames(
        &self,
        location: (usize, usize),
        shared: &SharedCohortActivations,
        frames: &[(PublicProjectionContext, Vec<u8>, [u8; 64])],
        opening: &[u8],
        limits: &WireLimits,
    ) -> Result<(), OboroError> {
        let (slot, tile) = location;
        let activations = shared.activations();
        let mut cohorts = Vec::with_capacity(frames.len());
        for ((context, frame, digest), inputs) in frames.iter().zip(activations) {
            // The RFC 0023 transcript checks its own reads. This also pins
            // them to the provisional words used by the earlier graph pass.
            if raw_claims_frame_digest(frame) != *digest {
                return Err(invalid("claims frame changed between replay and opening"));
            }
            cohorts.push(Cohort {
                context: *context,
                activations: inputs,
                frame,
            });
        }
        if activations.len() != frames.len() {
            return Err(invalid("wrong indexed reply group count"));
        }
        let replies = Cohort::split_replies(&cohorts, &self.groups)?;
        self.slots[slot][tile].verify_indexed_replay(&replies, opening, limits, Some(shared))?;
        Ok(())
    }
}

/// A group on the first pass, or one reply's groups for a tile on the second.
pub(super) const CLAIM_BYTES: usize = 1 << 30;

pub(super) fn read_claims(
    source: &mut impl SingletonReceipts,
    slot: u32,
    offset: u32,
    positions: usize,
    rows: usize,
    limits: &WireLimits,
    remaining: &mut Option<usize>,
) -> Result<Vec<u8>, OboroError> {
    let Some(left) = remaining else {
        return source.next_tile(slot, offset);
    };
    // Per row at most one rank, a mask, and 15 sums. A packed
    // scalar costs at most four bytes plus the block tag.
    let bound = (16 + positions * rows * (5 + 2 + 15 * 5))
        .min(limits.max_obp_bytes)
        .min(32 << 20)
        .min(*left);
    let bytes = source.next_bounded_tile(slot, offset, bound)?;
    if bytes.len() > bound {
        return Err(invalid("oversized indexed claims frame"));
    }
    *left -= bytes.len();
    Ok(bytes)
}

pub(super) fn check_entry_inputs(
    expected: &[Vec<Vec<u16>>],
    replay: &[Vec<Vec<Vec<u16>>>],
) -> Result<(), OboroError> {
    if replay.len() != expected.len()
        || replay
            .iter()
            .zip(expected)
            .any(|(group, rows)| group.first() != Some(rows))
    {
        return Err(invalid(
            "authenticated entry inputs differ from graph replay",
        ));
    }
    Ok(())
}

#[test]
fn entry_check_requires_the_exact_graph_inputs_in_order() {
    let inputs = vec![vec![vec![0, 7]], vec![vec![0x8000, 7]]];
    let mut groups = vec![vec![inputs[0].clone()], vec![inputs[1].clone()]];
    assert!(check_entry_inputs(&inputs, &groups).is_ok());
    assert!(check_entry_inputs(&inputs, &groups[..1]).is_err());
    groups.swap(0, 1);
    assert!(check_entry_inputs(&inputs, &groups).is_err());
    groups.swap(0, 1);
    groups[0][0][0][0] ^= 0x8000;
    assert!(check_entry_inputs(&inputs, &groups).is_err());
}
