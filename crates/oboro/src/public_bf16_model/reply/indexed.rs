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
    pub(super) fn verify_frames(
        &self,
        location: (usize, usize),
        activations: &[Vec<Vec<u16>>],
        frames: &[(PublicProjectionContext, Vec<u8>, [u8; 64])],
        opening: &[u8],
        limits: &WireLimits,
    ) -> Result<(), OboroError> {
        let (slot, tile) = location;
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
        self.slots[slot][tile].verify_indexed_opening(&replies, opening, limits)?;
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
