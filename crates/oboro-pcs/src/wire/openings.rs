//! RFC-0001 Section 5. Structural decoding yields opening data whose source, query set,
//! and root still require authentication against the verifier's independent transcript.

use super::VerifyError;
use crate::Q44OpeningBundle;
use oboro_core::{WireCursor, WireError, WireLimits};

// 10 geometry bytes, at least one bitmap byte, u64 popcount, two vector
// counts, one salt, and at least one canonical base-field element.
const MIN_SEGMENT_BYTES: usize = 10 + 1 + 8 + 4 + 4 + 64 + 4;

// A source can span several segments (including multiple requests or fold levels).
// Bound the u32 count by the section's public byte budget.
fn max_segments(limits: &WireLimits) -> usize {
    (limits.max_obp_bytes.saturating_sub(4) / MIN_SEGMENT_BYTES).min(u32::MAX as usize)
}

/// Q44 segments in protocol order. Each segment carries only its unique queried columns.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q44DeduplicatedProof {
    pub segments: Vec<Q44OpeningBundle>,
}

impl Q44DeduplicatedProof {
    /// Encode the u32-counted sequence of structurally checked segments.
    pub fn encode_section_body(&self, limits: &WireLimits) -> Result<Vec<u8>, VerifyError> {
        if self.segments.len() > max_segments(limits) {
            return Err(WireError::VectorLengthExceeded {
                declared: self.segments.len(),
                max_allowed: max_segments(limits),
            }
            .into());
        }
        let mut size = 4u64;
        for segment in &self.segments {
            size = size.saturating_add(segment.structural_bytes(limits)? as u64);
        }
        let size = check_size(size, limits)?;
        let mut out = Vec::with_capacity(size);
        out.extend_from_slice(&(self.segments.len() as u32).to_le_bytes());
        for segment in &self.segments {
            segment.write_segment(&mut out);
        }
        debug_assert_eq!(size, out.len());
        Ok(out)
    }

    /// Parse each complete segment and reject trailing bytes. To verify a proof, check the
    /// expected segment sequence and call [`Q44OpeningBundle::verify_segment`] for each entry.
    pub fn decode_section_body(
        mut body: WireCursor<'_>,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        check_size(body.remaining() as u64, limits)?;
        let count = body.read_count_bounded(max_segments(limits), MIN_SEGMENT_BYTES)?;
        let mut segments = Vec::with_capacity(count);
        for _ in 0..count {
            segments.push(Q44OpeningBundle::read_structural_segment(
                &mut body, limits,
            )?);
        }
        body.ensure_empty(Some(5))?;
        Ok(Self { segments })
    }
}

fn check_size(size: u64, limits: &WireLimits) -> Result<usize, WireError> {
    if size > limits.max_obp_bytes as u64 {
        return Err(WireError::PayloadExceedsMaxSize {
            declared: size,
            max_allowed: limits.max_obp_bytes,
        });
    }
    Ok(size as usize)
}
