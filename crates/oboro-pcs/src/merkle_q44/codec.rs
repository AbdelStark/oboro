//! Canonical RFC-0001 Section 5 segment codec. Each segment starts with 10 bytes
//! of source and tree geometry. The fixed frontier bitmap and its u64 popcount
//! follow, then the two u32-counted digest vectors and flat canonical M31 columns.

use super::{MerkleError, Q44OpeningBundle, Q44QueryPlan, LEAF_SALT_BYTES};
use crate::wire::{VerifyError, MAX_OPENINGS};
use oboro_core::{WireCursor, WireError, WireLimits, M31, M31_PRIME};

const GEOMETRY_BYTES: usize = 4 + 4 + 1 + 1;
const DIGEST_BYTES: usize = 64;
const MASK31: u64 = 0x7fff_ffff;

/// Public, non-blinded level-zero physical row occupancy for `SourceKind::M31` (`ZK_TV0 == 0`).
///
/// Physical row `d * high_stride + h` (`0 <= d < logical_digits.next_power_of_two()`,
/// `0 <= h < high_stride`) is transmitted iff `d < logical_digits && h < occupied_high`.
/// Every omitted physical row is known zero padding and is reinserted as `M31::ZERO`
/// prior to `SaltedMerkleTree512` leaf hashing against the unchanged registered root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompactL0Layout {
    pub logical_digits: usize,
    pub high_stride: usize,
    pub occupied_high: usize,
}

impl CompactL0Layout {
    /// Validate layout consistency with `active_rows` and return the number of
    /// transmitted occupied physical rows per opened column.
    pub fn validate(self, active_rows: u32) -> Result<usize, VerifyError> {
        if self.logical_digits == 0
            || self.high_stride == 0
            || !self.high_stride.is_power_of_two()
            || self.occupied_high == 0
            || self.occupied_high > self.high_stride
            || self
                .logical_digits
                .checked_next_power_of_two()
                .and_then(|d| d.checked_mul(self.high_stride))
                != Some(active_rows as usize)
        {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "invalid compact L0 row occupancy layout",
            }
            .into());
        }
        Ok(self.logical_digits * self.occupied_high)
    }

    /// Number of occupied rows transmitted per column when valid.
    pub const fn transmitted_rows(self) -> usize {
        self.logical_digits * self.occupied_high
    }
}

#[inline]
const fn packed_m31_bytes(count: u64) -> u64 {
    (count * 31).div_ceil(8)
}

/// Zero-allocation 31-bit canonical `M31` bit-packer (8 cells <-> 31 bytes fast path).
struct M31Packer31 {
    buf: [u32; 8],
    len: usize,
}

impl M31Packer31 {
    const fn new() -> Self {
        Self {
            buf: [0; 8],
            len: 0,
        }
    }

    #[inline]
    fn push(&mut self, value: M31, out: &mut Vec<u8>) {
        self.buf[self.len] = value.value();
        self.len += 1;
        if self.len == 8 {
            Self::flush_eight(&self.buf, out);
            self.len = 0;
        }
    }

    #[inline]
    fn push_slice(&mut self, values: &[M31], out: &mut Vec<u8>) {
        if self.len == 0 {
            let mut chunks = values.chunks_exact(8);
            for c in &mut chunks {
                let raw = [
                    c[0].value(),
                    c[1].value(),
                    c[2].value(),
                    c[3].value(),
                    c[4].value(),
                    c[5].value(),
                    c[6].value(),
                    c[7].value(),
                ];
                Self::flush_eight(&raw, out);
            }
            for &v in chunks.remainder() {
                self.push(v, out);
            }
        } else {
            for &v in values {
                self.push(v, out);
            }
        }
    }

    #[inline]
    fn flush_eight(v: &[u32; 8], out: &mut Vec<u8>) {
        let (v0, v1, v2, v3) = (
            u64::from(v[0]),
            u64::from(v[1]),
            u64::from(v[2]),
            u64::from(v[3]),
        );
        let (v4, v5, v6, v7) = (
            u64::from(v[4]),
            u64::from(v[5]),
            u64::from(v[6]),
            u64::from(v[7]),
        );
        let w0 = v0 | (v1 << 31) | (v2 << 62);
        let w1 = (v2 >> 2) | (v3 << 29) | (v4 << 60);
        let w2 = (v4 >> 4) | (v5 << 27) | (v6 << 58);
        let w3 = (v6 >> 6) | (v7 << 25);
        out.extend_from_slice(&w0.to_le_bytes());
        out.extend_from_slice(&w1.to_le_bytes());
        out.extend_from_slice(&w2.to_le_bytes());
        out.extend_from_slice(&w3.to_le_bytes()[..7]);
    }

    fn finish(self, out: &mut Vec<u8>) {
        let (mut pending, mut used) = (0u64, 0u32);
        for &v in &self.buf[..self.len] {
            pending |= u64::from(v) << used;
            used += 31;
            while used >= 8 {
                out.push(pending as u8);
                pending >>= 8;
                used -= 8;
            }
        }
        if used > 0 {
            out.push(pending as u8);
        }
    }
}

/// Streaming 31-bit canonical `M31` unpacker rejecting `M31_PRIME` (`0x7fff_ffff`)
/// and any nonzero trailing padding bits.
struct M31Unpacker31<'a> {
    chunks: std::slice::ChunksExact<'a, u8>,
    tail: &'a [u8],
    full_chunks_remaining: usize,
    tail_count: usize,
    buf: [M31; 8],
    pos: usize,
    len: usize,
    tail_done: bool,
}

impl<'a> M31Unpacker31<'a> {
    fn new(bytes: &'a [u8], count: usize) -> Result<Self, VerifyError> {
        let expected = packed_m31_bytes(count as u64) as usize;
        if bytes.len() != expected {
            return Err(WireError::UnexpectedEof {
                needed: expected,
                remaining: bytes.len(),
            }
            .into());
        }
        let full_chunks = count / 8;
        let split = full_chunks * 31;
        let (head, tail) = bytes.split_at(split);
        Ok(Self {
            chunks: head.chunks_exact(31),
            tail,
            full_chunks_remaining: full_chunks,
            tail_count: count % 8,
            buf: [M31::ZERO; 8],
            pos: 0,
            len: 0,
            tail_done: false,
        })
    }

    #[inline]
    fn unpack_chunk(chunk: &[u8], dst: &mut [M31]) -> Result<(), VerifyError> {
        let w0 = u64::from_le_bytes(chunk[0..8].try_into().expect("8 bytes"));
        let w1 = u64::from_le_bytes(chunk[8..16].try_into().expect("8 bytes"));
        let w2 = u64::from_le_bytes(chunk[16..24].try_into().expect("8 bytes"));
        let mut last = [0u8; 8];
        last[..7].copy_from_slice(&chunk[24..31]);
        let w3 = u64::from_le_bytes(last);
        let raw = [
            (w0 & MASK31) as u32,
            ((w0 >> 31) & MASK31) as u32,
            (((w0 >> 62) | (w1 << 2)) & MASK31) as u32,
            ((w1 >> 29) & MASK31) as u32,
            (((w1 >> 60) | (w2 << 4)) & MASK31) as u32,
            ((w2 >> 27) & MASK31) as u32,
            (((w2 >> 58) | (w3 << 6)) & MASK31) as u32,
            ((w3 >> 25) & MASK31) as u32,
        ];
        if (raw[0] == M31_PRIME)
            | (raw[1] == M31_PRIME)
            | (raw[2] == M31_PRIME)
            | (raw[3] == M31_PRIME)
            | (raw[4] == M31_PRIME)
            | (raw[5] == M31_PRIME)
            | (raw[6] == M31_PRIME)
            | (raw[7] == M31_PRIME)
        {
            return Err(WireError::NonCanonicalM31 { raw: M31_PRIME }.into());
        }
        for (out, r) in dst.iter_mut().zip(raw) {
            *out = M31::new(r);
        }
        Ok(())
    }

    fn refill(&mut self) -> Result<(), VerifyError> {
        if self.full_chunks_remaining > 0 {
            let chunk = self.chunks.next().expect("checked 31-byte chunk");
            self.full_chunks_remaining -= 1;
            Self::unpack_chunk(chunk, &mut self.buf)?;
            self.pos = 0;
            self.len = 8;
            return Ok(());
        }
        if !self.tail_done {
            self.tail_done = true;
            let (mut acc, mut avail, mut at) = (0u64, 0u32, 0usize);
            for dst in self.buf.iter_mut().take(self.tail_count) {
                while avail < 31 {
                    acc |= u64::from(self.tail[at]) << avail;
                    at += 1;
                    avail += 8;
                }
                let raw = (acc & MASK31) as u32;
                *dst =
                    M31::from_canonical_checked(raw).ok_or(WireError::NonCanonicalM31 { raw })?;
                acc >>= 31;
                avail -= 31;
            }
            debug_assert_eq!(at, self.tail.len());
            if acc != 0 {
                return Err(VerifyError::MalformedPayload {
                    reason: "nonzero compact M31 padding",
                });
            }
            self.pos = 0;
            self.len = self.tail_count;
            return Ok(());
        }
        Err(WireError::UnexpectedEof {
            needed: 1,
            remaining: 0,
        }
        .into())
    }

    #[inline]
    fn next_m31(&mut self) -> Result<M31, VerifyError> {
        if self.pos == self.len {
            self.refill()?;
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        Ok(v)
    }

    #[inline]
    fn unpack_slice(&mut self, dst: &mut [M31]) -> Result<(), VerifyError> {
        if self.pos == self.len {
            let mut out_chunks = dst.chunks_exact_mut(8);
            for out_chunk in &mut out_chunks {
                if self.full_chunks_remaining > 0 {
                    let chunk = self.chunks.next().expect("checked 31-byte chunk");
                    self.full_chunks_remaining -= 1;
                    Self::unpack_chunk(chunk, out_chunk)?;
                } else {
                    for slot in out_chunk {
                        *slot = self.next_m31()?;
                    }
                }
            }
            for slot in out_chunks.into_remainder() {
                *slot = self.next_m31()?;
            }
        } else {
            for slot in dst {
                *slot = self.next_m31()?;
            }
        }
        Ok(())
    }

    fn finish(mut self) -> Result<(), VerifyError> {
        if self.pos == self.len && self.full_chunks_remaining == 0 && !self.tail_done {
            self.refill()?;
        }
        if self.pos != self.len || self.full_chunks_remaining != 0 || !self.tail_done {
            return Err(VerifyError::MalformedPayload {
                reason: "unconsumed compact M31 elements",
            });
        }
        Ok(())
    }
}

/// Authenticated model or witness geometry expected for one Section 5 segment.
/// Query indices come separately from the transcript after its PCS root barrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q44SegmentGeometry {
    pub source_id: u32,
    pub active_rows: u32,
    pub tree_depth: u8,
    pub cap_depth: u8,
}

/// Canonical traversal shared by segments with identical authenticated tree/cap
/// depths and transcript-derived draws. Each verification checks its own source,
/// row count, frontier, salts, columns, siblings, byte budget and expected root.
pub struct Q44VerificationPlan(Q44QueryPlan);

/// Reusable space for the opened leaves' SHA-512 digests and their parents.
/// One scratch area is sufficient for any number of sequential segments.
#[derive(Default)]
pub struct Q44VerificationScratch {
    hashes: Vec<[u8; 64]>,
}

impl Q44VerificationPlan {
    /// Validate public tree/cap dimensions before any challenge is drawn.
    pub fn validate_geometry(tree_depth: u8, cap_depth: u8) -> Result<(), VerifyError> {
        Q44QueryPlan::bitmap_len_for_geometry(u32::from(tree_depth), u32::from(cap_depth))?;
        Ok(())
    }

    pub fn new(
        tree_depth: u8,
        cap_depth: u8,
        query_indices: &[usize],
    ) -> Result<Self, VerifyError> {
        check_count(query_indices.len(), MAX_OPENINGS)?;
        Ok(Self(Q44QueryPlan::new(
            tree_depth.into(),
            cap_depth.into(),
            query_indices,
        )?))
    }

    /// The canonical ascending distinct indices used for opening and column algebra.
    /// The security budget uses the original transcript draw count, including repeats.
    pub fn indices(&self) -> &[usize] {
        self.0.indices()
    }

    /// Authenticate this segment using the selected CPU SHA-512 implementation.
    pub fn verify_segment(
        &self,
        bundle: &Q44OpeningBundle,
        expected: Q44SegmentGeometry,
        root: &[u8; 64],
        limits: &WireLimits,
        scratch: &mut Q44VerificationScratch,
    ) -> Result<(), VerifyError> {
        self.verify_with::<super::MerkleCompressor>(bundle, expected, root, limits, scratch)
    }

    /// Authenticate using portable SHA-512 for both salted leaves and internal nodes.
    pub fn verify_segment_scalar(
        &self,
        bundle: &Q44OpeningBundle,
        expected: Q44SegmentGeometry,
        root: &[u8; 64],
        limits: &WireLimits,
        scratch: &mut Q44VerificationScratch,
    ) -> Result<(), VerifyError> {
        self.verify_with::<oboro_core::sha512::ScalarSha512>(
            bundle, expected, root, limits, scratch,
        )
    }

    fn verify_with<C: oboro_core::sha512::Sha512Compress>(
        &self,
        bundle: &Q44OpeningBundle,
        expected: Q44SegmentGeometry,
        root: &[u8; 64],
        limits: &WireLimits,
        scratch: &mut Q44VerificationScratch,
    ) -> Result<(), VerifyError> {
        expected.check_expected(Q44SegmentGeometry::from_bundle(bundle))?;
        bundle.structural_bytes(limits)?;
        Ok(self
            .0
            .authenticate::<C>(bundle, root, &mut scratch.hashes)?)
    }
}

impl Q44SegmentGeometry {
    /// Compute the exact canonical byte count from authenticated geometry
    /// and raw draws before allocating or accessing any opened column.
    pub fn planned_bytes(self, draws: &[usize], limits: &WireLimits) -> Result<usize, VerifyError> {
        self.layout(draws, limits, None).map(|(_, n)| n)
    }

    fn read(cur: &mut WireCursor<'_>) -> Result<Self, WireError> {
        Ok(Self {
            source_id: cur.read_u32()?,
            active_rows: cur.read_u32()?,
            tree_depth: cur.read_u8()?,
            cap_depth: cur.read_u8()?,
        })
    }

    pub(crate) fn from_bundle(bundle: &Q44OpeningBundle) -> Self {
        Self {
            source_id: bundle.source_id,
            active_rows: bundle.active_rows,
            tree_depth: bundle.tree_depth,
            cap_depth: bundle.cap_depth,
        }
    }

    fn check_expected(self, actual: Self) -> Result<(), MerkleError> {
        if actual != self {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "Q44 segment differs from expected source or tree geometry",
            });
        }
        Ok(())
    }

    fn wire_bytes(self, bitmap_bytes: usize, siblings: usize, leaves: usize) -> u64 {
        // d <= 30, q_open <= 8192, active_rows fits u32. All products fit u64.
        (GEOMETRY_BYTES + 8 + 4 + 4) as u64
            + bitmap_bytes as u64
            + siblings as u64 * DIGEST_BYTES as u64
            + leaves as u64 * (LEAF_SALT_BYTES as u64 + u64::from(self.active_rows) * 4)
    }

    fn compact_wire_bytes(siblings: usize, leaves: usize, transmitted_rows: usize) -> u64 {
        siblings as u64 * DIGEST_BYTES as u64
            + leaves as u64 * LEAF_SALT_BYTES as u64
            + packed_m31_bytes(leaves as u64 * transmitted_rows as u64)
    }

    fn checked_bitmap_len(self, limits: &WireLimits) -> Result<usize, VerifyError> {
        if self.active_rows == 0 {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "Q44 columns must contain at least one active row",
            }
            .into());
        }
        check_count(self.active_rows as usize, limits.max_active_rows as usize)?;
        Ok(Q44QueryPlan::bitmap_len_for_geometry(
            self.tree_depth.into(),
            self.cap_depth.into(),
        )?)
    }

    fn frontier_siblings(
        self,
        bitmap: &[u8],
        roots: u64,
        limits: &WireLimits,
    ) -> Result<u64, MerkleError> {
        // Bitmap length and both depths have already been checked. The last byte may
        // have high padding bits for frontiers with fewer than eight subtrees.
        let upper_depth = self.tree_depth - self.cap_depth;
        let bits = 1u32 << upper_depth;
        let used = bits % 8;
        if roots == 0
            || roots > u64::from(bits)
            || roots > limits.max_q44_unique_leaves.min(MAX_OPENINGS) as u64
            || (used != 0 && bitmap[bitmap.len() - 1] >> used != 0)
            || bitmap
                .iter()
                .map(|b| u64::from(b.count_ones()))
                .sum::<u64>()
                != roots
        {
            return Err(MerkleError::Q44FrontierMalformed);
        }

        // The bitmap fixes every occupied path from the cap up to the root. The
        // first path has upper_depth edges; each subsequent path adds exactly the
        // edges below its first disagreement with the preceding occupied index.
        let mut edges = u64::from(upper_depth);
        let mut previous: Option<u32> = None;
        for (i, &byte) in bitmap.iter().enumerate() {
            let mut occupied = byte;
            while occupied != 0 {
                let index = 8 * i as u32 + occupied.trailing_zeros();
                if let Some(prev) = previous {
                    edges += u64::from(u32::BITS - (prev ^ index).leading_zeros());
                }
                previous = Some(index);
                occupied &= occupied - 1;
            }
        }
        // Each of roots-1 binary joins accounts for two edges and needs no sibling on wire.
        Ok(edges - 2 * (roots - 1))
    }

    fn check_counts(
        self,
        leaves: usize,
        siblings: usize,
        roots: u64,
        top_siblings: u64,
        limits: &WireLimits,
    ) -> Result<(), VerifyError> {
        check_count(leaves, limits.max_q44_unique_leaves.min(MAX_OPENINGS))?;
        check_count(siblings, limits.max_q44_siblings.min(u32::MAX as usize))?;
        let u = leaves as u64;
        if u < roots || u > roots << self.cap_depth {
            return Err(MerkleError::Q44FrontierMalformed.into());
        }
        // Below the cap, sum the missing children (2*n[h+1]-n[h]) across all
        // occupied subtrees. Interior occupancies range from tightly packed to
        // maximally spread leaves. Exact positions come only from the transcript.
        let mut min = top_siblings + u;
        let mut max = min;
        if self.cap_depth != 0 {
            min = top_siblings + 2 * roots;
            max = min;
            for h in 1..self.cap_depth {
                min += roots.max(u.div_ceil(1 << h));
                max += u.min(roots << (self.cap_depth - h));
            }
        }
        if !(min..=max).contains(&(siblings as u64 + u)) {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "Q44 sibling count is impossible for this frontier and leaf count",
            }
            .into());
        }
        Ok(())
    }

    pub(crate) fn minimum_extent(self, limits: &WireLimits) -> Result<usize, VerifyError> {
        let bitmap = self.checked_bitmap_len(limits)?;
        Ok(check_bytes(
            self.wire_bytes(bitmap, usize::from(self.tree_depth), 1),
            limits,
            None,
        )?)
    }

    pub(crate) fn compact_minimum_extent(
        self,
        l0_layout: Option<CompactL0Layout>,
        limits: &WireLimits,
    ) -> Result<usize, VerifyError> {
        self.checked_bitmap_len(limits)?;
        let transmitted_rows = match l0_layout {
            Some(layout) => layout.validate(self.active_rows)?,
            None => self.active_rows as usize,
        };
        Ok(check_bytes(
            Self::compact_wire_bytes(usize::from(self.tree_depth), 1, transmitted_rows),
            limits,
            None,
        )?)
    }

    /// Exact compact wire byte length for `transmitted_rows` using an already-built plan.
    pub(crate) fn compact_bytes_for_plan(
        self,
        plan: &Q44VerificationPlan,
        transmitted_rows: usize,
        limits: &WireLimits,
        remaining: Option<usize>,
    ) -> Result<usize, VerifyError> {
        let bitmap = self.checked_bitmap_len(limits)?;
        let leaves = plan.0.indices().len();
        let siblings = plan.0.sibling_count();
        check_count(leaves, limits.max_q44_unique_leaves)?;
        check_count(siblings, limits.max_q44_siblings)?;
        // Enforce the structural budget before restoring omitted rows or the frontier.
        check_bytes(self.wire_bytes(bitmap, siblings, leaves), limits, None)?;
        Ok(check_bytes(
            Self::compact_wire_bytes(siblings, leaves, transmitted_rows),
            limits,
            remaining,
        )?)
    }

    pub(crate) fn compact_layout(
        self,
        queries: &[usize],
        transmitted_rows: usize,
        limits: &WireLimits,
        remaining: Option<usize>,
    ) -> Result<(Q44QueryPlan, usize), VerifyError> {
        check_count(queries.len(), MAX_OPENINGS)?;
        self.checked_bitmap_len(limits)?;
        check_bytes(
            Self::compact_wire_bytes(0, 1, transmitted_rows),
            limits,
            remaining,
        )?;
        let plan = Q44VerificationPlan::new(self.tree_depth, self.cap_depth, queries)?;
        let bytes = self.compact_bytes_for_plan(&plan, transmitted_rows, limits, remaining)?;
        Ok((plan.0, bytes))
    }

    pub(crate) fn layout(
        self,
        queries: &[usize],
        limits: &WireLimits,
        remaining: Option<usize>,
    ) -> Result<(Q44QueryPlan, usize), VerifyError> {
        check_count(queries.len(), MAX_OPENINGS)?;
        let depth = u32::from(self.tree_depth);
        let cap = u32::from(self.cap_depth);
        let bitmap_bytes = self.checked_bitmap_len(limits)?;
        // One nonempty opened column, its salt and the full bitmap must fit before
        // allocating traversal state, even when the expected geometry is not valid.
        check_bytes(self.wire_bytes(bitmap_bytes, 0, 1), limits, remaining)?;
        let plan = Q44QueryPlan::new(depth, cap, queries)?;
        let leaves = plan.indices().len();
        let siblings = plan.sibling_count();
        check_count(leaves, limits.max_q44_unique_leaves)?;
        check_count(siblings, limits.max_q44_siblings)?;
        let bytes = check_bytes(
            self.wire_bytes(bitmap_bytes, siblings, leaves),
            limits,
            remaining,
        )?;
        Ok((plan, bytes))
    }
}

fn check_count(count: usize, max: usize) -> Result<(), WireError> {
    if count > max {
        return Err(WireError::VectorLengthExceeded {
            declared: count,
            max_allowed: max,
        });
    }
    Ok(())
}

fn check_bytes(
    size: u64,
    limits: &WireLimits,
    remaining: Option<usize>,
) -> Result<usize, WireError> {
    if size > limits.max_obp_bytes as u64 {
        return Err(WireError::PayloadExceedsMaxSize {
            declared: size,
            max_allowed: limits.max_obp_bytes,
        });
    }
    let needed = size as usize;
    if let Some(remaining) = remaining {
        if needed > remaining {
            return Err(WireError::UnexpectedEof { needed, remaining });
        }
    }
    Ok(needed)
}

impl Q44OpeningBundle {
    /// Encodes one complete segment after checking its shape against transcript-derived
    /// queries and independently supplied geometry. A segment carries no leaf indices.
    pub fn encode_segment(
        &self,
        expected: Q44SegmentGeometry,
        query_indices: &[usize],
        limits: &WireLimits,
    ) -> Result<Vec<u8>, VerifyError> {
        expected.check_expected(Q44SegmentGeometry::from_bundle(self))?;
        let (plan, bytes) = expected.layout(query_indices, limits, None)?;
        plan.validate_bundle(self)?;
        let mut out = Vec::with_capacity(bytes);
        self.write_segment(&mut out);
        debug_assert_eq!(out.len(), bytes);
        Ok(out)
    }

    // Structural framing is also used when the caller has not yet replayed Fiat-Shamir.
    /// Exact canonical segment length after bounded structural validation.
    /// The caller still authenticates the segment against independent queries and root.
    pub fn structural_bytes(&self, limits: &WireLimits) -> Result<usize, VerifyError> {
        let geometry = Q44SegmentGeometry::from_bundle(self);
        let bitmap_len = geometry.checked_bitmap_len(limits)?;
        check_bytes(geometry.wire_bytes(bitmap_len, 0, 1), limits, None)?;
        let leaves = self.leaf_salts.len();
        let siblings = self.dedup_siblings.len();
        if self.frontier_bitmap.len() != bitmap_len {
            return Err(MerkleError::Q44FrontierMalformed.into());
        }
        let top_siblings =
            geometry.frontier_siblings(&self.frontier_bitmap, self.frontier_root_count, limits)?;
        geometry.check_counts(
            leaves,
            siblings,
            self.frontier_root_count,
            top_siblings,
            limits,
        )?;
        let bytes = check_bytes(
            geometry.wire_bytes(bitmap_len, siblings, leaves),
            limits,
            None,
        )?;
        if self.opened_columns.len() != leaves {
            return Err(MerkleError::SaltCountMismatch {
                leaves: self.opened_columns.len(),
                salts: leaves,
            }
            .into());
        }
        for column in &self.opened_columns {
            if column.len() != self.active_rows as usize {
                return Err(MerkleError::InvalidActiveRowCount {
                    expected: self.active_rows as usize,
                    actual: column.len(),
                }
                .into());
            }
        }
        Ok(bytes)
    }

    pub(crate) fn compact_structural_bytes(
        &self,
        l0_layout: Option<CompactL0Layout>,
        limits: &WireLimits,
    ) -> Result<usize, VerifyError> {
        let geometry = Q44SegmentGeometry::from_bundle(self);
        let transmitted_rows = match l0_layout {
            Some(layout) => layout.validate(geometry.active_rows)?,
            None => geometry.active_rows as usize,
        };
        let bitmap_len = geometry.checked_bitmap_len(limits)?;
        let leaves = self.leaf_salts.len();
        let siblings = self.dedup_siblings.len();
        if self.frontier_bitmap.len() != bitmap_len {
            return Err(MerkleError::Q44FrontierMalformed.into());
        }
        let top_siblings =
            geometry.frontier_siblings(&self.frontier_bitmap, self.frontier_root_count, limits)?;
        geometry.check_counts(
            leaves,
            siblings,
            self.frontier_root_count,
            top_siblings,
            limits,
        )?;
        let bytes = check_bytes(
            Q44SegmentGeometry::compact_wire_bytes(siblings, leaves, transmitted_rows),
            limits,
            None,
        )?;
        if self.opened_columns.len() != leaves {
            return Err(MerkleError::SaltCountMismatch {
                leaves: self.opened_columns.len(),
                salts: leaves,
            }
            .into());
        }
        for column in &self.opened_columns {
            if column.len() != self.active_rows as usize {
                return Err(MerkleError::InvalidActiveRowCount {
                    expected: self.active_rows as usize,
                    actual: column.len(),
                }
                .into());
            }
            if let Some(layout) = l0_layout {
                for (row_idx, &cell) in column.iter().enumerate() {
                    let digit = row_idx / layout.high_stride;
                    let high = row_idx % layout.high_stride;
                    if (digit >= layout.logical_digits || high >= layout.occupied_high)
                        && cell != M31::ZERO
                    {
                        return Err(VerifyError::MalformedPayload {
                            reason: "nonzero padding row in compact L0 opening",
                        });
                    }
                }
            }
        }
        Ok(bytes)
    }

    // Called after `compact_structural_bytes` validated dimensions, zero padding, and budget.
    pub(crate) fn write_segment_compact(
        &self,
        l0_layout: Option<CompactL0Layout>,
        out: &mut Vec<u8>,
    ) {
        out.extend_from_slice(self.dedup_siblings.as_flattened());
        out.extend_from_slice(self.leaf_salts.as_flattened());
        let mut packer = M31Packer31::new();
        if let Some(layout) = l0_layout {
            for column in &self.opened_columns {
                for d in 0..layout.logical_digits {
                    let base = d * layout.high_stride;
                    packer.push_slice(&column[base..base + layout.occupied_high], out);
                }
            }
        } else {
            for column in &self.opened_columns {
                packer.push_slice(column, out);
            }
        }
        packer.finish(out);
    }

    pub(crate) fn decode_planned_compact(
        cursor: &mut WireCursor<'_>,
        expected: Q44SegmentGeometry,
        query_indices: &[usize],
        l0_layout: Option<CompactL0Layout>,
        limits: &WireLimits,
    ) -> Result<(Self, Q44VerificationPlan), VerifyError> {
        let transmitted_rows = match l0_layout {
            Some(layout) => layout.validate(expected.active_rows)?,
            None => expected.active_rows as usize,
        };
        let remaining = cursor.remaining();
        let (plan, bytes) =
            expected.compact_layout(query_indices, transmitted_rows, limits, Some(remaining))?;
        let mut body = WireCursor::new(cursor.read_exact(bytes)?);
        let siblings = plan.sibling_count();
        let leaves = plan.indices().len();
        let sibling_payload = body.read_exact(siblings * DIGEST_BYTES)?;
        let salt_payload = body.read_exact(leaves * LEAF_SALT_BYTES)?;
        let total_cells = leaves * transmitted_rows;
        let cell_bytes = packed_m31_bytes(total_cells as u64) as usize;
        let cell_payload = body.read_exact(cell_bytes)?;
        body.ensure_empty(Some(5))?;

        let mut unpacker = M31Unpacker31::new(cell_payload, total_cells)?;
        let mut opened_columns = Vec::with_capacity(leaves);
        if let Some(layout) = l0_layout {
            for _ in 0..leaves {
                let mut col = vec![M31::ZERO; expected.active_rows as usize];
                for d in 0..layout.logical_digits {
                    let base = d * layout.high_stride;
                    unpacker.unpack_slice(&mut col[base..base + layout.occupied_high])?;
                }
                opened_columns.push(col);
            }
        } else {
            let rows = expected.active_rows as usize;
            for _ in 0..leaves {
                let mut col = vec![M31::ZERO; rows];
                unpacker.unpack_slice(&mut col)?;
                opened_columns.push(col);
            }
        }
        unpacker.finish()?;

        let bundle = Self {
            source_id: expected.source_id,
            active_rows: expected.active_rows,
            tree_depth: expected.tree_depth,
            cap_depth: expected.cap_depth,
            frontier_bitmap: plan.build_frontier_bitmap(),
            frontier_root_count: plan.frontier_root_count(),
            dedup_siblings: decode_digests(sibling_payload),
            leaf_salts: decode_digests(salt_payload),
            opened_columns,
        };
        Ok((bundle, Q44VerificationPlan(plan)))
    }

    /// Encode one compact lossless segment (zero Q44 metadata/frontier overhead, 31-bit
    /// canonical `M31` cell packing, optional known-zero L0 row omission) directly into `out`.
    pub fn encode_segment_compact_into(
        &self,
        expected: Q44SegmentGeometry,
        query_indices: &[usize],
        l0_layout: Option<CompactL0Layout>,
        limits: &WireLimits,
        out: &mut Vec<u8>,
    ) -> Result<(), VerifyError> {
        expected.check_expected(Q44SegmentGeometry::from_bundle(self))?;
        let transmitted_rows = match l0_layout {
            Some(layout) => layout.validate(expected.active_rows)?,
            None => expected.active_rows as usize,
        };
        let (plan, bytes) =
            expected.compact_layout(query_indices, transmitted_rows, limits, None)?;
        plan.validate_bundle(self)?;
        let structural = self.compact_structural_bytes(l0_layout, limits)?;
        debug_assert_eq!(structural, bytes);
        let start = out.len();
        out.reserve(bytes);
        self.write_segment_compact(l0_layout, out);
        debug_assert_eq!(out.len() - start, bytes);
        Ok(())
    }

    /// Decode one compact lossless segment using transcript-derived `query_indices`.
    pub fn decode_segment_compact_planned(
        cursor: &mut WireCursor<'_>,
        expected: Q44SegmentGeometry,
        query_indices: &[usize],
        l0_layout: Option<CompactL0Layout>,
        limits: &WireLimits,
    ) -> Result<(Self, Q44VerificationPlan), VerifyError> {
        Self::decode_planned_compact(cursor, expected, query_indices, l0_layout, limits)
    }

    /// Decode a compact lossless segment from an exact pre-sliced buffer using a shared plan.
    pub(crate) fn decode_slice_with_plan_compact(
        slice: &[u8],
        expected: Q44SegmentGeometry,
        plan: &Q44VerificationPlan,
        l0_layout: Option<CompactL0Layout>,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let transmitted_rows = match l0_layout {
            Some(layout) => layout.validate(expected.active_rows)?,
            None => expected.active_rows as usize,
        };
        let bytes =
            expected.compact_bytes_for_plan(plan, transmitted_rows, limits, Some(slice.len()))?;
        if slice.len() != bytes {
            return Err(WireError::UnexpectedEof {
                needed: bytes,
                remaining: slice.len(),
            }
            .into());
        }
        let mut body = WireCursor::new(slice);
        let siblings = plan.0.sibling_count();
        let leaves = plan.0.indices().len();
        let sibling_payload = body.read_exact(siblings * DIGEST_BYTES)?;
        let salt_payload = body.read_exact(leaves * LEAF_SALT_BYTES)?;
        let total_cells = leaves * transmitted_rows;
        let cell_bytes = packed_m31_bytes(total_cells as u64) as usize;
        let cell_payload = body.read_exact(cell_bytes)?;
        body.ensure_empty(Some(5))?;

        let mut unpacker = M31Unpacker31::new(cell_payload, total_cells)?;
        let mut opened_columns = Vec::with_capacity(leaves);
        if let Some(layout) = l0_layout {
            for _ in 0..leaves {
                let mut col = vec![M31::ZERO; expected.active_rows as usize];
                for d in 0..layout.logical_digits {
                    let base = d * layout.high_stride;
                    unpacker.unpack_slice(&mut col[base..base + layout.occupied_high])?;
                }
                opened_columns.push(col);
            }
        } else {
            let rows = expected.active_rows as usize;
            for _ in 0..leaves {
                let mut col = vec![M31::ZERO; rows];
                unpacker.unpack_slice(&mut col)?;
                opened_columns.push(col);
            }
        }
        unpacker.finish()?;

        Ok(Self {
            source_id: expected.source_id,
            active_rows: expected.active_rows,
            tree_depth: expected.tree_depth,
            cap_depth: expected.cap_depth,
            frontier_bitmap: plan.0.build_frontier_bitmap(),
            frontier_root_count: plan.0.frontier_root_count(),
            dedup_siblings: decode_digests(sibling_payload),
            leaf_salts: decode_digests(salt_payload),
            opened_columns,
        })
    }

    // Called after the bundle's dimensions and budget have been checked.
    pub(crate) fn write_segment(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.source_id.to_le_bytes());
        out.extend_from_slice(&self.active_rows.to_le_bytes());
        out.push(self.tree_depth);
        out.push(self.cap_depth);
        out.extend_from_slice(&self.frontier_bitmap);
        out.extend_from_slice(&self.frontier_root_count.to_le_bytes());
        out.extend_from_slice(&(self.dedup_siblings.len() as u32).to_le_bytes());
        out.extend_from_slice(self.dedup_siblings.as_flattened());
        out.extend_from_slice(&(self.leaf_salts.len() as u32).to_le_bytes());
        out.extend_from_slice(self.leaf_salts.as_flattened());
        for column in &self.opened_columns {
            for value in column {
                out.extend_from_slice(&value.value().to_le_bytes());
            }
        }
    }

    /// Authenticate a parsed segment against the expected source, shape (including cap depth),
    /// commitment root and transcript-derived column queries, with the supplied wire limits.
    pub fn verify_segment(
        &self,
        expected: Q44SegmentGeometry,
        query_indices: &[usize],
        root: &[u8; 64],
        limits: &WireLimits,
    ) -> Result<(), VerifyError> {
        expected.check_expected(Q44SegmentGeometry::from_bundle(self))?;
        check_count(query_indices.len(), MAX_OPENINGS)?;
        self.structural_bytes(limits)?;
        super::SaltedMerkleTree512::verify_q44(
            root,
            expected.source_id,
            expected.active_rows,
            expected.tree_depth,
            query_indices,
            self,
        )?;
        Ok(())
    }

    /// Consume exactly one RFC-0001 segment, checking its shape against the transcript queries.
    /// The caller checks the final section boundary and authenticates the expected Merkle root.
    pub fn decode_segment(
        cursor: &mut WireCursor<'_>,
        expected: Q44SegmentGeometry,
        query_indices: &[usize],
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        Self::decode_planned(cursor, expected, query_indices, limits).map(|(bundle, _)| bundle)
    }

    pub(crate) fn decode_planned(
        cursor: &mut WireCursor<'_>,
        expected: Q44SegmentGeometry,
        query_indices: &[usize],
        limits: &WireLimits,
    ) -> Result<(Self, Q44VerificationPlan), VerifyError> {
        let remaining = cursor.remaining();
        expected.check_expected(Q44SegmentGeometry::read(cursor)?)?;
        let (plan, bytes) = expected.layout(query_indices, limits, Some(remaining))?;
        let mut body = WireCursor::new(cursor.read_exact(bytes - GEOMETRY_BYTES)?);
        let bundle =
            Self::read_contents(&mut body, expected, plan.bitmap_len(), Some(&plan), limits)?;
        body.ensure_empty(Some(5))?;
        Ok((bundle, Q44VerificationPlan(plan)))
    }

    pub(crate) fn read_structural_segment(
        cursor: &mut WireCursor<'_>,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let remaining = cursor.remaining();
        let geometry = Q44SegmentGeometry::read(cursor)?;
        let bitmap_len = geometry.checked_bitmap_len(limits)?;
        check_bytes(
            geometry.wire_bytes(bitmap_len, 0, 1),
            limits,
            Some(remaining),
        )?;
        Self::read_contents(cursor, geometry, bitmap_len, None, limits)
    }

    fn read_contents(
        cursor: &mut WireCursor<'_>,
        geometry: Q44SegmentGeometry,
        bitmap_len: usize,
        plan: Option<&Q44QueryPlan>,
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let bitmap = cursor.read_exact(bitmap_len)?;
        let frontier_root_count = cursor.read_u64()?;
        let top_siblings = geometry.frontier_siblings(bitmap, frontier_root_count, limits)?;
        if let Some(plan) = plan {
            if !plan.matches_frontier(bitmap) {
                return Err(MerkleError::Q44FrontierMalformed.into());
            }
        }
        let siblings = cursor.read_u32()? as usize;
        if let Some(plan) = plan {
            if siblings != plan.sibling_count() {
                return Err(MerkleError::Q44SiblingCountMismatch {
                    expected: plan.sibling_count(),
                    actual: siblings,
                }
                .into());
            }
        }
        check_count(siblings, limits.max_q44_siblings)?;
        let sibling_len = check_bytes(
            siblings as u64 * DIGEST_BYTES as u64,
            limits,
            Some(cursor.remaining()),
        )?;
        let sibling_payload = cursor.read_exact(sibling_len)?;
        let leaves = cursor.read_u32()? as usize;
        if let Some(plan) = plan {
            if leaves != plan.indices().len() {
                return Err(MerkleError::SaltCountMismatch {
                    leaves: plan.indices().len(),
                    salts: leaves,
                }
                .into());
            }
        }
        geometry.check_counts(leaves, siblings, frontier_root_count, top_siblings, limits)?;
        check_bytes(
            geometry.wire_bytes(bitmap_len, siblings, leaves),
            limits,
            None,
        )?;
        let salt_payload = cursor.read_exact(leaves * LEAF_SALT_BYTES)?;
        // Reserve storage only once the entire flattened column payload fits the input.
        let column_bytes = leaves as u64 * u64::from(geometry.active_rows) * 4;
        let column_len = check_bytes(column_bytes, limits, Some(cursor.remaining()))?;
        let mut columns = WireCursor::new(cursor.read_exact(column_len)?);
        let mut opened_columns = Vec::with_capacity(leaves);
        for _ in 0..leaves {
            let column: Result<Vec<_>, _> = (0..geometry.active_rows)
                .map(|_| columns.read_m31())
                .collect();
            opened_columns.push(column?);
        }
        Ok(Self {
            source_id: geometry.source_id,
            active_rows: geometry.active_rows,
            tree_depth: geometry.tree_depth,
            cap_depth: geometry.cap_depth,
            frontier_bitmap: bitmap.to_vec(),
            frontier_root_count,
            dedup_siblings: decode_digests(sibling_payload),
            leaf_salts: decode_digests(salt_payload),
            opened_columns,
        })
    }
}

fn decode_digests(bytes: &[u8]) -> Vec<[u8; DIGEST_BYTES]> {
    bytes
        .chunks_exact(DIGEST_BYTES)
        .map(|digest| digest.try_into().expect("exact digest width"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::{M31, M31_PRIME};

    const SOURCE: u32 = 0x1234_5678;
    const QUERIES: &[usize] = &[31, 0, 1, 31];

    fn fixture() -> (Q44SegmentGeometry, Q44OpeningBundle) {
        let bundle = Q44OpeningBundle {
            source_id: SOURCE,
            active_rows: 2,
            tree_depth: 5,
            cap_depth: 2,
            frontier_bitmap: vec![0x81],
            frontier_root_count: 2,
            // One missing child beside leaf 31, then two siblings on each of levels 1..=3.
            dedup_siblings: (1..=7).map(|i| [i; 64]).collect(),
            leaf_salts: vec![[0xa0; 64], [0xa1; 64], [0xbf; 64]],
            opened_columns: vec![
                vec![M31::ZERO, M31::ONE],
                vec![M31::new(0x1234), M31::new(M31_PRIME - 1)],
                vec![M31::new(32), M31::new(33)],
            ],
        };
        (Q44SegmentGeometry::from_bundle(&bundle), bundle)
    }

    #[test]
    fn immutable_plan_and_digest_storage_serve_distinct_segment_roots_and_heights() {
        use crate::SaltedMerkleTree512;
        let draws = [7, 2, 0, 4, 2, 5];
        let plan = Q44VerificationPlan::new(3, 2, &draws).unwrap();
        assert_eq!(plan.indices(), &[0, 2, 4, 5, 7]);
        let mut scratch = Q44VerificationScratch::default();
        let limits = WireLimits::default();
        let mut storage = None;
        for (source, rows) in [(2, 5), (9, 50), (5, 32)] {
            let columns: Vec<Vec<_>> = (0..8)
                .map(|i| (0..rows).map(|r| M31::new(i * rows + r)).collect())
                .collect();
            let tree =
                SaltedMerkleTree512::build(source, &columns, vec![[source as u8; 64]; 8]).unwrap();
            let bundle = tree.open_q44(2, &draws, &columns).unwrap();
            let geometry = Q44SegmentGeometry::from_bundle(&bundle);
            let root = tree.root();
            plan.verify_segment(&bundle, geometry, &root, &limits, &mut scratch)
                .unwrap();
            plan.verify_segment_scalar(&bundle, geometry, &root, &limits, &mut scratch)
                .unwrap();
            if let Some(ptr) = storage {
                assert_eq!(ptr, scratch.hashes.as_ptr());
            }
            storage = Some(scratch.hashes.as_ptr());
            let wrong_plan = Q44VerificationPlan::new(3, 2, &[1, 2, 4, 5, 7]).unwrap();
            assert!(wrong_plan
                .verify_segment(&bundle, geometry, &root, &limits, &mut scratch)
                .is_err());
            let tight = WireLimits {
                max_q44_unique_leaves: 4,
                ..limits
            };
            assert!(matches!(
                plan.verify_segment(&bundle, geometry, &root, &tight, &mut scratch),
                Err(VerifyError::Wire(WireError::VectorLengthExceeded {
                    declared: 5,
                    max_allowed: 4
                }))
            ));
        }
        assert!(matches!(
            Q44VerificationPlan::new(3, 2, &vec![0; MAX_OPENINGS + 1]),
            Err(VerifyError::Wire(WireError::VectorLengthExceeded { .. }))
        ));
    }

    #[test]
    fn exact_segment_bytes_and_composable_cursor() {
        let limits = WireLimits::default();
        let (geometry, bundle) = fixture();
        let wire = bundle.encode_segment(geometry, QUERIES, &limits).unwrap();
        let mut golden = vec![
            0x78, 0x56, 0x34, 0x12, 2, 0, 0, 0, 5, 2, // Geometry
            0x81, 2, 0, 0, 0, 0, 0, 0, 0, // Frontier and popcount
            7, 0, 0, 0, // Digest count
        ];
        for i in 1..=7 {
            golden.extend_from_slice(&[i; 64]);
        }
        golden.extend_from_slice(&3u32.to_le_bytes());
        for i in [0xa0, 0xa1, 0xbf] {
            golden.extend_from_slice(&[i; 64]);
        }
        for word in [0, 1, 0x1234, M31_PRIME - 1, 32, 33] {
            golden.extend_from_slice(&word.to_le_bytes());
        }
        assert_eq!(wire, golden);
        assert_eq!(wire.len(), 691);
        assert_eq!(
            bundle
                .encode_segment(geometry, &[1, 31, 0], &limits)
                .unwrap(),
            wire
        );

        let section = [wire.as_slice(), wire.as_slice()].concat();
        let mut cursor = WireCursor::new(&section);
        for _ in 0..2 {
            assert_eq!(
                Q44OpeningBundle::decode_segment(&mut cursor, geometry, QUERIES, &limits).unwrap(),
                bundle
            );
        }
        cursor.ensure_empty(Some(5)).unwrap();
    }

    #[test]
    fn tree_opening_stays_authenticated_through_its_wire_encoding() {
        use crate::SaltedMerkleTree512;

        let columns: Vec<_> = (0..8).map(|i| vec![M31::new(i + 1)]).collect();
        let salts = (0..8).map(|i| [i; 64]).collect();
        let tree = SaltedMerkleTree512::build(SOURCE, &columns, salts).unwrap();
        let queries = [7, 0, 7];
        let bundle = tree.open_q44(2, &queries, &columns).unwrap();
        let geometry = Q44SegmentGeometry {
            source_id: SOURCE,
            active_rows: 1,
            tree_depth: 3,
            cap_depth: 2,
        };
        let limits = WireLimits::default();
        let wire = bundle.encode_segment(geometry, &queries, &limits).unwrap();
        let mut cursor = WireCursor::new(&wire);
        let decoded =
            Q44OpeningBundle::decode_segment(&mut cursor, geometry, &queries, &limits).unwrap();
        cursor.ensure_empty(Some(5)).unwrap();
        SaltedMerkleTree512::verify_q44(&tree.root(), SOURCE, 1, 3, &queries, &decoded).unwrap();
    }

    #[test]
    fn depth_23_has_exact_520_byte_frontier_header() {
        let q = (1 << 23) - 1;
        let mut frontier_bitmap = vec![0; 512];
        frontier_bitmap[511] = 0x80;
        let bundle = Q44OpeningBundle {
            source_id: 0,
            active_rows: 1,
            tree_depth: 23,
            cap_depth: 11,
            frontier_bitmap,
            frontier_root_count: 1,
            dedup_siblings: vec![[0x33; 64]; 23],
            leaf_salts: vec![[0x44; 64]],
            opened_columns: vec![vec![M31::ONE]],
        };
        let geometry = Q44SegmentGeometry::from_bundle(&bundle);
        let limits = WireLimits::default();
        let wire = bundle.encode_segment(geometry, &[q, q], &limits).unwrap();
        let start = GEOMETRY_BYTES;
        assert_eq!(&wire[start..start + 512], &bundle.frontier_bitmap);
        assert_eq!(&wire[start + 512..start + 520], &1u64.to_le_bytes());
        assert_eq!(&wire[start + 520..start + 524], &23u32.to_le_bytes());
        assert_eq!(wire.len(), 10 + 520 + 4 + 23 * 64 + 4 + 64 + 4);
        assert_eq!(
            Q44OpeningBundle::decode_segment(&mut WireCursor::new(&wire), geometry, &[q], &limits)
                .unwrap(),
            bundle
        );
    }

    #[test]
    fn rejects_inconsistent_counts_geometry_truncation_and_noncanonical_limbs() {
        let (geometry, bundle) = fixture();
        let limits = WireLimits::default();
        let wire = bundle.encode_segment(geometry, QUERIES, &limits).unwrap();
        let decode = |bytes: &[u8]| {
            Q44OpeningBundle::decode_segment(
                &mut WireCursor::new(bytes),
                geometry,
                QUERIES,
                &limits,
            )
        };
        assert!(matches!(
            decode(&wire[..wire.len() - 1]),
            Err(VerifyError::Wire(WireError::UnexpectedEof { .. }))
        ));
        // The four source metadata fields each come from the public context.
        for offset in [0, 4, 8, 9] {
            let mut bad = wire.clone();
            bad[offset] ^= 1;
            assert!(matches!(
                decode(&bad),
                Err(VerifyError::Merkle(MerkleError::InvalidQ44Geometry { .. }))
            ));
        }
        for offset in [10, 11] {
            let mut bad = wire.clone();
            bad[offset] ^= 1;
            assert!(matches!(
                decode(&bad),
                Err(VerifyError::Merkle(MerkleError::Q44FrontierMalformed))
            ));
        }
        for wrong in [6u32, 8, u32::MAX] {
            let mut bad = wire.clone();
            bad[19..23].copy_from_slice(&wrong.to_le_bytes());
            assert!(matches!(
                decode(&bad),
                Err(VerifyError::Merkle(
                    MerkleError::Q44SiblingCountMismatch { .. }
                ))
            ));
        }
        let mut bad = wire.clone();
        let salt_offset = 23 + 7 * 64;
        bad[salt_offset..salt_offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(matches!(
            decode(&bad),
            Err(VerifyError::Merkle(MerkleError::SaltCountMismatch { .. }))
        ));
        let mut bad = wire.clone();
        bad[wire.len() - 4..].copy_from_slice(&M31_PRIME.to_le_bytes());
        assert!(matches!(
            decode(&bad),
            Err(VerifyError::Wire(WireError::NonCanonicalM31 {
                raw: M31_PRIME
            }))
        ));
    }

    #[test]
    fn rejects_nonzero_unused_frontier_bits_and_honors_allocation_limits() {
        let (geometry, mut bundle) = fixture();
        let limits = WireLimits::default();
        let wire = bundle.encode_segment(geometry, QUERIES, &limits).unwrap();
        for limited in [
            WireLimits {
                max_active_rows: 1,
                ..limits
            },
            WireLimits {
                max_q44_siblings: 6,
                ..limits
            },
            WireLimits {
                max_q44_unique_leaves: 2,
                ..limits
            },
            WireLimits {
                max_obp_bytes: wire.len() - 1,
                ..limits
            },
        ] {
            assert!(bundle.encode_segment(geometry, QUERIES, &limited).is_err());
            assert!(Q44OpeningBundle::decode_segment(
                &mut WireCursor::new(&wire),
                geometry,
                QUERIES,
                &limited
            )
            .is_err());
        }
        bundle.cap_depth = 4;
        bundle.frontier_bitmap[0] = 3; // Two occupied subtrees, six unused high bits.
        let geometry = Q44SegmentGeometry::from_bundle(&bundle);
        let mut wire = bundle.encode_segment(geometry, QUERIES, &limits).unwrap();
        wire[GEOMETRY_BYTES] |= 0x80;
        assert_eq!(
            Q44OpeningBundle::decode_segment(
                &mut WireCursor::new(&wire),
                geometry,
                QUERIES,
                &limits
            ),
            Err(VerifyError::Merkle(MerkleError::Q44FrontierMalformed))
        );
        bundle.frontier_bitmap[0] |= 0x80;
        assert!(bundle.encode_segment(geometry, QUERIES, &limits).is_err());

        // A 128 MiB bitmap alone exceeds the default artifact cap. No tree or
        // bitmap needs to be allocated in order to reject these ten input bytes.
        let huge = Q44SegmentGeometry {
            source_id: 0,
            active_rows: 1,
            tree_depth: 30,
            cap_depth: 0,
        };
        let prefix = [0, 0, 0, 0, 1, 0, 0, 0, 30, 0];
        assert!(matches!(
            Q44OpeningBundle::decode_segment(&mut WireCursor::new(&prefix), huge, &[0], &limits),
            Err(VerifyError::Wire(WireError::PayloadExceedsMaxSize { .. }))
        ));
    }

    #[test]
    fn compact_31bit_m31_packer_matches_bitwise_reference_and_rejects_prime_and_pad() {
        for count in 0..=67usize {
            let values: Vec<M31> = (0..count)
                .map(|i| match i % 5 {
                    0 => M31::ZERO,
                    1 => M31::ONE,
                    2 => M31::new(M31_PRIME - 1),
                    3 => M31::new(0x5555_5555),
                    _ => M31::new((0x2a1b_3c4du32.wrapping_mul(i as u32 + 1)) % M31_PRIME),
                })
                .collect();
            let mut packed = Vec::new();
            let mut p = M31Packer31::new();
            for &v in &values {
                p.push(v, &mut packed);
            }
            p.finish(&mut packed);
            assert_eq!(packed.len(), packed_m31_bytes(count as u64) as usize);

            // Bit-by-bit reference check.
            let mut expected = vec![0u8; (count * 31).div_ceil(8)];
            for (idx, &v) in values.iter().enumerate() {
                for bit in 0..31 {
                    let pos = idx * 31 + bit;
                    expected[pos / 8] |= (((v.value() >> bit) & 1) as u8) << (pos % 8);
                }
            }
            assert_eq!(packed, expected, "count={count}");

            // Roundtrip decode check.
            let mut u = M31Unpacker31::new(&packed, count).unwrap();
            let mut decoded = Vec::with_capacity(count);
            for _ in 0..count {
                decoded.push(u.next_m31().unwrap());
            }
            u.finish().unwrap();
            assert_eq!(decoded, values);

            // Nonzero trailing pad bit check whenever count % 8 != 0.
            let rem_bits = (count * 31) % 8;
            if rem_bits != 0 {
                let mut bad_pad = packed.clone();
                *bad_pad.last_mut().unwrap() |= 1u8 << rem_bits;
                let mut u = M31Unpacker31::new(&bad_pad, count).unwrap();
                let res: Result<(), VerifyError> = (|| {
                    for _ in 0..count {
                        u.next_m31()?;
                    }
                    u.finish()
                })();
                assert!(res.is_err(), "accepted nonzero pad bit for count={count}");
            }
        }

        // Reject M31_PRIME (0x7fff_ffff) at every lane 0..=7 and in a 3-element tail.
        for count in [8usize, 11] {
            for bad_pos in 0..count {
                let mut forged = vec![0u8; (count * 31).div_ceil(8)];
                for bit in 0..31 {
                    let pos = bad_pos * 31 + bit;
                    forged[pos / 8] |= 1u8 << (pos % 8);
                }
                let mut u = M31Unpacker31::new(&forged, count).unwrap();
                let res: Result<(), VerifyError> = (|| {
                    for _ in 0..count {
                        u.next_m31()?;
                    }
                    u.finish()
                })();
                assert!(
                    matches!(
                        res,
                        Err(VerifyError::Wire(WireError::NonCanonicalM31 {
                            raw: M31_PRIME
                        }))
                    ),
                    "accepted M31_PRIME at bad_pos={bad_pos} in count={count}"
                );
            }
        }
    }

    #[test]
    fn compact_segment_omits_l0_zero_rows_preserves_root_and_rejects_nonzero_padding() {
        use crate::SaltedMerkleTree512;

        // d_w = 5 (D* = 8), high_stride = 4, occupied_high = 3 -> 15 occupied of 32 active rows!
        let layout = CompactL0Layout {
            logical_digits: 5,
            high_stride: 4,
            occupied_high: 3,
        };
        assert_eq!(layout.validate(32).unwrap(), 15);
        for bad in [
            CompactL0Layout {
                logical_digits: 0,
                high_stride: 4,
                occupied_high: 3,
            },
            CompactL0Layout {
                logical_digits: 5,
                high_stride: 3,
                occupied_high: 2,
            },
            CompactL0Layout {
                logical_digits: 5,
                high_stride: 4,
                occupied_high: 5,
            },
            CompactL0Layout {
                logical_digits: 5,
                high_stride: 4,
                occupied_high: 0,
            },
        ] {
            assert!(bad.validate(32).is_err());
        }
        assert!(layout.validate(16).is_err());

        let mut columns = vec![vec![M31::ZERO; 32]; 8];
        for (c, col) in columns.iter_mut().enumerate() {
            for d in 0..layout.logical_digits {
                for h in 0..layout.occupied_high {
                    col[d * layout.high_stride + h] =
                        M31::new(((c * 97 + d * 13 + h * 7 + 1) as u32) % M31_PRIME);
                }
            }
        }
        let salts: Vec<[u8; 64]> = (0..8).map(|i| [i + 1; 64]).collect();
        let tree = SaltedMerkleTree512::build(SOURCE, &columns, salts.clone()).unwrap();
        let queries = [7, 0, 3, 7];
        let bundle = tree.open_q44(2, &queries, &columns).unwrap();
        let geometry = Q44SegmentGeometry::from_bundle(&bundle);
        let limits = WireLimits::default();

        let std_bytes = bundle.encode_segment(geometry, &queries, &limits).unwrap();
        let compact_len = bundle
            .compact_structural_bytes(Some(layout), &limits)
            .unwrap();
        let mut compact = Vec::with_capacity(compact_len);
        bundle.write_segment_compact(Some(layout), &mut compact);
        assert_eq!(compact.len(), compact_len);
        assert!(compact.len() < std_bytes.len());

        // The compressed bytes fit. The reconstructed columns and frontier do not.
        let tight = WireLimits {
            max_obp_bytes: std_bytes.len() - 1,
            ..limits
        };
        let mut cur = WireCursor::new(&compact);
        assert!(matches!(
            Q44OpeningBundle::decode_planned_compact(&mut cur, geometry, &queries, Some(layout), &tight),
            Err(VerifyError::Wire(WireError::PayloadExceedsMaxSize { declared, max_allowed }))
                if declared == std_bytes.len() as u64 && max_allowed == tight.max_obp_bytes
        ));
        assert_eq!(cur.remaining(), compact.len());

        let mut cur = WireCursor::new(&compact);
        let (decoded, plan) = Q44OpeningBundle::decode_planned_compact(
            &mut cur,
            geometry,
            &queries,
            Some(layout),
            &limits,
        )
        .unwrap();
        assert_eq!(cur.remaining(), 0);
        assert_eq!(decoded, bundle);
        assert!(matches!(
            Q44OpeningBundle::decode_slice_with_plan_compact(
                &compact,
                geometry,
                &plan,
                Some(layout),
                &tight
            ),
            Err(VerifyError::Wire(WireError::PayloadExceedsMaxSize { .. }))
        ));
        let mut scratch = Q44VerificationScratch::default();
        plan.verify_segment(&decoded, geometry, &tree.root(), &limits, &mut scratch)
            .unwrap();

        // Nonzero cell in an omitted L0 padding row:
        // 1) Compact encoder rejects it fail-closed.
        let mut forged_cols = columns.clone();
        forged_cols[0][5 * layout.high_stride] = M31::ONE; // d = 5 >= logical_digits = 5
        let forged_tree = SaltedMerkleTree512::build(SOURCE, &forged_cols, salts).unwrap();
        let forged_bundle = forged_tree.open_q44(2, &queries, &forged_cols).unwrap();
        assert!(forged_bundle
            .compact_structural_bytes(Some(layout), &limits)
            .is_err());

        // 2) Even if someone forcibly serializes the occupied rows with the forged tree's
        //    siblings/salts, decoding reinserts M31::ZERO at row 20 -> RootMismatch against forged_tree.root()!
        let mut raw_forged = Vec::new();
        forged_bundle.write_segment_compact(Some(layout), &mut raw_forged);
        let mut cur2 = WireCursor::new(&raw_forged);
        let (rebuilt, plan2) = Q44OpeningBundle::decode_planned_compact(
            &mut cur2,
            geometry,
            &queries,
            Some(layout),
            &limits,
        )
        .unwrap();
        assert!(matches!(
            plan2.verify_segment(
                &rebuilt,
                geometry,
                &forged_tree.root(),
                &limits,
                &mut scratch
            ),
            Err(VerifyError::Merkle(MerkleError::RootMismatch))
        ));
    }
}
