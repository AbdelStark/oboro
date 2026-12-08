//! Canonical RFC-0001 Section 5 segment codec. Each segment starts with 10 bytes
//! of source and tree geometry. The fixed frontier bitmap and its u64 popcount
//! follow, then the two u32-counted digest vectors and flat canonical M31 columns.

use super::{MerkleError, Q44OpeningBundle, Q44QueryPlan, LEAF_SALT_BYTES};
use crate::wire::{VerifyError, MAX_OPENINGS};
use oboro_core::{WireCursor, WireError, WireLimits};

const GEOMETRY_BYTES: usize = 4 + 4 + 1 + 1;
const DIGEST_BYTES: usize = 64;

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
}
