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

impl Q44SegmentGeometry {
    fn read(cur: &mut WireCursor<'_>) -> Result<Self, WireError> {
        Ok(Self {
            source_id: cur.read_u32()?,
            active_rows: cur.read_u32()?,
            tree_depth: cur.read_u8()?,
            cap_depth: cur.read_u8()?,
        })
    }

    fn from_bundle(bundle: &Q44OpeningBundle) -> Self {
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

    fn layout(
        self,
        queries: &[usize],
        limits: &WireLimits,
        remaining: Option<usize>,
    ) -> Result<(Q44QueryPlan, usize), VerifyError> {
        if self.active_rows == 0 {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "Q44 columns must contain at least one active row",
            }
            .into());
        }
        check_count(self.active_rows as usize, limits.max_active_rows as usize)?;
        // Raw transcript draws may repeat. The distinct-leaf limit applies after deduplication.
        check_count(queries.len(), MAX_OPENINGS)?;
        let depth = u32::from(self.tree_depth);
        let cap = u32::from(self.cap_depth);
        let bitmap_bytes = Q44QueryPlan::bitmap_len_for_geometry(depth, cap)?;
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
        debug_assert_eq!(out.len(), bytes);
        Ok(out)
    }

    /// Consumes exactly one RFC-0001 segment from a Section 5 body. The caller checks
    /// `cursor.ensure_empty(Some(5))` after the last segment and authenticates each
    /// decoded bundle with `SaltedMerkleTree512::verify_q44`.
    pub fn decode_segment(
        cursor: &mut WireCursor<'_>,
        expected: Q44SegmentGeometry,
        query_indices: &[usize],
        limits: &WireLimits,
    ) -> Result<Self, VerifyError> {
        let remaining = cursor.remaining();
        expected.check_expected(Q44SegmentGeometry::read(cursor)?)?;
        let (plan, bytes) = expected.layout(query_indices, limits, Some(remaining))?;
        let mut body = WireCursor::new(cursor.read_exact(bytes - GEOMETRY_BYTES)?);
        let bitmap = body.read_exact(plan.bitmap_len())?;
        let frontier_root_count = body.read_u64()?;
        if frontier_root_count != plan.frontier_root_count() || !plan.matches_frontier(bitmap) {
            return Err(MerkleError::Q44FrontierMalformed.into());
        }

        // Check both counts and borrow their payloads before allocating either vector.
        let siblings = body.read_u32()? as usize;
        if siblings != plan.sibling_count() {
            return Err(MerkleError::Q44SiblingCountMismatch {
                expected: plan.sibling_count(),
                actual: siblings,
            }
            .into());
        }
        let sibling_payload = body.read_exact(siblings * DIGEST_BYTES)?;
        let salts = body.read_u32()? as usize;
        if salts != plan.indices().len() {
            return Err(MerkleError::SaltCountMismatch {
                leaves: plan.indices().len(),
                salts,
            }
            .into());
        }
        let salt_payload = body.read_exact(salts * LEAF_SALT_BYTES)?;
        let mut opened_columns = Vec::with_capacity(salts);
        for _ in 0..salts {
            let column: Result<Vec<_>, _> =
                (0..expected.active_rows).map(|_| body.read_m31()).collect();
            opened_columns.push(column?);
        }
        body.ensure_empty(Some(5))?;
        Ok(Self {
            source_id: expected.source_id,
            active_rows: expected.active_rows,
            tree_depth: expected.tree_depth,
            cap_depth: expected.cap_depth,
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
