//! `Q44` `d_cap* = 11` (`520 B/segment`) deterministic subtree-capped Merkle deduplication
//! and `64 B` explicit-salt `SHA-512` Merkle tree (`SaltedMerkleTree512`).

mod bundle;
mod codec;

pub use bundle::Q44OpeningBundle;
pub(crate) use bundle::Q44QueryPlan;
pub use codec::Q44SegmentGeometry;

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};
use oboro_zeroize::zeroize_with;

#[cfg(not(feature = "simd-sha512"))]
use oboro_core::sha512::ScalarSha512 as MerkleCompressor;
use oboro_core::sha512::{sha512_merkle_pair, Sha512Compress};
use oboro_core::{Sha512, WireLimits, M31};
#[cfg(feature = "simd-sha512")]
use oboro_sha512_simd::RuntimeSha512 as MerkleCompressor;

/// Optimal deterministic subtree-cap depth `d_cap* = 11` at `d = 23`.
pub const D_CAP_STAR: u32 = 11;

/// Explicit CSPRNG salt bytes per Merkle leaf (`>= 1,381x` smaller than saltless `(t+1)` seeds on wide L0).
pub const LEAF_SALT_BYTES: usize = 64;

/// Fixed wire header size (`512 B` frontier bitmap + `8 B` sorted-root count = `520 B/segment`, `0 B` leaf indices).
pub const Q44_WIRE_HEADER_BYTES: usize = 520;

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum MerkleError {
    LeavesNotPowerOfTwo { count: usize },
    InvalidTreeDepth { depth: u32 },
    InvalidActiveRowCount { expected: usize, actual: usize },
    SaltCountMismatch { leaves: usize, salts: usize },
    LeafIndexOutOfBounds { index: usize, leaves: usize },
    CapDepthExceedsTreeDepth { tree_depth: u32, cap_depth: u32 },
    InvalidAuthPathDepth { expected: usize, actual: usize },
    InvalidQ44Geometry { reason: &'static str },
    Q44FrontierMalformed,
    Q44SiblingCountMismatch { expected: usize, actual: usize },
    RootMismatch,
}

impl fmt::Display for MerkleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTreeDepth { depth } => write!(f, "invalid Merkle tree depth {depth}"),
            Self::InvalidActiveRowCount { expected, actual } => {
                write!(f, "expected {expected} active Merkle rows, found {actual}")
            }
            Self::LeavesNotPowerOfTwo { count } => {
                write!(f, "leaf count {count} must be a non-zero power of two")
            }
            Self::SaltCountMismatch { leaves, salts } => {
                write!(f, "salt count {salts} != leaf count {leaves}")
            }
            Self::LeafIndexOutOfBounds { index, leaves } => {
                write!(f, "leaf index {index} out of bounds for {leaves} leaves")
            }
            Self::CapDepthExceedsTreeDepth {
                tree_depth,
                cap_depth,
            } => write!(f, "cap_depth {cap_depth} > tree_depth {tree_depth}"),
            Self::InvalidAuthPathDepth { expected, actual } => {
                write!(f, "auth path depth {actual} != expected {expected}")
            }
            Self::InvalidQ44Geometry { reason } => write!(f, "invalid Q44 geometry: {reason}"),
            Self::Q44FrontierMalformed => {
                f.write_str("Q44 frontier differs from the queried subtrees")
            }
            Self::Q44SiblingCountMismatch { expected, actual } => {
                write!(f, "expected {expected} Q44 sibling digests, found {actual}")
            }
            Self::RootMismatch => write!(f, "Merkle authentication path root mismatch"),
        }
    }
}

impl std::error::Error for MerkleError {}

impl OboroErrorCode for MerkleError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::RootMismatch | Self::Q44FrontierMalformed => ErrorCode::PCS_005,
            Self::LeavesNotPowerOfTwo { .. }
            | Self::InvalidTreeDepth { .. }
            | Self::InvalidActiveRowCount { .. }
            | Self::SaltCountMismatch { .. }
            | Self::LeafIndexOutOfBounds { .. }
            | Self::CapDepthExceedsTreeDepth { .. }
            | Self::InvalidQ44Geometry { .. }
            | Self::Q44SiblingCountMismatch { .. }
            | Self::InvalidAuthPathDepth { .. } => ErrorCode::PCS_008,
        }
    }
}

/// Exact deduplication accounting for `Q44` subtree-capped Merkle openings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Q44DedupStats {
    pub tree_depth: u32,
    pub cap_depth: u32,
    pub frontier_bitmap_bytes: usize,
    pub wire_header_bytes: usize,
    pub naive_siblings: usize,
    pub dedup_siblings: usize,
    pub bytes_saved_64b: usize,
}

pub struct Q44SubtreeCap;

impl Q44SubtreeCap {
    /// Computes exact deduplicated sibling count and wire header bytes for a set of queried leaves.
    /// Analytical comparisons may use any cap up to the tree depth, including alternative
    /// caps for the depth-23 profile.
    pub fn analyze_queries(
        tree_depth: u32,
        cap_depth: u32,
        query_indices: &[usize],
    ) -> Result<Q44DedupStats, MerkleError> {
        let plan = Q44QueryPlan::for_analysis(tree_depth, cap_depth, query_indices)?;
        let frontier_bitmap_bytes = plan.bitmap_len();
        let wire_header_bytes = frontier_bitmap_bytes + 8;
        let size_error = || MerkleError::InvalidQ44Geometry {
            reason: "Merkle opening statistics exceed host size",
        };
        // The naive baseline spends a separate authentication path per original draw.
        let naive_siblings = query_indices
            .len()
            .checked_mul(tree_depth as usize)
            .ok_or_else(size_error)?;
        let dedup_siblings = plan.sibling_count();
        let naive_bytes = naive_siblings.checked_mul(64).ok_or_else(size_error)?;
        let dedup_bytes = dedup_siblings
            .checked_mul(64)
            .and_then(|bytes| bytes.checked_add(wire_header_bytes))
            .ok_or_else(size_error)?;
        let bytes_saved_64b = naive_bytes.saturating_sub(dedup_bytes);
        Ok(Q44DedupStats {
            tree_depth,
            cap_depth,
            frontier_bitmap_bytes,
            wire_header_bytes,
            naive_siblings,
            dedup_siblings,
            bytes_saved_64b,
        })
    }

    /// Compares explicit `64 B` leaf salts against `zo0k` (`ePrint 2026/391`) `(t + 1)` saltless field seeds:
    /// returns `(explicit_salt_bytes, saltless_seed_bytes)` (`87,616 B` vs `121,064,160 B` = `1,381.76x` at L0).
    pub const fn compare_explicit_salts_vs_saltless(
        q0: usize,
        active_rows: usize,
        ext_degree: usize,
    ) -> (usize, usize) {
        let explicit_bytes = q0 * LEAF_SALT_BYTES;
        let saltless_bytes = (q0 + 1) * ext_degree * 4 * active_rows;
        (explicit_bytes, saltless_bytes)
    }
}

/// Individual salted `SHA-512` authentication path for a column opening.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MerkleAuthPath512 {
    pub leaf_index: usize,
    pub salt: [u8; LEAF_SALT_BYTES],
    pub siblings: Vec<[u8; 64]>,
}

/// Domain-separated `SHA-512` Merkle tree with `64 B` explicit per-leaf salts and VZP active-row binding.
#[derive(Clone)]
pub struct SaltedMerkleTree512 {
    source_id: u32,
    active_rows: u32,
    depth: u32,
    salts: Vec<[u8; LEAF_SALT_BYTES]>,
    layers: Vec<Vec<[u8; 64]>>, // layers[0] = leaves, layers[depth] = [root]
}

impl fmt::Debug for SaltedMerkleTree512 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let root = self.root();
        let prefix = u64::from_be_bytes(root[..8].try_into().expect("SHA-512 digest prefix"));
        f.debug_struct("SaltedMerkleTree512")
            .field("source_id", &self.source_id)
            .field("active_rows", &self.active_rows)
            .field("depth", &self.depth)
            .field("leaf_count", &self.salts.len())
            .field("root_hex_prefix", &format_args!("{prefix:016x}"))
            .field("salts", &"<REDACTED>")
            .finish()
    }
}

impl Drop for SaltedMerkleTree512 {
    fn drop(&mut self) {
        zeroize_with(&mut self.salts, [0; LEAF_SALT_BYTES]);
    }
}

impl SaltedMerkleTree512 {
    pub fn build(
        source_id: u32,
        columns: &[Vec<M31>],
        salts: Vec<[u8; LEAF_SALT_BYTES]>,
    ) -> Result<Self, MerkleError> {
        let n = columns.len();
        // Take ownership before validating geometry so every return path erases salts.
        let row_count = columns.first().map_or(0, Vec::len);
        let depth = n.trailing_zeros();
        let mut tree = Self {
            source_id,
            active_rows: 0,
            depth,
            salts,
            layers: Vec::new(),
        };
        if n == 0 || !n.is_power_of_two() {
            return Err(MerkleError::LeavesNotPowerOfTwo { count: n });
        }
        if tree.salts.len() != n {
            return Err(MerkleError::SaltCountMismatch {
                leaves: n,
                salts: tree.salts.len(),
            });
        }
        let max_rows = WireLimits::default().max_active_rows as usize;
        if !(1..=max_rows).contains(&row_count) {
            return Err(MerkleError::InvalidActiveRowCount {
                expected: row_count.clamp(1, max_rows),
                actual: row_count,
            });
        }
        tree.active_rows = row_count as u32;
        let mut leaves = Vec::with_capacity(n);
        for (leaf_idx, (col, salt)) in columns.iter().zip(&tree.salts).enumerate() {
            if col.len() != row_count {
                return Err(MerkleError::InvalidActiveRowCount {
                    expected: row_count,
                    actual: col.len(),
                });
            }
            leaves.push(hash_salted_leaf(
                source_id,
                tree.active_rows,
                leaf_idx as u64,
                salt,
                col,
            ));
        }

        let mut layers = Vec::with_capacity(depth as usize + 1);
        layers.push(leaves);
        for d in 0..depth as usize {
            let prev = &layers[d];
            let mut next = vec![[0; 64]; prev.len() / 2];
            for (children, parents) in prev.chunks(8).zip(next.chunks_mut(4)) {
                let mut pairs = [([0; 64], [0; 64]); 4];
                for (pair, children) in pairs.iter_mut().zip(children.chunks_exact(2)) {
                    *pair = (children[0], children[1]);
                }
                MerkleCompressor::compress_merkle_pairs(&pairs[..parents.len()], parents);
            }
            layers.push(next);
        }

        tree.layers = layers;
        Ok(tree)
    }

    pub fn root(&self) -> [u8; 64] {
        self.layers[self.depth as usize][0]
    }

    pub const fn depth(&self) -> u32 {
        self.depth
    }

    pub const fn source_id(&self) -> u32 {
        self.source_id
    }

    pub const fn active_rows(&self) -> u32 {
        self.active_rows
    }

    pub fn open(&self, leaf_index: usize) -> Result<MerkleAuthPath512, MerkleError> {
        let leaves = self.layers[0].len();
        if leaf_index >= leaves {
            return Err(MerkleError::LeafIndexOutOfBounds {
                index: leaf_index,
                leaves,
            });
        }
        let mut siblings = Vec::with_capacity(self.depth as usize);
        let mut idx = leaf_index;
        for layer in self.layers.iter().take(self.depth as usize) {
            siblings.push(layer[idx ^ 1]);
            idx >>= 1;
        }
        Ok(MerkleAuthPath512 {
            leaf_index,
            salt: self.salts[leaf_index],
            siblings,
        })
    }

    pub fn verify_opening(
        root: &[u8; 64],
        source_id: u32,
        active_rows: u32,
        tree_depth: u32,
        column: &[M31],
        path: &MerkleAuthPath512,
    ) -> Result<(), MerkleError> {
        let leaves = 1usize
            .checked_shl(tree_depth)
            .ok_or(MerkleError::InvalidTreeDepth { depth: tree_depth })?;
        let expected = active_rows as usize;
        let max_rows = WireLimits::default().max_active_rows as usize;
        if !(1..=max_rows).contains(&expected) {
            return Err(MerkleError::InvalidActiveRowCount {
                expected: expected.clamp(1, max_rows),
                actual: expected,
            });
        }
        if column.len() != expected {
            return Err(MerkleError::InvalidActiveRowCount {
                expected,
                actual: column.len(),
            });
        }
        if path.leaf_index >= leaves {
            return Err(MerkleError::LeafIndexOutOfBounds {
                index: path.leaf_index,
                leaves,
            });
        }
        if path.siblings.len() != tree_depth as usize {
            return Err(MerkleError::InvalidAuthPathDepth {
                expected: tree_depth as usize,
                actual: path.siblings.len(),
            });
        }
        let mut acc = hash_salted_leaf(
            source_id,
            active_rows,
            path.leaf_index as u64,
            &path.salt,
            column,
        );
        let mut idx = path.leaf_index;
        for sib in &path.siblings {
            if (idx & 1) == 0 {
                acc = hash_internal_node(&acc, sib);
            } else {
                acc = hash_internal_node(sib, &acc);
            }
            idx >>= 1;
        }
        if &acc != root {
            return Err(MerkleError::RootMismatch);
        }
        Ok(())
    }
}

/// Hash the RFC-0003 VZP leaf. The first 128-byte SHA-512 block holds the
/// 10-byte tag, source ID, row count, leaf index, 64-byte salt and 38 zero bytes.
/// Canonical M31 cells start at the next block. Together with the minimum 17-byte
/// SHA-512 trailer, the tag, metadata and salt account for 107 non-padding bytes.
pub fn hash_salted_leaf(
    source_id: u32,
    active_rows: u32,
    leaf_index: u64,
    salt: &[u8; LEAF_SALT_BYTES],
    column: &[M31],
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-VZP1");
    h.update(&source_id.to_le_bytes());
    h.update(&active_rows.to_le_bytes());
    h.update(&leaf_index.to_le_bytes());
    h.update(salt);
    h.update(&[0; 38]);
    for &cell in column {
        h.update(&cell.value().to_le_bytes());
    }
    h.finalize()
}

pub fn hash_internal_node(left: &[u8; 64], right: &[u8; 64]) -> [u8; 64] {
    sha512_merkle_pair::<MerkleCompressor>(left, right)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vzp_leaf_matches_independent_sha512_vector() {
        let salt = core::array::from_fn(|i| i as u8);
        let cells = [M31::ZERO, M31::new(42), M31::new(0x7fff_fffe)];
        // hashlib.sha512(prefix[128] || three little-endian u32 cells).
        let digest = [
            0x07, 0x4b, 0xb9, 0x54, 0x8c, 0x52, 0x2e, 0x42, 0xcb, 0xc9, 0x77, 0x13, 0x60, 0xb4,
            0x8a, 0x36, 0x6b, 0xd1, 0xcc, 0x8d, 0x4a, 0xdb, 0x91, 0xff, 0xa1, 0x9e, 0x13, 0x83,
            0x81, 0xef, 0x98, 0xa6, 0x13, 0x36, 0xd9, 0xfa, 0x7d, 0x99, 0x9d, 0x34, 0x25, 0x66,
            0x0f, 0xa6, 0x46, 0xd3, 0x66, 0x9a, 0xb3, 0x86, 0x5e, 0x18, 0x98, 0xb2, 0xc5, 0x17,
            0x67, 0x64, 0x9c, 0x36, 0x43, 0x3d, 0xba, 0xd6,
        ];
        assert_eq!(
            hash_salted_leaf(0x0403_0201, 3, 0x0807_0605_0403_0201, &salt, &cells),
            digest
        );
    }

    #[test]
    fn all_leaves_use_the_declared_width() {
        let salts = vec![[0; LEAF_SALT_BYTES]; 2];
        let uneven = vec![vec![M31::ZERO], vec![M31::ZERO; 2]];
        assert!(matches!(
            SaltedMerkleTree512::build(4, &uneven, salts.clone()),
            Err(MerkleError::InvalidActiveRowCount {
                expected: 1,
                actual: 2
            })
        ));
        let cols = vec![vec![M31::ONE]; 2];
        let tree = SaltedMerkleTree512::build(4, &cols, salts).unwrap();
        let path = tree.open(1).unwrap();
        assert!(matches!(
            SaltedMerkleTree512::verify_opening(&tree.root(), 4, 2, 1, &cols[1], &path),
            Err(MerkleError::InvalidActiveRowCount {
                expected: 2,
                actual: 1
            })
        ));
        assert!(matches!(
            SaltedMerkleTree512::verify_opening(&tree.root(), 4, 1, usize::BITS, &cols[1], &path),
            Err(MerkleError::InvalidTreeDepth { .. })
        ));
    }

    #[test]
    fn q44_wire_header_and_saltless_reversal_exact() {
        let queries: Vec<usize> = (0..1369).map(|i| (i * 6151) & ((1 << 23) - 1)).collect();
        let stats = Q44SubtreeCap::analyze_queries(23, D_CAP_STAR, &queries).unwrap();
        assert_eq!(stats.frontier_bitmap_bytes, 512);
        assert_eq!(stats.wire_header_bytes, Q44_WIRE_HEADER_BYTES); // 520 B
        assert!(stats.dedup_siblings < stats.naive_siblings);
        assert!(stats.bytes_saved_64b > 800_000);

        let (explicit, saltless) =
            Q44SubtreeCap::compare_explicit_salts_vs_saltless(1_369, 1_841, 12);
        assert_eq!(explicit, 87_616);
        assert_eq!(saltless, 121_064_160);
        assert!(saltless / explicit >= 1_381);
    }

    #[test]
    fn salted_merkle_tree_roundtrip_and_tamper_fail() {
        let cols: Vec<Vec<M31>> = (0..16)
            .map(|c| vec![M31::new(c + 1), M31::new(c * 7 + 3)])
            .collect();
        let salts: Vec<[u8; 64]> = (0..16).map(|c| [c as u8; 64]).collect();
        let tree = SaltedMerkleTree512::build(42, &cols, salts).unwrap();
        let path = tree.open(5).unwrap();
        SaltedMerkleTree512::verify_opening(&tree.root(), 42, 2, 4, &cols[5], &path).unwrap();

        let mut bad_col = cols[5].clone();
        bad_col[0] += M31::ONE;
        assert_eq!(
            SaltedMerkleTree512::verify_opening(&tree.root(), 42, 2, 4, &bad_col, &path),
            Err(MerkleError::RootMismatch)
        );
    }
}
