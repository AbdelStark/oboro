//! `Q44` `d_cap* = 11` (`520 B/segment`) deterministic subtree-capped Merkle deduplication
//! and `64 B` explicit-salt `SHA-512` Merkle tree (`SaltedMerkleTree512`).

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};
use oboro_zeroize::zeroize_with;

use oboro_core::{sha512, Sha512, M31};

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
    SaltCountMismatch { leaves: usize, salts: usize },
    LeafIndexOutOfBounds { index: usize, leaves: usize },
    CapDepthExceedsTreeDepth { tree_depth: u32, cap_depth: u32 },
    InvalidAuthPathDepth { expected: usize, actual: usize },
    RootMismatch,
}

impl fmt::Display for MerkleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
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
            Self::RootMismatch => write!(f, "Merkle authentication path root mismatch"),
        }
    }
}

impl std::error::Error for MerkleError {}

impl OboroErrorCode for MerkleError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::RootMismatch => ErrorCode::PCS_005,
            Self::LeavesNotPowerOfTwo { .. }
            | Self::SaltCountMismatch { .. }
            | Self::LeafIndexOutOfBounds { .. }
            | Self::CapDepthExceedsTreeDepth { .. }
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
    pub fn analyze_queries(
        tree_depth: u32,
        cap_depth: u32,
        query_indices: &[usize],
    ) -> Result<Q44DedupStats, MerkleError> {
        if cap_depth > tree_depth {
            return Err(MerkleError::CapDepthExceedsTreeDepth {
                tree_depth,
                cap_depth,
            });
        }
        let frontier_bits = 1usize << (tree_depth - cap_depth);
        let frontier_bitmap_bytes = frontier_bits.div_ceil(8);
        let wire_header_bytes = frontier_bitmap_bytes + 8;

        let naive_siblings = query_indices.len() * (tree_depth as usize);

        // Track unique occupied nodes at each level from leaves (`level = tree_depth`) up to `cap_depth`.
        let mut current: Vec<usize> = query_indices.to_vec();
        current.sort_unstable();
        current.dedup();

        let mut dedup_siblings = 0usize;
        for _level in (cap_depth + 1..=tree_depth).rev() {
            let mut parents = Vec::with_capacity(current.len());
            let mut idx = 0;
            while idx < current.len() {
                let node = current[idx];
                let sibling = node ^ 1;
                if idx + 1 < current.len() && current[idx + 1] == sibling {
                    // Both children present in opened set -> 0 external siblings needed!
                    parents.push(node >> 1);
                    idx += 2;
                } else {
                    // Exactly one child present -> 1 external sibling hash needed.
                    dedup_siblings += 1;
                    parents.push(node >> 1);
                    idx += 1;
                }
            }
            current = parents;
        }
        // At `cap_depth`, any unqueried frontier subtree roots needed to reconstruct up to root:
        for _level in (1..=cap_depth).rev() {
            let mut parents = Vec::with_capacity(current.len());
            let mut idx = 0;
            while idx < current.len() {
                let node = current[idx];
                let sibling = node ^ 1;
                if idx + 1 < current.len() && current[idx + 1] == sibling {
                    parents.push(node >> 1);
                    idx += 2;
                } else {
                    dedup_siblings += 1;
                    parents.push(node >> 1);
                    idx += 1;
                }
            }
            current = parents;
        }

        let naive_bytes = naive_siblings * 64;
        let dedup_bytes = dedup_siblings * 64 + wire_header_bytes;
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
        let active_rows = columns.first().map_or(0, |c| c.len() as u32);
        let depth = n.trailing_zeros();
        let mut tree = Self {
            source_id,
            active_rows,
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
        let mut leaves = Vec::with_capacity(n);
        for (leaf_idx, (col, salt)) in columns.iter().zip(&tree.salts).enumerate() {
            leaves.push(hash_salted_leaf(
                source_id,
                active_rows,
                leaf_idx as u64,
                salt,
                col,
            ));
        }

        let mut layers = Vec::with_capacity(depth as usize + 1);
        layers.push(leaves);
        for d in 0..depth as usize {
            let prev = &layers[d];
            let mut next = Vec::with_capacity(prev.len() / 2);
            for pair in prev.chunks_exact(2) {
                next.push(hash_internal_node(&pair[0], &pair[1]));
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
        let leaves = 1usize << tree_depth;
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

pub fn hash_salted_leaf(
    source_id: u32,
    active_rows: u32,
    leaf_index: u64,
    salt: &[u8; LEAF_SALT_BYTES],
    column: &[M31],
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-VZP-LEAF-V1:");
    h.update(&source_id.to_le_bytes());
    h.update(&active_rows.to_le_bytes());
    h.update(&leaf_index.to_le_bytes());
    h.update(salt);
    for &cell in column {
        h.update(&cell.value().to_le_bytes());
    }
    h.finalize()
}

pub fn hash_internal_node(left: &[u8; 64], right: &[u8; 64]) -> [u8; 64] {
    let mut buf = [0u8; 129];
    buf[0] = 0x01;
    buf[1..65].copy_from_slice(left);
    buf[65..129].copy_from_slice(right);
    sha512(&buf)
}

#[cfg(test)]
mod tests {
    use super::*;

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
