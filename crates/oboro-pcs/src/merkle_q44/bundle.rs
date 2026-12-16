//! Canonical bottom-up traversal for a Q44 opening segment.

use super::{
    hash_salted_leaf_slices_with, MerkleCompressor, MerkleError, SaltedMerkleTree512, D_CAP_STAR,
    LEAF_SALT_BYTES,
};
use oboro_core::sha512::Sha512Compress;
use oboro_core::{WireLimits, M31};

/// Deduplicated authentication data and public opened columns in ascending
/// unique leaf order. The query indices are reproduced from the transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Q44OpeningBundle {
    pub source_id: u32,
    pub active_rows: u32,
    pub tree_depth: u8,
    pub cap_depth: u8,
    /// Little-endian bits marking occupied subtrees, each spanning `2^cap_depth` leaves.
    pub frontier_bitmap: Vec<u8>,
    /// Population count of the bitmap, serialized as a little-endian u64.
    pub frontier_root_count: u64,
    /// One digest per missing child, from the leaf layer up, then by ascending parent.
    pub dedup_siblings: Vec<[u8; 64]>,
    pub leaf_salts: Vec<[u8; LEAF_SALT_BYTES]>,
    pub opened_columns: Vec<Vec<M31>>,
}

// Confidential prover custody opts in with `Redacted<Q44OpeningBundle>`.
// Public proof readers retain their original ownership and formatting.
impl oboro_zeroize::ZeroizeOnDrop for Q44OpeningBundle {
    fn zeroize_in_place(&mut self) {
        self.frontier_bitmap.zeroize_in_place();
        self.dedup_siblings.zeroize_in_place();
        self.leaf_salts.zeroize_in_place();
        self.opened_columns.zeroize_in_place();
    }
}

enum Children {
    Both,
    /// Exactly one child is open. The missing child's index fixes its left/right order.
    Missing(usize),
}

/// A level's instructions operate on the preceding layer's hashes in sorted order.
/// No allocation here depends on the number of unqueried leaves in the tree.
pub(crate) struct Q44QueryPlan {
    indices: Vec<usize>,
    tree_depth: u32,
    cap_depth: u32,
    bitmap_len: usize,
    occupied_frontier: Vec<usize>,
    levels: Vec<Vec<Children>>,
    sibling_count: usize,
}

impl Q44QueryPlan {
    fn analysis_bitmap_len(tree_depth: u32, cap_depth: u32) -> Result<usize, MerkleError> {
        if tree_depth >= usize::BITS {
            return Err(MerkleError::InvalidTreeDepth { depth: tree_depth });
        }
        if cap_depth > tree_depth {
            return Err(MerkleError::CapDepthExceedsTreeDepth {
                tree_depth,
                cap_depth,
            });
        }
        Ok((1usize << (tree_depth - cap_depth)).div_ceil(8))
    }

    pub(crate) fn bitmap_len_for_geometry(
        tree_depth: u32,
        cap_depth: u32,
    ) -> Result<usize, MerkleError> {
        let len = Self::analysis_bitmap_len(tree_depth, cap_depth)?;
        if !(1..=30).contains(&tree_depth) {
            return Err(MerkleError::InvalidTreeDepth { depth: tree_depth });
        }
        if tree_depth == 23 && cap_depth != D_CAP_STAR {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "the depth-23 profile requires cap depth 11",
            });
        }
        Ok(len)
    }

    pub(crate) fn new(
        tree_depth: u32,
        cap_depth: u32,
        query_indices: &[usize],
    ) -> Result<Self, MerkleError> {
        Self::bitmap_len_for_geometry(tree_depth, cap_depth)?;
        if query_indices.is_empty() {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "empty opening has no leaf to authenticate",
            });
        }
        Self::for_analysis(tree_depth, cap_depth, query_indices)
    }

    // Alternative caps and empty query sets remain useful for cost modeling.
    // Actual openings additionally require the wire profile checked above.
    pub(super) fn for_analysis(
        tree_depth: u32,
        cap_depth: u32,
        query_indices: &[usize],
    ) -> Result<Self, MerkleError> {
        let bitmap_len = Self::analysis_bitmap_len(tree_depth, cap_depth)?;
        let leaves = 1usize << tree_depth;
        if let Some(&index) = query_indices.iter().find(|&&i| i >= leaves) {
            return Err(MerkleError::LeafIndexOutOfBounds { index, leaves });
        }
        let mut indices = query_indices.to_vec();
        indices.sort_unstable();
        indices.dedup();

        let mut occupied_frontier: Vec<_> = indices.iter().map(|&i| i >> cap_depth).collect();
        occupied_frontier.dedup();

        let mut nodes = indices.clone();
        let mut levels = Vec::with_capacity(tree_depth as usize);
        let mut sibling_count = 0;
        for _ in 0..tree_depth {
            let mut parents = Vec::new();
            let mut read = 0;
            while read < nodes.len() {
                let child = nodes[read];
                let paired = child & 1 == 0 && nodes.get(read + 1) == Some(&(child + 1));
                // Parents preserve sorted order and can replace children already processed.
                nodes[parents.len()] = child >> 1;
                if paired {
                    parents.push(Children::Both);
                    read += 2;
                } else {
                    parents.push(Children::Missing(child ^ 1));
                    sibling_count += 1;
                    read += 1;
                }
            }
            nodes.truncate(parents.len());
            levels.push(parents);
        }
        Ok(Self {
            indices,
            tree_depth,
            cap_depth,
            bitmap_len,
            occupied_frontier,
            levels,
            sibling_count,
        })
    }

    pub(crate) fn indices(&self) -> &[usize] {
        &self.indices
    }

    pub(crate) fn bitmap_len(&self) -> usize {
        self.bitmap_len
    }

    pub(crate) fn frontier_root_count(&self) -> u64 {
        self.occupied_frontier.len() as u64
    }

    pub(crate) fn sibling_count(&self) -> usize {
        self.sibling_count
    }

    pub(crate) fn build_frontier_bitmap(&self) -> Vec<u8> {
        let mut bitmap = vec![0u8; self.bitmap_len];
        for &b in &self.occupied_frontier {
            bitmap[b / 8] |= 1 << (b % 8);
        }
        bitmap
    }

    pub(crate) fn matches_frontier(&self, bitmap: &[u8]) -> bool {
        // Requiring all expected bits and the exact population excludes extra
        // occupied subtrees and any nonzero unused bit in the last byte.
        bitmap.len() == self.bitmap_len
            && bitmap
                .iter()
                .map(|byte| u64::from(byte.count_ones()))
                .sum::<u64>()
                == self.frontier_root_count()
            && self
                .occupied_frontier
                .iter()
                .all(|&b| bitmap[b / 8] & (1 << (b % 8)) != 0)
    }

    pub(crate) fn validate_bundle(&self, bundle: &Q44OpeningBundle) -> Result<(), MerkleError> {
        if u32::from(bundle.tree_depth) != self.tree_depth
            || u32::from(bundle.cap_depth) != self.cap_depth
            || bundle.active_rows == 0
        {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "bundle depth, cap or active rows disagree with segment geometry",
            });
        }
        if bundle.frontier_root_count != self.frontier_root_count()
            || !self.matches_frontier(&bundle.frontier_bitmap)
        {
            return Err(MerkleError::Q44FrontierMalformed);
        }
        if bundle.dedup_siblings.len() != self.sibling_count {
            return Err(MerkleError::Q44SiblingCountMismatch {
                expected: self.sibling_count,
                actual: bundle.dedup_siblings.len(),
            });
        }
        if bundle.leaf_salts.len() != self.indices.len() {
            return Err(MerkleError::SaltCountMismatch {
                leaves: self.indices.len(),
                salts: bundle.leaf_salts.len(),
            });
        }
        if bundle.opened_columns.len() != self.indices.len() {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "opened column count differs from the number of distinct queries",
            });
        }
        for col in &bundle.opened_columns {
            check_column_rows(col, bundle.active_rows)?;
        }
        Ok(())
    }
}

fn check_column_rows(column: &[M31], active_rows: u32) -> Result<(), MerkleError> {
    if column.len() != active_rows as usize {
        return Err(MerkleError::InvalidActiveRowCount {
            expected: active_rows as usize,
            actual: column.len(),
        });
    }
    Ok(())
}

impl SaltedMerkleTree512 {
    /// Open transcript-derived queries against the original full column table.
    /// Each distinct query contributes one column and one salt. The depth-23
    /// profile uses cap depth 11; other segment depths accept caps up to their depth.
    pub fn open_q44(
        &self,
        cap_depth: u8,
        query_indices: &[usize],
        columns: &[Vec<M31>],
    ) -> Result<Q44OpeningBundle, MerkleError> {
        if self.active_rows == 0 || columns.len() != self.salts.len() {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "opening requires the full nonempty committed column table",
            });
        }
        let plan = Q44QueryPlan::new(self.depth, u32::from(cap_depth), query_indices)?;
        self.open_q44_columns(plan, cap_depth, |_, idx| &columns[idx])
    }

    /// Open columns supplied in sorted, unique query-index order. This also authenticates
    /// recomputed columns against the original salted leaves before releasing any opening.
    pub fn open_q44_selected(
        &self,
        cap_depth: u8,
        query_indices: &[usize],
        selected_columns: &[Vec<M31>],
    ) -> Result<Q44OpeningBundle, MerkleError> {
        let plan = Q44QueryPlan::new(self.depth, u32::from(cap_depth), query_indices)?;
        if selected_columns.len() != plan.indices().len() {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "expected one column per distinct query index",
            });
        }
        self.open_q44_columns(plan, cap_depth, |rank, _| &selected_columns[rank])
    }

    pub(crate) fn open_q44_columns<'a>(
        &self,
        plan: Q44QueryPlan,
        cap_depth: u8,
        column_at: impl Fn(usize, usize) -> &'a [M31],
    ) -> Result<Q44OpeningBundle, MerkleError> {
        if plan.bitmap_len() > WireLimits::default().max_obp_bytes {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "frontier bitmap exceeds the proof byte limit",
            });
        }
        // Validate every requested column before copying any salt out of the tree.
        let indices = plan.indices();
        let mut columns = Vec::with_capacity(indices.len());
        for (rank, &idx) in indices.iter().enumerate() {
            let column = column_at(rank, idx);
            check_column_rows(column, self.active_rows)?;
            columns.push(column);
        }
        let mut digests = vec![[0u8; 64]; indices.len()];
        hash_salted_leaf_slices_with::<MerkleCompressor>(
            self.source_id,
            self.active_rows,
            indices,
            &self.salts,
            &columns,
            &mut digests,
        );
        for (&idx, digest) in indices.iter().zip(&digests) {
            if *digest != self.layers[0][idx] {
                return Err(MerkleError::RootMismatch);
            }
        }
        let mut dedup_siblings = Vec::with_capacity(plan.sibling_count());
        for (height, level) in plan.levels.iter().enumerate() {
            for branch in level {
                if let Children::Missing(index) = branch {
                    dedup_siblings.push(self.layers[height][*index]);
                }
            }
        }
        let mut frontier_bitmap = vec![0; plan.bitmap_len()];
        for &bit in &plan.occupied_frontier {
            frontier_bitmap[bit / 8] |= 1 << (bit % 8);
        }
        Ok(Q44OpeningBundle {
            source_id: self.source_id,
            active_rows: self.active_rows,
            tree_depth: self.depth as u8,
            cap_depth,
            frontier_bitmap,
            frontier_root_count: plan.frontier_root_count(),
            dedup_siblings,
            leaf_salts: indices.iter().map(|&idx| self.salts[idx]).collect(),
            opened_columns: columns.into_iter().map(<[M31]>::to_vec).collect(),
        })
    }

    /// Authenticate a Q44 bundle against a trusted root, segment metadata, and
    /// transcript-derived leaf indices. The frontier and sibling count must match
    /// the canonical bottom-up walk exactly before any leaf hashes are folded.
    pub fn verify_q44(
        root: &[u8; 64],
        expected_source_id: u32,
        expected_active_rows: u32,
        expected_tree_depth: u8,
        query_indices: &[usize],
        bundle: &Q44OpeningBundle,
    ) -> Result<(), MerkleError> {
        if bundle.source_id != expected_source_id
            || bundle.active_rows != expected_active_rows
            || bundle.tree_depth != expected_tree_depth
        {
            return Err(MerkleError::InvalidQ44Geometry {
                reason: "opening metadata differs from the expected segment",
            });
        }
        let plan = Q44QueryPlan::new(
            u32::from(expected_tree_depth),
            u32::from(bundle.cap_depth),
            query_indices,
        )?;
        plan.authenticate::<MerkleCompressor>(bundle, root, &mut Vec::new())
    }
}

impl Q44QueryPlan {
    pub(super) fn authenticate<C: Sha512Compress>(
        &self,
        bundle: &Q44OpeningBundle,
        root: &[u8; 64],
        hashes: &mut Vec<[u8; 64]>,
    ) -> Result<(), MerkleError> {
        self.validate_bundle(bundle)?;
        hashes.resize(self.indices().len(), [0; 64]);
        super::hash_salted_leaves_with::<C>(
            bundle.source_id,
            bundle.active_rows,
            self.indices(),
            &bundle.leaf_salts,
            &bundle.opened_columns,
            hashes,
        );
        let mut siblings = bundle.dedup_siblings.iter();
        for level in &self.levels {
            let mut child = 0;
            for (group, branches) in level.chunks(4).enumerate() {
                let mut pairs = [([0; 64], [0; 64]); 4];
                for (pair, branch) in pairs.iter_mut().zip(branches) {
                    let first = hashes[child];
                    child += 1;
                    *pair = match *branch {
                        Children::Both => {
                            let second = hashes[child];
                            child += 1;
                            (first, second)
                        }
                        Children::Missing(index) => {
                            let sibling = *siblings.next().expect("validated Q44 sibling count");
                            if index & 1 == 0 {
                                (sibling, first)
                            } else {
                                (first, sibling)
                            }
                        }
                    };
                }
                // Read all children in the batch before overwriting their slots with parents.
                let start = 4 * group;
                C::compress_merkle_pairs(
                    &pairs[..branches.len()],
                    &mut hashes[start..start + branches.len()],
                );
            }
        }
        if &hashes[0] != root {
            return Err(MerkleError::RootMismatch);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Q44SubtreeCap;

    #[test]
    fn selected_columns_authenticate_in_unique_query_order() {
        let columns: Vec<_> = (0..8u32).map(|i| vec![M31::new(i), M31::ONE]).collect();
        let salts = (0..8u8).map(|i| [i; LEAF_SALT_BYTES]).collect();
        let tree = SaltedMerkleTree512::build(7, &columns, salts).unwrap();
        let queries = [7, 2, 7];
        let mut selected = [columns[2].clone(), columns[7].clone()];
        let full = tree.open_q44(2, &queries, &columns).unwrap();
        assert_eq!(
            tree.open_q44_selected(2, &queries, &selected).unwrap(),
            full
        );
        assert!(matches!(
            tree.open_q44_selected(2, &queries, &selected[..1]),
            Err(MerkleError::InvalidQ44Geometry { .. })
        ));
        selected.swap(0, 1);
        assert_eq!(
            tree.open_q44_selected(2, &queries, &selected),
            Err(MerkleError::RootMismatch)
        );
        selected[0].pop();
        assert_eq!(
            tree.open_q44_selected(2, &queries, &selected),
            Err(MerkleError::InvalidActiveRowCount {
                expected: 2,
                actual: 1
            })
        );
    }

    #[test]
    fn q44_matches_individual_paths_for_every_nonempty_depth_three_subset() {
        let columns: Vec<Vec<_>> = (0..8)
            .map(|j| (0..32).map(|k| M31::new(32 * j + k)).collect())
            .collect();
        let salts = (0..8).map(|i| [i; LEAF_SALT_BYTES]).collect();
        let tree = SaltedMerkleTree512::build(7, &columns, salts).unwrap();
        for mask in 1..256 {
            let mut queries: Vec<usize> = (0..8).rev().filter(|j| mask & (1 << j) != 0).collect();
            queries.push(queries[0]);
            let mut bundle = tree.open_q44(2, &queries, &columns).unwrap();
            let verify = |b: &Q44OpeningBundle| {
                SaltedMerkleTree512::verify_q44(&tree.root(), 7, 32, 3, &queries, b)
            };
            verify(&bundle).unwrap();

            let mut missing = std::collections::BTreeMap::new();
            for (p, &j) in queries[..queries.len() - 1].iter().rev().enumerate() {
                let path = tree.open(j).unwrap();
                assert_eq!(bundle.leaf_salts[p], path.salt);
                SaltedMerkleTree512::verify_opening(
                    &tree.root(),
                    7,
                    32,
                    3,
                    &bundle.opened_columns[p],
                    &path,
                )
                .unwrap();
                for (level, &hash) in path.siblings.iter().enumerate() {
                    let sibling = (j >> level) ^ 1;
                    if !queries.iter().any(|q| q >> level == sibling) {
                        missing.insert((level, sibling), hash);
                    }
                }
            }
            assert!(missing
                .into_values()
                .eq(bundle.dedup_siblings.iter().copied()));
            for p in 0..bundle.dedup_siblings.len() {
                bundle.dedup_siblings[p][0] ^= 1;
                assert_eq!(verify(&bundle), Err(MerkleError::RootMismatch));
                bundle.dedup_siblings[p][0] ^= 1;
            }
        }
    }

    #[test]
    fn analytical_alternative_caps_share_the_wire_traversal() {
        let queries = [0, 7, (1 << 23) - 1];
        let wire = Q44QueryPlan::new(23, 11, &queries).unwrap();
        let other = Q44SubtreeCap::analyze_queries(23, 10, &queries).unwrap();
        assert_eq!(wire.sibling_count(), other.dedup_siblings);
        assert_eq!(other.frontier_bitmap_bytes, 1024);
        assert!(Q44QueryPlan::new(23, 10, &queries).is_err());
        assert_eq!(
            Q44SubtreeCap::analyze_queries(0, 0, &[])
                .unwrap()
                .dedup_siblings,
            0
        );
        assert!(Q44QueryPlan::new(4, 4, &[]).is_err());
    }

    #[test]
    fn batched_q44_opening_rejects_tampered_column_in_every_lane_and_tail() {
        let columns: Vec<_> = (0..16u32)
            .map(|i| vec![M31::new(i + 1), M31::new(i * 3 + 5), M31::new(i * 7 + 2)])
            .collect();
        let salts = (0..16u8)
            .map(|i| [i.wrapping_mul(17); LEAF_SALT_BYTES])
            .collect();
        let tree = SaltedMerkleTree512::build(11, &columns, salts).unwrap();
        // 6 distinct sorted queries exercise one full 4-way batch (lanes 0..3) and a 2-leaf tail (lanes 4..5).
        let queries = [1, 3, 5, 8, 11, 14];
        let valid: Vec<_> = queries.iter().map(|&idx| columns[idx].clone()).collect();
        let bundle = tree.open_q44_selected(2, &queries, &valid).unwrap();
        assert_eq!(bundle, tree.open_q44(2, &queries, &columns).unwrap());

        for lane in 0..valid.len() {
            let mut tampered = valid.clone();
            tampered[lane][1] += M31::ONE;
            assert_eq!(
                tree.open_q44_selected(2, &queries, &tampered),
                Err(MerkleError::RootMismatch),
                "expected RootMismatch when tampering lane {lane}"
            );
        }
    }
}
