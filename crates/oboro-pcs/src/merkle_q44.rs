//! `Q44` `d_cap* = 11` (`520 B/segment`) deterministic subtree-capped Merkle deduplication
//! and `64 B` explicit-salt `SHA-512` Merkle tree (`SaltedMerkleTree512`).

mod bundle;
mod codec;

pub use bundle::Q44OpeningBundle;
pub(crate) use bundle::Q44QueryPlan;
pub use codec::{CompactL0Layout, Q44SegmentGeometry, Q44VerificationPlan, Q44VerificationScratch};

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};
use oboro_zeroize::zeroize_with;

#[cfg(not(feature = "simd-sha512"))]
pub(crate) use oboro_core::sha512::ScalarSha512 as MerkleCompressor;
use oboro_core::sha512::{sha512_merkle_pair, Sha512Compress, SHA512_INITIAL_STATE};
use oboro_core::{WireLimits, M31};
#[cfg(feature = "simd-sha512")]
pub(crate) use oboro_sha512_simd::RuntimeSha512 as MerkleCompressor;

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

/// Internal storage for one Merkle tree level. Large trees store power-of-two
/// subtrees in disjoint chunks so allocation and subtree hashing parallelize
/// cleanly without copying into a single flat vector.
#[derive(Clone)]
enum MerkleLayer {
    Flat(Vec<[u8; 64]>),
    Chunked {
        chunks: Vec<Vec<[u8; 64]>>,
        shift: u32,
        mask: usize,
        len: usize,
    },
}

impl MerkleLayer {
    fn from_chunks(chunks: Vec<Vec<[u8; 64]>>) -> Self {
        let chunk_len = chunks.first().map_or(0, Vec::len);
        debug_assert!(chunk_len.is_power_of_two());
        let len = chunks.len() * chunk_len;
        let shift = chunk_len.trailing_zeros();
        Self::Chunked {
            chunks,
            shift,
            mask: chunk_len - 1,
            len,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Flat(v) => v.len(),
            Self::Chunked { len, .. } => *len,
        }
    }
}

impl core::ops::Index<usize> for MerkleLayer {
    type Output = [u8; 64];

    #[inline]
    fn index(&self, idx: usize) -> &Self::Output {
        match self {
            Self::Flat(v) => &v[idx],
            Self::Chunked {
                chunks,
                shift,
                mask,
                ..
            } => &chunks[idx >> *shift][idx & *mask],
        }
    }
}

/// Domain-separated `SHA-512` Merkle tree with `64 B` explicit per-leaf salts and VZP active-row binding.
#[derive(Clone)]
pub struct SaltedMerkleTree512 {
    source_id: u32,
    active_rows: u32,
    depth: u32,
    salts: Vec<[u8; LEAF_SALT_BYTES]>,
    layers: Vec<MerkleLayer>, // layers[0] = leaves, layers[depth] = [root]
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
        if !cfg!(miri) && n >= 4096 && n.is_power_of_two() {
            let avail = std::thread::available_parallelism()
                .map_or(1, |t| t.get())
                .min(16);
            let mut num_chunks = 1usize << (usize::BITS - 1 - avail.leading_zeros());
            while num_chunks > 1 && n / num_chunks < 256 {
                num_chunks /= 2;
            }
            if num_chunks >= 2 {
                let row_count = columns.first().map_or(0, Vec::len);
                let depth = n.trailing_zeros();
                // Take ownership before validating geometry so every return path erases salts.
                let mut tree = Self {
                    source_id,
                    active_rows: 0,
                    depth,
                    salts,
                    layers: Vec::new(),
                };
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
                for col in columns {
                    if col.len() != row_count {
                        return Err(MerkleError::InvalidActiveRowCount {
                            expected: row_count,
                            actual: col.len(),
                        });
                    }
                }
                tree.active_rows = row_count as u32;
                let active_rows = tree.active_rows;
                let chunk_leaves = n / num_chunks;
                let sub_depth = chunk_leaves.trailing_zeros() as usize;
                // Build all `num_chunks` independent subtrees in one parallel scope so
                // allocation, VZP leaf hashing, and internal hashing stay L2-resident.
                let mut subtrees: Vec<Vec<Vec<[u8; 64]>>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = columns
                        .chunks_exact(chunk_leaves)
                        .zip(tree.salts.chunks_exact(chunk_leaves))
                        .enumerate()
                        .map(|(c, (col_chunk, salt_chunk))| {
                            let base = (c * chunk_leaves) as u64;
                            scope.spawn(move || {
                                let mut sub_layers = Vec::with_capacity(sub_depth + 1);
                                let mut leaves = vec![[0u8; 64]; chunk_leaves];
                                hash_leaf_run::<MerkleCompressor>(
                                    source_id,
                                    active_rows,
                                    salt_chunk,
                                    col_chunk,
                                    &mut leaves,
                                    |i| base + i as u64,
                                );
                                sub_layers.push(leaves);
                                for d in 0..sub_depth {
                                    let prev = &sub_layers[d];
                                    let mut next = vec![[0u8; 64]; prev.len() / 2];
                                    hash_merkle_layer_chunk::<MerkleCompressor>(prev, &mut next);
                                    sub_layers.push(next);
                                }
                                sub_layers
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                        .collect()
                });
                let mut layers = Vec::with_capacity(depth as usize + 1);
                for d in 0..sub_depth {
                    let mut chunks = Vec::with_capacity(num_chunks);
                    for sub in &mut subtrees {
                        chunks.push(core::mem::take(&mut sub[d]));
                    }
                    layers.push(MerkleLayer::from_chunks(chunks));
                }
                let mut top: Vec<[u8; 64]> =
                    subtrees.into_iter().map(|sub| sub[sub_depth][0]).collect();
                layers.push(MerkleLayer::Flat(top.clone()));
                while top.len() > 1 {
                    let mut next = vec![[0u8; 64]; top.len() / 2];
                    hash_merkle_layer_chunk::<MerkleCompressor>(&top, &mut next);
                    layers.push(MerkleLayer::Flat(next.clone()));
                    top = next;
                }
                tree.layers = layers;
                return Ok(tree);
            }
        }
        Self::build_with_hashers(
            source_id,
            columns,
            salts,
            |id, rows, columns, salts, leaves| {
                hash_leaf_run_parallel::<MerkleCompressor>(id, rows, salts, columns, leaves);
                Ok(())
            },
            |prev, next| {
                hash_merkle_layer(prev, next);
                Ok(())
            },
        )
    }

    /// Build with trusted implementations of the salted VZP leaf hash and
    /// ordered SHA-512 parent hash. All leaves and every level are retained
    /// for authenticated openings. The tree validates physical dimensions
    /// and supplies exact-length destinations to both callbacks.
    pub fn build_with_hashers<E: From<MerkleError>>(
        source_id: u32,
        columns: &[Vec<M31>],
        salts: Vec<[u8; LEAF_SALT_BYTES]>,
        hash_leaves: impl FnOnce(u32, u32, &[Vec<M31>], &[[u8; 64]], &mut [[u8; 64]]) -> Result<(), E>,
        hash_parents: impl FnMut(&[[u8; 64]], &mut [[u8; 64]]) -> Result<(), E>,
    ) -> Result<Self, E> {
        let row_count = columns.first().map_or(0, Vec::len);
        Self::build_from_leaves(
            source_id,
            columns.len(),
            row_count,
            salts,
            |id, rows, salts, leaves| {
                for col in columns {
                    if col.len() != row_count {
                        return Err(MerkleError::InvalidActiveRowCount {
                            expected: row_count,
                            actual: col.len(),
                        }
                        .into());
                    }
                }
                hash_leaves(id, rows, columns, salts, leaves)
            },
            hash_parents,
        )
    }

    /// Build from the salted leaf hashes of `leaf_count` columns of `row_count`
    /// cells, for a prover that never holds the columns. The caller's leaf hasher
    /// is trusted exactly as in [`Self::build_with_hashers`]. An opening still
    /// rehashes every column it releases against these leaves.
    pub fn build_from_leaves<E: From<MerkleError>>(
        source_id: u32,
        leaf_count: usize,
        row_count: usize,
        salts: Vec<[u8; LEAF_SALT_BYTES]>,
        hash_leaves: impl FnOnce(u32, u32, &[[u8; 64]], &mut [[u8; 64]]) -> Result<(), E>,
        mut hash_parents: impl FnMut(&[[u8; 64]], &mut [[u8; 64]]) -> Result<(), E>,
    ) -> Result<Self, E> {
        let n = leaf_count;
        // Take ownership before validating geometry so every return path erases salts.
        let depth = n.trailing_zeros();
        let mut tree = Self {
            source_id,
            active_rows: 0,
            depth,
            salts,
            layers: Vec::new(),
        };
        if n == 0 || !n.is_power_of_two() {
            return Err(MerkleError::LeavesNotPowerOfTwo { count: n }.into());
        }
        if tree.salts.len() != n {
            return Err(MerkleError::SaltCountMismatch {
                leaves: n,
                salts: tree.salts.len(),
            }
            .into());
        }
        let max_rows = WireLimits::default().max_active_rows as usize;
        if !(1..=max_rows).contains(&row_count) {
            return Err(MerkleError::InvalidActiveRowCount {
                expected: row_count.clamp(1, max_rows),
                actual: row_count,
            }
            .into());
        }
        tree.active_rows = row_count as u32;
        let mut leaves = vec![[0; 64]; n];
        hash_leaves(source_id, tree.active_rows, &tree.salts, &mut leaves)?;

        let mut layers = Vec::with_capacity(depth as usize + 1);
        layers.push(MerkleLayer::Flat(leaves));
        for d in 0..depth as usize {
            let MerkleLayer::Flat(prev) = &layers[d] else {
                unreachable!("build_from_leaves uses flat layers");
            };
            let mut next = vec![[0; 64]; prev.len() / 2];
            hash_parents(prev, &mut next)?;
            layers.push(MerkleLayer::Flat(next));
        }

        tree.layers = layers;
        Ok(tree)
    }

    /// Chunked variant of [`Self::build_from_leaves`] that pre-allocates `chunk_count`
    /// power-of-two subtree buffers in parallel and invokes `hash_leaf_chunk` + `hash_parents`
    /// sequentially per subtree so both CPU (L3-resident) and GPU backends run cleanly.
    pub fn build_chunked_from_leaves<E: From<MerkleError>>(
        source_id: u32,
        leaf_count: usize,
        row_count: usize,
        chunk_count: usize,
        salts: Vec<[u8; LEAF_SALT_BYTES]>,
        mut hash_leaf_chunk: impl FnMut(u32, u32, usize, &[[u8; 64]], &mut [[u8; 64]]) -> Result<(), E>,
        mut hash_parents: impl FnMut(&[[u8; 64]], &mut [[u8; 64]]) -> Result<(), E>,
    ) -> Result<Self, E> {
        if cfg!(miri)
            || chunk_count <= 1
            || !chunk_count.is_power_of_two()
            || !leaf_count.is_power_of_two()
            || leaf_count < chunk_count * 4
        {
            return Self::build_from_leaves(
                source_id,
                leaf_count,
                row_count,
                salts,
                |id, rows, salts, leaves| hash_leaf_chunk(id, rows, 0, salts, leaves),
                hash_parents,
            );
        }
        let n = leaf_count;
        let depth = n.trailing_zeros();
        let mut tree = Self {
            source_id,
            active_rows: 0,
            depth,
            salts,
            layers: Vec::new(),
        };
        if tree.salts.len() != n {
            return Err(MerkleError::SaltCountMismatch {
                leaves: n,
                salts: tree.salts.len(),
            }
            .into());
        }
        let max_rows = WireLimits::default().max_active_rows as usize;
        if !(1..=max_rows).contains(&row_count) {
            return Err(MerkleError::InvalidActiveRowCount {
                expected: row_count.clamp(1, max_rows),
                actual: row_count,
            }
            .into());
        }
        tree.active_rows = row_count as u32;
        let chunk_leaves = n / chunk_count;
        let sub_depth = chunk_leaves.trailing_zeros() as usize;

        // Pre-allocate all leaf chunks and all internal subtree chunks in parallel
        // (2 threads per chunk: one for leaves, one for internal nodes) to avoid
        // single-threaded minor page faults across 64 MiB of `[u8; 64]` vectors.
        type DigestVec = Vec<[u8; 64]>;
        let (mut leaf_chunks, mut internal_chunks): (Vec<DigestVec>, Vec<Vec<DigestVec>>) =
            std::thread::scope(|scope| {
                let mut leaf_handles = Vec::with_capacity(chunk_count);
                let mut int_handles = Vec::with_capacity(chunk_count);
                for _ in 0..chunk_count {
                    leaf_handles.push(scope.spawn(move || vec![[0u8; 64]; chunk_leaves]));
                    int_handles.push(scope.spawn(move || {
                        let mut subs = Vec::with_capacity(sub_depth);
                        let mut len = chunk_leaves / 2;
                        for _ in 0..sub_depth {
                            subs.push(vec![[0u8; 64]; len]);
                            len /= 2;
                        }
                        subs
                    }));
                }
                let leaves = leaf_handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect();
                let internals = int_handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect();
                (leaves, internals)
            });

        let mut top = Vec::with_capacity(chunk_count);
        for c in 0..chunk_count {
            let start = c * chunk_leaves;
            let leaves = &mut leaf_chunks[c];
            hash_leaf_chunk(
                source_id,
                tree.active_rows,
                start,
                &tree.salts[start..start + chunk_leaves],
                leaves,
            )?;
            let subs = &mut internal_chunks[c];
            if sub_depth > 0 {
                hash_parents(leaves, &mut subs[0])?;
                for d in 1..sub_depth {
                    let (head, tail) = subs.split_at_mut(d);
                    hash_parents(&head[d - 1], &mut tail[0])?;
                }
                top.push(subs[sub_depth - 1][0]);
            } else {
                top.push(leaves[0]);
            }
        }

        let mut layers = Vec::with_capacity(depth as usize + 1);
        layers.push(MerkleLayer::from_chunks(leaf_chunks));
        for d in 0..sub_depth.saturating_sub(1) {
            let mut chunks = Vec::with_capacity(chunk_count);
            for subs in &mut internal_chunks {
                chunks.push(core::mem::take(&mut subs[d]));
            }
            layers.push(MerkleLayer::from_chunks(chunks));
        }
        layers.push(MerkleLayer::Flat(top.clone()));
        while top.len() > 1 {
            let mut next = vec![[0u8; 64]; top.len() / 2];
            hash_parents(&top, &mut next)?;
            layers.push(MerkleLayer::Flat(next.clone()));
            top = next;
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

/// SHA-512 compression backend selected for the normal leaf and internal-node paths.
pub fn merkle_sha512_backend() -> &'static str {
    #[cfg(feature = "simd-sha512")]
    {
        MerkleCompressor::backend().as_str()
    }
    #[cfg(not(feature = "simd-sha512"))]
    {
        "scalar"
    }
}

#[derive(Clone, Copy)]
struct Leaf<'a> {
    index: u64,
    salt: &'a [u8; LEAF_SALT_BYTES],
    cells: &'a [M31],
}

/// One 128-byte VZP header, canonical little-endian cells, then the FIPS
/// padding. Scratch consists of one block and one chaining state per column
/// regardless of its height. N is one for a single leaf and four for a batch.
fn hash_leaf_group<const N: usize>(
    source_id: u32,
    active_rows: u32,
    leaves: [Leaf<'_>; N],
    out: &mut [[u8; 64]; N],
    compress: impl Fn(&mut [[u64; 8]; N], &[[u8; 128]; N]),
) {
    let rows = leaves[0].cells.len();
    debug_assert!(leaves.iter().all(|l| l.cells.len() == rows));
    let mut states = [SHA512_INITIAL_STATE; N];
    let mut blocks = [[0u8; 128]; N];
    for (block, leaf) in blocks.iter_mut().zip(&leaves) {
        block[..10].copy_from_slice(b"OBORO-VZP1");
        block[10..14].copy_from_slice(&source_id.to_le_bytes());
        block[14..18].copy_from_slice(&active_rows.to_le_bytes());
        block[18..26].copy_from_slice(&leaf.index.to_le_bytes());
        block[26..90].copy_from_slice(leaf.salt);
    }
    compress(&mut states, &blocks);

    let tail = rows / 32 * 32;
    for start in (0..tail).step_by(32) {
        for (block, leaf) in blocks.iter_mut().zip(&leaves) {
            write_cells(block, &leaf.cells[start..start + 32]);
        }
        compress(&mut states, &blocks);
    }
    let used = (rows - tail) * 4;
    for (block, leaf) in blocks.iter_mut().zip(&leaves) {
        write_cells(&mut block[..used], &leaf.cells[tail..]);
        block[used..].fill(0);
        block[used] = 0x80;
    }
    if used >= 112 {
        compress(&mut states, &blocks);
        blocks.fill([0; 128]);
    }
    let bits = ((128 + 4 * rows as u128) * 8).to_be_bytes();
    for block in &mut blocks {
        block[112..].copy_from_slice(&bits);
    }
    compress(&mut states, &blocks);
    for (digest, state) in out.iter_mut().zip(&states) {
        for (bytes, word) in digest.chunks_exact_mut(8).zip(state) {
            bytes.copy_from_slice(&word.to_be_bytes());
        }
    }
    zeroize_with(&mut blocks, [0; 128]);
    zeroize_with(&mut states, [0; 8]);
}

fn write_cells(block: &mut [u8], cells: &[M31]) {
    for (dst, cell) in block.chunks_exact_mut(4).zip(cells) {
        dst.copy_from_slice(&cell.value().to_le_bytes());
    }
}

fn hash_one<C: Sha512Compress>(
    source_id: u32,
    active_rows: u32,
    leaf: Leaf<'_>,
    out: &mut [u8; 64],
) {
    hash_leaf_group(
        source_id,
        active_rows,
        [leaf],
        core::array::from_mut(out),
        |states, blocks| C::compress_blocks(&mut states[0], blocks),
    );
}

/// Hash the RFC-0003 VZP leaf. The first 128-byte SHA-512 block holds the
/// 10-byte tag, source ID, row count, leaf index, 64-byte salt and 38 zero bytes.
/// Canonical M31 cells start at the next block.
pub fn hash_salted_leaf(
    source_id: u32,
    active_rows: u32,
    leaf_index: u64,
    salt: &[u8; LEAF_SALT_BYTES],
    column: &[M31],
) -> [u8; 64] {
    let mut out = [0; 64];
    hash_one::<MerkleCompressor>(
        source_id,
        active_rows,
        Leaf {
            index: leaf_index,
            salt,
            cells: column,
        },
        &mut out,
    );
    out
}

/// The validated opening supplies salts and equal-height columns in the same
/// sorted distinct index order. Output slots are reused by the Q44 tree fold.
pub(crate) fn hash_salted_leaves_with<C: Sha512Compress>(
    source_id: u32,
    active_rows: u32,
    indices: &[usize],
    salts: &[[u8; 64]],
    columns: &[Vec<M31>],
    out: &mut [[u8; 64]],
) {
    assert_eq!(indices.len(), out.len());
    hash_leaf_run::<C>(source_id, active_rows, salts, columns, out, |rank| {
        indices[rank] as u64
    });
}

/// Batched 4-way salted leaf hashing over borrowed column slices and tree salts.
pub(crate) fn hash_salted_leaf_slices_with<C: Sha512Compress>(
    source_id: u32,
    active_rows: u32,
    indices: &[usize],
    all_salts: &[[u8; 64]],
    columns: &[&[M31]],
    out: &mut [[u8; 64]],
) {
    assert_eq!(indices.len(), out.len());
    assert_eq!(columns.len(), out.len());
    let leaf_at = |i: usize| Leaf {
        index: indices[i] as u64,
        salt: &all_salts[indices[i]],
        cells: columns[i],
    };
    let batched = out.len() / 4 * 4;
    let (main, tail) = out.split_at_mut(batched);
    #[allow(unused_mut)]
    let mut handled = false;
    #[cfg(feature = "simd-sha512")]
    if batched > 0
        && core::any::type_name::<C>() != core::any::type_name::<oboro_core::sha512::ScalarSha512>()
        && columns.iter().all(|c| c.len() == active_rows as usize)
    {
        let mut idx_buf = [0u64; 64];
        let mut salt_buf = [&all_salts[0]; 64];
        let mut col_buf: [&[M31]; 64] = [&[]; 64];
        handled = true;
        let mut pos = 0usize;
        while pos < batched {
            let chunk = (batched - pos).min(64);
            for k in 0..chunk {
                let idx = indices[pos + k];
                idx_buf[k] = idx as u64;
                salt_buf[k] = &all_salts[idx];
                col_buf[k] = columns[pos + k];
            }
            if !oboro_sha512_simd::circle_simd::try_hash_salted_vzp_leaf_slices(
                source_id,
                active_rows,
                &idx_buf[..chunk],
                &salt_buf[..chunk],
                &col_buf[..chunk],
                &mut main[pos..pos + chunk],
            ) {
                handled = false;
                break;
            }
            pos += chunk;
        }
    }
    if !handled {
        for (i, digests) in main.chunks_exact_mut(4).enumerate() {
            let leaves = core::array::from_fn(|lane| leaf_at(i * 4 + lane));
            hash_leaf_group(
                source_id,
                active_rows,
                leaves,
                digests.try_into().expect("four leaves"),
                C::compress_four_blocks,
            );
        }
    }
    for (lane, dst) in tail.iter_mut().enumerate() {
        hash_one::<C>(source_id, active_rows, leaf_at(batched + lane), dst);
    }
}

fn hash_leaf_run<C: Sha512Compress>(
    source_id: u32,
    active_rows: u32,
    salts: &[[u8; 64]],
    columns: &[Vec<M31>],
    out: &mut [[u8; 64]],
    index_at: impl Fn(usize) -> u64,
) {
    assert_eq!(salts.len(), out.len());
    assert_eq!(columns.len(), out.len());
    let leaf_at = |i: usize| Leaf {
        index: index_at(i),
        salt: &salts[i],
        cells: &columns[i],
    };
    let batched = out.len() / 4 * 4;
    let (main, tail) = out.split_at_mut(batched);
    #[allow(unused_mut)]
    let mut handled = false;
    #[cfg(feature = "simd-sha512")]
    if batched > 0
        && core::any::type_name::<C>() != core::any::type_name::<oboro_core::sha512::ScalarSha512>()
        && columns.iter().all(|c| c.len() == active_rows as usize)
    {
        let mut idx_buf = [0u64; 64];
        let mut salt_buf = [&salts[0]; 64];
        let mut col_buf: [&[M31]; 64] = [&[]; 64];
        handled = true;
        let mut pos = 0usize;
        while pos < batched {
            let chunk = (batched - pos).min(64);
            for k in 0..chunk {
                idx_buf[k] = index_at(pos + k);
                salt_buf[k] = &salts[pos + k];
                col_buf[k] = &columns[pos + k];
            }
            if !oboro_sha512_simd::circle_simd::try_hash_salted_vzp_leaf_slices(
                source_id,
                active_rows,
                &idx_buf[..chunk],
                &salt_buf[..chunk],
                &col_buf[..chunk],
                &mut main[pos..pos + chunk],
            ) {
                handled = false;
                break;
            }
            pos += chunk;
        }
    }
    if !handled {
        for (i, digests) in main.chunks_exact_mut(4).enumerate() {
            let leaves = core::array::from_fn(|lane| leaf_at(i * 4 + lane));
            hash_leaf_group(
                source_id,
                active_rows,
                leaves,
                digests.try_into().expect("four leaves"),
                C::compress_four_blocks,
            );
        }
    }
    for (lane, dst) in tail.iter_mut().enumerate() {
        hash_one::<C>(source_id, active_rows, leaf_at(batched + lane), dst);
    }
}

#[inline]
fn merkle_worker_count(work_units: usize, min_per_worker: usize) -> usize {
    if cfg!(miri) || work_units < 2 * min_per_worker {
        return 1;
    }
    let avail = std::thread::available_parallelism().map_or(1, |n| n.get());
    avail.min(16).min(work_units / min_per_worker).max(1)
}

fn hash_merkle_layer_chunk<C: Sha512Compress>(children: &[[u8; 64]], out: &mut [[u8; 64]]) {
    let batched = out.len() / 4 * 4;
    let (main_out, tail_out) = out.split_at_mut(batched);
    #[allow(unused_mut)]
    let mut handled = false;
    #[cfg(feature = "simd-sha512")]
    if batched > 0
        && core::any::type_name::<C>() != core::any::type_name::<oboro_core::sha512::ScalarSha512>()
    {
        handled = oboro_sha512_simd::circle_simd::try_compress_merkle_layer(
            &children[..batched * 2],
            main_out,
        );
    }
    if !handled {
        for (chunk, parents) in children[..batched * 2]
            .chunks_exact(8)
            .zip(main_out.chunks_exact_mut(4))
        {
            let mut pairs = [([0; 64], [0; 64]); 4];
            for (pair, pair_children) in pairs.iter_mut().zip(chunk.chunks_exact(2)) {
                *pair = (pair_children[0], pair_children[1]);
            }
            C::compress_merkle_pairs(&pairs, parents);
        }
    }
    if !tail_out.is_empty() {
        let mut pairs = [([0; 64], [0; 64]); 4];
        for (pair, pair_children) in pairs
            .iter_mut()
            .zip(children[batched * 2..].chunks_exact(2))
        {
            *pair = (pair_children[0], pair_children[1]);
        }
        C::compress_merkle_pairs(&pairs[..tail_out.len()], tail_out);
    }
}

/// Hash a complete Merkle layer (`children.len() == 2 * out.len()`) using
/// 4-way batched SHA-512 compression, parallelized across CPU cores on large layers.
pub fn hash_merkle_layer(children: &[[u8; 64]], out: &mut [[u8; 64]]) {
    assert_eq!(children.len(), out.len() * 2);
    let workers = merkle_worker_count(out.len(), 512);
    if workers == 1 {
        hash_merkle_layer_chunk::<MerkleCompressor>(children, out);
        return;
    }
    let parents_per_worker = out.len().div_ceil(workers).div_ceil(4) * 4;
    std::thread::scope(|scope| {
        for (child_chunk, parent_chunk) in children
            .chunks(parents_per_worker * 2)
            .zip(out.chunks_mut(parents_per_worker))
        {
            scope.spawn(move || {
                hash_merkle_layer_chunk::<MerkleCompressor>(child_chunk, parent_chunk);
            });
        }
    });
}

fn hash_salted_leaves_flat_chunk<C: Sha512Compress>(
    source_id: u32,
    active_rows: u32,
    first_col: u64,
    columns: &[M31],
    salts: &[[u8; 64]],
    out: &mut [[u8; 64]],
) {
    let rows = active_rows as usize;
    let leaf_at = |i: usize| Leaf {
        index: first_col + i as u64,
        salt: &salts[i],
        cells: &columns[i * rows..(i + 1) * rows],
    };
    let batched = out.len() / 4 * 4;
    let (main, tail) = out.split_at_mut(batched);
    #[allow(unused_mut)]
    let mut handled = false;
    #[cfg(feature = "simd-sha512")]
    if batched > 0
        && core::any::type_name::<C>() != core::any::type_name::<oboro_core::sha512::ScalarSha512>()
    {
        handled = oboro_sha512_simd::circle_simd::try_hash_salted_vzp_leaves_flat(
            source_id,
            active_rows,
            first_col,
            &columns[..batched * rows],
            &salts[..batched],
            main,
        );
    }
    if !handled {
        for (i, digests) in main.chunks_exact_mut(4).enumerate() {
            let leaves = core::array::from_fn(|lane| leaf_at(i * 4 + lane));
            hash_leaf_group(
                source_id,
                active_rows,
                leaves,
                digests.try_into().expect("four leaves"),
                C::compress_four_blocks,
            );
        }
    }
    for (lane, dst) in tail.iter_mut().enumerate() {
        hash_one::<C>(source_id, active_rows, leaf_at(batched + lane), dst);
    }
}

/// Hash a contiguous column-major slice of salted VZP leaves (`columns.len() == out.len() * active_rows`)
/// using 4-way batched SHA-512 compression, parallelized across CPU cores on large batches.
pub fn hash_salted_leaves_flat(
    source_id: u32,
    active_rows: u32,
    first_col: u64,
    columns: &[M31],
    salts: &[[u8; 64]],
    out: &mut [[u8; 64]],
) {
    let rows = active_rows as usize;
    assert_eq!(salts.len(), out.len());
    assert_eq!(Some(columns.len()), out.len().checked_mul(rows));
    let blocks_per_leaf = 2 + rows / 32;
    let workers = merkle_worker_count(out.len().saturating_mul(blocks_per_leaf), 2048);
    if workers == 1 || out.len() < 16 {
        hash_salted_leaves_flat_chunk::<MerkleCompressor>(
            source_id,
            active_rows,
            first_col,
            columns,
            salts,
            out,
        );
        return;
    }
    let cols_per_worker = out.len().div_ceil(workers).div_ceil(4) * 4;
    std::thread::scope(|scope| {
        for (chunk_idx, (salt_chunk, out_chunk)) in salts
            .chunks(cols_per_worker)
            .zip(out.chunks_mut(cols_per_worker))
            .enumerate()
        {
            let start = chunk_idx * cols_per_worker;
            let col_chunk = &columns[start * rows..(start + out_chunk.len()) * rows];
            let chunk_first = first_col + start as u64;
            scope.spawn(move || {
                hash_salted_leaves_flat_chunk::<MerkleCompressor>(
                    source_id,
                    active_rows,
                    chunk_first,
                    col_chunk,
                    salt_chunk,
                    out_chunk,
                );
            });
        }
    });
}

/// Hash row-major FFT output without materializing a second codeword.
/// The dyadic all-zero rows after the occupied prefix are hashed too.
pub fn hash_salted_leaves_row_major(
    source_id: u32,
    active_rows: u32,
    evaluations: &[M31],
    salts: &[[u8; 64]],
    leaves: &mut [[u8; 64]],
) {
    let rows = active_rows as usize;
    let domain = leaves.len();
    assert!(
        (1..=oboro_core::WireLimits::default().max_active_rows).contains(&active_rows)
            && domain > 0
    );
    assert_eq!(salts.len(), domain);
    assert_eq!(evaluations.len() % domain, 0);
    assert!(evaluations.len() / domain <= rows);
    let workers = merkle_worker_count(domain.saturating_mul(2 + rows / 32), 2048);
    let batch = domain.div_ceil(workers).div_ceil(4) * 4;
    let hash = |start: usize, out: &mut [[u8; 64]]| {
        // Up to 128 KiB per worker for common widths. Align to a SHA-512 SIMD group.
        let tile = ((1 << 15) / rows / 4).max(1) * 4;
        let mut scratch = vec![M31::ZERO; tile.min(out.len()) * rows];
        for (i, digests) in out.chunks_mut(tile).enumerate() {
            let first = start + i * tile;
            let count = digests.len();
            let columns = &mut scratch[..count * rows];
            for (j, block) in columns.chunks_mut(32 * rows).enumerate() {
                let col = first + 32 * j;
                for (r, src) in evaluations.chunks_exact(domain).enumerate() {
                    for (dst, &x) in block.chunks_exact_mut(rows).zip(&src[col..]) {
                        dst[r] = x;
                    }
                }
            }
            hash_salted_leaves_flat_chunk::<MerkleCompressor>(
                source_id,
                active_rows,
                first as u64,
                columns,
                &salts[first..first + count],
                digests,
            );
        }
    };
    if workers == 1 {
        return hash(0, leaves);
    }
    std::thread::scope(|scope| {
        for (worker, out) in leaves.chunks_mut(batch).enumerate() {
            scope.spawn(move || hash(worker * batch, out));
        }
    });
}

fn hash_leaf_run_parallel<C: Sha512Compress>(
    source_id: u32,
    active_rows: u32,
    salts: &[[u8; 64]],
    columns: &[Vec<M31>],
    out: &mut [[u8; 64]],
) {
    assert_eq!(salts.len(), out.len());
    assert_eq!(columns.len(), out.len());
    let blocks_per_leaf = 2 + active_rows as usize / 32;
    let workers = merkle_worker_count(out.len() * blocks_per_leaf, 2048);
    if workers == 1 || out.len() < 16 {
        hash_leaf_run::<C>(source_id, active_rows, salts, columns, out, |i| i as u64);
        return;
    }
    let cols_per_worker = out.len().div_ceil(workers).div_ceil(4) * 4;
    std::thread::scope(|scope| {
        for (chunk_idx, ((col_chunk, salt_chunk), out_chunk)) in columns
            .chunks(cols_per_worker)
            .zip(salts.chunks(cols_per_worker))
            .zip(out.chunks_mut(cols_per_worker))
            .enumerate()
        {
            let base = (chunk_idx * cols_per_worker) as u64;
            scope.spawn(move || {
                hash_leaf_run::<C>(
                    source_id,
                    active_rows,
                    salt_chunk,
                    col_chunk,
                    out_chunk,
                    |i| base + i as u64,
                );
            });
        }
    });
}

pub fn hash_internal_node(left: &[u8; 64], right: &[u8; 64]) -> [u8; 64] {
    sha512_merkle_pair::<MerkleCompressor>(left, right)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vzp_batches_match_independent_fips_messages_across_padding_boundaries() {
        let indices = [0, 3, 5, 12, 19, 34, 55, 61, 93];
        let salts: [[u8; 64]; 9] =
            core::array::from_fn(|i| core::array::from_fn(|j| (i * 37 + j) as u8));
        let source_id = 0x741283u32;
        // 28 cells need a second SHA padding block; 32 fill a payload block.
        let heights: &[usize] = if cfg!(miri) {
            &[27, 28, 32]
        } else {
            &[0, 1, 27, 28, 31, 32, 33, 59, 60, 63, 64, 65, 3636, 33792]
        };
        for &rows in heights {
            let columns: Vec<Vec<M31>> = (0..indices.len())
                .map(|i| {
                    (0..rows)
                        .map(|j| M31::from_i64((i as i64 + 19) * 65537 - (j as i64 + 1) * 7919))
                        .collect()
                })
                .collect();
            let expected: Vec<_> = columns
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let mut preimage = b"OBORO-VZP1".to_vec();
                    preimage.extend(source_id.to_le_bytes());
                    preimage.extend((rows as u32).to_le_bytes());
                    preimage.extend((indices[i] as u64).to_le_bytes());
                    preimage.extend(salts[i]);
                    preimage.resize(128, 0);
                    for cell in c {
                        preimage.extend(cell.value().to_le_bytes());
                    }
                    oboro_core::sha512(&preimage)
                })
                .collect();
            // The wide cases cover two full quads and one trailing leaf. The
            // narrow cases additionally check every smaller batch length.
            let counts: &[usize] = if rows > 65 || cfg!(miri) {
                &[9]
            } else {
                &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
            };
            for &n in counts {
                let mut actual = [[0; 64]; 9];
                hash_salted_leaves_with::<MerkleCompressor>(
                    source_id,
                    rows as u32,
                    &indices[..n],
                    &salts[..n],
                    &columns[..n],
                    &mut actual[..n],
                );
                assert_eq!(&actual[..n], &expected[..n], "rows={rows} leaves={n}");
                assert!(actual[n..].iter().all(|d| d == &[0; 64]));
            }
        }
    }

    #[test]
    fn single_leaf_hashes_supplied_header_and_column_independently() {
        // This byte-hash API historically accepts a count distinct from the
        // actual slice length. The verification entry points enforce geometry.
        let salt = [99; 64];
        let value = M31::new(0x04030201);
        let mut bytes = [0u8; 132];
        bytes[..10].copy_from_slice(b"OBORO-VZP1");
        bytes[10..14].copy_from_slice(&12u32.to_le_bytes());
        bytes[14..18].copy_from_slice(&42u32.to_le_bytes());
        bytes[18..26].copy_from_slice(&u64::MAX.to_le_bytes());
        bytes[26..90].copy_from_slice(&salt);
        bytes[128..].copy_from_slice(&[1, 2, 3, 4]);
        assert_eq!(
            hash_salted_leaf(12, 42, u64::MAX, &salt, &[value]),
            oboro_core::sha512(&bytes)
        );
    }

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

    #[test]
    fn parallel_merkle_layer_and_salted_leaves_match_scalar_across_thresholds() {
        for parents_len in [1usize, 3, 4, 7, 15, 16, 65, 256, 513] {
            let children: Vec<[u8; 64]> = (0..2 * parents_len)
                .map(|i| {
                    let mut node = [0u8; 64];
                    node[..8].copy_from_slice(&(i as u64).to_le_bytes());
                    node[63] = (i & 0xff) as u8;
                    node
                })
                .collect();
            let mut got = vec![[0u8; 64]; parents_len];
            hash_merkle_layer(&children, &mut got);
            for (idx, (pair, actual)) in children.chunks_exact(2).zip(&got).enumerate() {
                assert_eq!(
                    *actual,
                    hash_internal_node(&pair[0], &pair[1]),
                    "hash_merkle_layer mismatch parents_len={parents_len} idx={idx}"
                );
            }
        }

        for &(leaves, rows, first_col) in &[
            (1usize, 1u32, 0u64),
            (3, 3, 7),
            (4, 0, 7),
            (4, 16, 13),
            (15, 16, 137),
            (16, 33, 5),
            (65, 16, 99),
            (513, 16, 1024),
            (2048, 0, 0),
        ] {
            let r = rows as usize;
            let flat: Vec<M31> = (0..leaves * r)
                .map(|i| M31::from_u64((i as u64).wrapping_mul(2654435761) + 1))
                .collect();
            let salts: Vec<[u8; 64]> = (0..leaves)
                .map(|i| {
                    let mut s = [0u8; 64];
                    s[..8].copy_from_slice(&((i as u64) + first_col).to_le_bytes());
                    s[63] = (i.wrapping_mul(31) & 0xff) as u8;
                    s
                })
                .collect();
            let mut got = vec![[0u8; 64]; leaves];
            hash_salted_leaves_flat(17, rows, first_col, &flat, &salts, &mut got);
            for (idx, (salt, actual)) in salts.iter().zip(&got).enumerate() {
                let col = &flat[idx * r..(idx + 1) * r];
                assert_eq!(
                    *actual,
                    hash_salted_leaf(17, rows, first_col + idx as u64, salt, col),
                    "hash_salted_leaves_flat mismatch leaves={leaves} rows={rows} idx={idx}"
                );
            }
        }
    }

    #[test]
    fn row_major_salted_leaves_match_flat_zero_padded_columns() {
        for &(live, leaves) in &[
            (1usize, 1usize),
            (5, 35),
            (17, 65),
            (65, if cfg!(miri) { 8 } else { 4097 }),
        ] {
            let rows = live.next_power_of_two();
            let evals: Vec<_> = (0..live * leaves)
                .map(|i| M31::from_u64((i as u64 + 1) * 137))
                .collect();
            let mut flat = vec![M31::ZERO; rows * leaves];
            for (i, &v) in evals.iter().enumerate() {
                flat[i % leaves * rows + i / leaves] = v;
            }
            let salts: Vec<_> = (0..leaves).map(|i| [i as u8; 64]).collect();
            let mut got = vec![[0; 64]; leaves];
            let mut want = got.clone();
            hash_salted_leaves_row_major(3, rows as u32, &evals, &salts, &mut got);
            hash_salted_leaves_flat(3, rows as u32, 0, &flat, &salts, &mut want);
            assert_eq!(got, want);
        }
    }

    #[test]
    fn chunked_merkle_tree_matches_flat_root_and_openings() {
        let n = if cfg!(miri) { 64usize } else { 4096usize };
        let rows = 4usize;
        let columns: Vec<Vec<M31>> = (0..n)
            .map(|c| {
                (0..rows)
                    .map(|r| M31::from_u64((c as u64) * 131 + (r as u64) * 17 + 3))
                    .collect()
            })
            .collect();
        let salts: Vec<[u8; 64]> = (0..n)
            .map(|i| {
                let mut s = [0u8; 64];
                s[..8].copy_from_slice(&(i as u64).to_le_bytes());
                s[63] = (i & 0xff) as u8;
                s
            })
            .collect();
        let flat = SaltedMerkleTree512::build_with_hashers::<MerkleError>(
            99,
            &columns,
            salts.clone(),
            |id, r, cols, ss, out| {
                hash_leaf_run_parallel::<MerkleCompressor>(id, r, ss, cols, out);
                Ok(())
            },
            |prev, next| {
                hash_merkle_layer(prev, next);
                Ok(())
            },
        )
        .unwrap();
        let fast = SaltedMerkleTree512::build(99, &columns, salts.clone()).unwrap();
        assert_eq!(fast.root(), flat.root());
        let flat_cells: Vec<M31> = columns.iter().flat_map(|c| c.iter().copied()).collect();
        for chunk_count in [1usize, 2, 4, 8, 16] {
            let chunked = SaltedMerkleTree512::build_chunked_from_leaves::<MerkleError>(
                99,
                n,
                rows,
                chunk_count,
                salts.clone(),
                |id, r, col_start, ss, out| {
                    let count = ss.len();
                    hash_salted_leaves_flat(
                        id,
                        r,
                        col_start as u64,
                        &flat_cells[col_start * rows..(col_start + count) * rows],
                        ss,
                        out,
                    );
                    Ok(())
                },
                |prev, next| {
                    hash_merkle_layer(prev, next);
                    Ok(())
                },
            )
            .unwrap();
            assert_eq!(chunked.root(), flat.root(), "chunk_count={chunk_count}");
            for idx in [0usize, 1, n / 3, n / 2 - 1, n / 2, n - 1] {
                assert_eq!(fast.open(idx).unwrap(), flat.open(idx).unwrap());
                assert_eq!(chunked.open(idx).unwrap(), flat.open(idx).unwrap());
            }
            let queried = [0usize, 3, n / 4 + 1, n / 2 + 5, n - 1];
            let b_flat = flat.open_q44(2, &queried, &columns).unwrap();
            let b_fast = fast.open_q44(2, &queried, &columns).unwrap();
            let b_chunked = chunked.open_q44(2, &queried, &columns).unwrap();
            assert_eq!(b_fast, b_flat);
            assert_eq!(b_chunked, b_flat);
        }
    }
}
