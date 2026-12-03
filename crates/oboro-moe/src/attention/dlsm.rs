//! Checked dyadic key intervals and persistent checkpoints for one public signed-i16 K/V source.
//!
//! The clear SHA-512 format gives each object a distinct ASCII domain below, followed by
//! the 64-byte source ID and a u32 lane count. Page hashes bind the absolute first key,
//! then the K and V lanes in token order, then the real row count. Nodes bind the absolute
//! start, row count and ordered child roots. The content hash binds the total rows and
//! ordered frontier descriptors, then the partial page hash when a tail is present.
//! Each descriptor contributes its start, row count and digest. Counts, offsets and
//! the frontier length are u32 LE. Epochs are u64 LE. Lane cells are signed i16 LE.

use crate::irope::MAX_CONTEXT;
use crate::{MoeError, KV_BLOCK_ALIGNMENT as PAGE};
use oboro_core::Sha512;
use std::fmt;
use std::sync::Arc;

type Digest = [u8; 64];

/// One complete, epoch-scoped interval of absolute keys. A partial tail has no such descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DlsmKvBlockDescriptor {
    pub start_key_abs: usize,
    pub block_len: usize,
    pub epoch: u64,
    pub block_root: Digest,
}

/// Check the geometry of an ordered buddy merge. Authenticating the two inputs and
/// establishing the parent's contents are separate from this descriptor check.
pub fn validate_dlsm_kv_merge(
    left: &DlsmKvBlockDescriptor,
    right: &DlsmKvBlockDescriptor,
) -> Result<(), MoeError> {
    for block in [left, right] {
        if block.start_key_abs % PAGE != 0 {
            return Err(MoeError::MisalignedKvBlockBoundary {
                block_start_key: block.start_key_abs,
                alignment: PAGE,
            });
        }
    }
    let len = left.block_len;
    if !(PAGE..=MAX_CONTEXT / 2).contains(&len)
        || !len.is_power_of_two()
        || right.block_len != len
        || left.epoch != right.epoch
        || left.start_key_abs > MAX_CONTEXT - 2 * len
        || left.start_key_abs % (2 * len) != 0
        || right.start_key_abs != left.start_key_abs + len
    {
        return Err(MoeError::InvalidKvGeometry);
    }
    Ok(())
}

struct Piece {
    offset: usize,
    keys: Box<[i16]>,
    values: Box<[i16]>,
}

struct Page {
    root: Digest,
    pieces: Vec<Arc<Piece>>,
}

// Complete pages are immutable and can be shared across forks. The open page
// holds at most 1024 pieces; extending it copies only references to old pieces.
#[derive(Clone)]
struct Contents {
    pages: Vec<Arc<Page>>,
    open_pieces: Vec<Arc<Piece>>,
    open_hash: Sha512,
    rows: usize,
    frontier: Vec<(usize, usize, Digest)>,
}

fn frame(domain: &[u8], source_id: &Digest, lanes: usize) -> Sha512 {
    let mut hash = Sha512::new();
    hash.update(domain);
    hash.update(source_id);
    hash.update(&(lanes as u32).to_le_bytes());
    hash
}

fn new_page_hash(source_id: &Digest, lanes: usize, start: usize) -> Sha512 {
    let mut hash = frame(b"oboro/public/KV/page/v1", source_id, lanes);
    hash.update(&(start as u32).to_le_bytes());
    hash
}

fn hash_cells(hash: &mut Sha512, cells: &[i16]) {
    let mut bytes = [0; 128];
    for chunk in cells.chunks(64) {
        for (pair, &cell) in bytes.chunks_exact_mut(2).zip(chunk) {
            pair.copy_from_slice(&cell.to_le_bytes());
        }
        hash.update(&bytes[..2 * chunk.len()]);
    }
}

impl Contents {
    fn open_root(&self, len: usize) -> Digest {
        let mut hash = self.open_hash.clone();
        hash.update(&(len as u32).to_le_bytes());
        hash.finalize()
    }

    fn digest(&self, source_id: &Digest, lanes: usize) -> Digest {
        let mut hash = frame(b"oboro/public/KV/contents/v1", source_id, lanes);
        hash.update(&(self.rows as u32).to_le_bytes());
        hash.update(&(self.frontier.len() as u32).to_le_bytes());
        for &(start, len, root) in &self.frontier {
            hash.update(&(start as u32).to_le_bytes());
            hash.update(&(len as u32).to_le_bytes());
            hash.update(&root);
        }
        let tail = self.rows % PAGE;
        if tail != 0 {
            hash.update(&self.open_root(tail));
        }
        hash.finalize()
    }

    fn seal(&mut self, source_id: &Digest, lanes: usize, epoch: u64) -> Result<(), MoeError> {
        let start = self.rows - PAGE;
        let root = self.open_root(PAGE);
        self.pages.push(Arc::new(Page {
            root,
            pieces: std::mem::take(&mut self.open_pieces),
        }));
        self.open_hash = new_page_hash(source_id, lanes, self.rows);
        let mut carry = DlsmKvBlockDescriptor {
            start_key_abs: start,
            block_len: PAGE,
            epoch,
            block_root: root,
        };
        while let Some(&(offset, len, left_root)) = self.frontier.last() {
            if len != carry.block_len {
                break;
            }
            let left = DlsmKvBlockDescriptor {
                start_key_abs: offset,
                block_len: len,
                epoch,
                block_root: left_root,
            };
            validate_dlsm_kv_merge(&left, &carry)?;
            let mut parent = frame(b"oboro/public/KV/node/v1", source_id, lanes);
            parent.update(&(offset as u32).to_le_bytes());
            parent.update(&((2 * len) as u32).to_le_bytes());
            parent.update(&left_root);
            parent.update(&carry.block_root);
            self.frontier.pop();
            carry.start_key_abs = offset;
            carry.block_len = 2 * len;
            carry.block_root = parent.finalize();
        }
        self.frontier
            .push((carry.start_key_abs, carry.block_len, carry.block_root));
        Ok(())
    }

    // Slices from a checked row through the end of its immutable append piece.
    fn piece_from(&self, position: usize, lanes: usize) -> (&[i16], &[i16]) {
        let page = position / PAGE;
        let offset = position % PAGE;
        let pieces = self
            .pages
            .get(page)
            .map_or(&self.open_pieces, |p| &p.pieces);
        let idx = pieces.partition_point(|p| p.offset <= offset) - 1;
        let piece = &pieces[idx];
        let first = (offset - piece.offset) * lanes;
        (&piece.keys[first..], &piece.values[first..])
    }
}

#[derive(Clone, Copy)]
#[repr(u8)]
enum Transition {
    Genesis = 0,
    Append = 1,
    Fork = 2,
    Rollover = 3,
}

/// A checkpoint of one public source with immutable backing. Its content root identifies
/// the actual ordered K/V rows independently of turn boundaries, session and epoch. Its
/// lineage root additionally identifies the source, session, edge, epoch and parent step.
/// The caller pins the authorized predecessor and branch tip outside the cache.
#[derive(Clone)]
pub struct PublicKvCheckpoint {
    source_id: Digest,
    session_id: [u8; 32],
    edge_id: [u8; 32],
    epoch: u64,
    lanes: usize,
    parent: Option<Digest>,
    operation: Transition,
    contents: Arc<Contents>,
    content_root: Digest,
}

impl fmt::Debug for PublicKvCheckpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PublicKvCheckpoint")
            .field("epoch", &self.epoch)
            .field("lanes", &self.lanes)
            .field("rows", &self.len())
            .finish_non_exhaustive()
    }
}

impl PublicKvCheckpoint {
    /// Start a clear cache. The application authenticates the source ID for the
    /// model, layer and lane layout. Each key or value row has 1..=8×128 i16 cells.
    pub fn empty(
        source_id: Digest,
        session_id: [u8; 32],
        edge_id: [u8; 32],
        epoch: u64,
        lanes: usize,
    ) -> Result<Self, MoeError> {
        if !(1..=8 * 128).contains(&lanes) {
            return Err(MoeError::InvalidKvGeometry);
        }
        let contents = Contents {
            pages: Vec::new(),
            open_pieces: Vec::new(),
            open_hash: new_page_hash(&source_id, lanes, 0),
            rows: 0,
            frontier: Vec::new(),
        };
        let content_root = contents.digest(&source_id, lanes);
        Ok(Self {
            source_id,
            session_id,
            edge_id,
            epoch,
            lanes,
            parent: None,
            operation: Transition::Genesis,
            contents: Arc::new(contents),
            content_root,
        })
    }

    pub fn source_id(&self) -> Digest {
        self.source_id
    }
    pub fn session_id(&self) -> [u8; 32] {
        self.session_id
    }
    pub fn edge_id(&self) -> [u8; 32] {
        self.edge_id
    }
    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn lanes(&self) -> usize {
        self.lanes
    }
    pub fn len(&self) -> usize {
        self.contents.rows
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn parent_root(&self) -> Option<Digest> {
        self.parent
    }
    pub fn content_root(&self) -> Digest {
        self.content_root
    }

    /// The public chain anchor for this transition. Genesis, append, fork and
    /// rollover have distinct operation tags and non-genesis anchors bind their predecessor.
    pub fn root(&self) -> Digest {
        let mut hash = frame(
            b"oboro/public/KV/checkpoint/v1",
            &self.source_id,
            self.lanes,
        );
        hash.update(&self.session_id);
        hash.update(&self.edge_id);
        hash.update(&self.epoch.to_le_bytes());
        hash.update(&[self.operation as u8]);
        if let Some(parent) = self.parent {
            hash.update(&parent);
        }
        hash.update(&self.content_root);
        hash.finalize()
    }

    fn successor(&self, expected_parent: &Digest, operation: Transition) -> Result<Self, MoeError> {
        if &self.root() != expected_parent {
            return Err(MoeError::KvLineageMismatch);
        }
        let mut next = self.clone();
        next.parent = Some(*expected_parent);
        next.operation = operation;
        Ok(next)
    }

    /// Append real rows at the current absolute end. Payloads are hashed in
    /// key-position order, K lanes then V lanes per position, each signed i16 LE.
    pub fn append(
        &self,
        expected_parent: &Digest,
        start_key_abs: usize,
        keys: &[i16],
        values: &[i16],
    ) -> Result<Self, MoeError> {
        if start_key_abs != self.len()
            || keys.is_empty()
            || keys.len() != values.len()
            || keys.len() % self.lanes != 0
            || keys.len() / self.lanes > MAX_CONTEXT - self.len()
        {
            return Err(MoeError::InvalidKvGeometry);
        }
        let mut next = self.successor(expected_parent, Transition::Append)?;
        let store = Arc::make_mut(&mut next.contents);
        let mut taken = 0;
        while taken < keys.len() {
            let offset = store.rows % PAGE;
            let cells = ((PAGE - offset) * self.lanes).min(keys.len() - taken);
            let k = &keys[taken..taken + cells];
            let v = &values[taken..taken + cells];
            for (kr, vr) in k.chunks_exact(self.lanes).zip(v.chunks_exact(self.lanes)) {
                hash_cells(&mut store.open_hash, kr);
                hash_cells(&mut store.open_hash, vr);
            }
            store.open_pieces.push(Arc::new(Piece {
                offset,
                keys: k.into(),
                values: v.into(),
            }));
            taken += cells;
            store.rows += cells / self.lanes;
            if store.rows % PAGE == 0 {
                store.seal(&self.source_id, self.lanes, self.epoch)?;
            }
        }
        next.content_root = store.digest(&self.source_id, self.lanes);
        Ok(next)
    }

    /// Start a child with the parent's actual contents. Global branch authorization
    /// and edge-ID allocation belong to the caller's durable lineage registry.
    pub fn fork_from_checkpoint(
        &self,
        expected_parent: &Digest,
        child_edge_id: [u8; 32],
    ) -> Result<Self, MoeError> {
        if child_edge_id == self.edge_id {
            return Err(MoeError::KvLineageMismatch);
        }
        let mut child = self.successor(expected_parent, Transition::Fork)?;
        child.edge_id = child_edge_id;
        Ok(child)
    }

    /// Check an identity handoff into the next epoch against every re-presented
    /// clear K and V cell. Retained rows keep their immutable backing. Private
    /// masked PCS handoffs and policies that drop or reorder rows need other relations.
    pub fn rollover(
        &self,
        expected_parent: &Digest,
        next_epoch: u64,
        retained_keys: &[i16],
        retained_values: &[i16],
    ) -> Result<Self, MoeError> {
        if self.epoch.checked_add(1) != Some(next_epoch) {
            return Err(MoeError::KvLineageMismatch);
        }
        if self.len().checked_mul(self.lanes) != Some(retained_keys.len())
            || retained_keys.len() != retained_values.len()
        {
            return Err(MoeError::InvalidKvGeometry);
        }
        let mut next = self.successor(expected_parent, Transition::Rollover)?;
        let mut offset = 0;
        let pages = self
            .contents
            .pages
            .iter()
            .map(|p| &p.pieces)
            .chain(std::iter::once(&self.contents.open_pieces));
        for piece in pages.flatten() {
            let end = offset + piece.keys.len();
            if *piece.keys != retained_keys[offset..end]
                || *piece.values != retained_values[offset..end]
            {
                return Err(MoeError::KvLineageMismatch);
            }
            offset = end;
        }
        next.epoch = next_epoch;
        Ok(next)
    }

    /// Complete dyadic intervals in increasing absolute-key order. The unfinished
    /// page also contributes to the content root; its rows are available through `row`.
    pub fn blocks(&self) -> impl Iterator<Item = DlsmKvBlockDescriptor> + '_ {
        self.contents
            .frontier
            .iter()
            .map(|&(start, len, root)| DlsmKvBlockDescriptor {
                start_key_abs: start,
                block_len: len,
                epoch: self.epoch,
                block_root: root,
            })
    }

    pub fn row(&self, absolute_key: usize) -> Result<(&[i16], &[i16]), MoeError> {
        if absolute_key >= self.len() {
            return Err(MoeError::InvalidKvGeometry);
        }
        let (keys, values) = self.contents.piece_from(absolute_key, self.lanes);
        Ok((&keys[..self.lanes], &values[..self.lanes]))
    }

    /// Compare the independently authorized logical prefix across sessions or branches.
    /// Full pages compare by content digest. Compare the remaining real cells directly,
    /// even if the two histories split those rows across different appends.
    pub fn has_prefix(&self, prefix: &Self) -> bool {
        if self.source_id != prefix.source_id
            || self.lanes != prefix.lanes
            || self.len() < prefix.len()
        {
            return false;
        }
        if !self
            .contents
            .pages
            .iter()
            .zip(&prefix.contents.pages)
            .all(|(a, b)| a.root == b.root)
        {
            return false;
        }
        let mut pos = prefix.contents.pages.len() * PAGE;
        while pos < prefix.len() {
            let (ak, av) = self.contents.piece_from(pos, self.lanes);
            let (bk, bv) = prefix.contents.piece_from(pos, self.lanes);
            let cells = ak.len().min(bk.len());
            if ak[..cells] != bk[..cells] || av[..cells] != bv[..cells] {
                return false;
            }
            pos += cells / self.lanes;
        }
        true
    }
}

#[cfg(test)]
mod tests;
