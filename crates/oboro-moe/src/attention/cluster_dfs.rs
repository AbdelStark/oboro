//! Public two-level traversal for one batch of up to 64 actual branches.
use super::PrefixTrieClusterHeader;
use crate::{irope::MAX_CONTEXT, MoeError};
use oboro_core::Sha512;
use std::collections::{BTreeMap, BTreeSet};

/// DFS visits one shared source, then all its requested and padded child slots.
pub enum ClusterVisit<'a> {
    System {
        slot: u16,
        root_and_rows: Option<(&'a [u8; 64], usize)>,
    },
    Child {
        system_slot: u16,
        child_slot: u16,
        branch: Option<&'a PrefixTrieClusterHeader>,
    },
}

impl ClusterVisit<'_> {
    /// Fixed-size metadata for this public scheduling reference. Occupancy, roots and actual
    /// lengths are observable. The format is local to the scheduler and has no proof wire role.
    fn public_record(&self) -> [u8; 240] {
        let mut bytes = [0u8; 240];
        match *self {
            Self::System {
                slot,
                root_and_rows,
            } => {
                bytes[2..4].copy_from_slice(&slot.to_le_bytes());
                if let Some((root, rows)) = root_and_rows {
                    bytes[1] = 1;
                    bytes[8..12].copy_from_slice(&(rows as u32).to_le_bytes());
                    bytes[48..112].copy_from_slice(root);
                }
            }
            Self::Child {
                system_slot,
                child_slot,
                branch,
            } => {
                bytes[0] = 1;
                bytes[2..4].copy_from_slice(&system_slot.to_le_bytes());
                bytes[4..6].copy_from_slice(&child_slot.to_le_bytes());
                if let Some(h) = branch {
                    bytes[1] = 1;
                    bytes[6..8].copy_from_slice(&h.fixed_fanout.to_le_bytes());
                    bytes[8..12].copy_from_slice(&(h.t_sys as u32).to_le_bytes());
                    bytes[12..16].copy_from_slice(&(h.t_suf as u32).to_le_bytes());
                    bytes[16..48].copy_from_slice(&h.trie_edge_id);
                    bytes[48..112].copy_from_slice(&h.kv_sys_root);
                    bytes[112..176].copy_from_slice(&h.kv_prev_root);
                    bytes[176..240].copy_from_slice(&h.kv_next_root);
                }
            }
        }
        bytes
    }
}

/// Physical traversal of an authorized public batch. Both levels have fixed slot counts.
/// The source and branch order are canonical by root and edge ID respectively.
/// A caller binding ordered requests must authenticate its request-to-edge map separately.
pub struct PublicPrefixBatch<'a> {
    clusters: Vec<Vec<&'a PrefixTrieClusterHeader>>,
    system_slots: u16,
    fanout: u16,
    system_capacity: u32,
    suffix_capacity: u32,
}

impl<'a> PublicPrefixBatch<'a> {
    pub fn new(
        branches: &'a [PrefixTrieClusterHeader],
        system_slots: u16,
        fanout: u16,
        system_capacity: u32,
        suffix_capacity: u32,
    ) -> Result<Self, MoeError> {
        if !(1..=64).contains(&branches.len())
            || !(1..=64).contains(&system_slots)
            || !(1..=64).contains(&fanout)
            || u64::from(system_capacity) + u64::from(suffix_capacity) > MAX_CONTEXT as u64
        {
            return Err(MoeError::InvalidKvGeometry);
        }
        let mut groups = BTreeMap::<[u8; 64], Vec<&PrefixTrieClusterHeader>>::new();
        let mut edges = BTreeSet::new();
        for branch in branches {
            branch.validate()?;
            if !edges.insert(branch.trie_edge_id)
                || branch.fixed_fanout != fanout
                || branch.t_sys > system_capacity as usize
                || branch.t_suf > suffix_capacity as usize
            {
                return Err(MoeError::InvalidKvGeometry);
            }
            let group = groups.entry(branch.kv_sys_root).or_default();
            if group.len() >= usize::from(fanout)
                || group
                    .first()
                    .is_some_and(|first| first.t_sys != branch.t_sys)
            {
                return Err(MoeError::InvalidKvGeometry);
            }
            group.push(branch);
        }
        if groups.len() > usize::from(system_slots) {
            return Err(MoeError::InvalidKvGeometry);
        }
        let clusters = groups
            .into_values()
            .map(|mut group| {
                group.sort_unstable_by_key(|h| h.trie_edge_id);
                group
            })
            .collect();
        Ok(Self {
            clusters,
            system_slots,
            fanout,
            system_capacity,
            suffix_capacity,
        })
    }

    pub fn visits(&self) -> impl Iterator<Item = ClusterVisit<'a>> + '_ {
        (0..self.system_slots).flat_map(move |slot| {
            let group = self
                .clusters
                .get(usize::from(slot))
                .map_or(&[][..], Vec::as_slice);
            let root_and_rows = group.first().map(|h| (&h.kv_sys_root, h.t_sys));
            std::iter::once(ClusterVisit::System {
                slot,
                root_and_rows,
            })
            .chain((0..self.fanout).map(move |child_slot| ClusterVisit::Child {
                system_slot: slot,
                child_slot,
                branch: group.get(usize::from(child_slot)).copied(),
            }))
        })
    }

    /// Fixed-size records for the validated public traversal, including empty slots.
    pub fn records(&self) -> impl Iterator<Item = [u8; 240]> + '_ {
        self.visits().map(|visit| visit.public_record())
    }

    /// Hash the public capacities and complete ordered visit stream, including empty slots.
    pub fn schedule_digest(&self) -> [u8; 64] {
        let mut hash = Sha512::new();
        hash.update(b"OBRO-public-prefix-DFS-v1");
        hash.update(&self.system_slots.to_le_bytes());
        hash.update(&self.fanout.to_le_bytes());
        hash.update(&self.system_capacity.to_le_bytes());
        hash.update(&self.suffix_capacity.to_le_bytes());
        for record in self.records() {
            hash.update(&record);
        }
        hash.finalize()
    }
}
