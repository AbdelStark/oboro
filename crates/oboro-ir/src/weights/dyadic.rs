//! Public host placement of Llama 3.1 8B weight data, with RFC-0008 §1.4 FFN slabs.

use core::ops::Range;
use oboro_core::Sha512;

use super::{invalid, CertifiedModelSourceLayout, JoinedTailPlan, StorageRegime, UNIFORM_M0_BITS};
use crate::IrError;

/// The two logical intervals on a Maverick hidden axis. These intervals alone
/// do not specify a model source map or the placement of its vocabulary axes.
pub const MAVERICK_HIDDEN_SLABS: [Range<usize>; 2] = [0..4096, 4096..5120];

const LLAMA3_FFN_SLABS: [Range<usize>; 3] = [0..8192, 8192..12288, 12288..14336];

/// Stable tags in the host static-layout digest.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum WeightLayoutProfile {
    Padded = 0,
    ExactDyadic = 1,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum WeightSourceRole {
    Embedding = 0,
    Query = 1,
    Key = 2,
    Value = 3,
    AttentionOutput = 4,
    Gate = 5,
    Up = 6,
    Down = 7,
    Head = 8,
}

const LAYER_ROLES: [WeightSourceRole; 7] = [
    WeightSourceRole::Query,
    WeightSourceRole::Key,
    WeightSourceRole::Value,
    WeightSourceRole::AttentionOutput,
    WeightSourceRole::Gate,
    WeightSourceRole::Up,
    WeightSourceRole::Down,
];

/// One logical rectangle and its data rows in the concatenated host layout.
/// The local projection/embedding geometry uses the physical slab ID.
#[derive(Clone, Debug)]
pub struct PhysicalWeightSlab {
    geometry: CertifiedModelSourceLayout,
    output_offset: usize,
    address_offset: usize,
    row_base: u64,
}

impl PhysicalWeightSlab {
    pub fn geometry(&self) -> CertifiedModelSourceLayout {
        self.geometry
    }

    pub fn output_offset(&self) -> usize {
        self.output_offset
    }

    pub fn address_offset(&self) -> usize {
        self.address_offset
    }

    pub fn row_base(&self) -> u64 {
        self.row_base
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicalWeightCell {
    pub slab_id: u32,
    pub slab_row: usize,
    pub column: usize,
    pub absolute_row: u64,
}

/// One original tensor. Each real coefficient has a single (slab, row, column)
/// location. The embedding uses hidden output and vocabulary address.
#[derive(Debug)]
pub struct Llama3WeightSource {
    logical: CertifiedModelSourceLayout,
    role: WeightSourceRole,
    layer: Option<u16>,
    slabs: Vec<PhysicalWeightSlab>,
}

impl Llama3WeightSource {
    pub fn source_id(&self) -> u32 {
        self.logical.source_id()
    }

    pub fn role(&self) -> WeightSourceRole {
        self.role
    }

    pub fn layer(&self) -> Option<u16> {
        self.layer
    }

    pub fn output_dim(&self) -> usize {
        self.logical.output_dim()
    }

    pub fn address_dim(&self) -> usize {
        self.logical.address_dim()
    }

    pub fn slabs(&self) -> &[PhysicalWeightSlab] {
        &self.slabs
    }

    pub fn cell(&self, output: usize, address: usize) -> Result<PhysicalWeightCell, IrError> {
        for slab in self.slabs() {
            if let (Some(j), Some(k)) = (
                output.checked_sub(slab.output_offset),
                address.checked_sub(slab.address_offset),
            ) {
                if j < slab.geometry.output_dim() && k < slab.geometry.address_dim() {
                    let (slab_row, column) = slab.geometry.cell(j, k)?;
                    return Ok(PhysicalWeightCell {
                        slab_id: slab.geometry.source_id(),
                        slab_row,
                        column,
                        absolute_row: slab.row_base + slab_row as u64,
                    });
                }
            }
        }
        Err(invalid("weight coordinate outside the logical source"))
    }
}

/// A host data layout with the 226 logical sources in reference order. Cell
/// counts exclude Circle tails, masks, and authentication data.
#[derive(Debug)]
pub struct Llama3WeightLayout {
    profile: WeightLayoutProfile,
    sources: Vec<Llama3WeightSource>,
    slab_count: u32,
    data_rows: u64,
}

impl Llama3WeightLayout {
    pub fn new(profile: WeightLayoutProfile, storage: StorageRegime) -> Result<Self, IrError> {
        let padded = JoinedTailPlan::llama3_1_8b(storage)?;
        let mut sources = Vec::with_capacity(padded.sources().len());
        let mut data_rows = 0u64;
        let mut slab_count = 0u32;
        for (index, &logical) in padded.sources().iter().enumerate() {
            let (role, layer) = if index == 0 {
                (WeightSourceRole::Embedding, None)
            } else if index == padded.sources().len() - 1 {
                (WeightSourceRole::Head, None)
            } else {
                let position = index - 1;
                (
                    LAYER_ROLES[position % LAYER_ROLES.len()],
                    Some((position / LAYER_ROLES.len()) as u16),
                )
            };
            // The profile defines exact FFN intervals. Refuse a changed logical
            // blueprint rather than dropping or extending its final interval.
            let ffn_extent = match role {
                WeightSourceRole::Gate | WeightSourceRole::Up => Some(logical.output_dim()),
                WeightSourceRole::Down => Some(logical.address_dim()),
                _ => None,
            };
            if profile == WeightLayoutProfile::ExactDyadic
                && ffn_extent.is_some_and(|extent| extent != LLAMA3_FFN_SLABS[2].end)
            {
                return Err(invalid("FFN axis differs from the exact layout profile"));
            }
            let mut slabs = Vec::new();
            let mut add = |outputs: Range<usize>, addresses: Range<usize>| -> Result<(), IrError> {
                let geometry = match logical.num_digits() {
                    Some(digits) => CertifiedModelSourceLayout::projection(
                        slab_count,
                        outputs.len(),
                        addresses.len(),
                        digits,
                    )?,
                    None => CertifiedModelSourceLayout::transposed_embedding(
                        slab_count,
                        outputs.len(),
                        addresses.len(),
                    )?,
                };
                slabs.push(PhysicalWeightSlab {
                    geometry,
                    output_offset: outputs.start,
                    address_offset: addresses.start,
                    row_base: data_rows,
                });
                data_rows = data_rows
                    .checked_add(u64::from(geometry.rows_data()))
                    .ok_or_else(|| invalid("physical data row count overflow"))?;
                slab_count = slab_count
                    .checked_add(1)
                    .ok_or_else(|| invalid("physical slab ID overflow"))?;
                Ok(())
            };
            let outputs = 0..logical.output_dim();
            let addresses = 0..logical.address_dim();
            match (profile, role) {
                (
                    WeightLayoutProfile::ExactDyadic,
                    WeightSourceRole::Gate | WeightSourceRole::Up,
                ) => {
                    for interval in LLAMA3_FFN_SLABS {
                        add(interval, addresses.clone())?;
                    }
                }
                (WeightLayoutProfile::ExactDyadic, WeightSourceRole::Down) => {
                    for interval in LLAMA3_FFN_SLABS {
                        add(outputs.clone(), interval)?;
                    }
                }
                _ => add(outputs, addresses)?,
            }
            sources.push(Llama3WeightSource {
                logical,
                role,
                layer,
                slabs,
            });
        }
        Ok(Self {
            profile,
            sources,
            slab_count,
            data_rows,
        })
    }

    pub fn profile(&self) -> WeightLayoutProfile {
        self.profile
    }

    pub fn sources(&self) -> &[Llama3WeightSource] {
        &self.sources
    }

    pub fn slabs(&self) -> impl Iterator<Item = &PhysicalWeightSlab> {
        self.sources.iter().flat_map(|source| source.slabs())
    }

    pub fn slab_count(&self) -> usize {
        self.slab_count as usize
    }

    pub fn data_rows(&self) -> u64 {
        self.data_rows
    }

    pub fn data_cells(&self) -> u64 {
        self.data_rows << UNIFORM_M0_BITS
    }

    pub fn cell(
        &self,
        source_id: u32,
        output: usize,
        address: usize,
    ) -> Result<PhysicalWeightCell, IrError> {
        self.sources
            .get(source_id as usize)
            .ok_or_else(|| invalid("unknown logical weight source"))?
            .cell(output, address)
    }

    /// SHA-512 binding of an independently registered base IR digest to this
    /// host placement. The frame includes profile, logical roles, digits, axis
    /// extents, slab placement and uniform-column geometry, in source order.
    /// Cache residency, open-query schedules and weight values are separate.
    pub fn static_digest(&self, registered_base_ir_static_digest: &[u8; 64]) -> [u8; 64] {
        let mut hash = Sha512::new();
        hash.update(b"OBRO/llama3-weight-layout/v1\0");
        hash.update(registered_base_ir_static_digest);
        hash.update(&[self.profile as u8, UNIFORM_M0_BITS]);
        hash.update(&(self.sources.len() as u32).to_le_bytes());
        hash.update(&self.slab_count.to_le_bytes());
        hash.update(&self.data_rows.to_le_bytes());
        for source in &self.sources {
            hash.update(&source.source_id().to_le_bytes());
            hash.update(&[source.role as u8, source.logical.num_digits().unwrap_or(0)]);
            hash.update(&source.layer.unwrap_or(u16::MAX).to_le_bytes());
            hash.update(&(source.output_dim() as u64).to_le_bytes());
            hash.update(&(source.address_dim() as u64).to_le_bytes());
            hash.update(&(source.slabs.len() as u32).to_le_bytes());
            for slab in source.slabs() {
                let g = slab.geometry;
                hash.update(&g.source_id().to_le_bytes());
                hash.update(&(slab.output_offset as u64).to_le_bytes());
                hash.update(&(slab.address_offset as u64).to_le_bytes());
                hash.update(&(g.output_dim() as u64).to_le_bytes());
                hash.update(&(g.address_dim() as u64).to_le_bytes());
                hash.update(&slab.row_base.to_le_bytes());
                hash.update(&[
                    g.rows_log2(),
                    g.cols_log2(),
                    g.j_lo_bits(),
                    g.num_digits().unwrap_or(0),
                ]);
            }
        }
        hash.finalize()
    }

    /// Checks the complete framed layout against a digest fixed by the caller's
    /// registration policy. This does not inspect a checkpoint or verify a PCS proof.
    pub fn verify_static_digest(
        &self,
        base: &[u8; 64],
        expected: &[u8; 64],
    ) -> Result<(), IrError> {
        if self.static_digest(base) != *expected {
            return Err(invalid(
                "registered static digest disagrees with weight layout",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
