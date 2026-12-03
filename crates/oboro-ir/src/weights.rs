//! RFC-0005 §§3–4. Uniform-column weight layouts and analytical storage counts.
//! A plan describes data rows. Mask rows, salts, authentication paths, and the
//! proof of a shared recursive tail are separate from these counts.

use crate::digit_rlc::check_digit_contraction_span;
use crate::IrError;
use oboro_core::{RegimeFlags, WireLimits};
use std::collections::BTreeSet;

pub mod dyadic;
mod llama3;

pub const UNIFORM_M0_BITS: u8 = 18;
const COLS: usize = 1 << UNIFORM_M0_BITS;
pub(crate) const MAX_VARS: u8 = 30;

fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidWeightGeometry { reason }
}

/// Host residency of the Level-0 codeword. Query counts are planning inputs.
/// A plan does not certify the soundness of the supplied query count.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StorageRegime {
    MCached { blowup_bits: u8, q_open: u32 },
    MStream { blowup_bits: u8, q_open: u32 },
}

impl StorageRegime {
    pub fn blowup_bits(self) -> u8 {
        match self {
            Self::MCached { blowup_bits, .. } | Self::MStream { blowup_bits, .. } => blowup_bits,
        }
    }

    pub fn q_open(self) -> u32 {
        match self {
            Self::MCached { q_open, .. } | Self::MStream { q_open, .. } => q_open,
        }
    }

    pub fn validate_flags(self, flags: RegimeFlags) -> Result<(), IrError> {
        if flags.contains(RegimeFlags::M_CACHED) != matches!(self, Self::MCached { .. }) {
            return Err(invalid("M_CACHED flag disagrees with storage regime"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Operation {
    DigitProjection { num_digits: u8 },
    EmbeddingLookup,
}

/// One physical weight tensor with message coordinates `(j_hi, (j_lo, address))`.
/// Projection addresses run along the input axis. For transposed embeddings the
/// output is a hidden coordinate and the address is a vocabulary index.
/// Unused coefficients in the padded rectangle are public zeros.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CertifiedModelSourceLayout {
    source_id: u32,
    output_dim: usize,
    address_dim: usize,
    j_lo_bits: u8,
    rows_log2: u8,
    operation: Operation,
}

impl CertifiedModelSourceLayout {
    pub fn projection(
        source_id: u32,
        output_dim: usize,
        k_dim: usize,
        num_digits: u8,
    ) -> Result<Self, IrError> {
        check_digit_contraction_span(k_dim)?;
        if !matches!(num_digits, 2 | 4) {
            return Err(invalid("a digit projection requires two or four digits"));
        }
        Self::new(
            source_id,
            output_dim,
            k_dim,
            Operation::DigitProjection { num_digits },
        )
    }

    pub fn transposed_embedding(
        source_id: u32,
        hidden_dim: usize,
        vocab_size: usize,
    ) -> Result<Self, IrError> {
        Self::new(
            source_id,
            hidden_dim,
            vocab_size,
            Operation::EmbeddingLookup,
        )
    }

    fn new(
        source_id: u32,
        output_dim: usize,
        address_dim: usize,
        operation: Operation,
    ) -> Result<Self, IrError> {
        if output_dim == 0 || address_dim == 0 || address_dim > COLS {
            return Err(invalid(
                "empty weight axis or address width exceeds uniform columns",
            ));
        }
        // Both log widths fit in u8 on every supported host.
        let address_bits = (usize::BITS - (address_dim - 1).leading_zeros()) as u8;
        let output_bits = (usize::BITS - (output_dim - 1).leading_zeros()) as u8;
        let j_lo_bits = UNIFORM_M0_BITS - address_bits;
        let rows_log2 = output_bits.saturating_sub(j_lo_bits);
        if rows_log2 > MAX_VARS - UNIFORM_M0_BITS {
            return Err(invalid("weight source exceeds the 30-variable table limit"));
        }
        // With m0=18, the variable cap also implies at most 4096 rows,
        // within the 65536-row INT8 folding limit.
        Ok(Self {
            source_id,
            output_dim,
            address_dim,
            j_lo_bits,
            rows_log2,
            operation,
        })
    }

    pub fn source_id(&self) -> u32 {
        self.source_id
    }
    pub fn output_dim(&self) -> usize {
        self.output_dim
    }
    pub fn address_dim(&self) -> usize {
        self.address_dim
    }
    pub fn cols_log2(&self) -> u8 {
        UNIFORM_M0_BITS
    }
    pub fn rows_log2(&self) -> u8 {
        self.rows_log2
    }
    pub fn j_lo_bits(&self) -> u8 {
        self.j_lo_bits
    }
    pub fn rows_data(&self) -> u32 {
        1 << self.rows_log2
    }
    pub fn is_transposed_emb(&self) -> bool {
        self.operation == Operation::EmbeddingLookup
    }

    /// Dense contraction width. A token lookup selects one vocabulary entry.
    pub fn k_dim(&self) -> Option<usize> {
        self.num_digits().map(|_| self.address_dim)
    }

    pub fn num_digits(&self) -> Option<u8> {
        match self.operation {
            Operation::DigitProjection { num_digits } => Some(num_digits),
            Operation::EmbeddingLookup => None,
        }
    }

    /// Locate an actual tensor coefficient, excluding padding coordinates.
    pub fn cell(&self, output: usize, address: usize) -> Result<(usize, usize), IrError> {
        if output >= self.output_dim || address >= self.address_dim {
            return Err(invalid("weight coordinate outside the logical tensor"));
        }
        let low_mask = (1usize << self.j_lo_bits) - 1;
        let address_bits = UNIFORM_M0_BITS - self.j_lo_bits;
        Ok((
            output >> self.j_lo_bits,
            ((output & low_mask) << address_bits) | address,
        ))
    }
}

/// Checked per-source geometry for one common Level-0 column domain.
#[derive(Clone, Debug)]
pub struct JoinedTailPlan {
    sources: Vec<CertifiedModelSourceLayout>,
    storage: StorageRegime,
    total_data_rows: u64,
    padded_data_cells: u64,
    queried_column_cells: u64,
    stored_data_codeword_bytes: u64,
}

impl JoinedTailPlan {
    pub fn new_checked(
        sources: Vec<CertifiedModelSourceLayout>,
        storage: StorageRegime,
    ) -> Result<Self, IrError> {
        if !matches!(storage.blowup_bits(), 1 | 2) || storage.q_open() == 0 {
            return Err(invalid(
                "expected a registered blowup and positive query count",
            ));
        }
        if sources.is_empty() || sources.len() > WireLimits::default().max_sources as usize {
            return Err(invalid("weight source count outside the manifest limit"));
        }
        let mut ids = BTreeSet::new();
        let mut total_data_rows = 0u64;
        for source in &sources {
            if !ids.insert(source.source_id()) {
                return Err(invalid("duplicate weight source ID"));
            }
            total_data_rows = total_data_rows
                .checked_add(u64::from(source.rows_data()))
                .ok_or_else(|| invalid("weight row count overflow"))?;
        }
        let padded_data_cells = total_data_rows
            .checked_mul(COLS as u64)
            .ok_or_else(|| invalid("weight cell count overflow"))?;
        let queried_column_cells = total_data_rows
            .checked_mul(u64::from(storage.q_open()))
            .ok_or_else(|| invalid("queried weight cell count overflow"))?;
        let stored_data_codeword_bytes = match storage {
            StorageRegime::MCached { blowup_bits, .. } => padded_data_cells
                .checked_mul(4u64 << blowup_bits)
                .ok_or_else(|| invalid("stored weight codeword byte count overflow"))?,
            StorageRegime::MStream { .. } => 0,
        };
        Ok(Self {
            sources,
            storage,
            total_data_rows,
            padded_data_cells,
            queried_column_cells,
            stored_data_codeword_bytes,
        })
    }

    pub fn sources(&self) -> &[CertifiedModelSourceLayout] {
        &self.sources
    }
    pub fn storage(&self) -> StorageRegime {
        self.storage
    }
    pub fn total_data_rows(&self) -> u64 {
        self.total_data_rows
    }
    pub fn padded_data_cells(&self) -> u64 {
        self.padded_data_cells
    }

    /// Logical data cells for all query draws, counting repeated indices.
    /// Q44 reads at most this many distinct data cells after deduplication.
    pub fn queried_column_cells(&self) -> u64 {
        self.queried_column_cells
    }

    /// Pre-deduplication DMA budget for the data portion of cached columns.
    pub fn cached_data_dma_cells(&self) -> u64 {
        match self.storage {
            StorageRegime::MCached { .. } => self.queried_column_cells,
            StorageRegime::MStream { .. } => 0,
        }
    }

    /// Host Level-0 codeword bytes for the data rows (one four-byte M31 per cell).
    pub fn stored_data_codeword_bytes(&self) -> u64 {
        self.stored_data_codeword_bytes
    }
}

#[cfg(test)]
mod tests;
