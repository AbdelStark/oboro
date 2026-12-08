//! Public selector endpoints and Q51 scalar arithmetic.

mod weights;
pub use weights::*;

use crate::IrError;
use oboro_core::{Ext12M31, ExtensionField};

/// Constant address-bit codes in a public selector read.
pub const SELECTED_PRODUCT_FIXED_ZERO: u8 = 254;
pub const SELECTED_PRODUCT_FIXED_ONE: u8 = 255;
const MAX_BITS: u8 = 30;

fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidLookup { reason }
}

/// MLE of the public predicate `x < table_len`. Coordinates are LSB first.
pub fn eval_prefix_lt<F: ExtensionField>(table_len: usize, point_lsb: &[F]) -> Result<F, IrError> {
    if point_lsb.len() > usize::from(MAX_BITS) || table_len > 1usize << point_lsb.len() {
        return Err(invalid("Q51 prefix exceeds its lookup domain"));
    }
    if table_len == 1usize << point_lsb.len() {
        return Ok(F::ONE);
    }
    let mut less = F::ZERO;
    for (bit, &r) in point_lsb.iter().enumerate() {
        // A more significant bit either decides the comparison or preserves it.
        less = if (table_len >> bit) & 1 == 1 {
            (F::ONE - r) + r * less
        } else {
            (F::ONE - r) * less
        };
    }
    Ok(less)
}

/// Evaluate the Q51 quadratic on an actual multiplicity-limb evaluation.
/// A fresh uniform mask gives a uniform result at one fixed non-Boolean
/// point. At zero this returns the limb itself. A caller handling secrets
/// must establish commitment, single-use, and joint-opening guarantees.
pub fn q51_blinded_limb<F: ExtensionField>(limb: F, i_v: F, mask: F) -> F {
    (F::ONE - i_v) * (limb + i_v * mask)
}

/// Address bits appear least significant first. Numeric codes select original
/// source-row bits, including high bits fixed by the cut member's source block.
/// The public table's values are Boolean by type.
#[derive(Clone, Copy, Debug)]
pub struct PublicSelectorRead<'a> {
    pub bit_sources: &'a [u8],
    pub entries: &'a [bool],
}

/// A dyadic member in the concatenated check at `offset`, gathered from
/// `source_block` of its original source. An absent selector includes every row.
#[derive(Clone, Copy, Debug)]
pub struct PublicSelectorMember<'a> {
    pub offset: usize,
    pub local_bits: u8,
    pub source_bits: u8,
    pub source_block: usize,
    pub selector: Option<PublicSelectorRead<'a>>,
}

struct SelectorRead<'a> {
    entries: &'a [bool],
    fixed_address: usize,
    // (MSB-first local point coordinate, table address bit mask)
    free: Vec<(usize, usize)>,
}

impl<'a> SelectorRead<'a> {
    fn new(
        read: PublicSelectorRead<'a>,
        member: &PublicSelectorMember<'_>,
    ) -> Result<Self, IrError> {
        if read.bit_sources.len() > usize::from(MAX_BITS)
            || read.entries.len() != 1usize << read.bit_sources.len()
        {
            return Err(invalid("public selector table has the wrong width"));
        }
        let mut fixed_address = 0;
        let mut named = 0u32;
        let mut free = Vec::new();
        for (address_bit, &source) in read.bit_sources.iter().enumerate() {
            let mask = 1 << address_bit;
            match source {
                SELECTED_PRODUCT_FIXED_ZERO => {}
                SELECTED_PRODUCT_FIXED_ONE => fixed_address |= mask,
                bit => {
                    if bit >= member.source_bits || named & (1u32 << bit) != 0 {
                        return Err(invalid("invalid or repeated public selector source bit"));
                    }
                    named |= 1u32 << bit;
                    if bit < member.local_bits {
                        free.push((usize::from(member.local_bits - 1 - bit), mask));
                    } else if (member.source_block >> (bit - member.local_bits)) & 1 != 0 {
                        fixed_address |= mask;
                    }
                }
            }
        }
        Ok(Self {
            entries: read.entries,
            fixed_address,
            free,
        })
    }

    fn evaluate<F: ExtensionField>(&self, point_msb: &[F]) -> F {
        fn interpolate<F: ExtensionField>(
            entries: &[bool],
            point: &[F],
            address: usize,
            free: &[(usize, usize)],
        ) -> F {
            if let Some((&(coordinate, mask), rest)) = free.split_first() {
                let low = interpolate(entries, point, address, rest);
                let high = interpolate(entries, point, address | mask, rest);
                low + point[coordinate] * (high - low)
            } else if entries[address] {
                F::ONE
            } else {
                F::ZERO
            }
        }
        interpolate(self.entries, point_msb, self.fixed_address, &self.free)
    }
}

struct Member<'a> {
    block: usize,
    high_bits: usize,
    selector: Option<SelectorRead<'a>>,
}

fn block_weight<F: ExtensionField>(block: usize, high_msb: &[F]) -> F {
    high_msb
        .iter()
        .rev()
        .enumerate()
        .fold(F::ONE, |w, (i, &r)| {
            w * if (block >> i) & 1 == 1 { r } else { F::ONE - r }
        })
}

/// An independently prescribed, ordered map of disjoint selector members.
/// Gaps in the check domain contribute zero.
pub struct PublicSelectorPlan<'a> {
    bits: u8,
    members: Vec<Member<'a>>,
}

impl<'a> PublicSelectorPlan<'a> {
    pub fn new(bits: u8, members: &[PublicSelectorMember<'a>]) -> Result<Self, IrError> {
        if bits > MAX_BITS || members.is_empty() {
            return Err(invalid("invalid public selector check geometry"));
        }
        let mut compiled = Vec::new();
        let mut previous_end = 0;
        for member in members {
            if member.local_bits > bits
                || member.source_bits > MAX_BITS
                || member.local_bits > member.source_bits
                || member.source_block >= 1usize << (member.source_bits - member.local_bits)
            {
                return Err(invalid("selector member lies outside its source or check"));
            }
            let width = 1usize << member.local_bits;
            if member.offset < previous_end
                || member.offset % width != 0
                || member.offset > (1usize << bits) - width
            {
                return Err(invalid(
                    "selector members must be ordered, aligned, and disjoint",
                ));
            }
            previous_end = member.offset + width;
            compiled.push(Member {
                block: member.offset / width,
                high_bits: usize::from(bits - member.local_bits),
                selector: member
                    .selector
                    .map(|read| SelectorRead::new(read, member))
                    .transpose()?,
            });
        }
        Ok(Self {
            bits,
            members: compiled,
        })
    }

    /// Evaluate only the high block coordinates and each selector's free
    /// address bits. No allocation grows with the full lookup domain.
    pub fn evaluate<F: ExtensionField>(&self, point_msb: &[F]) -> Result<F, IrError> {
        if point_msb.len() != usize::from(self.bits) {
            return Err(invalid("public selector point has the wrong width"));
        }
        let mut sum = F::ZERO;
        for member in &self.members {
            let (high, low) = point_msb.split_at(member.high_bits);
            let local = member
                .selector
                .as_ref()
                .map_or(F::ONE, |read| read.evaluate(low));
            sum += block_weight(member.block, high) * local;
        }
        Ok(sum)
    }

    /// Check both claimed coordinates against independently replayed protocol
    /// points, and each claimed scalar against this public selector map.
    pub fn verify_endpoints<F: ExtensionField>(
        &self,
        expected_orig: &[F],
        expected_fin: &[F],
        claims: &SelectedProductEndpointClaims<F>,
    ) -> Result<(), IrError> {
        let orig = self.evaluate(expected_orig)?;
        let fin = self.evaluate(expected_fin)?;
        if claims.orig_point != expected_orig
            || claims.fin_point != expected_fin
            || claims.orig_claim_0 != orig
            || claims.fin_claim_1 != fin
        {
            return Err(IrError::Nc1342SelectorMismatch);
        }
        Ok(())
    }
}

/// The two public selector evaluations required by the SelectedProduct split.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedProductEndpointClaims<F = Ext12M31> {
    pub orig_point: Vec<F>,
    pub orig_claim_0: F,
    pub fin_point: Vec<F>,
    pub fin_claim_1: F,
}

#[cfg(test)]
mod tests;
