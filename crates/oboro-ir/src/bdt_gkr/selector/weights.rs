//! F13 public wiring of a selected cut to its original weight sources.

use std::collections::BTreeMap;

use super::{block_weight, PublicSelectorMember, PublicSelectorPlan, SelectorRead};
use crate::bdt_gkr::{CutPartition, BDT_GKR_MAX_PART_SIZE};
use crate::IrError;
use oboro_core::ExtensionField;

/// An original source ID paired with the part of its registered dyadic layout
/// used in this cut. The geometry's offset is relative to the cut start.
#[derive(Clone, Copy, Debug)]
pub struct CutWeightMember<'a> {
    pub source_id: u32,
    pub geometry: PublicSelectorMember<'a>,
}

/// Public scalar at independently prescribed check and source points. This is
/// a coefficient of a weight functional and contains no weight evaluation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CutWeightKernelClaim<F> {
    pub cut: CutPartition,
    pub source_id: u32,
    pub coefficient: F,
}

/// Compiled from the verifier's independently registered cut and source map.
/// Gaps, unselected rows, and the dyadic padding at the end have weight zero.
pub struct PublicCutWeightPlan<'a> {
    cut: CutPartition,
    selectors: PublicSelectorPlan<'a>,
    members: Vec<CutWeightMember<'a>>,
    source_widths: BTreeMap<u32, u8>,
}

impl SelectorRead<'_> {
    /// Iterate only over combinations of the free address bits. Subtracting
    /// the mask advances the subset in increasing numeric order, even when
    /// constant address bits separate two free bits.
    fn selected_assignments(&self) -> impl Iterator<Item = usize> + '_ {
        let mask = self.free.iter().fold(0, |acc, &(_, bit)| acc | bit);
        std::iter::successors(Some(0usize), move |&address| {
            (address != mask).then(|| address.wrapping_sub(mask) & mask)
        })
        .filter(|&address| self.entries[self.fixed_address | address])
    }
}

impl<'a> PublicCutWeightPlan<'a> {
    pub fn new(cut: CutPartition, members: &[CutWeightMember<'a>]) -> Result<Self, IrError> {
        const MISMATCH: IrError = IrError::F13CutWeightAccountMismatch;
        let width = cut
            .end
            .checked_sub(cut.start)
            .filter(|n| (1..=BDT_GKR_MAX_PART_SIZE as u64).contains(n))
            .ok_or(MISMATCH)? as usize;
        let bits = width.next_power_of_two().ilog2() as u8;
        let geometries: Vec<_> = members.iter().map(|member| member.geometry).collect();
        let selectors = PublicSelectorPlan::new(bits, &geometries)?;
        let mut source_widths = BTreeMap::new();
        let mut total_reads = 0;
        for (member, selector) in members.iter().zip(&selectors.members) {
            let geom = member.geometry;
            let block_size = 1u64 << geom.local_bits;
            if geom.offset + block_size as usize > width
                || source_widths
                    .insert(member.source_id, geom.source_bits)
                    .is_some_and(|bits| bits != geom.source_bits)
            {
                return Err(MISMATCH);
            }
            total_reads += selector.selector.as_ref().map_or(block_size, |read| {
                // A fixed assignment leaves every unmentioned local bit free.
                read.selected_assignments().count() as u64 * (block_size >> read.free.len())
            });
        }
        if total_reads != cut.weight_elements_read {
            return Err(MISMATCH);
        }
        Ok(Self {
            cut,
            selectors,
            members: members.to_vec(),
            source_widths,
        })
    }

    /// Stream a linear combination of queries to one original source MLE.
    /// Each visitor argument is a public MSB-first source point and its public
    /// coefficient. The cut may refer to this source at several locations.
    pub fn visit_source_queries<F: ExtensionField>(
        &self,
        source_id: u32,
        check_point_msb: &[F],
        mut visit: impl FnMut(&[F], F),
    ) -> Result<(), IrError> {
        if check_point_msb.len() != usize::from(self.selectors.bits)
            || !self.source_widths.contains_key(&source_id)
        {
            return Err(IrError::F13CutWeightAccountMismatch);
        }
        for (member, selector) in self.members.iter().zip(&self.selectors.members) {
            if member.source_id != source_id {
                continue;
            }
            let geom = member.geometry;
            let (high, low) = check_point_msb.split_at(selector.high_bits);
            let coefficient = block_weight(selector.block, high);
            let source_high = usize::from(geom.source_bits - geom.local_bits);
            let mut query = Vec::with_capacity(usize::from(geom.source_bits));
            for bit in (0..source_high).rev() {
                query.push(if geom.source_block >> bit & 1 == 0 {
                    F::ZERO
                } else {
                    F::ONE
                });
            }
            query.extend_from_slice(low);
            if let Some(read) = &selector.selector {
                for assignment in read.selected_assignments() {
                    let mut weight = coefficient;
                    for &(coord, mask) in &read.free {
                        let one = assignment & mask != 0;
                        query[source_high + coord] = if one { F::ONE } else { F::ZERO };
                        weight *= if one { low[coord] } else { F::ONE - low[coord] };
                    }
                    visit(&query, weight);
                }
            } else {
                visit(&query, coefficient);
            }
        }
        Ok(())
    }

    /// Evaluate the routing coefficient K(z,y) of one independently named
    /// source. At Boolean y this is exactly the coefficient of source row y
    /// in the selected cut MLE at z. At arbitrary y it is its multilinear
    /// extension. No table of check positions or source weights is read.
    pub fn source_kernel<F: ExtensionField>(
        &self,
        source_id: u32,
        check_point_msb: &[F],
        source_point_msb: &[F],
    ) -> Result<F, IrError> {
        if self
            .source_widths
            .get(&source_id)
            .map(|&bits| usize::from(bits))
            != Some(source_point_msb.len())
        {
            return Err(IrError::F13CutWeightAccountMismatch);
        }
        let mut result = F::ZERO;
        self.visit_source_queries(source_id, check_point_msb, |point, weight| {
            result += point
                .iter()
                .zip(source_point_msb)
                .fold(weight, |value, (&a, &b)| {
                    value * ((F::ONE - a) * (F::ONE - b) + a * b)
                });
        })?;
        Ok(result)
    }

    /// Check the full-width cut identity, source identity and public scalar
    /// against a trusted plan and independent protocol coordinates.
    pub fn verify_source_kernel<F: ExtensionField>(
        &self,
        expected_source: u32,
        check_point_msb: &[F],
        source_point_msb: &[F],
        claim: &CutWeightKernelClaim<F>,
    ) -> Result<(), IrError> {
        if claim.cut != self.cut
            || claim.source_id != expected_source
            || claim.coefficient
                != self.source_kernel(expected_source, check_point_msb, source_point_msb)?
        {
            return Err(IrError::F13CutWeightAccountMismatch);
        }
        Ok(())
    }
}
