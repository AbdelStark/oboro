//! Experimental public projection frames from OBORO-RFC-0021, 0022 and 0023.
//!
//! Registration, including the norm catalog, comes from an independent
//! checkpoint authority. Only the explicit RFC 0024 experiment accepts
//! indexed tiles in a session. The default receiver excludes them.
//! This experiment has only an interactive bound. It discloses the inputs,
//! schedules and products, and does not apply to a private statement.

use super::wire::{check_size, invalid, open_frame, HEADER_BYTES};
use super::*;
use crate::public_bf16_model::{projection_role, ModelRegistry, PROJECTION_COUNT};
use oboro_core::{sha512, WireCursor};
use oboro_ir::native_fp::input_slices::{InputSlices, PlaneNorm};

#[cfg(feature = "proving")]
mod issuer;
#[cfg(feature = "proving")]
pub use issuer::{CohortInputs, IssuedClaims, SliceIssuer};

#[cfg(feature = "proving")]
mod registration;
#[cfg(feature = "proving")]
pub use registration::enroll_catalog;

mod opening;
pub(crate) use opening::IndexedReader;
pub use opening::{Cohort, TileOutputs};
#[cfg(feature = "proving")]
pub use opening::{IndexedActivationCache, RetainedDiagonals, RetainedIndexed, TileSource};

const VERSION: u8 = 1;
const CATALOG: [u8; 4] = *b"OBNX";
const CLAIMS: [u8; 4] = *b"OBPX";
const MAX_FRAME: usize = 32 << 20;
const MAX_POSITIONS: usize = 32;
const MAX_PLANES: usize = 8;
const MAX_ROWS: usize = 8192;

fn cap(limits: &WireLimits) -> usize {
    limits.max_obp_bytes.min(MAX_FRAME)
}

/// A single tile in authenticated registry order. The borrowed anchor,
/// location and plane norms cannot be replaced after the pin check.
pub struct RegisteredTile<'a> {
    anchor: &'a Bf16ProjectionAnchor,
    registry: [u8; 64],
    pin: [u8; 64],
    slot: u32,
    offset: u32,
    norms: Vec<PlaneNorm>,
}

fn catalog_reader<'a>(
    frame: &'a [u8],
    registry: &[u8; 64],
    trusted_pin: &[u8; 64],
    limits: &WireLimits,
) -> Result<WireCursor<'a>, OboroError> {
    if limits.max_sources == 0 {
        return Err(invalid("norm catalog has no source allowance"));
    }
    let mut r = open_frame(
        frame,
        CATALOG,
        VERSION,
        cap(limits).min(limits.max_obm_bytes),
    )?;
    if r.read_exact(64)? != registry || sha512(frame) != *trusted_pin {
        return Err(invalid("wrong registry or independent norm pin"));
    }
    Ok(r)
}

impl<'a> RegisteredTile<'a> {
    fn read(
        r: &mut WireCursor<'_>,
        anchor: &'a Bf16ProjectionAnchor,
        registry: [u8; 64],
        pin: [u8; 64],
        slot: u32,
        offset: u32,
        limits: &WireLimits,
    ) -> Result<Self, OboroError> {
        if anchor.rows > MAX_ROWS || anchor.weight_grid.len() > MAX_PLANES {
            return Err(invalid("unsupported public slice dimensions"));
        }
        anchor.validate_portable_compact(limits)?;
        let d = anchor.weight_grid.len();
        // One position coefficient, at most 14 powers of z, and the
        // plane interpolation of degree at most 2(d-1). This is within
        // the existing registry's reserve for 38 activation digits.
        let degree = anchor.row_bits()? + 15 + 2 * (d as u32 - 1);
        require_composed_recursive_budget::<F>(&anchor.levels, degree)?;
        let mut norms = Vec::with_capacity(d);
        for _ in 0..d {
            let n = PlaneNorm {
                max: r.read_u8()?,
                one: r.read_u32()?,
                squared: r.read_u32()?,
            };
            n.validate(anchor.k)?;
            norms.push(n);
        }
        Ok(Self {
            anchor,
            registry,
            pin,
            slot,
            offset,
            norms,
        })
    }

    /// Check the catalog of a pinned ModelRegistry in canonical slot
    /// and row order. The caller must independently obtain trusted_pin
    /// from a registrar that recomputed all norms from the raw checkpoint.
    pub fn from_registry(
        registry: &'a ModelRegistry,
        trusted_pin: &[u8; 64],
        frame: &[u8],
        limits: &WireLimits,
    ) -> Result<Vec<Self>, OboroError> {
        let digest = registry.digest();
        let mut r = catalog_reader(frame, &digest, trusted_pin, limits)?;
        let mut out = Vec::new();
        for slot in 0..PROJECTION_COUNT {
            let mut offset = 0;
            for anchor in registry.tiles(projection_role(slot)?)? {
                if out.len() >= limits.max_sources as usize {
                    return Err(invalid("norm catalog exceeds source allowance"));
                }
                out.push(Self::read(
                    &mut r,
                    anchor,
                    digest,
                    *trusted_pin,
                    slot as u32,
                    offset,
                    limits,
                )?);
                offset = offset
                    .checked_add(anchor.rows as u32)
                    .ok_or_else(|| invalid("slice tile offset overflow"))?;
            }
        }
        if r.remaining() != 0 {
            return Err(invalid("trailing norm entries"));
        }
        Ok(out)
    }

    /// Single-tile experiment, with no model or inference claim.
    /// The registry is exactly the canonical OBPA frame at slot and row
    /// zero. Both this anchor and the norm pin must be independently trusted.
    pub fn single(
        anchor: &'a Bf16ProjectionAnchor,
        trusted_pin: &[u8; 64],
        frame: &[u8],
        limits: &WireLimits,
    ) -> Result<Self, OboroError> {
        let registry = sha512(&anchor.encode(limits)?);
        let mut r = catalog_reader(frame, &registry, trusted_pin, limits)?;
        let result = Self::read(&mut r, anchor, registry, *trusted_pin, 0, 0, limits)?;
        if r.remaining() != 0 {
            return Err(invalid("trailing norm entries"));
        }
        Ok(result)
    }

    /// Registry digest, source slot and first live row for the statement.
    pub fn location(&self) -> ([u8; 64], u32, u32) {
        (self.registry, self.slot, self.offset)
    }
    /// Digest that the opening will bind alongside every claim.
    pub fn catalog_pin(&self) -> [u8; 64] {
        self.pin
    }
}

/// A single position's proposed public claims in row-major order.
/// An empty widths slice requires cut zero and the complete diagonals.
pub struct PositionClaims<'a> {
    pub cut: u8,
    pub widths: &'a [u8],
    pub sums: &'a [i32],
}

fn check_cohort(activations: &[Vec<u16>], k: usize, limits: &WireLimits) -> Result<(), OboroError> {
    if !(1..=MAX_POSITIONS.min(usize::from(limits.max_batch_size))).contains(&activations.len())
        || activations.iter().any(|a| a.len() != k)
    {
        return Err(invalid("wrong slice cohort or activation length"));
    }
    Ok(())
}

// Widths and sums are bounded by the validated schedule and tile shape.
// Count the final expanded matrix even when every packed block is zero.
fn charge_position(remaining: &mut usize, widths: usize, cells: usize) -> Result<(), OboroError> {
    *remaining = remaining
        .checked_sub(2 + widths + 4 * cells)
        .ok_or_else(|| invalid("restored slice frame exceeds limit"))?;
    Ok(())
}

impl RegisteredTile<'_> {
    fn plan(
        &self,
        input: &[u16],
        cut: u8,
        widths: &[u8],
        remaining: &mut usize,
    ) -> Result<InputSlices, OboroError> {
        let grid = self.anchor.weight_grid;
        let groups = match widths.len() {
            0 if cut == 0 => {
                let x = Bf16DigitGrid::from_words(input)?;
                if x.len() > MAX_PLANES {
                    return Err(invalid("unsupported activation width"));
                }
                grid.len() + x.len() - 1
            }
            1..=8 => widths.len(),
            _ => return Err(invalid("invalid input slice schedule")),
        };
        // At most 15 groups on 8192 live rows per position. Charge
        // the restored row matrix and the complete schedule first.
        charge_position(remaining, widths.len(), self.anchor.rows * groups)?;
        if widths.is_empty() {
            Ok(InputSlices::diagonals(grid, input)?)
        } else {
            Ok(InputSlices::new(grid, &self.norms, input, cut, widths)?)
        }
    }

    fn decode(
        &self,
        activations: &[Vec<u16>],
        frame: &[u8],
        limits: &WireLimits,
        mut consume: impl FnMut(&InputSlices, &[i32], Vec<u16>) -> Result<(), OboroError>,
    ) -> Result<(), OboroError> {
        check_cohort(activations, self.anchor.k, limits)?;
        let cap = cap(limits);
        let mut r = open_frame(frame, CLAIMS, VERSION, cap)?;
        let mut restored = cap - HEADER_BYTES;
        let mut sums = Vec::new();
        for input in activations {
            let cut = r.read_u8()?;
            let n = r.read_u8()? as usize;
            let widths = r.read_exact(n)?;
            let plan = self.plan(input, cut, widths, &mut restored)?;
            let groups = plan.groups().len();
            // Even the all-zero encoding has a tag per group and block.
            check_size(
                groups * self.anchor.rows.div_ceil(packed::BLOCK_ROWS),
                r.remaining(),
            )?;
            packed::read_into(&mut r, self.anchor.rows, groups, &mut sums)?;
            let output = plan.unverified_outputs(self.anchor.rows, &sums)?;
            consume(&plan, &sums, output)?;
        }
        if r.remaining() != 0 {
            return Err(invalid("trailing slice claims"));
        }
        Ok(())
    }

    /// Check the arithmetic, returning unverified BF16 words. The caller
    /// must keep them internal until the source opening is authenticated.
    pub fn unverified_outputs(
        &self,
        activations: &[Vec<u16>],
        frame: &[u8],
        limits: &WireLimits,
    ) -> Result<Vec<Vec<u16>>, OboroError> {
        let mut outputs = Vec::new();
        self.decode(activations, frame, limits, |_, _, words| {
            outputs.push(words);
            Ok(())
        })?;
        Ok(outputs)
    }

    /// Encode checked integer claims in exactly one public cohort frame.
    #[cfg(feature = "proving")]
    pub fn encode_claims(
        &self,
        activations: &[Vec<u16>],
        positions: &[PositionClaims<'_>],
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        check_cohort(activations, self.anchor.k, limits)?;
        if activations.len() != positions.len() {
            return Err(invalid("wrong slice position count"));
        }
        // Check caller-supplied values before packing anything. plan
        // charges the restored budget before allocating each matrix.
        let mut restored = cap(limits).saturating_sub(HEADER_BYTES);
        for (input, position) in activations.iter().zip(positions) {
            let plan = self.plan(input, position.cut, position.widths, &mut restored)?;
            plan.unverified_outputs(self.anchor.rows, position.sums)?;
        }
        self.pack_checked(positions, limits)
    }

    /// Both callers have checked the shape and BF16 endpoints of every
    /// position. Only the issuer may supply its own completed checks.
    /// Always charge the final frame from scratch after any retries.
    #[cfg(feature = "proving")]
    fn pack_checked(
        &self,
        positions: &[PositionClaims<'_>],
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        let cap = cap(limits);
        let mut out = wire::begin_frame(CLAIMS, VERSION, 0, cap)?;
        let mut restored = cap - HEADER_BYTES;
        for position in positions {
            charge_position(&mut restored, position.widths.len(), position.sums.len())?;
            // unverified_outputs required exactly rows * groups cells.
            let groups = position.sums.len() / self.anchor.rows;
            check_size(out.len() + 2 + position.widths.len(), cap)?;
            out.extend([position.cut, position.widths.len() as u8]);
            out.extend(position.widths);
            // The OBPC codec stops on equality for its raw fallback.
            // OBPX accepts a frame exactly at its (at most 32 MiB) limit.
            if !packed::write(&mut out, position.sums, groups, cap + 1) {
                return Err(invalid("encoded slice frame exceeds limit"));
            }
        }
        check_size(out.len(), cap)?;
        let size = (out.len() - HEADER_BYTES) as u64;
        out[8..16].copy_from_slice(&size.to_le_bytes());
        Ok(out)
    }
}
