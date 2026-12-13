//! Exact CPU evaluation of public, finite Native-FP projection rows.
//!
//! The caller supplies operand bits and multiplicative dequantization scales. All
//! three paths round once to BF16. An exact zero maps to +0; a negative nonzero
//! value can round to −0. A rounded infinity is a typed error.
//!
//! These functions read clear operands. A private inference verifier also needs
//! authenticated openings for the operands, scales and rounding relation.

mod accumulator;
mod bf16;
mod blocks;
pub mod carry_collapse;
mod digit_grid;
pub mod input_slices;
mod profiler;
mod rmsnorm;
mod unary;

pub use bf16::*;
pub use blocks::*;
pub use carry_collapse::{
    bf16_rounding_cell, build_carry_collapse_witness, prove_succinct_bf16_rounding,
    verify_succinct_bf16_rounding, Bf16RoundingCell, CarryCollapseWitness, CarryRegime,
    CellBoundaryMode, CellMleEvals, PublicServedOutputOracle, RoundingOutputOracle,
    SuccinctRoundingOpeningClaim, SuccinctRoundingProof,
};
pub use digit_grid::{Bf16DigitGrid, Bf16ProjectionContractions};
pub use profiler::{profile_public_bf16_projection, PublicBf16ProjectionProfile};
pub use rmsnorm::verify_public_bf16_rmsnorm;
pub use unary::{bf16_unary_table_digest, Bf16Unary};

/// Errors raised while evaluating a public native projection row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum NativeFpError {
    /// Inconsistent operand, scale or public capacity dimensions.
    Shape,
    /// An operand or scale encodes an infinity or NaN.
    NonFinite,
    /// Exact round-to-nearest-even produces an infinity.
    Overflow,
    /// A value does not fit the format that the caller supplied.
    InvalidEncoding,
    /// Clear operands have a different attained maximum exponent.
    AnchorMismatch,
    /// Clear operands produce a different rounded output.
    ClaimMismatch,
    /// The served value lies outside the BF16 operation's numerical tolerance.
    EnclosureMismatch,
    /// An integer identity or intermediate exceeds its checked representation.
    Bound,
}

impl core::fmt::Display for NativeFpError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Shape => "invalid native projection dimensions",
            Self::NonFinite => "non-finite operand or scale",
            Self::Overflow => "native projection rounds to infinity",
            Self::InvalidEncoding => "invalid native operand encoding",
            Self::AnchorMismatch => {
                "native projection attained exponent disagrees with clear operands"
            }
            Self::ClaimMismatch => "native projection claim disagrees with clear operands",
            Self::EnclosureMismatch => "served BF16 value exceeds its numerical enclosure",
            Self::Bound => "native projection exceeds an integer bound",
        })
    }
}

impl std::error::Error for NativeFpError {}

impl oboro_core::OboroErrorCode for NativeFpError {
    fn code(&self) -> oboro_core::ErrorCode {
        match self {
            Self::ClaimMismatch => oboro_core::ErrorCode::IR_010,
            Self::EnclosureMismatch => oboro_core::ErrorCode::IR_026,
            _ => oboro_core::ErrorCode::IR_025,
        }
    }
}

/// Maximum number of paired scalar operands in a supported projection row.
pub const MAX_NATIVE_DOT_LEN: usize = 16_384;

/// Check a BF16 serving result and its attained exponent against the clear source row.
/// Both signed zero encodings are observable. The caller authenticates the source.
pub fn verify_public_bf16_dot(
    a: &[u16],
    b: &[u16],
    claimed_bits: u16,
    claimed_anchor: Option<u16>,
) -> Result<(), NativeFpError> {
    if claimed_bits & 0x7f80 == 0x7f80 {
        return Err(NativeFpError::NonFinite);
    }
    let dot = bf16_dot(a, b)?;
    if dot.anchor != claimed_anchor {
        return Err(NativeFpError::AnchorMismatch);
    }
    if dot.bits != claimed_bits {
        return Err(NativeFpError::ClaimMismatch);
    }
    Ok(())
}
