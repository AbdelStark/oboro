//! Circle polynomial encoding, salted Merkle openings and one-use mask ownership.
//!
//! [`CircleFftPlan`] evaluates coefficient rows over a standard Circle coset.
//! [`SaltedMerkleTree512`] commits to the resulting columns, and the [`merkle_q44`]
//! module deduplicates authentication paths for sampled columns. [`MaskLedger`] tracks
//! mask consumption by request and epoch. The [`udr`] module checks Policy 3 parameters
//! and error budgets. Applying its recursive schedule requires a protocol that authenticates
//! each reduction between levels.
//!
//! A four-point transform recovers both message coefficients and the two zeros that the
//! encoder appended.
//!
//! ```
//! use oboro_core::M31;
//! use oboro_pcs::{CircleError, CircleFftPlan};
//!
//! let plan = CircleFftPlan::new(2)?;
//! let message = [M31::from_i64(-3), M31::new(7)];
//! let mut evaluations = [M31::ZERO; 4];
//! plan.forward_eval_m31(&message, &mut evaluations)?;
//! let mut coefficients = [M31::ZERO; 4];
//! plan.inverse_coeff_m31(&evaluations, &mut coefficients)?;
//! assert_eq!(coefficients, [message[0], message[1], M31::ZERO, M31::ZERO]);
//! # Ok::<(), CircleError>(())
//! ```

#![forbid(unsafe_code)]

#[cfg(test)]
extern crate self as oboro_pcs;

pub mod circle;
pub mod interlevel;
pub mod mask_ledger;
pub mod mask_prefix;
pub mod merkle_q44;
pub mod odd_tail;
pub mod public_async;
pub mod public_embedding;
pub mod public_profile;
mod public_sumcheck;
pub mod slack_packed;
pub mod terminal;
pub mod udr;
pub mod wire;

pub use circle::{
    eval_circle_coeff_row, eval_circle_tensor_basis, eval_circle_tensor_basis_ext, CircleError,
    CircleFftPlan, CirclePoint, CIRCLE_GEN_ORDER_2_31,
};
pub use mask_ledger::{
    combine_coupled_u1_row, CommittedWitnessRows, MaskKind, MaskLedger, MaskLedgerError,
    MaskPayload, MaskSlotId, RoundFunctional, SteleUMask, WitnessMaskSlots,
};
pub use merkle_q44::{
    CompactL0Layout, MerkleAuthPath512, MerkleError, Q44DedupStats, Q44OpeningBundle,
    Q44SegmentGeometry, Q44SubtreeCap, SaltedMerkleTree512, D_CAP_STAR, LEAF_SALT_BYTES,
    Q44_WIRE_HEADER_BYTES,
};
pub use odd_tail::{
    checked_odd_r_rand, compute_odd_r_rand, validate_circle_randomizer_tail, TailError,
};
pub use slack_packed::{slack_packed_fresh, SlackPackedFresh};
pub use udr::{
    compute_policy3_certified_l0_error, compute_policy3_udr_pcs_error, optimal_q44_cap_depth,
    optimal_recursive_tail_schedule, L0CodewordMode, LigeritoLevelSpec, PcsQuerySchedule,
    PcsSoundnessRegime, RecursivePcsSchedule, UdrError, WITNESS_L0_LOG_DOMAIN, WITNESS_RATE_3_4_Q0,
    WITNESS_RATE_3_4_QC,
};
