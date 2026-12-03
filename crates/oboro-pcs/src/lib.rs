//! Circle-Ligerito Polynomial Commitment System (`Policy 3 D/3` UDR), odd-tail validator,
//! `Q44 d_cap* = 11` subtree-capped salted Merkle tree, and `MaskLedger` single-read state machine.

#![forbid(unsafe_code)]

pub mod circle;
pub mod mask_ledger;
pub mod merkle_q44;
pub mod odd_tail;
pub mod public_async;
pub mod public_embedding;
mod public_sumcheck;
pub mod slack_packed;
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
    MerkleAuthPath512, MerkleError, Q44DedupStats, Q44OpeningBundle, Q44SegmentGeometry,
    Q44SubtreeCap, SaltedMerkleTree512, D_CAP_STAR, LEAF_SALT_BYTES, Q44_WIRE_HEADER_BYTES,
};
pub use odd_tail::{
    checked_odd_r_rand, compute_odd_r_rand, validate_circle_randomizer_tail, TailError,
};
pub use slack_packed::{slack_packed_fresh, SlackPackedFresh};
pub use udr::{
    compute_policy3_udr_pcs_error, LigeritoLevelSpec, PcsQuerySchedule, PcsSoundnessRegime,
    RecursivePcsSchedule, UdrError, WITNESS_L0_LOG_DOMAIN, WITNESS_RATE_3_4_Q0,
    WITNESS_RATE_3_4_QC,
};
