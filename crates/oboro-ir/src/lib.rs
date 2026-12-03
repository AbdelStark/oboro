//! Model relation IR, exact architectural blueprints (`Llama 3.1 8B` & `Llama 4 Maverick 400B`),
//! `RmsNorm` `OUT_RADIX = 13` static bound verifier, algebraic boolean zerocheck `b(b-1)=0`,
//! causal `j*` attained-max guard, and `JointClaimBatch + DigitRlc` single-pass matmul folder.

#![forbid(unsafe_code)]

pub mod attention;
pub mod bdt_gkr;
pub mod blueprint;
pub mod cqis;
pub mod digit_rlc;
pub mod gather;
pub mod grouped_digits;
pub mod head;
pub mod native_fp;
pub mod rmsnorm;
pub mod weights;
pub mod zerocheck;

pub use blueprint::{
    llama3_1_8b, llama4_maverick_17b_128e, AttentionKind, LayerKind, ModelBlueprint,
};
pub use digit_rlc::{
    decompose_signed_digits_narrow, verify_causal_attained_max, BSyncBatchTranscript,
    BSyncClaimBatch, DigitRlcFold, IrError, JointClaimBatch, PublicBatchFold, PublicBatchMatrix,
    NARROW_DIGIT_MAX, NARROW_DIGIT_MIN, NARROW_QUOTIENT_MAX,
};
pub use grouped_digits::{ContractionLimbs, DigitContractions, DigitGrouping, GroupedDigits};
pub use rmsnorm::{
    validate_rmsnorm_out_radix, RmsNormBoundReport, RMSNORM_OPTIMAL_OUT_RADIX,
    RMSNORM_RADIX13_CARRY_MAX, RMSNORM_RADIX13_ZK_MAX,
};
pub use weights::{CertifiedModelSourceLayout, JoinedTailPlan, StorageRegime, UNIFORM_M0_BITS};
pub use zerocheck::{eval_boolean_zerocheck_poly, verify_boolean_slice};
