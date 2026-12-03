//! Model blueprints and CPU reference checks for Oboro's inference relations.
//!
//! [`ModelBlueprint`] describes the dense Llama 3.1 8B and routed Llama 4 Maverick
//! architectures. The [`cqis`] and [`native_fp`] modules check arithmetic under distinct
//! profiles. [`weights`] describes model sources and storage plans, while [`digit_rlc`]
//! implements grouped claim folding. Host checks compute or validate reference values.
//! A proof must also bind the operands and verify the corresponding relation.
//!
//! [`DigitGrouping::Grouped2`] represents a signed activation with an unsigned low byte
//! and a signed high digit. This example contracts both digits in one traversal of the
//! weight row and recombines their sums over the integers.
//!
//! ```
//! use oboro_ir::{DigitGrouping, IrError};
//!
//! let grouping = DigitGrouping::Grouped2;
//! let digits = grouping.decompose(-257)?;
//! assert_eq!(digits.as_slice(), &[255, -2]);
//! grouping.verify_digits(-257, digits.as_slice())?;
//! let result = grouping.contract(&[-257, 513], [2, -3])?;
//! assert_eq!(result.recombine(), -2053);
//! # Ok::<(), IrError>(())
//! ```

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
