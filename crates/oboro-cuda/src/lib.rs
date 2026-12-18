//! Safe kernel dispatch, CPU reference arithmetic, and analytical GPU budgets.
//!
//! [`CpuReferenceGpuBackend`] implements [`GpuKernelBackend`] on the host. Its matrix
//! contraction splits each field coordinate into unsigned byte limbs and accumulates
//! signed weights in `i32` up to [`MAX_SAFE_INT32_K`] terms per output.
//! [`dot_product_lazy_acc96`] computes a base-field inner product with deferred reduction.
//! The estimates in [`roofline`] carry [`EvidenceClass::DerivedRoofline`].
//! Measuring device latency requires a hardware run.
//!
//! The optional `cuda` feature exposes `CudaKernelBackend::open(ordinal)`. A Linux
//! build with `OBORO_CUDA_ARCH` set to a supported target (`sm_90a`, `sm_100a`, `sm_103a`,
//! `sm_120`, or `sm_120a`) embeds the authenticated device image. Successful device
//! dispatch supports split GEMV for 12- or 16-M31, a base-field inner product,
//! batch Circle FFT/IFFT, and RFC-0003 salted leaf and internal-node hashing.
//! Both extension fields use the same
//! row-major signed weight layout. Opening an unavailable device returns
//! [`CudaError::DeviceNotAvailable`].
//!
//! Contract the row vector `[2, 3]` with a row-major matrix whose rows are
//! `[4, -1]` and `[-2, 5]`.
//!
//! ```
//! use oboro_core::Ext12M31;
//! use oboro_cuda::{CpuReferenceGpuBackend, GpuKernelBackend};
//!
//! let x = [Ext12M31::from_i64(2), Ext12M31::from_i64(3)];
//! let y = CpuReferenceGpuBackend.tensor_core_split_gemv_ext12(&x, &[4, -1, -2, 5], 2)?;
//! assert_eq!(y, [Ext12M31::from_i64(2), Ext12M31::from_i64(13)]);
//! # Ok::<(), oboro_cuda::CudaError>(())
//! ```

#![forbid(unsafe_code)]

#[cfg(feature = "cuda")]
mod device;
#[cfg(feature = "cuda")]
pub use device::{CudaKernelBackend, HbmArena};
#[cfg(feature = "cuda")]
pub use oboro_cuda_sys::{HbmBudgetGuard, HbmUsage};
mod circle_merkle;
pub use circle_merkle::FftDirection;
pub mod carry_collapse;
pub mod carry_collapse_sumcheck;
pub mod gemv_tc;
mod indexed_quad;
pub mod lazy_m31;
pub mod promotion;
pub use indexed_quad::{
    IndexedPanel, IndexedProducts, IndexedQuadPosition, IndexedSession, INDEXED_RANKS,
};
mod resident_gkr;
mod resident_product;
mod resident_quad;
mod resident_unified;
pub mod roofline;
pub mod sharding;

pub use carry_collapse::{
    cpu_carry_collapse_witness, cpu_stage_b_carry_collapse_witness, CarryCollapseCommittedBatch,
    CarryCollapsePcieRoofline, CarryCollapseRegime, CarryCollapseWitnessBatch,
    StageBCommittedBatch, StageBWitnessBatch, CARRY_COLLAPSE_MAX_DEPTH,
    CARRY_COLLAPSE_MAX_DIAGONALS, CARRY_COLLAPSE_MAX_K, CARRY_COLLAPSE_MAX_PARTITION,
    CARRY_COLLAPSE_RANGE14_LEN, CARRY_COLLAPSE_RANGE16_LEN,
};
pub use carry_collapse_sumcheck::{
    cpu_cc_eval_m31_cols, cpu_cc_expand_eq, cpu_cc_fold_ext16, cpu_cc_fold_m31_to_ext16,
    cpu_cc_gkr_build_tree, cpu_cc_gkr_init_internal_state, cpu_cc_gkr_internal_cubic,
    cpu_cc_gkr_layer_join, cpu_cc_gkr_leaf_cubic, cpu_cc_gkr_leaf_fold0, cpu_cc_gkr_leaf_round0,
    cpu_cc_quad_round, cpu_cc_unified_cubic_round0, cpu_cc_unified_cubic_round_n,
    cpu_cc_unified_cubic_v3_round0, cpu_cc_unified_cubic_v3_round_n, CarryCollapseSumcheckRoofline,
};

pub use gemv_tc::{
    split_m31_to_u8_limbs, CpuReferenceGpuBackend, CudaError, GpuKernelBackend,
    IndexedClaimPosition, MAX_SAFE_INT32_K,
};
pub use lazy_m31::{dot_product_lazy_acc96, fold_u64_4prod, Acc96, MAX_U64_UNREDUCED_PRODUCTS};
pub use promotion::{GateAssessment, GateInputs, GateStatus, PromotionGateChecker};
pub use resident_gkr::{CarryCollapseGkrSession, CpuCarryCollapseGkrSession};
pub use resident_product::{CpuProductSession, ProductSession};
pub use resident_quad::{CpuQuadSession, QuadSession, QuadWindow};
pub use resident_unified::{CpuUnifiedSession, UnifiedCell, UnifiedInput, UnifiedSession};
pub use roofline::{
    check_rfc0014_hbm_budget, EvidenceClass, FusedCircleFftRoofline, FusedMerkleSubtreeRoofline,
    GpuArchSpec, RooflineWeightPassEstimate, SplitKGemvRoofline, RFC0014_4GPU_ASYNC_HBM_BYTES,
    RFC0014_STRICT_80GB_40PCT_CAP_BYTES,
};
pub use sharding::{
    GroupBuffering, HostStorageTier, MaverickProjection, MultiGpuShardPlan, ShardRates,
    ShardRoofline, ShardWork, B_ASYNC_TILE_SMEM_BYTES,
};
