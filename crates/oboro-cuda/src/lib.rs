//! H100 (`sm_90`) / B200 (`sm_100`) GPU kernel launch interface, exact `s8 x u8` split-accumulator
//! Tensor Core GEMV (`K <= 65,793`), `acc96` + 4-product `u64` deferred-reduction lazy-`M31` emulator,
//! and analytical roofline calculators (`EvidenceClass::DerivedRoofline`).

#![forbid(unsafe_code)]

pub mod gemv_tc;
pub mod lazy_m31;
pub mod roofline;

pub use gemv_tc::{
    split_m31_to_u8_limbs, CpuReferenceGpuBackend, CudaError, GpuKernelBackend, MAX_SAFE_INT32_K,
};
pub use lazy_m31::{dot_product_lazy_acc96, fold_u64_4prod, Acc96, MAX_U64_UNREDUCED_PRODUCTS};
pub use roofline::{
    check_rfc0014_hbm_budget, EvidenceClass, GpuArchSpec, RooflineWeightPassEstimate,
    RFC0014_4GPU_ASYNC_HBM_BYTES, RFC0014_STRICT_80GB_40PCT_CAP_BYTES,
};
