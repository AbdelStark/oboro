//! H100 SXM (`sm_90`) and B200 (`sm_100`) roofline calculators and `RFC-0014` `<= 40%` HBM guard.
//!
//! Per `evidence-policy.md`, every analytical roofline figure carries `EvidenceClass::DerivedRoofline`
//! with `measured_hardware_claims_permitted = false`.

use crate::gemv_tc::CudaError;

/// Strict `40%` decimal HBM cap on `80 GB` H100 (`32,000,000,000 B` = `29.802 GiB`).
pub const RFC0014_STRICT_80GB_40PCT_CAP_BYTES: u64 = 32_000_000_000;

/// Verified 4-GPU async double-buffered non-codeword HBM footprint (`13,255,223,450 B` = `12.345 GiB/GPU`).
pub const RFC0014_4GPU_ASYNC_HBM_BYTES: u64 = 13_255_223_450;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EvidenceClass {
    /// Analytical hardware pipe roofline; never reported as achieved wall-clock benchmark speed.
    DerivedRoofline {
        measured_hardware_claims_permitted: bool,
    },
    /// Empirically timed hardware execution on pinned commit and workload.
    MeasuredHardware,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GpuArchSpec {
    pub name: &'static str,
    pub sm_arch: &'static str,
    pub hbm_bw_bytes_per_sec: f64,
    pub int8_tc_macs_per_sec: f64,
}

impl GpuArchSpec {
    /// NVIDIA H100 SXM5 80GB (`sm_90`: `3.35 TB/s` HBM3, `3,958 TOPS` INT8 = `1,979e12` MAC/s).
    pub const fn h100_sxm5() -> Self {
        Self {
            name: "NVIDIA H100 SXM5 80GB",
            sm_arch: "sm_90",
            hbm_bw_bytes_per_sec: 3.35e12,
            int8_tc_macs_per_sec: 1.979e15,
        }
    }

    /// NVIDIA B200 Blackwell (`sm_100`: `8.0 TB/s` HBM3e, `9,000 TOPS` INT8 = `4,500e12` MAC/s).
    pub const fn b200_sxm() -> Self {
        Self {
            name: "NVIDIA B200 SXM 192GB",
            sm_arch: "sm_100",
            hbm_bw_bytes_per_sec: 8.0e12,
            int8_tc_macs_per_sec: 4.5e15,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RooflineWeightPassEstimate {
    pub evidence: EvidenceClass,
    pub weight_bytes: u64,
    pub num_ext12_vectors: usize,
    pub hbm_stream_ms: f64,
    pub tensor_core_ms: f64,
    pub bottleneck_ms: f64,
    pub is_memory_bound: bool,
}

impl GpuArchSpec {
    /// Analytical roofline pass time for `num_ext12_vectors` (`48` `u8` limbs each) contracted
    /// against `weight_bytes` systematic `s8` weights in `1.000x` pass.
    pub fn estimate_single_pass_weight_gemv(
        &self,
        weight_bytes: u64,
        num_ext12_vectors: usize,
    ) -> RooflineWeightPassEstimate {
        let w_f = weight_bytes as f64;
        let hbm_stream_ms = (w_f / self.hbm_bw_bytes_per_sec) * 1e3;
        let total_macs = w_f * ((num_ext12_vectors * 48) as f64);
        let tensor_core_ms = (total_macs / self.int8_tc_macs_per_sec) * 1e3;
        let bottleneck_ms = hbm_stream_ms.max(tensor_core_ms);
        RooflineWeightPassEstimate {
            evidence: EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false,
            },
            weight_bytes,
            num_ext12_vectors,
            hbm_stream_ms,
            tensor_core_ms,
            bottleneck_ms,
            is_memory_bound: hbm_stream_ms >= tensor_core_ms,
        }
    }
}

/// Validates `RFC-0014 §4 A1` `<= 40%` HBM streaming cap (`<= 32.0 GB` dec = `29.802 GiB`).
pub fn check_rfc0014_hbm_budget(bytes_per_gpu: u64) -> Result<f64, CudaError> {
    if bytes_per_gpu > RFC0014_STRICT_80GB_40PCT_CAP_BYTES {
        return Err(CudaError::HbmBudgetExceeded {
            bytes_per_gpu,
            cap_bytes: RFC0014_STRICT_80GB_40PCT_CAP_BYTES,
        });
    }
    Ok((bytes_per_gpu as f64) / ((1u64 << 30) as f64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h100_and_b200_single_pass_roofline_and_hbm40_cap() {
        let h100 = GpuArchSpec::h100_sxm5();
        let b200 = GpuArchSpec::b200_sxm();

        let est_h100 = h100.estimate_single_pass_weight_gemv(8_858_370_048, 1);
        let est_b200 = b200.estimate_single_pass_weight_gemv(8_858_370_048, 1);
        assert!(est_h100.is_memory_bound);
        assert!(est_b200.is_memory_bound);
        assert!((est_h100.bottleneck_ms / est_b200.bottleneck_ms - 2.388).abs() < 0.02);
        assert_eq!(
            est_h100.evidence,
            EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false
            }
        );

        let gib = check_rfc0014_hbm_budget(RFC0014_4GPU_ASYNC_HBM_BYTES).unwrap();
        assert!((gib - 12.345).abs() < 0.01);
        assert!(check_rfc0014_hbm_budget(33_000_000_000).is_err());
    }
}
