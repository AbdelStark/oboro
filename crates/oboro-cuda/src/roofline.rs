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
    pub sm_count: u32,
    pub hbm_bw_bytes_per_sec: f64,
    pub int8_tc_macs_per_sec: f64,
}

impl GpuArchSpec {
    /// NVIDIA H100 SXM5 80GB (`sm_90`: `132` SMs, `3.35 TB/s` HBM3, `3,958 TOPS` INT8 = `1,979e12` MAC/s).
    pub const fn h100_sxm5() -> Self {
        Self {
            name: "NVIDIA H100 SXM5 80GB",
            sm_arch: "sm_90",
            sm_count: 132,
            hbm_bw_bytes_per_sec: 3.35e12,
            int8_tc_macs_per_sec: 1.979e15,
        }
    }

    /// NVIDIA B200 Blackwell (`sm_100`: `160` SMs, `8.0 TB/s` HBM3e, `9,000 TOPS` INT8 = `4,500e12` MAC/s).
    pub const fn b200_sxm() -> Self {
        Self {
            name: "NVIDIA B200 SXM 192GB",
            sm_arch: "sm_100",
            sm_count: 160,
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

/// Analytical HBM roofline comparing single-stage upper Circle FFT launches
/// against SMEM-fused multi-stage `oboro_circle_upper_sm90` / `oboro_circle_ext16_upper_sm90`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusedCircleFftRoofline {
    pub evidence: EvidenceClass,
    pub log_n: u32,
    pub rows: u32,
    pub elem_bytes: u32,
    pub baseline_hbm_passes: u32,
    pub fused_hbm_passes: u32,
    pub baseline_hbm_bytes: u64,
    pub fused_hbm_bytes: u64,
    pub hbm_traffic_reduction_x: f64,
    pub baseline_hbm_ms: f64,
    pub fused_hbm_ms: f64,
}

/// Analytical HBM and kernel-launch roofline comparing 1-level-per-launch Merkle
/// parent hashing against `oboro_sha512_subtree_sm90` (`levels_per_launch in 1..=6`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FusedMerkleSubtreeRoofline {
    pub evidence: EvidenceClass,
    pub tree_depth: u32,
    pub levels_per_launch: u32,
    pub emit_all_levels: bool,
    pub baseline_launches: u32,
    pub fused_launches: u32,
    pub baseline_hbm_bytes: u64,
    pub fused_hbm_bytes: u64,
    pub hbm_traffic_reduction_x: f64,
    pub baseline_hbm_ms: f64,
    pub fused_hbm_ms: f64,
}

/// Analytical wave-occupancy and HBM roofline comparing unsplit GEMV against
/// 3-stage `cp.async` wave-quantized Split-K GEMV (`oboro_gemv_splitk*_sm90`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplitKGemvRoofline {
    pub evidence: EvidenceClass,
    pub k: u32,
    pub cols: u32,
    pub degree: u32,
    pub sm_count: u32,
    pub baseline_ctas: u32,
    pub split_k: u32,
    pub splitk_ctas: u32,
    pub baseline_sm_occupancy: f64,
    pub splitk_sm_occupancy: f64,
    pub sm_utilization_gain_x: f64,
    pub partials_scratch_bytes: u64,
    pub pipeline_stages: u32,
    pub static_smem_bytes_per_cta: u32,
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

    /// Analytical HBM bandwidth roofline for fused multi-stage SMEM Circle FFT
    /// (`is_ext16 = false`: M31 `tile_log = 13`, `upper <= 7`; `is_ext16 = true`:
    /// Ext16M31 `tile_log = 9`, `upper <= 8`).
    /// Each pass reads + writes the full codeword (`2 * rows * 2^log_n * elem_bytes`).
    pub fn estimate_fused_circle_fft(
        &self,
        log_n: u32,
        rows: u32,
        is_ext16: bool,
    ) -> FusedCircleFftRoofline {
        let (tile_log, max_upper, elem_bytes) = if is_ext16 {
            (9u32, 8u32, 64u32)
        } else {
            (13u32, 7u32, 4u32)
        };
        let rem = log_n.saturating_sub(tile_log);
        let baseline_hbm_passes = 1 + rem;
        let fused_hbm_passes = if rem == 0 {
            1
        } else {
            1 + rem.div_ceil(max_upper)
        };
        let payload_bytes = (u64::from(rows) << log_n) * u64::from(elem_bytes);
        // Each in-place pass performs 1 full HBM read + 1 full HBM write.
        let baseline_hbm_bytes = payload_bytes * 2 * u64::from(baseline_hbm_passes);
        let fused_hbm_bytes = payload_bytes * 2 * u64::from(fused_hbm_passes);
        let baseline_hbm_ms = (baseline_hbm_bytes as f64 / self.hbm_bw_bytes_per_sec) * 1e3;
        let fused_hbm_ms = (fused_hbm_bytes as f64 / self.hbm_bw_bytes_per_sec) * 1e3;
        FusedCircleFftRoofline {
            evidence: EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false,
            },
            log_n,
            rows,
            elem_bytes,
            baseline_hbm_passes,
            fused_hbm_passes,
            baseline_hbm_bytes,
            fused_hbm_bytes,
            hbm_traffic_reduction_x: baseline_hbm_bytes as f64 / fused_hbm_bytes as f64,
            baseline_hbm_ms,
            fused_hbm_ms,
        }
    }

    /// Analytical HBM bandwidth & launch-count roofline for `oboro_sha512_subtree_sm90`.
    pub fn estimate_fused_merkle_subtree(
        &self,
        tree_depth: u32,
        levels_per_launch: u32,
        emit_all_levels: bool,
    ) -> FusedMerkleSubtreeRoofline {
        let k = levels_per_launch.clamp(1, 6);
        let total_leaves = 1u64 << tree_depth;
        // Baseline: each level d reads 2^(d) nodes and writes 2^(d-1) nodes =>
        // total reads = 2 * (N - 1), total writes = N - 1, sum = 3 * (N - 1) digests.
        let baseline_hbm_bytes = 3 * (total_leaves - 1) * 64;
        let mut fused_reads = 0u64;
        let mut fused_writes = 0u64;
        let mut cur_nodes = total_leaves;
        let mut rem_depth = tree_depth;
        let mut fused_launches = 0u32;
        while rem_depth > 0 {
            let step = rem_depth.min(k);
            let next_nodes = cur_nodes >> step;
            fused_reads += cur_nodes;
            fused_writes += if emit_all_levels {
                cur_nodes - next_nodes
            } else {
                next_nodes
            };
            cur_nodes = next_nodes;
            rem_depth -= step;
            fused_launches += 1;
        }
        let fused_hbm_bytes = (fused_reads + fused_writes) * 64;
        let baseline_hbm_ms = (baseline_hbm_bytes as f64 / self.hbm_bw_bytes_per_sec) * 1e3;
        let fused_hbm_ms = (fused_hbm_bytes as f64 / self.hbm_bw_bytes_per_sec) * 1e3;
        FusedMerkleSubtreeRoofline {
            evidence: EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false,
            },
            tree_depth,
            levels_per_launch: k,
            emit_all_levels,
            baseline_launches: tree_depth,
            fused_launches,
            baseline_hbm_bytes,
            fused_hbm_bytes,
            hbm_traffic_reduction_x: baseline_hbm_bytes as f64 / fused_hbm_bytes as f64,
            baseline_hbm_ms,
            fused_hbm_ms,
        }
    }

    /// Analytical wave-occupancy roofline for wave-quantized Split-K + 3-stage
    /// `cp.async` GEMV (`oboro_gemv_splitk*_sm90`). Never a measured wall-clock claim.
    pub fn estimate_splitk_gemv(&self, k: u32, cols: u32, degree: u32) -> SplitKGemvRoofline {
        let baseline_ctas = cols.div_ceil(64);
        let split_k = choose_split_k_local(self.sm_count, k, cols);
        let splitk_ctas = baseline_ctas.saturating_mul(split_k);
        let sm_f = f64::from(self.sm_count.max(1));
        let wave_occ = |ctas: u32| -> f64 {
            if ctas == 0 {
                return 0.0;
            }
            let waves = ctas.div_ceil(self.sm_count.max(1));
            f64::from(ctas) / (f64::from(waves) * sm_f)
        };
        let baseline_sm_occupancy = wave_occ(baseline_ctas);
        let splitk_sm_occupancy = wave_occ(splitk_ctas);
        let sm_utilization_gain_x = if baseline_sm_occupancy > 0.0 {
            splitk_sm_occupancy / baseline_sm_occupancy
        } else {
            1.0
        };
        let partials_scratch_bytes = if split_k > 1 {
            u64::from(split_k) * u64::from(cols) * u64::from(degree) * 4
        } else {
            0
        };
        SplitKGemvRoofline {
            evidence: EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false,
            },
            k,
            cols,
            degree,
            sm_count: self.sm_count,
            baseline_ctas,
            split_k,
            splitk_ctas,
            baseline_sm_occupancy,
            splitk_sm_occupancy,
            sm_utilization_gain_x,
            partials_scratch_bytes,
            pipeline_stages: 3,
            static_smem_bytes_per_cta: 14 * 1024,
        }
    }
}

fn choose_split_k_local(sm_count: u32, k: u32, cols: u32) -> u32 {
    const MAX_SPLIT_K: u32 = 32;
    const MIN_TILES_PER_SLICE: u32 = 4;
    if sm_count <= 1 || k == 0 || cols == 0 {
        return 1;
    }
    let col_blocks = cols.div_ceil(64);
    let k_tiles = k.div_ceil(32);
    if col_blocks >= sm_count || k_tiles < 2 * MIN_TILES_PER_SLICE {
        return 1;
    }
    (sm_count / col_blocks)
        .min(k_tiles / MIN_TILES_PER_SLICE)
        .clamp(1, MAX_SPLIT_K)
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

        // Fused Circle FFT roofline (log_n = 20 M31 => 8 -> 2 passes = 4.0x HBM reduction;
        // log_n = 17 Ext16 => 9 -> 2 passes = 4.5x HBM reduction).
        let fft_m31 = h100.estimate_fused_circle_fft(20, 16, false);
        assert_eq!(fft_m31.baseline_hbm_passes, 8);
        assert_eq!(fft_m31.fused_hbm_passes, 2);
        assert!((fft_m31.hbm_traffic_reduction_x - 4.0).abs() < 1e-9);
        assert_eq!(
            fft_m31.evidence,
            EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false
            }
        );

        let fft_ext16 = h100.estimate_fused_circle_fft(17, 1, true);
        assert_eq!(fft_ext16.baseline_hbm_passes, 9);
        assert_eq!(fft_ext16.fused_hbm_passes, 2);
        assert!((fft_ext16.hbm_traffic_reduction_x - 4.5).abs() < 1e-9);

        // Fused Merkle subtree roofline (depth 20, k=5 => 20 -> 4 launches).
        let merkle_root = h100.estimate_fused_merkle_subtree(20, 5, false);
        assert_eq!(merkle_root.baseline_launches, 20);
        assert_eq!(merkle_root.fused_launches, 4);
        assert!(merkle_root.hbm_traffic_reduction_x > 2.8);
        let merkle_all = h100.estimate_fused_merkle_subtree(20, 5, true);
        assert_eq!(merkle_all.fused_launches, 4);
        assert!(merkle_all.hbm_traffic_reduction_x > 1.45);
        assert_eq!(
            merkle_all.evidence,
            EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false
            }
        );

        // Wave-quantized Split-K GEMV roofline for GQA K/V (cols = 1024, k = 4096).
        let kv_h100 = h100.estimate_splitk_gemv(4096, 1024, 16);
        assert_eq!(kv_h100.baseline_ctas, 16);
        assert_eq!(kv_h100.split_k, 8);
        assert_eq!(kv_h100.splitk_ctas, 128);
        assert!((kv_h100.sm_utilization_gain_x - 8.0).abs() < 1e-9);
        assert_eq!(kv_h100.pipeline_stages, 3);
        assert_eq!(
            kv_h100.evidence,
            EvidenceClass::DerivedRoofline {
                measured_hardware_claims_permitted: false
            }
        );

        let kv_b200 = b200.estimate_splitk_gemv(4096, 1024, 16);
        assert_eq!(kv_b200.split_k, 10);
        assert_eq!(kv_b200.splitk_ctas, 160);
        assert!((kv_b200.splitk_sm_occupancy - 1.0).abs() < 1e-9);
        assert!((kv_b200.sm_utilization_gain_x - 10.0).abs() < 1e-9);
    }
}
