//! Numerical assessment of RFC-0010 §7 for one production workload on a pinned
//! system. The collector supplies the scope, counters, build coverage and CPU
//! replay outcome. This module cannot establish their provenance. A published
//! report additionally needs independent bindings to the executable, physical
//! device, workload, counter records and proof artifact.

use crate::RFC0014_STRICT_80GB_40PCT_CAP_BYTES;

/// A full production run has a declared model and input geometry. Kernel tests
/// and public matrix fixtures remain distinguishable in collected evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkloadScope {
    KernelOnly,
    PublicMatrixFixture,
    Llama31_8B { tokens: u32 },
    Maverick { batch: u16, tokens: u32 },
}

impl WorkloadScope {
    fn is_rfc_workload(self) -> bool {
        match self {
            Self::Llama31_8B { tokens } => tokens == 131_072,
            Self::Maverick { batch, tokens } => {
                (1..=64).contains(&batch) && (1_024..=131_072).contains(&tokens)
            }
            Self::KernelOnly | Self::PublicMatrixFixture => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpillCoverage {
    /// ptxas records for every entry used in the run, including the selected
    /// 12-M31 GKR gen_term and leaf_term_r0x4 kernels.
    CompleteProverImage,
    KernelSubset,
}

#[derive(Clone, Copy, Debug)]
pub struct SpillObservation {
    pub coverage: SpillCoverage,
    /// Maximum of spill-store and spill-load bytes across the covered entries.
    pub max_spill_bytes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrafficSource {
    NsightComputeDramCounters,
    OtherDeviceDramCounters,
    ModeledOrEmulated,
}

#[derive(Clone, Copy, Debug)]
pub struct GemvBandwidth {
    pub source: TrafficSource,
    /// Number of u8 challenge limbs in the signed-weight Tensor Core GEMV.
    pub limbs: u8,
    pub r_tau: u32,
    /// Sustained measured physical HBM traffic at full counter precision.
    pub achieved_hbm_bytes_per_sec: f64,
    /// Finite positive reference peak for the pinned SKU and clock profile.
    /// Clock differences can put a measured rate above a nominal SKU peak.
    pub reference_peak_bytes_per_sec: f64,
}

impl GemvBandwidth {
    fn check(self) -> Result<(), GateFailureReason> {
        if self.source == TrafficSource::ModeledOrEmulated || self.limbs != 48 || self.r_tau > 2048
        {
            return Err(GateFailureReason::WrongScope);
        }
        let achieved = self.achieved_hbm_bytes_per_sec;
        let reference = self.reference_peak_bytes_per_sec;
        if !(self.r_tau > 0
            && achieved >= 0.0
            && reference.is_finite()
            && reference > 0.0
            && (achieved / reference).is_finite())
        {
            return Err(GateFailureReason::InvalidMetadata);
        }
        if achieved == 0.0 {
            return Err(GateFailureReason::ThresholdNotMet);
        }
        // Exactly compare 10 * achieved with 7 * reference. Division rounded
        // to binary64 can map a subthreshold measurement to the displayed 0.70.
        fn dyadic(value: f64) -> (u64, u64) {
            let bits = value.to_bits();
            let e = bits >> 52;
            let significand = bits & ((1u64 << 52) - 1);
            if e == 0 {
                (1, significand)
            } else {
                (e, (1u64 << 52) | significand)
            }
        }
        let (ae, a) = dyadic(achieved);
        let (re, r) = dyadic(reference);
        // When the reference is two or more binades higher, the ratio is < 1/2.
        // Otherwise alignment costs at most one bit and both integers fit in u64.
        threshold(ae > re || (re - ae <= 1 && 10 * a >= (7 * r) << (re - ae)))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct GkrTraffic {
    pub source: TrafficSource,
    /// Field extension degree and skipped rounds for the fused fold and GKR.
    pub extension_degree: u8,
    pub k_skip: u8,
    pub elements: u64,
    /// Total physical HBM bytes read plus written across the measured elements.
    pub dram_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidencySource {
    /// Peak device memory delta observed across the whole proving run.
    EndToEndCuMemGetInfo,
    /// Partial kernel workspace or an analytical memory plan.
    PartialOrModeled,
}

#[derive(Clone, Copy, Debug)]
pub struct DevicePeak {
    pub rank: u8,
    pub capacity_bytes: u64,
    pub peak_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct PeakHbm<'a> {
    pub scope: WorkloadScope,
    pub source: ResidencySource,
    pub num_gpus: u8,
    pub devices: &'a [DevicePeak],
}

impl PeakHbm<'_> {
    fn check(self, expected: Option<WorkloadScope>) -> Result<(), GateFailureReason> {
        if self.source != ResidencySource::EndToEndCuMemGetInfo
            || !self.scope.is_rfc_workload()
            || expected != Some(self.scope)
            || !matches!(self.num_gpus, 1 | 4 | 8)
        {
            return Err(GateFailureReason::WrongScope);
        }
        if self.devices.len() != usize::from(self.num_gpus) {
            return Err(GateFailureReason::InvalidMetadata);
        }
        let mut seen = 0u8;
        let mut all_within_cap = true;
        for d in self.devices {
            if d.rank >= self.num_gpus
                || seen & (1u8 << d.rank) != 0
                || d.capacity_bytes == 0
                || d.peak_bytes == 0
                || d.peak_bytes > d.capacity_bytes
            {
                return Err(GateFailureReason::InvalidMetadata);
            }
            seen |= 1u8 << d.rank;
            // Exact 40% comparison, including capacities not divisible by 5.
            all_within_cap &= d.peak_bytes <= RFC0014_STRICT_80GB_40PCT_CAP_BYTES
                && 5 * u128::from(d.peak_bytes) <= 2 * u128::from(d.capacity_bytes);
        }
        threshold(all_within_cap)
    }
}

/// A coordinator records the outcome of an actual verifier call. Constructing
/// a value here checks no proof and conveys no authority to publish a report.
#[derive(Clone, Copy, Debug)]
pub enum CpuReplay {
    StrictRejected,
    PublicFixtureOnly,
    StrictAccepted {
        scope: WorkloadScope,
        proof_sha512: [u8; 64],
        world_b_security_bits: f64,
    },
}

/// Observations for one invocation. A missing measurement is represented by
/// `None`. Campaign-level comparisons require separate runs for each workload.
#[derive(Clone, Copy, Debug, Default)]
pub struct GateInputs<'a> {
    pub workload: Option<WorkloadScope>,
    /// Independently calculated from the exact GPU-emitted candidate artifact.
    pub expected_proof_sha512: Option<[u8; 64]>,
    pub spills: Option<SpillObservation>,
    pub gemv_bandwidth: Option<GemvBandwidth>,
    pub gkr_traffic: Option<GkrTraffic>,
    pub peak_hbm: Option<PeakHbm<'a>>,
    pub cpu_replay: Option<CpuReplay>,
}

/// A present, incomplete or inapplicable observation fails the gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateStatus {
    Missing,
    Failed,
    Passed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromotionGate {
    Spills,
    GemvBandwidth,
    GkrTraffic,
    PeakHbm,
    CpuReplay,
}

/// Public diagnostics for a supplied observation. When there are multiple
/// issues, the checker returns the first applicable reason for that gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateFailureReason {
    WrongScope,
    InvalidMetadata,
    ThresholdNotMet,
    StrictReplayRejected,
    ProofDigestMismatch,
}

impl GateFailureReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::WrongScope => "wrong_scope",
            Self::InvalidMetadata => "invalid_metadata",
            Self::ThresholdNotMet => "threshold_not_met",
            Self::StrictReplayRejected => "strict_replay_rejected",
            Self::ProofDigestMismatch => "proof_digest_mismatch",
        }
    }
}

fn threshold(met: bool) -> Result<(), GateFailureReason> {
    if met {
        Ok(())
    } else {
        Err(GateFailureReason::ThresholdNotMet)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GateAssessment {
    pub spills: GateStatus,
    pub gemv_bandwidth: GateStatus,
    pub gkr_traffic: GateStatus,
    pub peak_hbm: GateStatus,
    pub cpu_replay: GateStatus,
    reasons: [Option<GateFailureReason>; 5],
}

impl GateAssessment {
    /// One reason for each failed observation. Missing and passed gates have none.
    pub fn failure_reason(&self, gate: PromotionGate) -> Option<GateFailureReason> {
        self.reasons[gate as usize]
    }

    /// True exactly when all five predicates passed on the supplied values.
    pub fn all_passed(&self) -> bool {
        [
            self.spills,
            self.gemv_bandwidth,
            self.gkr_traffic,
            self.peak_hbm,
            self.cpu_replay,
        ]
        .iter()
        .all(|&status| status == GateStatus::Passed)
    }
}

/// Evaluate RFC-0010's five predicates without constructing a measured report.
pub struct PromotionGateChecker;

impl PromotionGateChecker {
    pub fn assess(input: &GateInputs<'_>) -> GateAssessment {
        let spills = input.spills.map(|s| {
            if s.coverage != SpillCoverage::CompleteProverImage {
                return Err(GateFailureReason::WrongScope);
            }
            threshold(s.max_spill_bytes == 0)
        });
        let gemv = input.gemv_bandwidth.map(GemvBandwidth::check);
        let gkr = input.gkr_traffic.map(|g| {
            if g.source != TrafficSource::NsightComputeDramCounters
                || g.extension_degree != 12
                || g.k_skip != 3
            {
                return Err(GateFailureReason::WrongScope);
            }
            if g.elements == 0 {
                return Err(GateFailureReason::InvalidMetadata);
            }
            threshold(u128::from(g.dram_bytes) <= 200 * u128::from(g.elements))
        });
        let peak = input.peak_hbm.map(|h| h.check(input.workload));
        let replay = input.cpu_replay.map(|outcome| match outcome {
            CpuReplay::StrictRejected => Err(GateFailureReason::StrictReplayRejected),
            CpuReplay::PublicFixtureOnly => Err(GateFailureReason::WrongScope),
            CpuReplay::StrictAccepted {
                scope,
                proof_sha512,
                world_b_security_bits,
            } => {
                if !scope.is_rfc_workload() || input.workload != Some(scope) {
                    return Err(GateFailureReason::WrongScope);
                }
                let digest = input
                    .expected_proof_sha512
                    .ok_or(GateFailureReason::InvalidMetadata)?;
                if proof_sha512 != digest {
                    return Err(GateFailureReason::ProofDigestMismatch);
                }
                if !world_b_security_bits.is_finite() || world_b_security_bits < 0.0 {
                    return Err(GateFailureReason::InvalidMetadata);
                }
                threshold(world_b_security_bits >= 128.0)
            }
        });
        let results = [spills, gemv, gkr, peak, replay];
        let [spills, gemv_bandwidth, gkr_traffic, peak_hbm, cpu_replay] =
            results.map(|r| match r {
                None => GateStatus::Missing,
                Some(Ok(())) => GateStatus::Passed,
                Some(Err(_)) => GateStatus::Failed,
            });
        GateAssessment {
            spills,
            gemv_bandwidth,
            gkr_traffic,
            peak_hbm,
            cpu_replay,
            reasons: results.map(|r| r.and_then(Result::err)),
        }
    }
}

#[cfg(test)]
mod tests;
