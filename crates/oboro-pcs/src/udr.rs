//! Unconditional `Policy 3 D/3` Unique Decoding Radius (`UDR`) query schedule for Circle-Ligerito,
//! strictly separated from `2025/2055` Johnson MCA and disproved capacity conjectures.

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};

use oboro_core::transcript::{binary64_power_of_two, ext12_error_upper_bound, round_error_up};

pub const WITNESS_L0_LOG_DOMAIN: u32 = 23;
pub const WITNESS_RATE_3_4_QC: usize = 2_868;
pub const WITNESS_RATE_3_4_Q0: usize = 1_369;

/// Soundness regime selector; only `UnconditionalPolicy3Udr` is permitted inside Oboro's TCB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PcsSoundnessRegime {
    /// Unconditional `e_i = floor((D_i - 1) / 3) < D_i / 3` Unique Decoding Radius (`Diamond-Gruen 2024/1351`).
    UnconditionalPolicy3Udr,
    /// Conditional Johnson `(1 - sqrt(rho))` MCA (`ePrint 2025/2055 Thm 4.6`), kept outside Oboro's TCB.
    ConditionalJohnsonMcaSeparated,
    /// Capacity-regime MCA (`1 - rho`), constructively disproved (`2025/2046`, `2026/782`).
    RefutedCapacityMca,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum UdrError {
    NonTcbRegimeRejected {
        regime: PcsSoundnessRegime,
    },
    InvalidCodeGeometry {
        c_cols: usize,
        n_domain: usize,
    },
    ZeroOpeningQueries,
    /// The concrete Policy 3 error exceeds the independent 360-bit PCS budget.
    InsufficientPolicy3Security,
}

impl fmt::Display for UdrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonTcbRegimeRejected { regime } => write!(
                f,
                "PCS regime {:?} rejected: Oboro TCB permits only UnconditionalPolicy3Udr (D/3)",
                regime
            ),
            Self::InvalidCodeGeometry { c_cols, n_domain } => write!(
                f,
                "invalid code geometry C_0={c_cols}, N_0={n_domain} (requires 2 <= C_0 < N_0)"
            ),
            Self::InsufficientPolicy3Security => write!(f, "Policy 3 D/3 PCS error exceeds 2^-360"),
            Self::ZeroOpeningQueries => {
                write!(
                    f,
                    "q_open == 0 skips PCS column verification and has zero soundness"
                )
            }
        }
    }
}

impl std::error::Error for UdrError {}

impl OboroErrorCode for UdrError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::NonTcbRegimeRejected { .. } => ErrorCode::PCS_001,
            Self::InvalidCodeGeometry { .. } => ErrorCode::PCS_002,
            Self::ZeroOpeningQueries => ErrorCode::PCS_003,
            Self::InsufficientPolicy3Security => ErrorCode::PCS_006,
        }
    }
}

/// Exact `Policy 3 D/3` UDR query counts for a single PCS level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcsQuerySchedule {
    pub c_cols: usize,
    pub n_domain: usize,
    pub d_min: usize,
    pub udr_radius_e: usize,
    pub target_bits: u32,
    /// Registration / standalone far-from-code query count `q_c`: `((N_0 - e - 1)/N_0)^{q_c} <= 2^{-target}`.
    pub q_cert: usize,
    /// Chained near-code opening query count `q_open`: `((N_0 - D_0 + e)/N_0)^{q_open} <= 2^{-target}`.
    pub q_open: usize,
}

impl PcsQuerySchedule {
    /// Computes exact `Policy 3 D/3` query counts from `(C_0, N_0, target_bits)`.
    pub fn compute(
        regime: PcsSoundnessRegime,
        c_cols: usize,
        n_domain: usize,
        target_bits: u32,
    ) -> Result<Self, UdrError> {
        if regime != PcsSoundnessRegime::UnconditionalPolicy3Udr {
            return Err(UdrError::NonTcbRegimeRejected { regime });
        }
        if c_cols < 2 || c_cols >= n_domain {
            return Err(UdrError::InvalidCodeGeometry { c_cols, n_domain });
        }
        let d_min = n_domain - c_cols + 1;
        let udr_radius_e = (d_min - 1) / 3;

        let far_num = (n_domain - udr_radius_e - 1) as f64;
        let near_num = (n_domain - d_min + udr_radius_e) as f64;
        let n_f = n_domain as f64;

        let q_cert = ((f64::from(target_bits)) / -(far_num / n_f).log2()).ceil() as usize;
        let q_open = ((f64::from(target_bits)) / -(near_num / n_f).log2()).ceil() as usize;

        Ok(Self {
            c_cols,
            n_domain,
            d_min,
            udr_radius_e,
            target_bits,
            q_cert,
            q_open,
        })
    }

    /// Canonical `CertifiedModelSource` schedule at uniform `m_0 = 18` (`C_0 = 262,144`), `360`-bit PCS target,
    /// blowup `b in {1, 2}` (`q_open = 616` at `b = 1` Rate `1/2`; `q_open = 360` at `b = 2` Rate `1/4`).
    pub fn certified_model_m18(blowup_bits: u32) -> Result<Self, UdrError> {
        let c_cols = 1usize << 18;
        let n_domain = 1usize << (18 + blowup_bits);
        Self::compute(
            PcsSoundnessRegime::UnconditionalPolicy3Udr,
            c_cols,
            n_domain,
            360,
        )
    }

    /// Canonical witness Level-0 Rate `3/4` (`N_0 = 2^23`, `C_0 = 3 * 2^21`) schedule at `360`-bit PCS target.
    pub fn witness_level0_rate_3_4() -> Result<Self, UdrError> {
        let n_domain = 1usize << WITNESS_L0_LOG_DOMAIN;
        let c_cols = 3 * (1usize << 21);
        Self::compute(
            PcsSoundnessRegime::UnconditionalPolicy3Udr,
            c_cols,
            n_domain,
            360,
        )
    }
}

/// Enforces the independent Policy 3 PCS budget after evaluating the total QROM bound.
pub fn require_policy3_security(eps_pcs: f64) -> Result<(), UdrError> {
    if (0.0..=binary64_power_of_two(-360)).contains(&eps_pcs) {
        Ok(())
    } else {
        Err(UdrError::InsufficientPolicy3Security)
    }
}

/// Bounds the unconditional `Policy 3 D/3` UDR PCS soundness error from above
/// `eps_PCS = ((N_0 - D_0 + e)/N_0)^{q_open} + 2 * ell_0 * (e + 1) / p^12`
/// for concrete opening parameters `(c_cols, n_domain, log_total_rows, q_open)`.
pub fn compute_policy3_udr_pcs_error(
    c_cols: usize,
    n_domain: usize,
    log_total_rows: u32,
    q_open: usize,
) -> Result<f64, UdrError> {
    if q_open == 0 {
        return Err(UdrError::ZeroOpeningQueries);
    }
    if c_cols < 2 || c_cols >= n_domain {
        return Err(UdrError::InvalidCodeGeometry { c_cols, n_domain });
    }
    let d_min = n_domain - c_cols + 1;
    let e = (d_min - 1) / 3;
    // Integer casts can round on large domains. Round the denominator down
    // and the numerator up before exponentiating toward positive infinity.
    let n_lower = f64::from_bits((n_domain as f64).to_bits() - 1);
    let mut factor = round_error_up(round_error_up((n_domain - d_min + e) as f64) / n_lower);
    let mut exponent = q_open;
    let mut eps_near = 1.0;
    while exponent > 0 {
        if exponent & 1 == 1 {
            eps_near = round_error_up(eps_near * factor).min(1.0);
        }
        exponent >>= 1;
        factor = round_error_up(factor * factor).min(1.0);
    }
    let proximity_numerator =
        round_error_up(2.0 * f64::from(log_total_rows.max(1)) * round_error_up((e + 1) as f64));
    let eps_prox = ext12_error_upper_bound(proximity_numerator);
    Ok(round_error_up(eps_near + eps_prox))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy3_gate_includes_exactly_the_360_bit_cutoff() {
        // Binary64 biased exponent 1023 - 360, zero significand.
        let cutoff = 0x2970_0000_0000_0000;
        for eps in [0.0, f64::from_bits(cutoff - 1), f64::from_bits(cutoff)] {
            assert_eq!(require_policy3_security(eps), Ok(()));
        }
        for eps in [f64::from_bits(cutoff + 1), -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(
                require_policy3_security(eps),
                Err(UdrError::InsufficientPolicy3Security)
            );
        }
    }

    #[test]
    fn concrete_bound_covers_both_udr_terms_without_narrowing_query_count() {
        // C=2, N=4 gives e=0 and exactly 1/4 agreement before amplification.
        let near = binary64_power_of_two(-12);
        assert!(compute_policy3_udr_pcs_error(2, 4, 1, 6).unwrap() > near);
        // With this many queries only the positive proximity term survives
        // at binary64 precision. Casting to i32 would turn q into a negative power.
        let many = i32::MAX as usize + 1;
        let bound = compute_policy3_udr_pcs_error(2, 4, 1, many).unwrap();
        assert!(bound > binary64_power_of_two(-371) && bound < binary64_power_of_two(-370));
    }

    #[test]
    fn policy3_udr_matches_exact_spec_schedules_and_rejects_johnson() {
        let m18_b1 = PcsQuerySchedule::certified_model_m18(1).unwrap();
        assert_eq!(m18_b1.q_open, 616);

        let m18_b2 = PcsQuerySchedule::certified_model_m18(2).unwrap();
        assert_eq!(m18_b2.q_open, 360);

        let wit_r34 = PcsQuerySchedule::witness_level0_rate_3_4().unwrap();
        assert_eq!(wit_r34.q_cert, WITNESS_RATE_3_4_QC); // 2,868
        assert_eq!(wit_r34.q_open, WITNESS_RATE_3_4_Q0); // 1,369

        assert!(PcsQuerySchedule::compute(
            PcsSoundnessRegime::ConditionalJohnsonMcaSeparated,
            1 << 18,
            1 << 19,
            360
        )
        .is_err());
    }
}
