//! Unconditional `Policy 3 D/3` Unique Decoding Radius (`UDR`) query schedule for Circle-Ligerito,
//! strictly separated from `2025/2055` Johnson MCA and disproved capacity conjectures.

use core::fmt;

use oboro_core::M31_PRIME;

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
pub enum UdrError {
    NonTcbRegimeRejected { regime: PcsSoundnessRegime },
    InvalidCodeGeometry { c_cols: usize, n_domain: usize },
    ZeroOpeningQueries,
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

/// Computes the exact unconditional `Policy 3 D/3` UDR PCS soundness error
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
    let near_ratio = ((n_domain - d_min + e) as f64) / (n_domain as f64);
    let eps_near = near_ratio.powi(q_open as i32);
    let p12 = (f64::from(M31_PRIME)).powi(12);
    let eps_prox = (2.0 * f64::from(log_total_rows.max(1)) * ((e + 1) as f64)) / p12;
    Ok(eps_near + eps_prox)
}

#[cfg(test)]
mod tests {
    use super::*;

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
