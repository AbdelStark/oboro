//! Unconditional `Policy 3 D/3` Unique Decoding Radius (`UDR`) query schedule for Circle-Ligerito,
//! strictly separated from `2025/2055` Johnson MCA and disproved capacity conjectures.

use core::fmt;
use oboro_core::{ErrorCode, Ext12M31, ExtensionField, OboroErrorCode};

mod schedule;
pub use schedule::{LigeritoLevelSpec, RecursivePcsSchedule};

use oboro_core::transcript::{binary64_power_of_two, round_error_up};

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
    /// Q39 half-distance mode lacks the strict D/3 premise.
    Q39HalfDistance,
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
    InvalidRecursiveSchedule {
        reason: &'static str,
    },
    InsufficientPcsTargetBits {
        target_bits: u32,
    },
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
                "invalid code geometry C_0={c_cols}, N_0={n_domain} (requires 2 <= C_0 < N_0 on a power-of-two Circle domain up to 2^30)"
            ),
            Self::InvalidRecursiveSchedule { reason } => write!(f, "invalid recursive schedule: {reason}"),
            Self::InsufficientPcsTargetBits { target_bits } => write!(f, "PCS schedule fails the {target_bits}-bit target or the mandatory 360-bit floor"),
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
            Self::InvalidCodeGeometry { .. } | Self::InvalidRecursiveSchedule { .. } => {
                ErrorCode::PCS_002
            }
            Self::ZeroOpeningQueries => ErrorCode::PCS_003,
            Self::InsufficientPolicy3Security | Self::InsufficientPcsTargetBits { .. } => {
                ErrorCode::PCS_006
            }
        }
    }
}

/// Single-level query counts. Each count budgets its sampling term independently.
/// A proof also incurs proximity and reduction errors.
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
    /// Computes sufficient query counts for the far-word and near-word cases.
    pub fn compute(
        regime: PcsSoundnessRegime,
        c_cols: usize,
        n_domain: usize,
        target_bits: u32,
    ) -> Result<Self, UdrError> {
        check_policy(regime, target_bits)?;
        let geometry = CodeGeometry::new(c_cols, n_domain)?;
        let q_cert = sufficient_queries(geometry.far_ratio(), target_bits)?;
        let q_open = sufficient_queries(geometry.near_ratio(), target_bits)?;

        Ok(Self {
            c_cols,
            n_domain,
            d_min: geometry.distance,
            udr_radius_e: geometry.radius,
            target_bits,
            q_cert,
            q_open,
        })
    }

    /// Canonical `CertifiedModelSource` schedule at uniform `m_0 = 18` (`C_0 = 262,144`), `360`-bit PCS target,
    /// blowup `b in {1, 2}` (`q_open = 616` at `b = 1` Rate `1/2`; `q_open = 360` at `b = 2` Rate `1/4`).
    pub fn certified_model_m18(blowup_bits: u32) -> Result<Self, UdrError> {
        let c_cols = 1usize << 18;
        let n_domain = 18u32
            .checked_add(blowup_bits)
            .and_then(|depth| 1usize.checked_shl(depth))
            .ok_or(UdrError::InvalidCodeGeometry {
                c_cols,
                n_domain: 0,
            })?;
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

fn check_policy(regime: PcsSoundnessRegime, target_bits: u32) -> Result<(), UdrError> {
    if regime != PcsSoundnessRegime::UnconditionalPolicy3Udr {
        return Err(UdrError::NonTcbRegimeRejected { regime });
    }
    if target_bits < 360 {
        return Err(UdrError::InsufficientPcsTargetBits { target_bits });
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct CodeGeometry {
    domain: usize,
    distance: usize,
    radius: usize,
}

impl CodeGeometry {
    fn new(c_cols: usize, n_domain: usize) -> Result<Self, UdrError> {
        if c_cols < 2 || c_cols >= n_domain || !n_domain.is_power_of_two() || n_domain > 1 << 30 {
            return Err(UdrError::InvalidCodeGeometry { c_cols, n_domain });
        }
        // Clearing the stereographic denominator gives degree at most C, hence
        // distance at least N-C. The Circle basis can attain this lower bound.
        let distance = n_domain - c_cols;
        Ok(Self {
            domain: n_domain,
            distance,
            radius: (distance - 1) / 3,
        })
    }

    fn far_ratio(self) -> f64 {
        (self.domain - self.radius - 1) as f64 / self.domain as f64
    }

    fn near_ratio(self) -> f64 {
        (self.domain - self.distance + self.radius) as f64 / self.domain as f64
    }

    fn level_error<F: ExtensionField>(
        self,
        log_rows: u32,
        queries: usize,
    ) -> Result<f64, UdrError> {
        if queries == 0 {
            return Err(UdrError::ZeroOpeningQueries);
        }
        // The committed word is either near or far. Without a separate
        // certificate of proximity, the worse alternative controls acceptance.
        let sample = UpperPower::of(self.far_ratio().max(self.near_ratio()), queries).as_f64();
        if log_rows == 0 {
            return Ok(sample);
        }
        // Diamond–Posen tensor folding: ell independent uniform challenges,
        // strict e<D/3. Bernoulli gives an exactly representable lower bound
        // on |F|=(2^31-1)^degree for both sealed challenge fields.
        let numerator = round_error_up(2.0 * f64::from(log_rows) * (self.radius + 1) as f64);
        let proximity = field_error::<F>(numerator);
        Ok(round_error_up(sample + proximity))
    }
}

/// Round up numerator / |F| using Bernoulli's lower bound on (2^31 - 1)^degree.
pub(crate) fn field_error<F: ExtensionField>(numerator: f64) -> f64 {
    let degree = F::DEGREE as i32;
    let field_lower =
        binary64_power_of_two(31 * degree) * (1.0 - f64::from(degree) * binary64_power_of_two(-31));
    round_error_up(numerator / field_lower)
}

/// Interactive degree-d moment-curve registration bound. The complete raw tuple
/// is fixed before a uniform nonzero slope; the response is fixed before the
/// independent column draws. See formal/original-matrix-self-proximity.md.
pub(crate) fn matrix_tuple_bound<F: ExtensionField>(
    width: usize,
    domain: usize,
    degree: usize,
    queries: usize,
) -> Result<(usize, f64), UdrError> {
    let g = CodeGeometry::new(width, domain)?;
    if degree == 0 || degree > u32::MAX as usize || queries == 0 {
        return Err(UdrError::InsufficientPolicy3Security);
    }
    let arity = degree
        .checked_add(2)
        .ok_or(UdrError::InsufficientPolicy3Security)?;
    let radius = (g.distance - 1) / arity;
    let numerator = (degree as u64) * (radius as u64 + 1);
    // numerator/(|F|-1) <= (numerator+1)/|F|; these small integers are exact
    // under the Circle N<=2^30 and authorized degree<=2^32-1 limits.
    let algebraic = field_error::<F>((numerator + 1) as f64);
    let ratio = (domain - radius - 1) as f64 / domain as f64;
    let sampling = UpperPower::of(ratio, queries).as_f64();
    let error = round_error_up(algebraic + sampling);
    require_policy3_security(error)?;
    Ok((radius, error))
}

/// Upper bound on the Ext12 folding and column-query terms for one commitment
/// without an independent proximity certificate. Assumes post-commitment
/// uniform folding challenges and independent uniform queries with replacement.
/// The caller must budget all commitments and any additional reductions.
pub fn compute_policy3_udr_pcs_error(
    c_cols: usize,
    n_domain: usize,
    log_total_rows: u32,
    q_open: usize,
) -> Result<f64, UdrError> {
    level_error::<Ext12M31>(c_cols, n_domain, log_total_rows, q_open)
}

pub(crate) fn level_error<F: ExtensionField>(
    c_cols: usize,
    n_domain: usize,
    log_rows: u32,
    queries: usize,
) -> Result<f64, UdrError> {
    CodeGeometry::new(c_cols, n_domain)?.level_error::<F>(log_rows, queries)
}

/// Positive normalized significand and a separate exponent. Comparing even
/// very small powers against 2^-target never relies on binary64 underflow.
#[derive(Clone, Copy)]
struct UpperPower {
    mantissa: f64,
    exponent: i128,
}

impl UpperPower {
    fn of(ratio: f64, mut power: usize) -> Self {
        // The sampling ratio is an exactly representable normal dyadic in (0,1).
        let exponent = ((ratio.to_bits() >> 52) as i32) - 1023;
        let mut factor = Self {
            mantissa: ratio / binary64_power_of_two(exponent),
            exponent: i128::from(exponent),
        };
        let mut result = Self {
            mantissa: 1.0,
            exponent: 0,
        };
        while power != 0 {
            if power & 1 == 1 {
                result = result.multiply(factor);
            }
            power >>= 1;
            factor = factor.multiply(factor);
        }
        result
    }

    fn multiply(self, other: Self) -> Self {
        let mut mantissa = self.mantissa * other.mantissa;
        if self.mantissa != 1.0 && other.mantissa != 1.0 {
            mantissa = round_error_up(mantissa);
        }
        let mut exponent = self.exponent + other.exponent;
        while mantissa >= 2.0 {
            mantissa *= 0.5;
            exponent += 1;
        }
        Self { mantissa, exponent }
    }

    fn as_f64(self) -> f64 {
        if self.exponent < -1074 {
            return f64::from_bits(1);
        }
        let scaled = self.mantissa * binary64_power_of_two(self.exponent as i32);
        if self.exponent < -1022 && self.mantissa != 1.0 {
            round_error_up(scaled)
        } else {
            scaled
        }
    }

    fn meets_target(self, target_bits: u32) -> bool {
        let target_exp = -i128::from(target_bits);
        self.exponent < target_exp || (self.exponent == target_exp && self.mantissa == 1.0)
    }
}

/// Find the first count whose conservatively rounded power meets the target.
/// Bisection only depends on the bit length of the resulting query count.
fn sufficient_queries(ratio: f64, target_bits: u32) -> Result<usize, UdrError> {
    let meets_target = |q| UpperPower::of(ratio, q).meets_target(target_bits);
    let mut high = 1usize;
    while !meets_target(high) {
        if high == usize::MAX {
            return Err(UdrError::InsufficientPcsTargetBits { target_bits });
        }
        high = high.saturating_mul(2);
    }
    let mut low = high / 2;
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if meets_target(mid) {
            high = mid;
        } else {
            low = mid;
        }
    }
    Ok(high)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_matrix_total_includes_algebraic_and_sampling_terms() {
        fn cutoff<F: ExtensionField>(width: usize, n: usize, degree: usize, first: usize) {
            assert!(matrix_tuple_bound::<F>(width, n, degree, first - 1).is_err());
            assert!(matrix_tuple_bound::<F>(width, n, degree, first).is_ok());
        }
        // Independently computed with exact rationals in original_matrix_moment.py.
        cutoff::<Ext12M31>(2048, 4096, 2, 1871);
        cutoff::<oboro_core::Ext16M31>(2048, 4096, 2, 1869);
        cutoff::<oboro_core::Ext16M31>(4096, 16384, 8, 3201);
        assert!(matrix_tuple_bound::<Ext12M31>(4096, 16384, 8, 8192).is_err());
    }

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
        // For C=2, N=4 and e=0 the far-word term is (3/4)^6.
        let sample = 729.0 / 4096.0;
        let bound = compute_policy3_udr_pcs_error(2, 4, 1, 6).unwrap();
        assert!(bound > sample && bound <= sample + 1e-14);
        // With this many queries only the positive proximity term survives
        // at binary64 precision. Casting to i32 would turn q into a negative power.
        let many = i32::MAX as usize + 1;
        let bound = compute_policy3_udr_pcs_error(2, 4, 1, many).unwrap();
        assert!(bound > binary64_power_of_two(-371) && bound < binary64_power_of_two(-370));
    }

    #[test]
    fn sampling_bounds_cover_dyadic_cutoffs_and_extreme_exponents() {
        // With only two coefficients, four points give near-word agreement exactly 1/2.
        for bits in [360, 1074, 1075, 65_536] {
            let plan =
                PcsQuerySchedule::compute(PcsSoundnessRegime::UnconditionalPolicy3Udr, 2, 4, bits)
                    .unwrap();
            assert_eq!(plan.q_open, bits as usize);
        }
        let mut previous = 1.0;
        for q in [1, 2, 10, 100, 1000, 2500, 5000, usize::MAX] {
            let actual = compute_policy3_udr_pcs_error(2, 4, 0, q).unwrap();
            assert!(actual > 0.0 && actual <= previous);
            previous = actual;
        }
        assert_eq!(previous, f64::from_bits(1));
        assert!(PcsQuerySchedule::certified_model_m18(u32::MAX).is_err());
        assert!(
            PcsQuerySchedule::compute(PcsSoundnessRegime::UnconditionalPolicy3Udr, 2, 5, 360)
                .is_err()
        );
        assert!(matches!(
            PcsQuerySchedule::compute(PcsSoundnessRegime::UnconditionalPolicy3Udr, 2, 4, 353),
            Err(UdrError::InsufficientPcsTargetBits { target_bits: 353 })
        ));
    }

    #[test]
    fn policy3_udr_matches_exact_spec_schedules_and_rejects_johnson() {
        let m18_b1 = PcsQuerySchedule::certified_model_m18(1).unwrap();
        assert_eq!((m18_b1.q_cert, m18_b1.q_open), (1369, 616));

        let m18_b2 = PcsQuerySchedule::certified_model_m18(2).unwrap();
        assert_eq!((m18_b2.q_cert, m18_b2.q_open), (868, 360));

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
