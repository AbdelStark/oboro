//! Linear, non-`Clone` `SHA-512` Fiat-Shamir transcript (`Transcript512`) and
//! `GR-4` World B (`Q_RO = 2^100`, `Q_sess = 2^20`, `C_lift = 8`, `k = 0` Zero-PoW) accounting.

use core::fmt;

use crate::field::{Ext12M31, M31, M31_PRIME};
use crate::sha512::Sha512;

/// RBR state-restoration factor `C_lift = 8` in `GR-4` World B.
pub const WORLD_B_C_LIFT: u64 = 8;

/// Maximum total algebraic numerator `N_max,tot = 520,191` clearing `>= 128`-bit World B
/// security at `Q_RO = 2^100, Q_sess = 2^20` over `12-M31` with `grind_bits == 0`.
pub const WORLD_B_MAX_TOTAL_NUMERATOR: u64 = 520_191;

/// Baseline non-lookup rounds `N_other = 107,048` in `Q49-1r`.
pub const WORLD_B_NON_LOOKUP_ROUNDS: u64 = 107_048;

/// Remaining lookup numerator budget `520,191 - 107,048 = 413,143`.
pub const WORLD_B_LOOKUP_BUDGET: u64 = WORLD_B_MAX_TOTAL_NUMERATOR - WORLD_B_NON_LOOKUP_ROUNDS;

/// Phase tag governing Proof-of-Work (`C4` zero-grind invariant) and causal ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChallengePhase {
    Sumcheck,
    Rlc,
    Sz,
    Mask,
    PcsOpening,
}

/// Errors emitted by `Transcript512` or QROM World B budget verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TranscriptError {
    GrindForbiddenOnAlgebraicRound {
        phase: ChallengePhase,
        grind_bits: u8,
    },
    OpeningBeforePcsRoot,
    DomainNotPowerOfTwo {
        domain_size: usize,
    },
    WorldBBudgetExceeded {
        total_numerator: u64,
        max_allowed: u64,
    },
}

impl fmt::Display for TranscriptError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GrindForbiddenOnAlgebraicRound { phase, grind_bits } => write!(
                f,
                "C4 violation: grind_bits={} forbidden on algebraic phase {:?}",
                grind_bits, phase
            ),
            Self::OpeningBeforePcsRoot => {
                write!(
                    f,
                    "NC-0630 violation: cannot squeeze PCS opening columns before absorbing PCS root"
                )
            }
            Self::DomainNotPowerOfTwo { domain_size } => {
                write!(f, "PCS domain size {} must be a power of two", domain_size)
            }
            Self::WorldBBudgetExceeded {
                total_numerator,
                max_allowed,
            } => write!(
                f,
                "GR-4 World B numerator {} exceeds Zero-PoW cap {} (< 128-bit PQ-QROM)",
                total_numerator, max_allowed
            ),
        }
    }
}

impl std::error::Error for TranscriptError {}

/// Single linear `SHA-512` sponge/chain transcript.
///
/// Deliberately omits `Clone` and `Copy` so transcript branching/rewinding cannot compile.
#[derive(Debug)]
pub struct Transcript512 {
    chain: [u8; 64],
    seq: u64,
    pcs_root_absorbed: bool,
}

impl Transcript512 {
    /// Initializes a domain-separated linear transcript.
    pub fn new(domain_separator: &[u8]) -> Self {
        let mut h = Sha512::new();
        h.update(b"OBORO-TRANSCRIPT512-V1:");
        h.update(&(domain_separator.len() as u64).to_le_bytes());
        h.update(domain_separator);
        Self {
            chain: h.finalize(),
            seq: 0,
            pcs_root_absorbed: false,
        }
    }

    /// Absorbs arbitrary labeled bytes into the linear chain.
    pub fn absorb_bytes(&mut self, label: &[u8], payload: &[u8]) {
        let mut h = Sha512::new();
        h.update(&[0x01]);
        h.update(&self.chain);
        h.update(&self.seq.to_le_bytes());
        h.update(&(label.len() as u64).to_le_bytes());
        h.update(label);
        h.update(&(payload.len() as u64).to_le_bytes());
        h.update(payload);
        self.chain = h.finalize();
        self.seq = self.seq.saturating_add(1);
    }

    pub fn absorb_u64(&mut self, label: &[u8], value: u64) {
        self.absorb_bytes(label, &value.to_le_bytes());
    }

    pub fn absorb_m31(&mut self, label: &[u8], value: M31) {
        self.absorb_bytes(label, &value.value().to_le_bytes());
    }

    pub fn absorb_ext12(&mut self, label: &[u8], value: Ext12M31) {
        self.absorb_bytes(label, &value.to_le_bytes());
    }

    /// Absorbs a 64-byte `SHA-512` Merkle root; unlocks `PcsOpening` column squeezing (`NC-0630`).
    pub fn absorb_pcs_root(&mut self, label: &[u8], root: &[u8; 64]) {
        self.absorb_bytes(label, root);
        self.pcs_root_absorbed = true;
    }

    /// Absorbs a non-PCS digest (public IO digest, static table digest).
    pub fn absorb_digest(&mut self, label: &[u8], digest: &[u8; 64]) {
        self.absorb_bytes(label, digest);
    }

    fn squeeze_block(&mut self, label: &[u8], counter: u64) -> [u8; 64] {
        let mut h = Sha512::new();
        h.update(&[0x02]);
        h.update(&self.chain);
        h.update(&self.seq.to_le_bytes());
        h.update(&(label.len() as u64).to_le_bytes());
        h.update(label);
        h.update(&counter.to_le_bytes());
        let out = h.finalize();
        if counter == 0 {
            let mut next = Sha512::new();
            next.update(&[0x03]);
            next.update(&self.chain);
            next.update(&out);
            self.chain = next.finalize();
            self.seq = self.seq.saturating_add(1);
        }
        out
    }

    /// Enforces `accounting.rs C4`: `grind_bits == 0` on `{Sumcheck, Rlc, Sz, Mask}` and
    /// `NC-0630` on `PcsOpening`.
    pub fn validate_phase(
        &self,
        phase: ChallengePhase,
        grind_bits: u8,
    ) -> Result<(), TranscriptError> {
        match phase {
            ChallengePhase::Sumcheck
            | ChallengePhase::Rlc
            | ChallengePhase::Sz
            | ChallengePhase::Mask => {
                if grind_bits != 0 {
                    return Err(TranscriptError::GrindForbiddenOnAlgebraicRound {
                        phase,
                        grind_bits,
                    });
                }
            }
            ChallengePhase::PcsOpening => {
                if !self.pcs_root_absorbed {
                    return Err(TranscriptError::OpeningBeforePcsRoot);
                }
            }
        }
        Ok(())
    }

    /// Squeezes an unbiased `M31` element via rejection sampling on 31-bit words (`0..p`).
    pub fn squeeze_m31(&mut self, label: &[u8]) -> M31 {
        let mut counter = 0u64;
        loop {
            let block = self.squeeze_block(label, counter);
            for chunk in block.chunks_exact(4) {
                let mut raw = [0u8; 4];
                raw.copy_from_slice(chunk);
                let cand = u32::from_le_bytes(raw) & M31_PRIME;
                if cand < M31_PRIME {
                    return M31::new(cand);
                }
            }
            counter += 1;
        }
    }

    /// Squeezes a full `12-M31` challenge with Zero-PoW (`grind_bits == 0`) enforcement.
    pub fn squeeze_ext12(
        &mut self,
        phase: ChallengePhase,
        label: &[u8],
    ) -> Result<Ext12M31, TranscriptError> {
        self.squeeze_ext12_with_grind(phase, label, 0)
    }

    pub fn squeeze_ext12_with_grind(
        &mut self,
        phase: ChallengePhase,
        label: &[u8],
        grind_bits: u8,
    ) -> Result<Ext12M31, TranscriptError> {
        self.validate_phase(phase, grind_bits)?;
        let mut limbs = [M31::ZERO; 12];
        for (i, slot) in limbs.iter_mut().enumerate() {
            let mut sub = Vec::with_capacity(label.len() + 2);
            sub.extend_from_slice(label);
            sub.push(b':');
            sub.push(i as u8);
            *slot = self.squeeze_m31(&sub);
        }
        Ok(Ext12M31::from_m31_limbs(limbs))
    }

    /// Squeezes `count` deterministic PCS column indices in `[0, domain_size)` strictly after
    /// absorbing `PcsLevelRoot` (`NC-0630`).
    pub fn squeeze_query_indices(
        &mut self,
        label: &[u8],
        domain_size: usize,
        count: usize,
    ) -> Result<Vec<usize>, TranscriptError> {
        self.validate_phase(ChallengePhase::PcsOpening, 0)?;
        if !domain_size.is_power_of_two() {
            return Err(TranscriptError::DomainNotPowerOfTwo { domain_size });
        }
        let mask = domain_size - 1;
        let mut out = Vec::with_capacity(count);
        let mut counter = 0u64;
        while out.len() < count {
            let block = self.squeeze_block(label, counter);
            for chunk in block.chunks_exact(8) {
                if out.len() == count {
                    break;
                }
                let mut raw = [0u8; 8];
                raw.copy_from_slice(chunk);
                let idx = (u64::from_le_bytes(raw) as usize) & mask;
                out.push(idx);
            }
            counter += 1;
        }
        Ok(out)
    }

    pub const fn sequence(&self) -> u64 {
        self.seq
    }
}

/// Exact `GR-4` World B multi-session PQ-QROM security accounting (`Q49-1r` Zero-PoW `k = 0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QromWorldBBudget {
    pub total_numerator: u64,
    pub security_bits: f64,
}

impl QromWorldBBudget {
    /// Evaluates exact World B RBR soundness with caller-supplied `eps_pcs`:
    /// `eps = C_lift * Q_sess * (2 Q_RO + 1)^2 * (N_tot / p^12 + eps_pcs)`,
    /// where `Q_RO = 2^100`, `Q_sess = 2^20`, `C_lift = 8`, `p = 2^31 - 1`.
    pub fn evaluate_zero_pow_with_pcs(
        total_numerator: u64,
        eps_pcs: f64,
    ) -> Result<Self, TranscriptError> {
        if total_numerator > WORLD_B_MAX_TOTAL_NUMERATOR {
            return Err(TranscriptError::WorldBBudgetExceeded {
                total_numerator,
                max_allowed: WORLD_B_MAX_TOTAL_NUMERATOR,
            });
        }
        let p12 = (f64::from(M31_PRIME)).powi(12);
        let lift = 2.0_f64.powi(225); // 8 * 2^20 * 2^202
        let eps = lift * ((total_numerator as f64) / p12 + eps_pcs);
        let security_bits = -eps.log2();
        Ok(Self {
            total_numerator,
            security_bits,
        })
    }

    /// Evaluates exact World B RBR soundness at canonical `eps_PCS = 2^-360`,
    /// yielding the exact Zero-PoW integer cap `N_max,tot = 520,191` (`128.00b`).
    pub fn evaluate_zero_pow(total_numerator: u64) -> Result<Self, TranscriptError> {
        Self::evaluate_zero_pow_with_pcs(total_numerator, 2.0_f64.powi(-360))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c4_rejects_grinding_and_nc0630_rejects_premature_opening() {
        let mut tr = Transcript512::new(b"test");
        assert!(matches!(
            tr.squeeze_ext12_with_grind(ChallengePhase::Rlc, b"beta", 20),
            Err(TranscriptError::GrindForbiddenOnAlgebraicRound { .. })
        ));
        assert!(matches!(
            tr.squeeze_query_indices(b"q0", 524_288, 616),
            Err(TranscriptError::OpeningBeforePcsRoot)
        ));

        tr.absorb_pcs_root(b"root", &[0xAA; 64]);
        let queries = tr.squeeze_query_indices(b"q0", 524_288, 616).unwrap();
        assert_eq!(queries.len(), 616);
    }

    #[test]
    fn q49_1r_world_b_zero_pow_margins() {
        // Base Q49-1r s=7: 264,742 -> 128.96b; B-Sync B=64 2-inst: 436,258 -> >= 128.24b.
        let base = QromWorldBBudget::evaluate_zero_pow(264_742).unwrap();
        assert!(base.security_bits > 128.95 && base.security_bits < 128.98);

        let bsync = QromWorldBBudget::evaluate_zero_pow(436_258).unwrap();
        assert!(bsync.security_bits > 128.20);

        let cap = QromWorldBBudget::evaluate_zero_pow(WORLD_B_MAX_TOTAL_NUMERATOR).unwrap();
        assert!(cap.security_bits >= 128.0);

        assert!(QromWorldBBudget::evaluate_zero_pow(WORLD_B_MAX_TOTAL_NUMERATOR + 1).is_err());
    }
}
