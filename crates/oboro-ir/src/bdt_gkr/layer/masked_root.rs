//! Masked arithmetic for the first, zero-variable fraction-tree layer.
//!
//! The registered caller supplies the blinded parent and role bindings. An
//! arithmetic pass leaves three prescribed openings pending. In particular,
//! arbitrary masked child values satisfying this equation do not authenticate
//! either child of the requested virtual tree.
use super::{combine, invalid, mix, scalars, FractionRoot, IrError, PublicFractionSide};
use crate::bdt_gkr::{PublicRangeCheck, BDT_GKR_K_SKIP, BDT_GKR_MAX_PART_SIZE};
use oboro_core::{ArithmeticProfile, ChallengePhase, ExtensionField, RegimeFlags, Transcript512};

/// Caller-authorized identity of one nontrivial virtual tree. The child source
/// must prescribe both ordered children of this root. The mask binding covers
/// the parent's two original blinds, four child pads and two correction pads.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FractionRootBinding {
    pub epoch: u64,
    pub partition: PublicRangeCheck,
    pub side: PublicFractionSide,
    pub ordered_source: [u8; 64],
    pub mask_source: [u8; 64],
}

pub struct MaskedParent<F> {
    transcript: Transcript512,
    binding: FractionRootBinding,
    parent: FractionRoot<F>,
    eta: F,
}

/// Public response after both corrections and the nonzero slope.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MaskedRootResponse<F> {
    pub left: FractionRoot<F>,
    pub right: FractionRoot<F>,
    /// -(t_N + eta t_D) + g P + g² Q under the original mask binding.
    pub parent_mask: F,
}

pub struct MaskedRootChallenge<F> {
    parent: MaskedParent<F>,
    corrections: [F; 2],
    slope: F,
}

/// Arithmetic checked. The verifier still needs source- and mask-authenticated
/// linear openings for both ordered masked children and the parent mask. The
/// next masked claim is their linear interpolation; its single coordinate is
/// the only bit of the immediate two-child table, splitting the original
/// grouped frontier into its low- and high-address halves.
pub struct PendingRootOpenings<F> {
    transcript: Transcript512,
    claims: RootOpeningClaims<F>,
}

/// Read-only projection of the obligations following a valid arithmetic response.
pub struct RootOpeningClaims<F> {
    pub binding: FractionRootBinding,
    pub blinded_parent: FractionRoot<F>,
    pub corrections: [F; 2],
    pub eta: F,
    pub slope: F,
    pub response: MaskedRootResponse<F>,
    pub next_coordinate: F,
    pub next_masked_claim: FractionRoot<F>,
}

impl<F> PendingRootOpenings<F> {
    /// Consume this arithmetic state to continue its authenticated-opening transcript.
    pub fn into_parts(self) -> (RootOpeningClaims<F>, Transcript512) {
        (self.claims, self.transcript)
    }

    pub fn claims(&self) -> &RootOpeningClaims<F> {
        &self.claims
    }
    pub fn transcript(&self) -> &Transcript512 {
        &self.transcript
    }
}

impl FractionRootBinding {
    /// Bind the independently prescribed original roles while phase-one roots
    /// are still open. This isolated component starts before the first parent
    /// batch and does not issue lookup, source or mask authority.
    pub fn bind<F: ExtensionField>(
        self,
        mut transcript: Transcript512,
        expected_blinded_parent: FractionRoot<F>,
    ) -> Result<MaskedParent<F>, IrError> {
        if !matches!(
            transcript.arithmetic_profile(),
            Some(ArithmeticProfile::ExactCqis12M31WorldB | ArithmeticProfile::ExactCqis16M31Td)
        ) || !transcript.regime_flags().is_some_and(|flags| {
            flags.contains(RegimeFlags::ZK_TV0) && !flags.contains(RegimeFlags::B_SYNC)
        }) {
            return Err(invalid("expected a single private CQIS fraction root"));
        }
        let plan = self.partition;
        let entries = match self.side {
            PublicFractionSide::Queries => plan.positions,
            PublicFractionSide::Multiplicities => plan.table_len,
        };
        if !(1..=BDT_GKR_MAX_PART_SIZE).contains(&plan.positions)
            || !(1..=BDT_GKR_MAX_PART_SIZE).contains(&plan.table_len)
            || plan.start.checked_add(plan.positions as u64).is_none()
            || entries <= 1 << BDT_GKR_K_SKIP
        {
            return Err(invalid(
                "fraction partition has no registered virtual root gate",
            ));
        }
        transcript.require_field::<F>()?;
        transcript.absorb_phase1_root(
            b"masked-fraction-root-ordered-source-v1",
            &self.ordered_source,
        )?;
        transcript.absorb_phase1_root(b"masked-fraction-root-mask-source-v1", &self.mask_source)?;
        transcript.absorb_u64(b"masked-fraction-root-epoch", self.epoch)?;
        transcript.absorb_u64(b"masked-fraction-root-check", plan.id.0)?;
        transcript.absorb_u64(b"masked-fraction-root-start", plan.start)?;
        transcript.absorb_u64(b"masked-fraction-root-positions", plan.positions as u64)?;
        transcript.absorb_u64(b"masked-fraction-root-table-length", plan.table_len as u64)?;
        transcript.absorb_bytes(
            b"masked-fraction-root-role",
            match self.side {
                PublicFractionSide::Queries => b"query",
                PublicFractionSide::Multiplicities => b"table",
            },
        )?;
        transcript.begin_typed_claim_batch::<F>(2)?;
        transcript
            .absorb_virtual_claim(b"masked-fraction-root-N", expected_blinded_parent.numerator)?;
        transcript.absorb_virtual_claim(
            b"masked-fraction-root-D",
            expected_blinded_parent.denominator,
        )?;
        let eta = transcript.squeeze_batch_rlc_challenge(b"masked-fraction-root-eta")?;
        Ok(MaskedParent {
            transcript,
            binding: self,
            parent: expected_blinded_parent,
            eta,
        })
    }
}

impl<F: ExtensionField> MaskedParent<F> {
    /// First-layer numerator/denominator challenge, after both parent blinds.
    pub fn eta(&self) -> F {
        self.eta
    }

    /// The two corrections enter as distinct field words before any slope.
    pub fn bind_corrections(
        mut self,
        corrections: [F; 2],
    ) -> Result<MaskedRootChallenge<F>, IrError> {
        self.transcript.absorb_bytes(
            b"masked-fraction-root-corrections-linear-quadratic",
            &scalars(corrections),
        )?;
        let slope = self
            .transcript
            .squeeze_nonzero_ext(ChallengePhase::Mask, b"masked-fraction-root-nonzero-slope")?;
        Ok(MaskedRootChallenge {
            parent: self,
            corrections,
            slope,
        })
    }
}

impl<F: ExtensionField> MaskedRootChallenge<F> {
    pub fn slope(&self) -> F {
        self.slope
    }

    /// Check the exact fraction numerator cross terms and denominator product.
    /// This transition cannot complete the three original opening obligations.
    pub fn check(
        mut self,
        response: MaskedRootResponse<F>,
    ) -> Result<PendingRootOpenings<F>, IrError> {
        let eta = self.parent.eta;
        let g = self.slope;
        let [d1, d2] = self.corrections;
        if combine(response.left.join(response.right), eta)
            != combine(self.parent.parent, eta) + response.parent_mask + g * (d1 + g * d2)
        {
            return Err(invalid("masked fraction root product mismatch"));
        }
        self.parent.transcript.absorb_bytes(
            b"masked-fraction-root-children-and-parent-mask",
            &scalars([
                response.left.numerator,
                response.left.denominator,
                response.right.numerator,
                response.right.denominator,
                response.parent_mask,
            ]),
        )?;
        let next_coordinate = self
            .parent
            .transcript
            .squeeze_ext(ChallengePhase::Rlc, b"masked-fraction-root-next-branch")?;
        Ok(PendingRootOpenings {
            claims: RootOpeningClaims {
                binding: self.parent.binding,
                blinded_parent: self.parent.parent,
                corrections: self.corrections,
                eta,
                slope: g,
                response,
                next_coordinate,
                next_masked_claim: mix(response.left, response.right, next_coordinate),
            },
            transcript: self.parent.transcript,
        })
    }
}
