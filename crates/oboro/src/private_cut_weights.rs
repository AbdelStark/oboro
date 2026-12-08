//! Masked F13 weighted-sumcheck arithmetic for one original source.
//! A successful replay produces outstanding opening obligations. This independent
//! component has no private wire discriminator or accepted inference verdict.
use crate::core::wire::PROTOCOL_VERSION_V2;
use crate::core::{
    ArithmeticProfile, ChallengePhase, ExtensionField, ObroHeader, RegimeFlags, Transcript512,
    WireLimits,
};
use crate::ir::{bdt_gkr::PublicCutWeightPlan, IrError};
use crate::OboroError;

mod openings;
pub use openings::{
    CoupledCutEvidence, CutOpeningAuthorization, CutOpeningCounts, RegisteredCutOpenings,
};

#[cfg(feature = "proving")]
mod prover;
#[cfg(feature = "proving")]
pub use openings::CoupledCutProof;
#[cfg(feature = "proving")]
pub use prover::PrivateCutMasks;

fn mismatch() -> OboroError {
    IrError::F13CutWeightAccountMismatch.into()
}

/// Independently registered source, cut and point at which the preceding
/// relation needs the selected weight functional. The root is an external
/// authorization. This reduction cannot establish its contents on its own.
pub struct CutWeightStatement<'a, 's, F> {
    pub plan: &'a PublicCutWeightPlan<'s>,
    pub source_id: u32,
    pub source_root: [u8; 64],
    pub check_point_msb: &'a [F],
}

/// Ascending powers of each quadratic. Only the blinded aggregate, blinded
/// messages and joint endpoint corrections cross this component's boundary.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MaskedCutMessages<F> {
    pub masked_aggregate: F,
    pub rounds: Vec<[F; 3]>,
    pub masked_weight: F,
    pub mask_correction: F,
}

/// Public coordinates and values still requiring the original model and mask
/// commitments. This type grants no PCS query authorization or proof acceptance.
#[derive(Debug)]
pub struct PendingCutWeightOpenings<F> {
    transcript: Transcript512,
    claims: CutWeightOpeningClaims<F>,
}

/// The endpoint equations use the same registered source and original mask
/// commitment as the start of this transcript.
#[derive(Debug)]
pub struct CutWeightOpeningClaims<F> {
    pub masked_aggregate: F,
    pub check_point_msb: Vec<F>,
    pub schedule_digest: [u8; 64],
    pub source_id: u32,
    pub source_root: [u8; 64],
    pub mask_root: [u8; 64],
    pub source_point_msb: Vec<F>,
    pub kernel: F,
    pub masked_weight: F,
    pub mask_correction: F,
}

impl<F> PendingCutWeightOpenings<F> {
    pub fn claims(&self) -> &CutWeightOpeningClaims<F> {
        &self.claims
    }

    /// The original transcript after binding both masked terminal scalars.
    pub fn transcript(&self) -> &Transcript512 {
        &self.transcript
    }
}

fn encode<F: ExtensionField>(values: &[F]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(F::WIRE_BYTES * values.len());
    for x in values {
        x.write_le_bytes(&mut bytes);
    }
    bytes
}

impl<F: ExtensionField> CutWeightStatement<'_, '_, F> {
    #[cfg(feature = "proving")]
    fn begin(
        &self,
        header: &ObroHeader,
        mask_root: &[u8; 64],
        aggregate: F,
    ) -> Result<(Transcript512, usize, [u8; 64]), OboroError> {
        self.begin_bound(header, mask_root, aggregate, None)
    }

    fn checked_bits(&self, header: &ObroHeader) -> Result<usize, OboroError> {
        let bits = usize::from(self.plan.source_bits(self.source_id)?);
        let raw = header.encode();
        // This stand-alone component binds an empty envelope in its own domain.
        if header.version == PROTOCOL_VERSION_V2 {
            ObroHeader::decode_private_v2_prefix(&raw, &WireLimits::default())?;
        } else {
            ObroHeader::decode_prefix(&raw, true)?;
        }
        if !matches!(
            header.profile,
            ArithmeticProfile::ExactCqis12M31WorldB | ArithmeticProfile::ExactCqis16M31Td
        ) || bits == 0
            || !header.flags.contains(RegimeFlags::ZK_TV0)
            || header.flags.contains(RegimeFlags::B_SYNC)
            || self.check_point_msb.len() != usize::from(self.plan.check_bits())
        {
            return Err(mismatch());
        }
        Ok(bits)
    }

    fn begin_bound(
        &self,
        header: &ObroHeader,
        mask_root: &[u8; 64],
        aggregate: F,
        layout: Option<&[u8; 64]>,
    ) -> Result<(Transcript512, usize, [u8; 64]), OboroError> {
        let bits = self.checked_bits(header)?;
        let mut tr = Transcript512::new(b"oboro:private-f13:weighted-sumcheck-component:v1");
        tr.absorb_wire_header(&header.encode())?;
        tr.require_field::<F>()?;
        if let Some(layout) = layout {
            tr.absorb_digest(b"registered-coupled-openings-v1", layout)?;
        }
        tr.absorb_phase1_root(b"original-source", &self.source_root)?;
        tr.absorb_phase1_root(b"stele-aggregate-endpoint-masks", mask_root)?;
        let schedule_digest = self.plan.schedule_digest();
        tr.absorb_digest(b"registered-cut", &schedule_digest)?;
        tr.absorb_u64(b"source-id", u64::from(self.source_id))?;
        tr.absorb_bytes(b"check-point-msb", &encode(self.check_point_msb))?;
        tr.absorb_bytes(b"masked-aggregate", &encode(&[aggregate]))?;
        Ok((tr, bits, schedule_digest))
    }

    /// The caller obtains the initial masked claim and mask root independently.
    /// Even a sum-preserving false endpoint can only reach pending obligations.
    pub fn replay(
        &self,
        header: &ObroHeader,
        mask_root: &[u8; 64],
        expected_masked_aggregate: F,
        messages: &MaskedCutMessages<F>,
    ) -> Result<PendingCutWeightOpenings<F>, OboroError> {
        self.replay_bound(header, mask_root, expected_masked_aggregate, messages, None)
    }

    fn replay_bound(
        &self,
        header: &ObroHeader,
        mask_root: &[u8; 64],
        expected_masked_aggregate: F,
        messages: &MaskedCutMessages<F>,
        layout: Option<&[u8; 64]>,
    ) -> Result<PendingCutWeightOpenings<F>, OboroError> {
        let (mut transcript, bits, schedule_digest) =
            self.begin_bound(header, mask_root, expected_masked_aggregate, layout)?;
        if messages.masked_aggregate != expected_masked_aggregate || messages.rounds.len() != bits {
            return Err(mismatch());
        }
        let mut claim = expected_masked_aggregate;
        let mut point = Vec::with_capacity(bits);
        for &poly in &messages.rounds {
            point.push(round(&mut transcript, &mut claim, poly)?);
        }
        let kernel = self
            .plan
            .source_kernel(self.source_id, self.check_point_msb, &point)?;
        if claim != kernel * messages.masked_weight + messages.mask_correction {
            return Err(mismatch());
        }
        transcript.absorb_bytes(
            b"masked-terminal",
            &encode(&[messages.masked_weight, messages.mask_correction]),
        )?;
        Ok(PendingCutWeightOpenings {
            transcript,
            claims: CutWeightOpeningClaims {
                masked_aggregate: expected_masked_aggregate,
                check_point_msb: self.check_point_msb.to_vec(),
                schedule_digest,
                source_id: self.source_id,
                source_root: self.source_root,
                mask_root: *mask_root,
                source_point_msb: point,
                kernel,
                masked_weight: messages.masked_weight,
                mask_correction: messages.mask_correction,
            },
        })
    }
}

fn round<F: ExtensionField>(
    tr: &mut Transcript512,
    claim: &mut F,
    poly: [F; 3],
) -> Result<F, OboroError> {
    let [a, b, c] = poly;
    if a + a + b + c != *claim {
        return Err(mismatch());
    }
    tr.absorb_bytes(b"quadratic-ascending", &encode(&poly))?;
    let r = tr.squeeze_ext(ChallengePhase::Sumcheck, b"source-coordinate-msb")?;
    *claim = a + r * (b + r * c);
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::Ext12M31;
    use crate::ir::bdt_gkr::{
        CheckInstanceId, CutPartition, CutWeightMember, PublicSelectorMember,
    };

    // Zero messages satisfy the raw equations for every challenge and have no
    // opening evidence. They isolate pre-challenge domain binding in replay.
    #[test]
    fn source_mask_authorizations_and_registered_map_bind_the_first_draw() {
        let cut = CutPartition {
            instance_id: CheckInstanceId((1 << 48) + 7),
            start: 19,
            end: 21,
            weight_elements_read: 2,
        };
        let member = CutWeightMember {
            source_id: 4,
            geometry: PublicSelectorMember {
                offset: 0,
                local_bits: 1,
                source_bits: 2,
                source_block: 0,
                selector: None,
            },
        };
        let plan = PublicCutWeightPlan::new(cut, &[member]).unwrap();
        let other = PublicCutWeightPlan::new(
            cut,
            &[CutWeightMember {
                geometry: PublicSelectorMember {
                    source_block: 1,
                    ..member.geometry
                },
                ..member
            }],
        )
        .unwrap();
        let header = ObroHeader::new(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::default_zk_cached(),
            0,
        );
        let zero = Ext12M31::ZERO;
        let msg = MaskedCutMessages {
            masked_aggregate: zero,
            rounds: vec![[zero; 3]; 2],
            masked_weight: zero,
            mask_correction: zero,
        };
        let first = |plan, source_root, mask_root, coord| {
            let point = [coord];
            CutWeightStatement {
                plan,
                source_id: 4,
                source_root,
                check_point_msb: &point,
            }
            .replay(&header, &mask_root, zero, &msg)
            .unwrap()
            .claims()
            .source_point_msb[0]
        };
        let draw = first(&plan, [11; 64], [12; 64], zero);
        for changed in [
            first(&plan, [13; 64], [12; 64], zero),
            first(&plan, [11; 64], [14; 64], zero),
            first(&other, [11; 64], [12; 64], zero),
            first(&plan, [11; 64], [12; 64], Ext12M31::ONE),
        ] {
            assert_ne!(draw, changed);
        }
    }
}
