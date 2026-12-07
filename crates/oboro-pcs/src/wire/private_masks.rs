//! Shared Q49 draws for the unrotated V2 co-committed witness-mask layout.
use super::{private_roots::replay_private_lookup_roots_v2, PrivateLookupPlanV2, VerifyError};
use oboro_core::{
    wire::PrivateInferenceInputV2, ExtensionField, Transcript512, WireCursor, WireLimits,
};

/// Verifier replay after both Section 3 mask root tables and the Q49 draws.
/// It owns the original linear transcript. Public consumers can read the lookup
/// coefficients and inspect progress without arming a PCS query from this state.
pub struct PrivateWitnessMaskReplayV2<'a, F> {
    transcript: Transcript512,
    lookup: [F; 3],
    witness_roots: Vec<[u8; 64]>,
    /// The rest of Section 3, beginning with the count of masked virtual claims.
    iop_tail: WireCursor<'a>,
    following_sections: WireCursor<'a>,
}

impl<'a, F: ExtensionField> PrivateWitnessMaskReplayV2<'a, F> {
    pub(super) fn single_witness_root(&self) -> Result<[u8; 64], VerifyError> {
        match self.witness_roots.as_slice() {
            [root] => Ok(*root),
            _ => Err(VerifyError::InvalidPolicy {
                reason: "expected one Phase 1 witness root",
            }),
        }
    }

    pub(super) fn into_iop_parts(self) -> (Transcript512, WireCursor<'a>, WireCursor<'a>) {
        (self.transcript, self.iop_tail, self.following_sections)
    }

    /// Q49 lookup coefficients in protocol order (beta, alpha, gamma).
    pub fn lookup_challenges(&self) -> [F; 3] {
        self.lookup
    }

    /// The transcript and the remaining unverified IOP/section bytes are
    /// read-only here. No typed private PCS level transition has occurred.
    pub fn transcript(&self) -> &Transcript512 {
        &self.transcript
    }

    /// Remaining byte counts within Section 3 and after its envelope.
    pub fn remaining_bytes(&self) -> (usize, usize) {
        (
            self.iop_tail.remaining(),
            self.following_sections.remaining(),
        )
    }
}

/// Read the original Sections 0–2 and the two counted Section 3 root tables.
/// In this specific compiled layout, each request's Stele-U, PSC and OOD rows
/// live in its ordered Phase 1 witness tree. The verifier must select this
/// entry point only for a relation with that physical packing. Membership,
/// independent mask generation, virtual claims and the later IOP remain open.
pub fn replay_private_witness_mask_prefix_v2<'a, F: ExtensionField>(
    expected: &PrivateInferenceInputV2,
    plan: &PrivateLookupPlanV2,
    proof: &'a [u8],
    limits: &WireLimits,
) -> Result<PrivateWitnessMaskReplayV2<'a, F>, VerifyError> {
    let (mut transcript, roots, mut following_sections) =
        replay_private_lookup_roots_v2(expected, plan, proof, limits)?;
    transcript.require_field::<F>()?;
    let (_, mut iop) = following_sections.read_section(3)?;
    for role in [b"stele_u_witness_root".as_slice(), b"psc_witness_root"] {
        let count = iop.read_count_bounded(roots.wit_roots.len(), 64)?;
        if count != roots.wit_roots.len() {
            return Err(VerifyError::InvalidPolicy {
                reason: "expected one co-committed mask root per request",
            });
        }
        for witness_root in &roots.wit_roots {
            if iop.read_digest512()? != *witness_root {
                return Err(VerifyError::InvalidPolicy {
                    reason: "mask root differs from its ordered Phase 1 witness tree",
                });
            }
            transcript.absorb_digest(role, witness_root)?;
        }
    }
    let lookup = [
        transcript.squeeze_lookup_challenge::<F>(b"v2/q49/beta")?,
        transcript.squeeze_lookup_challenge::<F>(b"v2/q49/alpha")?,
        transcript.squeeze_lookup_challenge::<F>(b"v2/q49/gamma")?,
    ];
    Ok(PrivateWitnessMaskReplayV2 {
        transcript,
        lookup,
        witness_roots: roots.wit_roots,
        iop_tail: iop,
        following_sections,
    })
}
