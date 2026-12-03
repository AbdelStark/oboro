//! Lockstep transcript schedule for the public B-Sync arithmetic reference.

use super::{check_digit_count, IrError};
use core::fmt;
use oboro_core::{ChallengePhase, Ext12M31, RegimeFlags, Transcript512, TranscriptError};

pub(super) fn check_bsync_header(tr: &Transcript512, batches: usize) -> Result<(), IrError> {
    tr.require_field::<Ext12M31>()?;
    if !tr
        .regime_flags()
        .is_some_and(|f| f.contains(RegimeFlags::B_SYNC))
    {
        return Err(IrError::InvalidBatchGeometry {
            reason: "bound header must select B-Sync",
        });
    }
    if !(2..=64).contains(&batches) {
        return Err(IrError::InvalidBatchGeometry {
            reason: "B-Sync needs 2..=64 requests",
        });
    }
    Ok(())
}

pub(super) fn draw_batch_challenges(
    tr: &mut Transcript512,
    log_batch: usize,
) -> Result<(Vec<Ext12M31>, Ext12M31), IrError> {
    let mut r_b = Vec::with_capacity(log_batch);
    r_b.push(tr.squeeze_batch_rlc_challenge(&[b'r', b'b', 0])?);
    for bit in 1..log_batch {
        r_b.push(tr.squeeze_ext12(ChallengePhase::Rlc, &[b'r', b'b', bit as u8])?);
    }
    Ok((r_b, tr.squeeze_ext12(ChallengePhase::Rlc, b"bsync_beta")?))
}

/// Binds all ordered request roots, draws a single shared output point, then accepts
/// PSC-blinded digit claims at that point. The caller supplies the public geometry
/// and independently blinded claims for each real request. This coordinator enforces
/// transcript order; proving the origin of the claims requires the enclosing relation.
pub struct BSyncClaimBatch<'a> {
    transcript: &'a mut Transcript512,
    batches: usize,
    groups: usize,
    r_t: Vec<Ext12M31>,
    r_j: Vec<Ext12M31>,
    accepted: usize,
    finished: bool,
}

impl fmt::Debug for BSyncClaimBatch<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BSyncClaimBatch")
            .field("batches", &self.batches)
            .field("groups", &self.groups)
            .field("accepted", &self.accepted)
            .field("finished", &self.finished)
            .finish_non_exhaustive()
    }
}

impl<'a> BSyncClaimBatch<'a> {
    /// Roots are in real request-slot order. Supply the expected B, G and table widths
    /// from the caller's public relation. B=1 uses the ordinary single-request transcript.
    pub fn bind_roots(
        transcript: &'a mut Transcript512,
        expected_batches: usize,
        groups: usize,
        log_t: u8,
        log_j: u8,
        roots: &[[u8; 64]],
    ) -> Result<Self, IrError> {
        check_bsync_header(transcript, expected_batches)?;
        Self::start(transcript, expected_batches, groups, log_t, log_j, roots)
    }

    pub(super) fn bind_single_public_root(
        transcript: &'a mut Transcript512,
        groups: usize,
        log_t: u8,
        log_j: u8,
        root: &[u8; 64],
    ) -> Result<Self, IrError> {
        transcript.require_field::<Ext12M31>()?;
        if transcript
            .regime_flags()
            .is_some_and(|f| f.contains(RegimeFlags::B_SYNC))
        {
            return Err(IrError::InvalidBatchGeometry {
                reason: "a single request must clear B-Sync",
            });
        }
        Self::start(
            transcript,
            1,
            groups,
            log_t,
            log_j,
            core::slice::from_ref(root),
        )
    }

    fn start(
        transcript: &'a mut Transcript512,
        expected_batches: usize,
        groups: usize,
        log_t: u8,
        log_j: u8,
        roots: &[[u8; 64]],
    ) -> Result<Self, IrError> {
        check_digit_count(groups)?;
        // The Section 0 token cap is 2^20. The joint output table is indexed by (t,j)
        // and the reference multilinear table geometry supports up to 30 variables.
        if log_t > 20 || u16::from(log_t) + u16::from(log_j) > 30 {
            return Err(IrError::InvalidBatchGeometry {
                reason: "B-Sync output point exceeds reference table dimensions",
            });
        }
        if roots.len() < expected_batches {
            return Err(IrError::PreAbsorbChallengeOrderingViolation {
                absorbed_batches: roots.len(),
                expected_batches,
            });
        }
        if roots.len() != expected_batches {
            return Err(IrError::InvalidBatchGeometry {
                reason: "extra B-Sync request roots",
            });
        }
        for root in roots {
            transcript.absorb_phase1_root(b"bsync_wit_root", root)?;
        }
        transcript.absorb_bytes(
            b"bsync_reference_geometry_v1",
            &[expected_batches as u8, groups as u8, log_t, log_j],
        )?;
        let mut draw_axis = |axis, width: u8| -> Result<Vec<_>, TranscriptError> {
            (0..width)
                .map(|bit| transcript.squeeze_ext12(ChallengePhase::Sumcheck, &[b'r', axis, bit]))
                .collect()
        };
        let r_t = draw_axis(b't', log_t)?;
        let r_j = draw_axis(b'j', log_j)?;
        transcript.begin_typed_claim_batch::<Ext12M31>(expected_batches * groups)?;
        Ok(Self {
            transcript,
            batches: expected_batches,
            groups,
            r_t,
            r_j,
            accepted: 0,
            finished: false,
        })
    }

    /// The same (r_t, r_j) applies to every real request and every digit group.
    pub fn shared_point(&self) -> (&[Ext12M31], &[Ext12M31]) {
        (&self.r_t, &self.r_j)
    }

    /// Absorbs one real request's complete row in increasing digit-group order.
    pub fn absorb_blinded_claims(
        &mut self,
        slot: usize,
        claims: &[Ext12M31],
    ) -> Result<(), IrError> {
        if slot != self.accepted || slot >= self.batches {
            return Err(IrError::InvalidBatchGeometry {
                reason: "unexpected B-Sync claim slot",
            });
        }
        if claims.len() != self.groups {
            return Err(IrError::InvalidBatchGeometry {
                reason: "B-Sync claim width differs from bound digit count",
            });
        }
        for (g, &claim) in claims.iter().enumerate() {
            if self.batches == 1 {
                let mut label = *b"digit_claim:\0";
                label[b"digit_claim:".len()] = g as u8;
                self.transcript.absorb_virtual_claim(&label, claim)?;
            } else {
                self.transcript
                    .absorb_virtual_claim(b"bsync_claim", claim)?;
            }
        }
        self.accepted += 1;
        Ok(())
    }

    /// Draws ceil(log2(B)) batch coordinates, then beta, exactly once. For non-dyadic B
    /// the arithmetic fold extends real slots with zero contributions. No roots or claims
    /// are supplied for padding. An incomplete batch can accept its remaining claim rows.
    pub fn squeeze_rb_and_beta(&mut self) -> Result<(Vec<Ext12M31>, Ext12M31), IrError> {
        if self.accepted != self.batches {
            return Err(IrError::PreAbsorbChallengeOrderingViolation {
                absorbed_batches: self.accepted,
                expected_batches: self.batches,
            });
        }
        if self.finished {
            return Err(IrError::InvalidBatchGeometry {
                reason: "B-Sync batch challenges already drawn",
            });
        }
        let challenges = if self.batches == 1 {
            (
                Vec::new(),
                self.transcript
                    .squeeze_batch_rlc_challenge(b"digit_rlc_beta")?,
            )
        } else {
            draw_batch_challenges(
                self.transcript,
                self.batches.next_power_of_two().ilog2() as usize,
            )?
        };
        self.finished = true;
        Ok(challenges)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::{ArithmeticProfile, ObroHeader};

    fn sync_flags() -> RegimeFlags {
        RegimeFlags::from_bits_checked(RegimeFlags::ZK_TV0 | RegimeFlags::B_SYNC).unwrap()
    }

    fn transcript(profile: ArithmeticProfile, flags: RegimeFlags) -> Transcript512 {
        let mut tr = Transcript512::new(b"bsync-reference-test");
        tr.absorb_wire_header(&ObroHeader::new(profile, flags, 0).encode())
            .unwrap();
        tr
    }

    #[test]
    fn preflight_preserves_header_and_shape_errors_allow_retry() {
        let profile = ArithmeticProfile::ExactCqis12M31WorldB;
        let mut tr = transcript(profile, sync_flags());
        let roots = [[9; 64]; 3];
        let seq = tr.sequence();
        for (b, g, t, j, roots_len) in [
            (1, 2, 0, 0, 1),
            (65, 2, 0, 0, 3),
            (3, 1, 0, 0, 3),
            (3, 3, 0, 0, 3),
            (3, 2, 21, 0, 3),
            (3, 2, 0, 31, 3),
            (3, 2, 20, 11, 3),
            (3, 2, u8::MAX, u8::MAX, 3),
            (2, 4, 0, 0, 3),
        ] {
            assert!(matches!(
                BSyncClaimBatch::bind_roots(&mut tr, b, g, t, j, &roots[..roots_len]),
                Err(IrError::InvalidBatchGeometry { .. })
            ));
            assert_eq!(tr.sequence(), seq);
        }
        assert!(matches!(
            BSyncClaimBatch::bind_roots(&mut tr, 3, 2, 0, 0, &roots[..2]),
            Err(IrError::PreAbsorbChallengeOrderingViolation {
                absorbed_batches: 2,
                expected_batches: 3
            })
        ));
        assert_eq!(tr.sequence(), seq);
        let batch = BSyncClaimBatch::bind_roots(&mut tr, 3, 2, 20, 10, &roots).unwrap();
        let (r_t, r_j) = batch.shared_point();
        assert_eq!((r_t.len(), r_j.len()), (20, 10));

        let mut plain = transcript(profile, RegimeFlags::default_zk_cached());
        assert!(matches!(
            BSyncClaimBatch::bind_roots(&mut plain, 3, 2, 0, 0, &roots),
            Err(IrError::InvalidBatchGeometry { .. })
        ));
        assert_eq!(plain.sequence(), seq);
        let mut td = transcript(ArithmeticProfile::ExactCqis16M31Td, sync_flags());
        assert!(matches!(
            BSyncClaimBatch::bind_roots(&mut td, 3, 2, 0, 0, &roots),
            Err(IrError::Transcript(
                TranscriptError::ChallengeFieldMismatch { .. }
            ))
        ));
        assert!(matches!(
            super::super::BSyncBatchTranscript::new(&mut td, 3),
            Err(IrError::Transcript(
                TranscriptError::ChallengeFieldMismatch { .. }
            ))
        ));
        assert_eq!(td.sequence(), seq);
    }

    #[test]
    fn non_dyadic_batch_uses_only_real_slots_and_retries_preserve_draws() {
        let roots = [[1; 64], [2; 64], [3; 64]];
        let run = |roots: &[[u8; 64]], last: Ext12M31, retry: bool| {
            let mut tr = transcript(ArithmeticProfile::ExactCqis12M31WorldB, sync_flags());
            let mut batch = BSyncClaimBatch::bind_roots(&mut tr, 3, 4, 1, 2, roots).unwrap();
            let (r_t, r_j) = batch.shared_point();
            let point = (r_t.to_vec(), r_j.to_vec());
            for slot in 0..3 {
                let mut row = [Ext12M31::from_i64(slot as i64); 4];
                if slot == 2 {
                    row[3] = last;
                }
                if retry {
                    assert!(
                        matches!(batch.squeeze_rb_and_beta(), Err(IrError::PreAbsorbChallengeOrderingViolation { absorbed_batches, expected_batches: 3 }) if absorbed_batches == slot)
                    );
                    assert!(batch.absorb_blinded_claims(slot + 1, &row).is_err());
                    assert!(batch.absorb_blinded_claims(slot, &row[..3]).is_err());
                }
                batch.absorb_blinded_claims(slot, &row).unwrap();
            }
            assert!(batch
                .absorb_blinded_claims(3, &[Ext12M31::ZERO; 4])
                .is_err());
            let draws = batch.squeeze_rb_and_beta().unwrap();
            assert_eq!(draws.0.len(), 2);
            assert!(batch.squeeze_rb_and_beta().is_err());
            (point, draws)
        };
        let baseline = run(&roots, Ext12M31::ZERO, false);
        assert_eq!(baseline, run(&roots, Ext12M31::ZERO, true));
        let changed_claim = run(&roots, Ext12M31::ONE, false);
        assert_eq!(baseline.0, changed_claim.0);
        assert_ne!(baseline.1, changed_claim.1);
        let changed_root = run(&[roots[0], roots[1], [4; 64]], Ext12M31::ZERO, false);
        assert_ne!(baseline.0 .0, changed_root.0 .0);
        assert_ne!(baseline.0 .1, changed_root.0 .1);
        assert_ne!(baseline.1, changed_root.1);
    }

    #[test]
    fn dyadic_batches_bind_degenerate_shared_output_and_exact_digit_count() {
        for b in [2usize, 8, 64] {
            let mut tr = transcript(ArithmeticProfile::ExactCqis12M31WorldB, sync_flags());
            let mut batch =
                BSyncClaimBatch::bind_roots(&mut tr, b, 2, 0, 0, &vec![[1; 64]; b]).unwrap();
            let (r_t, r_j) = batch.shared_point();
            assert!(r_t.is_empty() && r_j.is_empty());
            for slot in 0..b {
                batch
                    .absorb_blinded_claims(slot, &[Ext12M31::ONE; 2])
                    .unwrap();
            }
            assert_eq!(
                batch.squeeze_rb_and_beta().unwrap().0.len(),
                b.ilog2() as usize
            );
        }
    }
}
