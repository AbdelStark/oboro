//! Private opening of an RFC-0004 §6 escrow commitment.

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod draw_journal;
#[cfg(any(target_os = "linux", target_os = "macos"))]
pub use draw_journal::{
    PrivateApprovedProjection, PrivateApprovedSingletonModel, PrivateMatrixReference,
    PrivateSelfRegisteredSingletonModel, PrivateSingletonModelGeneration,
    PrivateSingletonModelRegistration, PrivateTokenAwaitingModelOpening, PrivateTokenDrawJournal,
    PrivateTokenDrawReservation, PrivateTokenOpeningGeneration, PrivateTokenPscBurn,
    PrivateTokenPscGeneration,
};
mod token_source;
pub use token_source::{PrivateOutputChecks, PrivateTokenOpening, PrivateTokenPlan};

use crate::ProverError;
use core::fmt;
use oboro_core::secret::{EntropyError, EntropySource, OsCsprng};
use oboro_core::wire::{IoCommitmentV1, PrivateRequestIo};
use oboro_core::Redacted;
use oboro_pcs::wire::VerifyError;

/// Owns the private token stream and salt of one request's escrow commitment.
/// The public descriptor binds the stream to its session, request index, and
/// public length bucket. The caller that knows the prompt/completion boundary
/// manages that information separately. An authorized client can recompute the
/// commitment with [`IoCommitmentV1::verify_preimage`].
///
/// This opening supports escrow. Confidential inference also requires a proof
/// linking this stream to the inference witness.
///
/// ```compile_fail
/// use oboro_prover::PzkIoWitness;
/// fn duplicate(witness: PzkIoWitness) -> (PzkIoWitness, PzkIoWitness) {
///     (witness.clone(), witness)
/// }
/// ```
pub struct PzkIoWitness {
    session_id: [u8; 32],
    request_index: u16,
    descriptor: PrivateRequestIo,
    active_tokens: Redacted<Vec<u32>>,
    salt_io: Box<Redacted<[u8; 64]>>,
}

impl PzkIoWitness {
    /// Takes ownership of the ordered active tokens and validates the request
    /// before sampling a fresh salt from the OS-backed CSPRNG. The commitment
    /// uses the smallest default bucket. The guards erase the live token words
    /// and all 64 allocated salt bytes on error or drop.
    pub fn new(
        session_id: [u8; 32],
        request_index: u16,
        active_tokens: Vec<u32>,
    ) -> Result<Self, ProverError> {
        Self::with_salt_filler(session_id, request_index, active_tokens, |salt| {
            OsCsprng::new()?.fill_bytes(salt)
        })
    }

    fn with_salt_filler(
        session_id: [u8; 32],
        request_index: u16,
        active_tokens: Vec<u32>,
        fill_salt: impl FnOnce(&mut [u8; 64]) -> Result<(), EntropyError>,
    ) -> Result<Self, ProverError> {
        let active_tokens = Redacted::new(active_tokens);
        IoCommitmentV1::validate_input(request_index, active_tokens.expose_secret())
            .map_err(VerifyError::from)?;
        // Fill the salt in its final allocation so moving the witness only moves a pointer.
        let mut salt_io = Box::new(Redacted::new([0; 64]));
        fill_salt(salt_io.expose_secret_mut())?;
        let descriptor = IoCommitmentV1::commit(
            &session_id,
            request_index,
            salt_io.expose_secret(),
            active_tokens.expose_secret(),
        )
        .map_err(VerifyError::from)?;
        Ok(Self {
            session_id,
            request_index,
            descriptor,
            active_tokens,
            salt_io,
        })
    }

    /// The public per-request descriptor for Section 0.
    pub fn descriptor(&self) -> &PrivateRequestIo {
        &self.descriptor
    }

    /// Public session identifier bound by the commitment.
    pub fn session_id(&self) -> &[u8; 32] {
        &self.session_id
    }

    /// Public zero-based request index bound by the commitment.
    pub fn request_index(&self) -> u16 {
        self.request_index
    }

    /// Borrows the secret opening salt for an authorized escrow recipient.
    pub fn escrow_salt(&self) -> &[u8; 64] {
        self.salt_io.expose_secret()
    }

    /// Borrows the ordered secret token stream, including its exact private length.
    pub fn escrow_active_tokens(&self) -> &[u32] {
        self.active_tokens.expose_secret()
    }

    /// Yields one private slot per public bucket position. A real token is
    /// `Some(id)`, and `None` is a masked padding slot. The numerical escrow
    /// padding word never appears as a token ID in this iterator.
    pub fn private_padded_tokens(&self) -> impl ExactSizeIterator<Item = Option<u32>> + '_ {
        let active = self.escrow_active_tokens();
        (0..self.descriptor.padded_t_act as usize).map(|pos| active.get(pos).copied())
    }
}

impl fmt::Debug for PzkIoWitness {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("PzkIoWitness { <REDACTED> }")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::wire::PZK_PAD_WORD;
    use oboro_core::{ErrorCode, OboroErrorCode};

    #[cfg(unix)]
    #[test]
    fn separate_requests_draw_fresh_salts_and_open_out_of_band() {
        let session = [0x93; 32];
        let first = PzkIoWitness::new(session, 3, vec![922, 1550, 0]).unwrap();
        let other = PzkIoWitness::new(session, 3, vec![922, 1550, 0]).unwrap();
        assert!(first.escrow_salt() != other.escrow_salt());
        assert_ne!(first.descriptor(), other.descriptor());
        for witness in [first, other] {
            assert!(IoCommitmentV1::verify_preimage(
                witness.descriptor(),
                witness.session_id(),
                witness.request_index(),
                witness.escrow_salt(),
                witness.escrow_active_tokens(),
            )
            .unwrap());
        }
    }

    #[test]
    fn padding_is_implicit_and_the_original_allocation_stays_owned() {
        let active = vec![0, 294, 905];
        let original = active.as_ptr();
        let witness = PzkIoWitness::with_salt_filler([0; 32], 0, active, |salt| {
            salt.fill(0x67);
            Ok(())
        })
        .unwrap();
        assert_eq!(witness.escrow_active_tokens().as_ptr(), original);
        let mut slots = witness.private_padded_tokens();
        assert_eq!(slots.len(), 16);
        assert!(slots.by_ref().take(3).eq([Some(0), Some(294), Some(905)]));
        assert_eq!(slots.len(), 13);
        assert!(slots.all(|slot| slot.is_none()));
        assert_eq!(format!("{witness:?}"), "PzkIoWitness { <REDACTED> }");
        assert_eq!(format!("{witness:#?}"), "PzkIoWitness { <REDACTED> }");
    }

    #[test]
    fn invalid_requests_fail_before_drawing_salt() {
        for (request, tokens) in [(0, vec![]), (0, vec![PZK_PAD_WORD]), (64, vec![5])] {
            let err = PzkIoWitness::with_salt_filler([0; 32], request, tokens, |_| {
                panic!("unexpected entropy request for invalid input")
            })
            .unwrap_err();
            assert!(matches!(err, ProverError::Artifact(VerifyError::Wire(_))));
        }
    }

    #[test]
    fn valid_request_preserves_partial_entropy_failure() {
        let err = PzkIoWitness::with_salt_filler([0; 32], 0, vec![4], |salt| {
            salt[..8].fill(0xa6);
            Err(std::io::Error::from(std::io::ErrorKind::Interrupted).into())
        })
        .unwrap_err();
        assert!(matches!(err, ProverError::EntropyFailure(_)));
        assert_eq!(err.code(), ErrorCode::PRVR_001);
    }
}
