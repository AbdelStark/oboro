//! Safe host implementation for the public single-matrix fixture.
#![forbid(unsafe_code)]

use oboro::prover::bridge::obtr::{
    decode_public_matrix_trace, validate_public_matrix_trace, COLS, ROWS,
};
use oboro::verifier::{
    bind_public_matrix_anchor, encode_public_matrix_statement_json,
    parse_public_matrix_anchor_json, MAX_STATEMENT_JSON_BYTES,
};
use oboro::{
    commit_model_cached, prove_public_fixture_single_pass, verify_obp_bytes,
    verify_public_fixture_obp_bytes, ArithmeticProfile, CertifiedModelArtifact, ErrorCode,
    ObmCertificate, OboroErrorCode, PrivateStepWitness, PublicStatement, RegimeFlags,
    VerificationReport, VerifyPolicy,
};

fn code(e: impl OboroErrorCode) -> ErrorCode {
    e.code()
}

enum Phase {
    AwaitingCapture,
    Checked,
    Proven(Vec<u8>),
}

/// Each session commits once. Its caller can pin and distribute the expected
/// verifier manifest and statement before handing a capture to the session.
pub(crate) struct Session {
    model: CertifiedModelArtifact,
    witness: PrivateStepWitness,
    expected: PublicStatement,
    manifest: Vec<u8>,
    statement_json: String,
    phase: Phase,
}

impl Session {
    pub(crate) fn new(
        weights: &[i8],
        expected_activations: &[i16],
        public_io_digest: &[u8; 64],
    ) -> Result<Self, ErrorCode> {
        if weights.len() != ROWS * COLS || expected_activations.len() != COLS {
            return Err(ErrorCode::FFI_001);
        }
        // The commit function takes wiping ownership of its signed weight vector.
        // These are the established 16 x 32 public-fixture registration parameters.
        let model = commit_model_cached(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::default_zk_cached(),
            weights.to_vec(),
            ROWS,
            COLS,
            6,
            2,
            17,
            8,
            872,
        )
        .map_err(code)?;
        let expected = PublicStatement {
            model: model.certificate.clone(),
            epoch_index: 0,
            public_io_digest: *public_io_digest,
            world_b_numerator: 347_463,
        };
        let manifest = expected.model.to_obm_bytes().map_err(code)?;
        let statement_json = encode_public_matrix_statement_json(&expected).map_err(code)?;
        let witness = PrivateStepWitness {
            activations_i16: expected_activations.to_vec(),
            moe_router: None,
        };
        Ok(Self {
            model,
            expected,
            manifest,
            statement_json,
            witness,
            phase: Phase::AwaitingCapture,
        })
    }

    pub(crate) fn manifest(&self) -> &[u8] {
        &self.manifest
    }

    pub(crate) fn statement(&self) -> &[u8] {
        self.statement_json.as_bytes()
    }

    pub(crate) fn push(&mut self, bytes: &[u8]) -> Result<(), ErrorCode> {
        if !matches!(self.phase, Phase::AwaitingCapture) {
            return Err(ErrorCode::FFI_003);
        }
        let capture = decode_public_matrix_trace(bytes).map_err(code)?;
        validate_public_matrix_trace(
            capture,
            &self.model.weights_s8,
            &self.witness.activations_i16,
        )
        .map_err(code)?;
        // The activation row is now checked byte-for-byte; the gate also checked
        // every score and the winner. The duplicate capture buffers have been erased.
        self.phase = Phase::Checked;
        Ok(())
    }

    pub(crate) fn prove(&mut self) -> Result<(), ErrorCode> {
        match self.phase {
            Phase::AwaitingCapture => return Err(ErrorCode::FFI_003),
            Phase::Proven(_) => return Ok(()),
            Phase::Checked => {}
        }
        let proof = prove_public_fixture_single_pass(&self.model, &self.expected, &self.witness)
            .map_err(code)?;
        verify_public_fixture_obp_bytes(&self.expected, &proof).map_err(code)?;
        self.phase = Phase::Proven(proof);
        Ok(())
    }

    pub(crate) fn proof(&self) -> Result<&[u8], ErrorCode> {
        match &self.phase {
            Phase::Proven(bytes) => Ok(bytes),
            _ => Err(ErrorCode::FFI_003),
        }
    }
}

/// Verify against two externally pinned public inputs. The caller chooses the
/// assurance through separate exported entry points; the artifacts cannot select it.
pub(crate) fn verify(
    manifest: &[u8],
    statement_json: &[u8],
    proof: &[u8],
    public_fixture: bool,
) -> Result<VerificationReport, ErrorCode> {
    let policy = VerifyPolicy::strict_v1();
    if manifest.len() > policy.max_obm_bytes
        || statement_json.len() > MAX_STATEMENT_JSON_BYTES
        || proof.len() > policy.max_obp_bytes
    {
        return Err(ErrorCode::WIRE_011);
    }
    let model = ObmCertificate::from_obm_bytes(manifest).map_err(code)?;
    let anchor = parse_public_matrix_anchor_json(statement_json).map_err(code)?;
    let expected = bind_public_matrix_anchor(anchor, model).map_err(code)?;
    if public_fixture {
        verify_public_fixture_obp_bytes(&expected, proof).map_err(code)
    } else {
        verify_obp_bytes(&expected, proof).map_err(code)
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn signed_endpoints_prove_against_the_pre_capture_statement() {
        let mut weights = [0i8; ROWS * COLS];
        let mut expected = [0i16; COLS];
        expected[0] = i16::MIN;
        expected[1] = i16::MAX;
        weights[0] = i8::MIN;
        weights[COLS + 1] = i8::MAX;
        let io = [0xb7; 64];
        let mut session = Session::new(&weights, &expected, &io).unwrap();
        let manifest = session.manifest().to_vec();
        let statement = session.statement().to_vec();
        let anchor = parse_public_matrix_anchor_json(&statement).unwrap();
        assert_eq!(anchor.model_manifest_digest, oboro::core::sha512(&manifest));
        assert_eq!(anchor.public_io_digest, io);

        let mut bytes = b"OBTR\x01\x01\x00\x00".to_vec();
        bytes.extend((ROWS as u32).to_le_bytes());
        bytes.extend((COLS as u32).to_le_bytes());
        for activation in expected {
            bytes.extend(activation.to_le_bytes());
        }
        let mut scores = [0i64; ROWS];
        scores[0] = 4_194_304; // (-128) * (-32768).
        scores[1] = 4_161_409; // 127 * 32767.
        for score in scores {
            bytes.extend(score.to_le_bytes());
        }
        bytes.extend(0u32.to_le_bytes());
        let mut drift = bytes.clone();
        *drift.last_mut().unwrap() = 1;
        assert_eq!(session.prove(), Err(ErrorCode::FFI_003));
        assert_eq!(session.push(&drift), Err(ErrorCode::PRVR_004));
        session.push(&bytes).unwrap();
        assert_eq!(session.push(&drift), Err(ErrorCode::FFI_003));
        session.prove().unwrap();
        let proof = session.proof().unwrap().to_vec();
        session.prove().unwrap();
        assert_eq!(session.proof().unwrap(), proof);
        assert_eq!(
            (session.manifest(), session.statement()),
            (manifest.as_slice(), statement.as_slice())
        );
        assert_eq!(
            verify(&manifest, &statement, &proof, true)
                .unwrap()
                .verified_queries,
            872
        );
        assert_eq!(
            verify(&manifest, &statement, &proof, false).unwrap_err(),
            ErrorCode::VRFY_013
        );

        // Even a well-formed independent statement bound to this manifest must
        // agree with the application digest committed in this particular proof.
        let cert = ObmCertificate::from_obm_bytes(&manifest).unwrap();
        let mut different = bind_public_matrix_anchor(anchor, cert).unwrap();
        different.public_io_digest[0] ^= 1;
        let json = encode_public_matrix_statement_json(&different).unwrap();
        assert_eq!(
            verify(&manifest, json.as_bytes(), &proof, true).unwrap_err(),
            ErrorCode::VRFY_008
        );
    }
}
