//! One public-data contraction represented by a canonical custom-geometry manifest.

use super::manifest::{self, ModelBlueprintDescriptor, ObmDecodeMode, SourceDescriptorWire};
use super::{
    supports_single_matrix_mode, SingleMatrixCertificate as ObmCertificate, VerifyError,
    MODEL_MERKLE_SOURCE_ID,
};
use crate::{TailError, UdrError};
use oboro_core::{sha512, WireLimits};

impl ObmCertificate {
    /// 16-byte header, two 8-byte envelopes, 126-byte blueprint, two u32 counts,
    /// one 84-byte source, and zero registration proof bytes.
    pub const VERIFIER_MANIFEST_BYTES: usize = 16 + 2 * 8 + 126 + 2 * 4 + 84;

    /// Domain-separated identifier for the reference v3 single-matrix relation.
    pub fn reference_ir_static_digest() -> [u8; 64] {
        sha512(b"OBRO-single-matrix-public-fixture-ir-v3")
    }

    /// Build the verifier-visible manifest for this public fixture. Registration
    /// contributes neither queries nor proof bytes to the single-matrix relation.
    pub fn to_manifest(&self) -> Result<manifest::ObmCertificate, VerifyError> {
        if !supports_single_matrix_mode(self.profile, self.flags) {
            return Err(VerifyError::MalformedPayload {
                reason: "unsupported single-matrix manifest profile or flags",
            });
        }
        self.validate_geometry()?;
        // validate_geometry bounded the full active row count. The checked
        // conversion also keeps this projection total on public mutable inputs.
        let rows_mask = u32::try_from(12 * (1 + u64::from(self.epochs_p))).map_err(|_| {
            VerifyError::MalformedPayload {
                reason: "mask row count exceeds manifest field width",
            }
        })?;
        let blueprint = ModelBlueprintDescriptor {
            model_id: 0xffff,
            num_layers: 0,
            d_model: 0,
            d_ff_dense: 0,
            d_ff_expert: 0,
            num_routed_experts: 0,
            num_shared_experts: 0,
            num_q_heads: 0,
            num_kv_heads: 0,
            head_dim: 0,
            vocab_size: 0,
            vocab_padded: 0,
            irope_chunk_size: 0,
            num_sources: 1,
            uniform_log_cols_m0: self.log_cols_c,
            blowup_bits: self.blowup_bits,
            epochs_p: self.epochs_p,
            r_rand: self.r_rand,
            q_cert: 0,
            q_open: self.q_open,
            ir_static_digest: Self::reference_ir_static_digest(),
        };
        let source = SourceDescriptorWire {
            source_id: MODEL_MERKLE_SOURCE_ID,
            layer_idx: u16::MAX,
            expert_idx: u16::MAX,
            rows_data: self.rows_j,
            rows_mask,
            cols_msg: self.cols_k,
            root: self.model_root,
        };
        Ok(manifest::ObmCertificate {
            profile: self.profile,
            flags: self.flags,
            blueprint,
            sources: vec![source],
            reg_proof_bytes: Vec::new(),
            shard_map: None,
        })
    }

    /// Require exactly the reference projection, including its fixed descriptor
    /// metadata, source ID, mask rows, and empty registration record.
    pub fn from_manifest(manifest: &manifest::ObmCertificate) -> Result<Self, VerifyError> {
        let [source] = manifest.sources.as_slice() else {
            return Err(VerifyError::MalformedPayload {
                reason: "single-matrix reference requires exactly one source",
            });
        };
        let b = &manifest.blueprint;
        let cert = Self {
            profile: manifest.profile,
            flags: manifest.flags,
            rows_j: source.rows_data,
            cols_k: source.cols_msg,
            log_cols_c: b.uniform_log_cols_m0,
            blowup_bits: b.blowup_bits,
            r_rand: b.r_rand,
            epochs_p: b.epochs_p,
            q_open: b.q_open,
            model_root: source.root,
        };
        if &cert.to_manifest()? != manifest {
            return Err(VerifyError::MalformedPayload {
                reason: "manifest does not describe the public single-matrix reference relation",
            });
        }
        Ok(cert)
    }

    pub fn to_obm_bytes(&self) -> Result<Vec<u8>, VerifyError> {
        Ok(self.to_manifest()?.to_verifier_obm_bytes()?)
    }

    pub fn from_obm_bytes(bytes: &[u8]) -> Result<Self, VerifyError> {
        let limits = WireLimits {
            max_obm_bytes: Self::VERIFIER_MANIFEST_BYTES,
            max_sources: 1,
            ..WireLimits::default()
        };
        let manifest = manifest::ObmCertificate::decode_with_blueprint_check(
            bytes,
            ObmDecodeMode::VerifierOnly,
            &limits,
            |b| {
                if b.q_open == 0 {
                    return Err(VerifyError::from(UdrError::ZeroOpeningQueries));
                }
                if b.r_rand == 0 {
                    return Err(TailError::ZeroRandomizerTail.into());
                }
                if b.r_rand & 1 == 0 {
                    return Err(TailError::EvenCircleTailRankCollapse {
                        r_rand: b.r_rand as usize,
                    }
                    .into());
                }
                Ok(())
            },
        )?;
        Self::from_manifest(&manifest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::{ArithmeticProfile, RegimeFlags};

    fn public_fixture() -> ObmCertificate {
        ObmCertificate {
            profile: ArithmeticProfile::ExactCqis12M31WorldB,
            flags: RegimeFlags::default_zk_cached(),
            rows_j: 8,
            cols_k: 16,
            log_cols_c: 5,
            blowup_bits: 2,
            r_rand: 9,
            epochs_p: 4,
            q_open: 871,
            model_root: [0xa1; 64],
        }
    }

    #[test]
    fn public_fixture_round_trips_only_its_canonical_manifest() {
        let cert = public_fixture();
        let bytes = cert.to_obm_bytes().unwrap();
        assert_eq!(bytes.len(), ObmCertificate::VERIFIER_MANIFEST_BYTES);
        let canonical =
            manifest::ObmCertificate::from_obm_bytes(&bytes, ObmDecodeMode::VerifierOnly).unwrap();
        assert_eq!(canonical, cert.to_manifest().unwrap());
        assert_eq!(
            canonical.blueprint.ir_static_digest,
            ObmCertificate::reference_ir_static_digest()
        );
        assert_eq!(canonical.blueprint.q_cert, 0);
        assert!(canonical.reg_proof_bytes.is_empty());
        assert_eq!(canonical.sources[0].rows_mask, 60);
        assert_eq!(canonical.sources[0].root, cert.model_root);
        assert_eq!(canonical.model_manifest_digest().unwrap(), sha512(&bytes));
        assert_eq!(ObmCertificate::from_obm_bytes(&bytes).unwrap(), cert);

        // These are structurally valid manifests containing additional or different claims.
        let mutations: &[fn(&mut manifest::ObmCertificate)] = &[
            |m| m.blueprint.ir_static_digest[0] ^= 1,
            |m| m.blueprint.num_layers = 1,
            |m| m.blueprint.q_cert = 7,
            |m| m.reg_proof_bytes.push(0x80),
            |m| m.sources[0].source_id += 1,
            |m| {
                m.profile = ArithmeticProfile::ExactCqis16M31Td;
                m.sources[0].rows_mask = 80;
            },
            |m| m.profile = ArithmeticProfile::NativeBf16Ziv,
        ];
        for mutate in mutations {
            let mut other = canonical.clone();
            mutate(&mut other);
            let wire = other.to_verifier_obm_bytes().unwrap();
            assert!(ObmCertificate::from_manifest(&other).is_err());
            assert!(ObmCertificate::from_obm_bytes(&wire).is_err());
        }
    }

    #[test]
    fn invalid_reference_geometry_returns_typed_errors() {
        let mut cert = public_fixture();
        let good = cert.to_obm_bytes().unwrap();
        cert.epochs_p = u32::MAX;
        assert!(matches!(
            cert.to_obm_bytes(),
            Err(VerifyError::MalformedPayload { .. })
        ));
        for (start, value, error) in [
            (82, 0u32, VerifyError::Udr(UdrError::ZeroOpeningQueries)),
            (74, 0, VerifyError::Tail(TailError::ZeroRandomizerTail)),
            (
                74,
                2,
                VerifyError::Tail(TailError::EvenCircleTailRankCollapse { r_rand: 2 }),
            ),
        ] {
            let mut bad = good.clone();
            bad[start..start + 4].copy_from_slice(&value.to_le_bytes());
            assert_eq!(ObmCertificate::from_obm_bytes(&bad), Err(error));
        }
    }
}
