//! Schema-v1 public input for the single-matrix fixture.

use crate::{digest_hex, CliFailure};
use oboro::pcs::wire::PublicMatrixAnchor;
use oboro::verifier::{parse_public_matrix_anchor_json as parse, MAX_STATEMENT_JSON_BYTES};
use oboro::{ObmCertificate, PublicStatement, VerifyError};
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

fn manifest_digest(cert: &ObmCertificate) -> Result<[u8; 64], CliFailure> {
    cert.to_manifest()
        .map_err(CliFailure::typed)?
        .model_manifest_digest()
        .map_err(CliFailure::typed)
}

fn bind(fields: PublicMatrixAnchor, cert: ObmCertificate) -> Result<PublicStatement, CliFailure> {
    if fields.model_manifest_digest != manifest_digest(&cert)? {
        return Err(CliFailure::typed(VerifyError::HeaderMismatchWithStatement));
    }
    Ok(PublicStatement {
        model: cert,
        epoch_index: u32::try_from(fields.epoch).map_err(|_| {
            CliFailure::io(io::Error::new(
                io::ErrorKind::InvalidData,
                "statement epoch exceeds u32",
            ))
        })?,
        public_io_digest: fields.public_io_digest,
        world_b_numerator: fields.world_b_numerator,
    })
}

pub(crate) fn load(path: &Path, cert: ObmCertificate) -> Result<PublicStatement, CliFailure> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(CliFailure::io)?
        .take(MAX_STATEMENT_JSON_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(CliFailure::io)?;
    bind(parse(&bytes).map_err(CliFailure::io)?, cert)
}

pub(crate) fn encode(stmt: &PublicStatement) -> Result<String, CliFailure> {
    let model = digest_hex(&manifest_digest(&stmt.model)?);
    let public_io = digest_hex(&stmt.public_io_digest);
    Ok(format!(
        concat!(
            "{{\"schema_version\":1,\"statement_kind\":\"public_matrix\",",
            "\"model_manifest_digest\":\"{}\",\"epoch_index\":{},",
            "\"public_io_digest\":\"{}\",\"world_b_numerator\":{}}}\n"
        ),
        model, stmt.epoch_index, public_io, stmt.world_b_numerator,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro::{ArithmeticProfile, RegimeFlags};

    #[test]
    fn encoded_statement_round_trips_only_with_the_matching_manifest() {
        let cert = ObmCertificate {
            profile: ArithmeticProfile::ExactCqis12M31WorldB,
            flags: RegimeFlags::default_zk_cached(),
            rows_j: 8,
            cols_k: 16,
            log_cols_c: 5,
            blowup_bits: 2,
            r_rand: 9,
            epochs_p: 4,
            q_open: 871,
            model_root: [7; 64],
        };
        let stmt = PublicStatement {
            model: cert.clone(),
            epoch_index: 2,
            public_io_digest: [0xab; 64],
            world_b_numerator: 347_463,
        };
        let canonical = encode(&stmt).unwrap();
        let fields = parse(canonical.as_bytes()).unwrap();
        assert_eq!(
            fields.model_manifest_digest,
            oboro::core::sha512(&cert.to_obm_bytes().unwrap())
        );
        let decoded = bind(fields, cert.clone()).unwrap();
        assert_eq!(decoded, stmt);
        assert_eq!(encode(&decoded).unwrap(), canonical);
        let mut other_cert = cert;
        other_cert.model_root = [8; 64];
        assert!(bind(parse(canonical.as_bytes()).unwrap(), other_cert).is_err());
    }
}
