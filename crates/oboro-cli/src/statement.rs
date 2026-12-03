//! Schema-v1 public input for the single-matrix fixture.
use crate::CliFailure;
use oboro::verifier::{
    bind_public_matrix_anchor as bind, encode_public_matrix_statement_json,
    parse_public_matrix_anchor_json as parse, MAX_STATEMENT_JSON_BYTES,
};
use oboro::{ObmCertificate, PublicStatement};
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub(crate) fn load(path: &Path, cert: ObmCertificate) -> Result<PublicStatement, CliFailure> {
    let mut bytes = Vec::new();
    File::open(path)
        .map_err(CliFailure::io)?
        .take(MAX_STATEMENT_JSON_BYTES as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(CliFailure::io)?;
    bind(parse(&bytes).map_err(CliFailure::io)?, cert).map_err(CliFailure::typed)
}

pub(crate) fn encode(stmt: &PublicStatement) -> Result<String, CliFailure> {
    encode_public_matrix_statement_json(stmt).map_err(CliFailure::typed)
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
