//! Public matrix statement JSON shared with the CLI.
use crate::{ObmCertificate, PublicStatement, VerifyError};
use oboro_pcs::wire::PublicMatrixAnchor;
use std::io;

/// Size cap for the schema-v1 public matrix statement JSON.
pub const MAX_STATEMENT_JSON_BYTES: usize = 16 * 1024;

/// Binds a separately supplied public-matrix statement to its expected verifier manifest.
pub fn bind_public_matrix_anchor(
    fields: PublicMatrixAnchor,
    cert: ObmCertificate,
) -> Result<PublicStatement, VerifyError> {
    if fields.model_manifest_digest != cert.to_manifest()?.model_manifest_digest()? {
        return Err(VerifyError::HeaderMismatchWithStatement);
    }
    Ok(PublicStatement {
        model: cert,
        epoch_index: u32::try_from(fields.epoch)
            .map_err(|_| VerifyError::HeaderMismatchWithStatement)?,
        public_io_digest: fields.public_io_digest,
        world_b_numerator: fields.world_b_numerator,
    })
}

/// Encodes the canonical schema-v1 public-matrix JSON distributed by the
/// application that fixes the expected statement.
pub fn encode_public_matrix_statement_json(stmt: &PublicStatement) -> Result<String, VerifyError> {
    fn hex(bytes: &[u8; 64]) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push(char::from(HEX[usize::from(b >> 4)]));
            out.push(char::from(HEX[usize::from(b & 15)]));
        }
        out
    }
    let fields = PublicMatrixAnchor::from_statement(stmt)?;
    Ok(format!(
        concat!(
            "{{\"schema_version\":1,\"statement_kind\":\"public_matrix\",",
            "\"model_manifest_digest\":\"{}\",\"epoch_index\":{},",
            "\"public_io_digest\":\"{}\",\"world_b_numerator\":{}}}\n"
        ),
        hex(&fields.model_manifest_digest),
        fields.epoch,
        hex(&fields.public_io_digest),
        fields.world_b_numerator,
    ))
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn hex_digit(byte: u8) -> io::Result<u8> {
    match byte {
        b'0'..=b'9' => Ok(byte - b'0'),
        b'a'..=b'f' => Ok(byte - b'a' + 10),
        b'A'..=b'F' => Ok(byte - b'A' + 10),
        _ => Err(invalid("invalid hex digit in statement")),
    }
}

/// All schema keys and string values contain only ASCII letters, digits or underscores.
/// Escaped Unicode code units for the same characters have identical JSON semantics.
struct Json<'a> {
    bytes: &'a [u8],
}

impl Json<'_> {
    fn whitespace(&mut self) {
        while let [b' ' | b'\t' | b'\r' | b'\n', rest @ ..] = self.bytes {
            self.bytes = rest;
        }
    }

    fn take(&mut self, byte: u8) -> bool {
        self.whitespace();
        if let Some(rest) = self.bytes.strip_prefix(&[byte]) {
            self.bytes = rest;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, byte: u8) -> io::Result<()> {
        if self.take(byte) {
            Ok(())
        } else {
            Err(invalid("invalid statement JSON syntax"))
        }
    }

    fn string(&mut self) -> io::Result<String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while let Some((&byte, rest)) = self.bytes.split_first() {
            self.bytes = rest;
            let byte = match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let [b'u', a, b, c, d, rest @ ..] = self.bytes else {
                        return Err(invalid("invalid escape in statement string"));
                    };
                    let code = [*a, *b, *c, *d].into_iter().try_fold(0u16, |n, digit| {
                        Ok::<_, io::Error>(16 * n + u16::from(hex_digit(digit)?))
                    })?;
                    self.bytes = rest;
                    u8::try_from(code).map_err(|_| invalid("invalid statement string character"))?
                }
                other => other,
            };
            if !byte.is_ascii_alphanumeric() && byte != b'_' {
                return Err(invalid("invalid statement string character"));
            }
            if out.len() == 128 {
                return Err(invalid("statement string exceeds 128 characters"));
            }
            out.push(char::from(byte));
        }
        Err(invalid("unterminated statement string"))
    }

    fn uint(&mut self) -> io::Result<u64> {
        self.whitespace();
        let n = self.bytes.iter().take_while(|b| b.is_ascii_digit()).count();
        if n == 0 || (n > 1 && self.bytes[0] == b'0') {
            return Err(invalid("expected an unsigned JSON integer"));
        }
        let (digits, rest) = self.bytes.split_at(n);
        self.bytes = rest;
        digits.iter().try_fold(0u64, |n, &digit| {
            n.checked_mul(10)
                .and_then(|n| n.checked_add(u64::from(digit - b'0')))
                .ok_or_else(|| invalid("statement integer exceeds u64"))
        })
    }

    fn digest(&mut self) -> io::Result<[u8; 64]> {
        let text = self.string()?;
        if text.len() != 128 {
            return Err(invalid("statement digest must have 128 hex digits"));
        }
        let mut bytes = [0; 64];
        for (byte, pair) in bytes.iter_mut().zip(text.as_bytes().chunks_exact(2)) {
            *byte = (hex_digit(pair[0])? << 4) | hex_digit(pair[1])?;
        }
        Ok(bytes)
    }
}

/// Parses a bounded schema-v1 JSON statement for the public single-matrix fixture.
/// The caller must authenticate its source and bind the model manifest separately.
pub fn parse_public_matrix_anchor_json(bytes: &[u8]) -> io::Result<PublicMatrixAnchor> {
    if bytes.len() > MAX_STATEMENT_JSON_BYTES {
        return Err(invalid("statement exceeds 16 KiB"));
    }
    let mut json = Json { bytes };
    let (mut version_seen, mut kind_seen) = (false, false);
    let mut manifest_digest = None;
    let mut epoch_index = None;
    let mut public_io_digest = None;
    let mut world_b_numerator = None;

    json.expect(b'{')?;
    loop {
        let key = json.string()?;
        json.expect(b':')?;
        match key.as_str() {
            "schema_version" if !version_seen => {
                if json.uint()? != 1 {
                    return Err(invalid("unsupported statement schema version"));
                }
                version_seen = true;
            }
            "statement_kind" if !kind_seen => {
                if json.string()? != "public_matrix" {
                    return Err(invalid("unsupported statement kind"));
                }
                kind_seen = true;
            }
            "model_manifest_digest" if manifest_digest.is_none() => {
                manifest_digest = Some(json.digest()?)
            }
            "epoch_index" if epoch_index.is_none() => {
                epoch_index = Some(
                    u32::try_from(json.uint()?)
                        .map_err(|_| invalid("statement epoch exceeds u32"))?,
                );
            }
            "public_io_digest" if public_io_digest.is_none() => {
                public_io_digest = Some(json.digest()?)
            }
            "world_b_numerator" if world_b_numerator.is_none() => {
                world_b_numerator = Some(json.uint()?)
            }
            _ => return Err(invalid("unknown or duplicate statement field")),
        }
        if json.take(b'}') {
            break;
        }
        json.expect(b',')?;
    }
    json.whitespace();
    if !json.bytes.is_empty() {
        return Err(invalid("trailing data after statement"));
    }
    let missing = || invalid("missing required statement field");
    if !version_seen || !kind_seen {
        return Err(missing());
    }
    Ok(PublicMatrixAnchor {
        model_manifest_digest: manifest_digest.ok_or_else(missing)?,
        epoch: u64::from(epoch_index.ok_or_else(missing)?),
        public_io_digest: public_io_digest.ok_or_else(missing)?,
        world_b_numerator: world_b_numerator.ok_or_else(missing)?,
    })
}

#[cfg(test)]
mod tests {
    use super::{parse_public_matrix_anchor_json as parse, *};

    fn entries() -> [String; 6] {
        [
            r#""schema_version":1"#.into(),
            r#""statement_kind":"public_matrix""#.into(),
            format!(r#""model_manifest_digest":"{}""#, "0A".repeat(64)),
            r#""epoch_index":4294967295"#.into(),
            format!(r#""public_io_digest":"{}""#, "F1".repeat(64)),
            r#""world_b_numerator":18446744073709551615"#.into(),
        ]
    }

    fn document(entries: &[String]) -> String {
        format!("{{{}}}", entries.join(","))
    }

    #[test]
    fn escaped_fields_and_reordered_members_preserve_exact_values() {
        let mut fields = entries();
        fields[0] = r#""schema\u005fversion":1"#.into();
        fields[1] = r#""statement_kind":"\u0070ublic_matrix""#.into();
        fields[4] = format!(r#""public_io_digest":"{}""#, r#"\u0046\u0031"#.repeat(64));
        fields.reverse();
        let text = format!("\n {{\t {} \r}}\n", fields.join(" \t,\n "));
        let parsed = parse(text.as_bytes()).unwrap();
        assert_eq!(parsed.epoch, u64::from(u32::MAX));
        assert_eq!(parsed.world_b_numerator, u64::MAX);
        assert_eq!(parsed.model_manifest_digest, [10; 64]);
        assert_eq!(parsed.public_io_digest, [241; 64]);
    }

    #[test]
    fn every_required_member_occurs_exactly_once_and_unknowns_are_rejected() {
        for i in 0..6 {
            let mut fields = entries().to_vec();
            fields.remove(i);
            assert!(parse(document(&fields).as_bytes()).is_err());
            let mut fields = entries().to_vec();
            fields.push(fields[i].clone());
            assert!(parse(document(&fields).as_bytes()).is_err());
        }
        let mut fields = entries().to_vec();
        fields.push(r#""schema\u005fversion":1"#.into());
        assert!(parse(document(&fields).as_bytes()).is_err());
        fields[6] = r#""private_field":"unexpected""#.into();
        assert!(parse(document(&fields).as_bytes()).is_err());
    }

    #[test]
    fn malformed_digests_numbers_and_unsupported_schema_are_invalid_data() {
        for (index, replacement) in [
            (0, r#""schema_version":2"#),
            (1, r#""statement_kind":"inference""#),
            (1, r#""statement_kind":"public\u00ZZmatrix""#),
            (1, r#""statement_kind":"public\ud800matrix""#),
            (2, r#""model_manifest_digest":"aa""#),
            (3, r#""epoch_index":4294967296"#),
            (3, r#""epoch_index":-1"#),
            (3, r#""epoch_index":1.0"#),
            (3, r#""epoch_index":1e0"#),
            (3, r#""epoch_index":"1""#),
            (3, r#""epoch_index":01"#),
            (3, r#""epoch_index":null"#),
            (5, r#""world_b_numerator":18446744073709551616"#),
        ] {
            let mut fields = entries();
            fields[index] = replacement.into();
            let error = parse(document(&fields).as_bytes()).err().unwrap();
            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{replacement}");
        }
        let invalid_hex = document(&entries()).replace("F1", "GG");
        assert!(parse(invalid_hex.as_bytes()).is_err());
    }

    #[test]
    fn only_json_whitespace_can_follow_a_complete_bounded_object() {
        let text = document(&entries());
        for malformed in [
            format!("{text}{{}}"),
            format!("{text}\u{000c}"),
            text.replacen(':', " ", 1),
            text.replacen(',', " ", 1),
            text.replace('}', ",}"),
            text[..text.len() - 1].to_owned(),
        ] {
            assert!(parse(malformed.as_bytes()).is_err());
        }
        let mut bytes = text.into_bytes();
        bytes.resize(MAX_STATEMENT_JSON_BYTES, b' ');
        assert!(parse(&bytes).is_ok());
        bytes.push(b' ');
        assert!(parse(&bytes).is_err());
    }
}
