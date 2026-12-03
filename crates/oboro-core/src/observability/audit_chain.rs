//! Canonical UTF-8 JSON Lines for public lifecycle observations. The first
//! sequence number is one. The digest is SHA-512 of the domain, the compact
//! JSON object without the two chain fields, and the previous 64 raw bytes.
//! Every line ends in LF. Digests and session IDs use exact-width lowercase hex.

use super::{AuditEvent, EpochBackend, ProverStage};
use crate::{ArithmeticProfile, ErrorCode, RegimeFlags, Sha512};
use std::fmt;
use std::io::{self, BufRead, Read, Write};

const DOMAIN: &[u8] = b"OBORO-AUDIT-V1:";
const MAX_LINE_BYTES: usize = 1024;

/// Metadata supplied from the trusted public request or registration. A public
/// matrix fixture has no session ID. Copying an audit record authenticates none
/// of the named external operations.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AuditContext {
    pub model_root: [u8; 64],
    pub session_id: Option<[u8; 32]>,
    pub epoch_index: u64,
    pub profile: ArithmeticProfile,
    pub regime_flags: RegimeFlags,
}

/// The terminal count and digest to retain in an independent trusted location.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AuditCheckpoint {
    pub records: u64,
    pub event_hash: [u8; 64],
}

impl AuditCheckpoint {
    pub const GENESIS: Self = Self {
        records: 0,
        event_hash: [0; 64],
    };

    fn check(&self) -> Result<(), AuditChainError> {
        if self.records == 0 && *self != Self::GENESIS {
            return Err(AuditChainError::CheckpointMismatch);
        }
        Ok(())
    }
}

/// Audit errors contain only static classifications and public I/O categories.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum AuditChainError {
    Io(io::ErrorKind),
    InvalidRecord,
    LineTooLong,
    SequenceMismatch,
    HashMismatch,
    CheckpointMismatch,
    UnsupportedRotation,
    WriterPoisoned,
}

impl fmt::Display for AuditChainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Io(_) => "audit I/O failed",
            Self::InvalidRecord => "invalid or incomplete canonical audit record",
            Self::LineTooLong => "audit line exceeds the size limit",
            Self::SequenceMismatch => "audit sequence mismatch or overflow",
            Self::HashMismatch => "audit event or predecessor digest mismatch",
            Self::CheckpointMismatch => "audit log does not match the expected checkpoint",
            Self::UnsupportedRotation => "verified rotation evidence is unavailable",
            Self::WriterPoisoned => "audit writer is unusable after an I/O failure",
        })
    }
}

impl std::error::Error for AuditChainError {}

impl crate::OboroErrorCode for AuditChainError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::Io(_) | Self::WriterPoisoned => ErrorCode::AUDT_002,
            Self::UnsupportedRotation => ErrorCode::EPCH_006,
            Self::InvalidRecord
            | Self::LineTooLong
            | Self::SequenceMismatch
            | Self::HashMismatch
            | Self::CheckpointMismatch => ErrorCode::AUDT_001,
        }
    }
}

const BACKENDS: &[(EpochBackend, &str)] = &[
    (EpochBackend::FsWal, "FsWal"),
    (EpochBackend::TpmNv, "TpmNv"),
    (EpochBackend::ExternalLog, "ExternalLog"),
];
const STAGES: &[(ProverStage, &str)] = &[
    (
        ProverStage::IntakeAndTranscriptInit,
        "IntakeAndTranscriptInit",
    ),
    (ProverStage::ForwardTraceCapture, "ForwardTraceCapture"),
    (ProverStage::Phase1WitnessCommit, "Phase1WitnessCommit"),
    (ProverStage::Phase2LookupCommit, "Phase2LookupCommit"),
    (ProverStage::VocabAndMoeSumcheck, "VocabAndMoeSumcheck"),
    (
        ProverStage::AttentionAndKvRollover,
        "AttentionAndKvRollover",
    ),
    (ProverStage::SinglePassWeightGemv, "SinglePassWeightGemv"),
    (ProverStage::BdtGkrNonlinearProof, "BdtGkrNonlinearProof"),
    (
        ProverStage::CoupledPcsOpeningAndQ44,
        "CoupledPcsOpeningAndQ44",
    ),
    (
        ProverStage::SerializationAndEpochCommit,
        "SerializationAndEpochCommit",
    ),
];

fn name<T: Eq>(
    pairs: &'static [(T, &'static str)],
    value: &T,
) -> Result<&'static str, AuditChainError> {
    pairs
        .iter()
        .find(|(t, _)| t == value)
        .map(|p| p.1)
        .ok_or(AuditChainError::InvalidRecord)
}

fn parse_name<T: Copy>(pairs: &[(T, &str)], value: Option<&str>) -> Result<T, AuditChainError> {
    pairs
        .iter()
        .find(|(_, s)| Some(*s) == value)
        .map(|p| p.0)
        .ok_or(AuditChainError::InvalidRecord)
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut value = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        value.push(char::from(DIGITS[usize::from(byte >> 4)]));
        value.push(char::from(DIGITS[usize::from(byte & 15)]));
    }
    value
}

fn json_string(value: Option<&str>) -> String {
    // All callers pass fixed enum names, stable registry identifiers, or lower hex.
    value.map_or_else(|| "null".into(), |text| format!("\"{text}\""))
}

fn event_line(
    tip: AuditCheckpoint,
    ts_unix_ns: u64,
    context: &AuditContext,
    event: &AuditEvent,
    artifact: Option<[u8; 64]>,
) -> Result<(String, AuditCheckpoint), AuditChainError> {
    use AuditEvent::*;
    let seq = tip
        .records
        .checked_add(1)
        .ok_or(AuditChainError::SequenceMismatch)?;
    let (kind, outcome, backend, stage, error) = match event {
        EpochReserved { backend, .. } => (
            "EpochAllocated",
            "Success",
            Some(name(BACKENDS, backend)?),
            None,
            None,
        ),
        EpochCommitted { .. } => ("EpochCommitted", "Success", None, None, None),
        EpochAbortedAndBurned { code, .. } => (
            "EpochAbortedAndBurned",
            "AbortedFailClosed",
            None,
            None,
            Some(*code),
        ),
        SecurityPolicyRejected { code, stage } => (
            "SecurityPolicyRejected",
            "Rejected",
            None,
            Some(name(STAGES, stage)?),
            Some(*code),
        ),
        RollingCommitmentRotated { .. } => return Err(AuditChainError::UnsupportedRotation),
    };
    if matches!(event, EpochCommitted { .. }) != artifact.is_some() {
        return Err(AuditChainError::InvalidRecord);
    }
    if let EpochReserved {
        model_root_prefix,
        epoch_index,
        ..
    }
    | EpochCommitted {
        model_root_prefix,
        epoch_index,
    }
    | EpochAbortedAndBurned {
        model_root_prefix,
        epoch_index,
        ..
    } = event
    {
        if *epoch_index != context.epoch_index || model_root_prefix != &context.model_root[..8] {
            return Err(AuditChainError::InvalidRecord);
        }
    }

    let root = hex(&context.model_root);
    let session = json_string(context.session_id.as_ref().map(|s| hex(s)).as_deref());
    let epoch = context.epoch_index;
    let profile = context.profile as u8;
    let flags = context.regime_flags.bits();
    let artifact = json_string(artifact.as_ref().map(|a| hex(a)).as_deref());
    let code = json_string(error.map(ErrorCode::as_str));
    let backend = json_string(backend);
    let stage = json_string(stage);
    let mut line = format!(
        "{{\"audit_seq\":{seq},\"ts_unix_ns\":{ts_unix_ns},\"kind\":\"{kind}\",\"outcome\":\"{outcome}\",\"model_root\":\"{root}\",\"session_id\":{session},\"epoch_index\":{epoch},\"profile\":{profile},\"regime_flags\":{flags},\"artifact_sha512\":{artifact},\"error_code\":{code},\"backend\":{backend},\"stage\":{stage}}}"
    );
    let mut hash = Sha512::new();
    hash.update(DOMAIN);
    hash.update(line.as_bytes());
    hash.update(&tip.event_hash);
    let event_hash = hash.finalize();
    line.pop(); // append chain fields inside the canonical object
    line.push_str(&format!(
        ",\"prev_event_hash\":\"{}\",\"event_hash\":\"{}\"}}\n",
        hex(&tip.event_hash),
        hex(&event_hash)
    ));
    debug_assert!(line.len() <= MAX_LINE_BYTES);
    Ok((
        line,
        AuditCheckpoint {
            records: seq,
            event_hash,
        },
    ))
}

/// Single writer for an exclusively owned, append-positioned sink. A successful
/// append writes and flushes the complete line. Filesystem durability, locking
/// between writers, clock trust and external checkpoint storage belong to the
/// caller. Any sink failure latches this instance closed, including partial writes.
pub struct AuditChainWriter<W> {
    output: W,
    tip: AuditCheckpoint,
    failed: bool,
}

impl<W: Write> AuditChainWriter<W> {
    /// Start an empty sink at genesis.
    pub fn new(output: W) -> Self {
        Self {
            output,
            tip: AuditCheckpoint::GENESIS,
            failed: false,
        }
    }

    /// Continue a sink after verifying its complete current contents against
    /// this independently trusted checkpoint and positioning it at the end.
    pub fn from_checkpoint(output: W, tip: AuditCheckpoint) -> Result<Self, AuditChainError> {
        tip.check()?;
        Ok(Self {
            output,
            tip,
            failed: false,
        })
    }

    /// Timestamp is caller-supplied public time. A committed proof requires its
    /// SHA-512 digest. Other events require an absent artifact. Emitting a
    /// rotation awaits a registered verifier for equivalence evidence.
    pub fn append(
        &mut self,
        ts_unix_ns: u64,
        context: &AuditContext,
        event: &AuditEvent,
        artifact_sha512: Option<[u8; 64]>,
    ) -> Result<AuditCheckpoint, AuditChainError> {
        if self.failed {
            return Err(AuditChainError::WriterPoisoned);
        }
        let (line, tip) = event_line(self.tip, ts_unix_ns, context, event, artifact_sha512)?;
        if let Err(e) = self
            .output
            .write_all(line.as_bytes())
            .and_then(|_| self.output.flush())
        {
            self.failed = true;
            return Err(AuditChainError::Io(e.kind()));
        }
        self.tip = tip;
        Ok(tip)
    }

    /// Last completely written and flushed event.
    pub fn checkpoint(&self) -> AuditCheckpoint {
        self.tip
    }

    pub fn into_inner(self) -> W {
        self.output
    }
}

struct Fields<'a>(std::str::Split<'a, char>);

impl<'a> Fields<'a> {
    fn new(line: &'a str) -> Result<Self, AuditChainError> {
        let body = line
            .strip_prefix('{')
            .and_then(|s| s.strip_suffix("}\n"))
            .ok_or(AuditChainError::InvalidRecord)?;
        Ok(Self(body.split(',')))
    }

    fn take(&mut self, key: &str) -> Result<&'a str, AuditChainError> {
        let (actual, value) = self
            .0
            .next()
            .and_then(|p| p.split_once(':'))
            .ok_or(AuditChainError::InvalidRecord)?;
        if quoted(actual)? != key {
            return Err(AuditChainError::InvalidRecord);
        }
        Ok(value)
    }

    fn number<T: std::str::FromStr>(&mut self, key: &str) -> Result<T, AuditChainError> {
        self.take(key)?
            .parse()
            .map_err(|_| AuditChainError::InvalidRecord)
    }

    fn string(&mut self, key: &str) -> Result<Option<&'a str>, AuditChainError> {
        match self.take(key)? {
            "null" => Ok(None),
            raw => quoted(raw).map(Some),
        }
    }

    fn bytes<const N: usize>(&mut self, key: &str) -> Result<Option<[u8; N]>, AuditChainError> {
        self.string(key)?.map(parse_hex).transpose()
    }
}

fn quoted(value: &str) -> Result<&str, AuditChainError> {
    value
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .ok_or(AuditChainError::InvalidRecord)
}

fn parse_hex<const N: usize>(text: &str) -> Result<[u8; N], AuditChainError> {
    fn nibble(value: u8) -> Result<u8, AuditChainError> {
        match value {
            b'0'..=b'9' => Ok(value - b'0'),
            b'a'..=b'f' => Ok(value - b'a' + 10),
            _ => Err(AuditChainError::InvalidRecord),
        }
    }
    if text.len() != 2 * N {
        return Err(AuditChainError::InvalidRecord);
    }
    let mut result = [0; N];
    for (out, pair) in result.iter_mut().zip(text.as_bytes().chunks_exact(2)) {
        *out = nibble(pair[0])? * 16 + nibble(pair[1])?;
    }
    Ok(result)
}

fn verify_line(tip: AuditCheckpoint, raw: &[u8]) -> Result<AuditCheckpoint, AuditChainError> {
    use AuditChainError::InvalidRecord;
    let line = std::str::from_utf8(raw).map_err(|_| InvalidRecord)?;
    let mut fields = Fields::new(line)?;
    if Some(fields.number::<u64>("audit_seq")?) != tip.records.checked_add(1) {
        return Err(AuditChainError::SequenceMismatch);
    }
    let ts = fields.number("ts_unix_ns")?;
    let kind = fields.string("kind")?.ok_or(InvalidRecord)?;
    // The encoder derives the mandatory outcome, and all absent fields, from the event.
    fields.string("outcome")?;
    let context = AuditContext {
        model_root: fields.bytes("model_root")?.ok_or(InvalidRecord)?,
        session_id: fields.bytes("session_id")?,
        epoch_index: fields.number("epoch_index")?,
        profile: ArithmeticProfile::from_u8(fields.number("profile")?).ok_or(InvalidRecord)?,
        regime_flags: RegimeFlags::from_bits_checked(fields.number("regime_flags")?)
            .ok_or(InvalidRecord)?,
    };
    let artifact = fields.bytes("artifact_sha512")?;
    let code = fields
        .string("error_code")?
        .map(|s| {
            ErrorCode::ALL
                .iter()
                .copied()
                .find(|c| c.as_str() == s)
                .ok_or(InvalidRecord)
        })
        .transpose()?;
    let backend = fields.string("backend")?;
    let stage = fields.string("stage")?;
    let prev_hash = fields.bytes("prev_event_hash")?.ok_or(InvalidRecord)?;
    let recorded_hash = fields.bytes("event_hash")?.ok_or(InvalidRecord)?;
    if fields.0.next().is_some() {
        return Err(InvalidRecord);
    }
    if tip.event_hash != prev_hash {
        return Err(AuditChainError::HashMismatch);
    }

    let model_root_prefix = context.model_root[..8]
        .try_into()
        .expect("fixed root prefix");
    let epoch_index = context.epoch_index;
    let event = match kind {
        "EpochAllocated" => AuditEvent::EpochReserved {
            model_root_prefix,
            epoch_index,
            backend: parse_name(BACKENDS, backend)?,
        },
        "EpochCommitted" => AuditEvent::EpochCommitted {
            model_root_prefix,
            epoch_index,
        },
        "EpochAbortedAndBurned" => AuditEvent::EpochAbortedAndBurned {
            model_root_prefix,
            epoch_index,
            code: code.ok_or(InvalidRecord)?,
        },
        "SecurityPolicyRejected" => AuditEvent::SecurityPolicyRejected {
            code: code.ok_or(InvalidRecord)?,
            stage: parse_name(STAGES, stage)?,
        },
        _ => return Err(InvalidRecord),
    };
    let (canonical, next) = event_line(tip, ts, &context, &event, artifact)?;
    if next.event_hash != recorded_hash {
        return Err(AuditChainError::HashMismatch);
    }
    if canonical != line {
        return Err(InvalidRecord);
    }
    Ok(next)
}

/// Stream a complete log from genesis and verify each record's canonical bytes,
/// sequence and predecessor. An independent terminal checkpoint detects truncation
/// at a record boundary and whole-chain replacement. Without one, any consistent
/// prefix (including the empty log) has a valid tip. A checkpoint does not prove
/// that a named proof was verified or that a clock was accurate.
pub fn verify_audit_chain(
    mut reader: impl BufRead,
    expected: Option<AuditCheckpoint>,
) -> Result<AuditCheckpoint, AuditChainError> {
    if let Some(expected) = expected {
        expected.check()?;
    }
    let mut tip = AuditCheckpoint::GENESIS;
    let mut line = Vec::with_capacity(MAX_LINE_BYTES + 1);
    loop {
        line.clear();
        let size = reader
            .by_ref()
            .take((MAX_LINE_BYTES + 1) as u64)
            .read_until(b'\n', &mut line)
            .map_err(|e| AuditChainError::Io(e.kind()))?;
        if size == 0 {
            break;
        }
        if size > MAX_LINE_BYTES {
            return Err(AuditChainError::LineTooLong);
        }
        tip = verify_line(tip, &line)?;
    }
    if expected.is_some_and(|checkpoint| tip != checkpoint) {
        return Err(AuditChainError::CheckpointMismatch);
    }
    Ok(tip)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufReader, Cursor};

    fn public_context() -> AuditContext {
        AuditContext {
            model_root: [0xab; 64],
            session_id: None,
            epoch_index: 9,
            profile: ArithmeticProfile::ExactCqis12M31WorldB,
            regime_flags: RegimeFlags::default_zk_cached(),
        }
    }

    fn reserve() -> AuditEvent {
        AuditEvent::EpochReserved {
            model_root_prefix: [0xab; 8],
            epoch_index: 9,
            backend: EpochBackend::TpmNv,
        }
    }

    fn complete() -> AuditEvent {
        AuditEvent::EpochCommitted {
            model_root_prefix: [0xab; 8],
            epoch_index: 9,
        }
    }

    #[test]
    fn canonical_wire_vector_and_incremental_resume() {
        let context = public_context();
        let mut bytes = vec![];
        let first = AuditChainWriter::new(&mut bytes)
            .append(7, &context, &reserve(), None)
            .unwrap();
        // Python hashlib.sha512 over json.dumps(..., separators=(",",":")) with ordered fields.
        assert_eq!(
            hex(&first.event_hash),
            concat!(
                "fc133eb5bac02c1002af042d1c62215ad3963273c56953de9032da8786edbe3",
                "502b7aa0fa420dd27a35d1d2650e7992ee12613629bddcd37013d549a6cbee6bd"
            )
        );
        assert_eq!(
            verify_audit_chain(bytes.as_slice(), Some(first)).unwrap(),
            first
        );
        let mut writer = AuditChainWriter::from_checkpoint(&mut bytes, first).unwrap();
        writer
            .append(8, &context, &complete(), Some([0x42; 64]))
            .unwrap();
        let mut next = context;
        next.epoch_index = 10;
        next.session_id = Some([0x11; 32]);
        let burned = AuditEvent::EpochAbortedAndBurned {
            model_root_prefix: [0xab; 8],
            epoch_index: 10,
            code: ErrorCode::MASK_001,
        };
        writer.append(9, &next, &burned, None).unwrap();
        let rejected = AuditEvent::SecurityPolicyRejected {
            code: ErrorCode::EPCH_001,
            stage: ProverStage::IntakeAndTranscriptInit,
        };
        let end = writer.append(10, &next, &rejected, None).unwrap();
        assert_eq!(end.records, 4);
        let text = std::str::from_utf8(&bytes).unwrap();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(lines[0].contains("\"session_id\":null"));
        assert!(lines[1].contains(&format!("\"artifact_sha512\":\"{}\"", "42".repeat(64))));
        assert!(lines[2]
            .contains("\"kind\":\"EpochAbortedAndBurned\",\"outcome\":\"AbortedFailClosed\""));
        assert!(lines[3].contains("\"error_code\":\"OBR-EPCH-001\",\"backend\":null,\"stage\":\"IntakeAndTranscriptInit\""));
        for buffer in [1, 39, 8192] {
            assert_eq!(
                verify_audit_chain(
                    BufReader::with_capacity(buffer, bytes.as_slice()),
                    Some(end)
                ),
                Ok(end)
            );
        }
    }

    #[test]
    fn deletes_reorders_edits_and_noncanonical_encodings_are_detected() {
        let context = public_context();
        let mut bytes = vec![];
        let mut writer = AuditChainWriter::new(&mut bytes);
        let first = writer.append(7, &context, &reserve(), None).unwrap();
        let end = writer
            .append(8, &context, &complete(), Some([0xcc; 64]))
            .unwrap();
        let text = std::str::from_utf8(&bytes).unwrap();
        let (one, two) = text.split_once('\n').unwrap();
        let prefix = format!("{one}\n");
        assert_eq!(verify_audit_chain(prefix.as_bytes(), None), Ok(first));
        for truncated in [prefix.as_bytes(), b"".as_slice()] {
            assert_eq!(
                verify_audit_chain(truncated, Some(end)),
                Err(AuditChainError::CheckpointMismatch)
            );
        }
        let wrong_tip = AuditCheckpoint {
            records: 2,
            event_hash: [0x42; 64],
        };
        assert_eq!(
            verify_audit_chain(bytes.as_slice(), Some(wrong_tip)),
            Err(AuditChainError::CheckpointMismatch)
        );
        for bad in [
            format!("{two}{prefix}"),
            format!("{prefix}{prefix}"),
            one.to_owned(),
            text.replacen("\"ts_unix_ns\":7", "\"ts_unix_ns\":9", 1),
            text.replacen("\"audit_seq\":1", "\"audit_seq\":01", 1),
            text.replacen("\"prev_event_hash\":\"0", "\"prev_event_hash\":\"1", 1),
            text.replacen("\"event_hash\":\"f", "\"event_hash\":\"0", 1),
            text.replacen("\"profile\":1", "\"profile\":6", 1),
            text.replacen("\"regime_flags\":9", "\"regime_flags\":16", 1),
            text.replacen("\"stage\":null", "\"stage\":\"UnknownStage\"", 1),
            text.replacen("\"backend\":\"TpmNv\"", "\"backend\":\"tpmnv\"", 1),
            text.replacen("\"outcome\":\"Success\"", "\"outcome\":\"Rejected\"", 1),
            text.replacen("ababab", "ABABAB", 1),
            format!("{text}\n"),
            text.replacen(
                "\"session_id\":null",
                "\"session_id\":null,\"session_id\":null",
                1,
            ),
            text.replacen("}\n", "}\r\n", 1),
        ] {
            assert!(verify_audit_chain(bad.as_bytes(), None).is_err());
        }
        let mut oversize = Cursor::new(vec![b' '; 24 * 1024]);
        assert_eq!(
            verify_audit_chain(&mut oversize, None),
            Err(AuditChainError::LineTooLong)
        );
        assert_eq!(oversize.position(), (MAX_LINE_BYTES + 1) as u64);
    }

    #[test]
    fn full_width_public_fields_and_all_declared_stages_fit_the_line_cap() {
        let context = AuditContext {
            model_root: [0xff; 64],
            session_id: Some([0xff; 32]),
            epoch_index: u64::MAX,
            profile: ArithmeticProfile::NativeMxfp4Ziv,
            regime_flags: RegimeFlags::from_bits_checked(RegimeFlags::KNOWN_MASK).unwrap(),
        };
        let observed = AuditEvent::EpochCommitted {
            model_root_prefix: [0xff; 8],
            epoch_index: u64::MAX,
        };
        let last = AuditCheckpoint {
            records: u64::MAX - 1,
            event_hash: [0xff; 64],
        };
        let (line, next) =
            event_line(last, u64::MAX, &context, &observed, Some([0xff; 64])).unwrap();
        assert!(line.len() <= MAX_LINE_BYTES);
        assert_eq!(verify_line(last, line.as_bytes()), Ok(next));
        for (stage, _) in STAGES {
            let rejected = AuditEvent::SecurityPolicyRejected {
                code: ErrorCode::VRFY_013,
                stage: *stage,
            };
            let (line, next) = event_line(last, u64::MAX, &context, &rejected, None).unwrap();
            assert!(line.len() <= MAX_LINE_BYTES);
            assert_eq!(verify_line(last, line.as_bytes()), Ok(next));
        }
    }

    #[test]
    fn invalid_typed_inputs_leave_writer_usable() {
        let context = public_context();
        let mut writer = AuditChainWriter::new(Vec::new());
        assert_eq!(
            writer.append(3, &context, &reserve(), Some([0; 64])),
            Err(AuditChainError::InvalidRecord)
        );
        assert_eq!(
            writer.append(3, &context, &complete(), None),
            Err(AuditChainError::InvalidRecord)
        );
        let rotation = AuditEvent::RollingCommitmentRotated {
            old_root_prefix: [0; 8],
            new_root_prefix: [1; 8],
            window_index: 1,
        };
        assert_eq!(
            writer.append(3, &context, &rotation, None),
            Err(AuditChainError::UnsupportedRotation)
        );
        let changed = AuditContext {
            epoch_index: 8,
            ..context
        };
        assert_eq!(
            writer.append(3, &changed, &reserve(), None),
            Err(AuditChainError::InvalidRecord)
        );
        let changed = AuditContext {
            model_root: [0; 64],
            ..context
        };
        assert_eq!(
            writer.append(3, &changed, &complete(), Some([0; 64])),
            Err(AuditChainError::InvalidRecord)
        );
        assert_eq!(writer.checkpoint(), AuditCheckpoint::GENESIS);
        assert_eq!(
            writer
                .append(u64::MAX, &context, &reserve(), None)
                .unwrap()
                .records,
            1
        );
        let bad = AuditCheckpoint {
            records: 0,
            event_hash: [1; 64],
        };
        assert!(AuditChainWriter::from_checkpoint(Vec::new(), bad).is_err());
        let last = AuditCheckpoint {
            records: u64::MAX,
            event_hash: [1; 64],
        };
        let mut full = AuditChainWriter::from_checkpoint(Vec::new(), last).unwrap();
        assert_eq!(
            full.append(0, &context, &reserve(), None),
            Err(AuditChainError::SequenceMismatch)
        );
        assert!(full.into_inner().is_empty());
    }

    #[test]
    fn partial_writes_or_failed_flushes_poison_the_writer() {
        struct FailAfter {
            remaining: usize,
            flush_error: bool,
        }
        impl Write for FailAfter {
            fn write(&mut self, data: &[u8]) -> io::Result<usize> {
                if self.remaining == 0 {
                    return Err(io::ErrorKind::BrokenPipe.into());
                }
                let written = data.len().min(self.remaining);
                self.remaining -= written;
                Ok(written)
            }
            fn flush(&mut self) -> io::Result<()> {
                if self.flush_error {
                    Err(io::ErrorKind::BrokenPipe.into())
                } else {
                    Ok(())
                }
            }
        }
        for sink in [
            FailAfter {
                remaining: 12,
                flush_error: false,
            },
            FailAfter {
                remaining: usize::MAX,
                flush_error: true,
            },
        ] {
            let mut writer = AuditChainWriter::new(sink);
            assert_eq!(
                writer.append(5, &public_context(), &reserve(), None),
                Err(AuditChainError::Io(io::ErrorKind::BrokenPipe))
            );
            assert_eq!(
                writer.append(6, &public_context(), &reserve(), None),
                Err(AuditChainError::WriterPoisoned)
            );
            assert_eq!(writer.checkpoint(), AuditCheckpoint::GENESIS);
        }
    }
}
