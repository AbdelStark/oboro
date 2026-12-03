//! Weight-free projection of canonical artifact metadata for the inspection command.

mod render;

use oboro::core::wire::{
    IoBindingMode, IoDescriptors, MoeSubMode, PrivateRequestIo, WireCursor, WireError, WireLimits,
    WIRE_HEADER_LEN,
};
use oboro::pcs::wire::{
    ObmCertificate, ObmDecodeMode, ObpProof, ProofStatement, SingleMatrixProof,
};
use oboro::{
    ArithmeticProfile, ObrmHeader, ObroHeader, RegimeFlags, VerifyError, OBRM_MAGIC, OBRO_MAGIC,
};

pub(crate) struct InspectReport {
    pub(crate) magic: [u8; 4],
    pub(crate) version: u8,
    pub(crate) profile: ArithmeticProfile,
    pub(crate) flags: RegimeFlags,
    pub(crate) payload_len: u64,
    /// (Section ID, body bytes). The body excludes the eight-byte envelope.
    pub(crate) sections: Vec<(u8, usize)>,
    pub(crate) model_manifest_digest: [u8; 64],
    pub(crate) details: InspectDetails,
}

pub(crate) enum InspectDetails {
    Manifest {
        epochs_p: u32,
    },
    PublicMatrix {
        epoch: u64,
        public_io_digest: [u8; 64],
        q44_segments: usize,
    },
    Inference {
        batch_size: usize,
        epoch: u64,
        moe_mode: MoeSubMode,
        io_mode: IoBindingMode,
        private_requests: Vec<PrivateRequestIo>,
        q44_segments: usize,
    },
}

/// Dispatch by the artifact's magic independently of its filename.
pub(crate) fn decode(bytes: &[u8]) -> Result<InspectReport, VerifyError> {
    if bytes.len() < WIRE_HEADER_LEN {
        return Err(WireError::BufferTooShort {
            actual: bytes.len(),
        }
        .into());
    }
    let limits = WireLimits::default();
    let magic = [bytes[0], bytes[1], bytes[2], bytes[3]];
    match magic {
        OBRM_MAGIC => decode_manifest(bytes, &limits),
        OBRO_MAGIC => decode_proof(bytes, &limits),
        actual => Err(WireError::InvalidMagic {
            expected: OBRO_MAGIC,
            actual,
        }
        .into()),
    }
}

fn decode_proof(bytes: &[u8], limits: &WireLimits) -> Result<InspectReport, VerifyError> {
    // Public inference permits a clear ZK bit. The statement codec checks the bit
    // whenever private IO or private MoE is declared.
    let (header, payload) = ObroHeader::decode_prefix_with_limits(bytes, false, limits)?;
    let mut cursor = WireCursor::new(payload);
    let (kind, first) = cursor.read_section_allowing_flags(0, 0x01)?;
    let mut sections = vec![(0, first.remaining())];
    for id in 1..=5 {
        let (_, body) = cursor.read_section(id)?;
        sections.push((id, body.remaining()));
    }
    cursor.ensure_empty(None)?;

    let (model_manifest_digest, details) = if kind == 0x01 {
        // This projection also checks the fixed relation's row, root and segment layout.
        let proof = SingleMatrixProof::from_obp_bytes(bytes, true)?;
        (
            proof.anchor.model_manifest_digest,
            InspectDetails::PublicMatrix {
                epoch: proof.anchor.epoch,
                public_io_digest: proof.anchor.public_io_digest,
                q44_segments: proof.openings.segments.len(),
            },
        )
    } else {
        let proof = ObpProof::from_obp_bytes_with_limits(bytes, false, limits)?;
        let ProofStatement::Inference(statement) = proof.statement else {
            return Err(VerifyError::MalformedPayload {
                reason: "expected an inference statement for Section 0 flag zero",
            });
        };
        let batch_size = statement.batch_size();
        let io_mode = statement.io_mode();
        let private_requests = match statement.io_descriptors {
            IoDescriptors::PPub(_) => Vec::new(),
            IoDescriptors::PZk(requests) => requests,
        };
        (
            statement.model_manifest_digest,
            InspectDetails::Inference {
                batch_size,
                epoch: statement.e_epoch,
                moe_mode: statement.moe_sub_mode,
                io_mode,
                private_requests,
                q44_segments: proof.openings.segments.len(),
            },
        )
    };
    Ok(InspectReport {
        magic: OBRO_MAGIC,
        version: header.version,
        profile: header.profile,
        flags: header.flags,
        payload_len: header.payload_len,
        sections,
        model_manifest_digest,
        details,
    })
}

fn decode_manifest(bytes: &[u8], limits: &WireLimits) -> Result<InspectReport, VerifyError> {
    let (header, payload) = ObrmHeader::decode_prefix_with_limits(bytes, limits)?;
    // ProverFull checks an optional local shard map without resolving any URI.
    let manifest =
        ObmCertificate::from_obm_bytes_with_limits(bytes, ObmDecodeMode::ProverFull, limits)?;
    let mut cursor = WireCursor::new(payload);
    let section_count = if manifest.shard_map.is_some() { 3 } else { 2 };
    let mut sections = Vec::new();
    for id in 0..section_count {
        let (_, body) = cursor.read_section(id)?;
        sections.push((id, body.remaining()));
    }
    cursor.ensure_empty(None)?;
    Ok(InspectReport {
        magic: OBRM_MAGIC,
        version: header.version,
        profile: header.profile,
        flags: header.flags,
        payload_len: header.payload_len,
        sections,
        model_manifest_digest: manifest.model_manifest_digest_with_limits(limits)?,
        details: InspectDetails::Manifest {
            epochs_p: manifest.blueprint.epochs_p,
        },
    })
}
