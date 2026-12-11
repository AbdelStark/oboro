//! 16-byte wire headers for `.obp` (`OBRO` proof) and `.obm` (`OBRM` certified model) artifacts.
//!
//! Layout (`16` bytes fixed prefix):
//! - `0..4`: `"OBRO"` (`[0x4F, 0x42, 0x52, 0x4F]`) or `"OBRM"` (`[0x4F, 0x42, 0x52, 0x4D]`)
//! - `4`: `0x01` (`PROTOCOL_VERSION_V1`)
//! - `5`: `ArithmeticProfile` (`0x01..=0x05`)
//! - `6`: `RegimeFlags` bitmask (`M_CACHED`, `B_SYNC`, `ACTIVE_MOE`, `ZK_TV0`)
//! - `7`: `0x00` reserved (strictly enforced zero; non-zero rejected)
//! - `8..16`: `u64` little-endian payload byte length
//!
//! A section parser must consume its declared body before reading the next
//! section. The artifact codec also checks the expected number of sections.
//!
//! ```
//! use oboro_core::wire::{WireCursor, WireError};
//!
//! // Section 0, zero flags and reserved bytes, four-byte body.
//! let bytes = [0, 0, 0, 0, 4, 0, 0, 0, 42, 0, 0, 0];
//! let mut payload = WireCursor::new(&bytes);
//! let (_, mut section) = payload.read_section(0)?;
//! assert_eq!(section.read_u32()?, 42);
//! section.ensure_empty(Some(0))?;
//! payload.ensure_empty(None)?;
//! # Ok::<(), WireError>(())
//! ```

use crate::{Ext12M31, Ext16M31, ExtScalar, M31};
use core::fmt;

mod checked_output;
mod io_binding;
mod statement;
pub use checked_output::CheckedOutputRule;
pub use io_binding::{IoCommitmentMode, PublicIoContext};
pub use statement::{
    bucket_padded_t_act, IoBindingMode, IoCommitmentV1, IoDescriptors, MoeSubMode,
    PrivateInferenceInputV2, PrivateRequestIo, PrivateTokenSourceV2, PublicRequestIo,
    PublicStatement, PZK_PAD_WORD,
};

pub const OBRO_MAGIC: [u8; 4] = *b"OBRO";
pub const OBRM_MAGIC: [u8; 4] = *b"OBRM";
pub const PROTOCOL_VERSION_V1: u8 = 0x01;
pub const PROTOCOL_VERSION_V2: u8 = 0x02;
pub const WIRE_HEADER_LEN: usize = 16;

/// Strictly separated arithmetic and field security profiles (`AGENTS.md` Invariant 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ArithmeticProfile {
    /// Deterministic integer-quantized `CQIS` over `12-M31` (`GR-4` World B Zero-PoW).
    ExactCqis12M31WorldB = 0x01,
    /// Deterministic integer-quantized `CQIS` over `16-M31` (`Toom-4` conservative trace-distance).
    ExactCqis16M31Td = 0x02,
    /// Native `FP8` (`E4M3`) 2-limb exact tile dot-product + Ziv single-rounding (`0` spot-checking).
    NativeFp8Ziv = 0x03,
    /// Native `BF16` (`E8M7`) 32-bit Ziv certified truncation window + tie-zone carry (`0` spot-checking).
    NativeBf16Ziv = 0x04,
    /// Native `MXFP4` (`E2M1` + `E8M0`) 1-scalar 32-element `M31` inner product + Ziv carry.
    NativeMxfp4Ziv = 0x05,
}

impl ArithmeticProfile {
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0x01 => Some(Self::ExactCqis12M31WorldB),
            0x02 => Some(Self::ExactCqis16M31Td),
            0x03 => Some(Self::NativeFp8Ziv),
            0x04 => Some(Self::NativeBf16Ziv),
            0x05 => Some(Self::NativeMxfp4Ziv),
            _ => None,
        }
    }
}

/// Execution, caching, batching, MoE, and zero-knowledge regime bitflags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegimeFlags(u8);

impl RegimeFlags {
    /// Bit 0: `1` = `Regime M-Cached` (`1.000x` pass, host L0 codeword); `0` = `Regime M-Stream` (`2.000x`).
    pub const M_CACHED: u8 = 1 << 0;
    /// Bit 1: `1` = `Regime B-Sync` lockstep multi-request batch; `0` = single or `B-Async`.
    pub const B_SYNC: u8 = 1 << 1;
    /// Bit 2: `1` = `Active-MoE` contraction-first (`(k, j)`-first, `e`-last) sparse MoE proving.
    pub const ACTIVE_MOE: u8 = 1 << 2;
    /// Bit 3: `1` = `ZK-TV0` (`Stele-U(X) + PSC(Y)` `MaskLedger` + salted Merkle, mandatory in ZK mode).
    pub const ZK_TV0: u8 = 1 << 3;

    pub const KNOWN_MASK: u8 = Self::M_CACHED | Self::B_SYNC | Self::ACTIVE_MOE | Self::ZK_TV0;

    pub const fn from_bits_checked(bits: u8) -> Option<Self> {
        if (bits & !Self::KNOWN_MASK) != 0 {
            None
        } else {
            Some(Self(bits))
        }
    }

    pub const fn default_zk_cached() -> Self {
        Self(Self::M_CACHED | Self::ZK_TV0)
    }

    pub const fn bits(self) -> u8 {
        self.0
    }

    pub const fn contains(self, flag: u8) -> bool {
        (self.0 & flag) == flag
    }
}

/// Public inputs for the legacy single-matrix format with an embedded model certificate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingleMatrixStatement<C> {
    pub model: C,
    pub epoch_index: u32,
    pub public_io_digest: [u8; 64],
    pub world_b_numerator: u64,
}

/// RFC-0001 limits for untrusted artifacts. Byte caps include the fixed header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireLimits {
    /// Maximum total proof bytes, including its 16-byte header.
    pub max_obp_bytes: usize,
    /// Maximum total model manifest bytes, including its 16-byte header.
    pub max_obm_bytes: usize,
    /// Maximum requests in a proof.
    pub max_batch_size: u16,
    /// Maximum rounds in one sumcheck block.
    pub max_sumcheck_rounds: u8,
    /// Maximum sumcheck blocks in a proof.
    pub max_sumcheck_blocks: usize,
    /// Maximum deduplicated sibling digests per Q44 segment.
    pub max_q44_siblings: usize,
    /// Maximum distinct queried leaves per Q44 segment.
    pub max_q44_unique_leaves: usize,
    /// Maximum active rows per opened segment.
    pub max_active_rows: u32,
    /// Maximum sources in a certified model.
    pub max_sources: u32,
}

impl Default for WireLimits {
    fn default() -> Self {
        Self {
            max_obp_bytes: 32 * 1024 * 1024,
            max_obm_bytes: 2 * 1024 * 1024,
            max_batch_size: 64,
            max_sumcheck_rounds: 30,
            max_sumcheck_blocks: 4_096,
            max_q44_siblings: 32_768,
            max_q44_unique_leaves: 4_096,
            max_active_rows: 65_536,
            max_sources: 16_384,
        }
    }
}

/// Failure to decode canonical wire data under the selected profile and limits.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    BufferTooShort {
        actual: usize,
    },
    InvalidMagic {
        expected: [u8; 4],
        actual: [u8; 4],
    },
    UnsupportedVersion {
        version: u8,
    },
    UnknownProfile {
        profile: u8,
    },
    InvalidRegimeFlags {
        flags: u8,
    },
    /// The public statement conflicts with a header flag or regime limit.
    InvalidRegimeCombination {
        reason: &'static str,
    },
    MissingMandatoryZkTv0Flag,
    NonZeroReservedByte {
        byte: u8,
    },
    PayloadLengthMismatch {
        declared: u64,
        actual: u64,
    },
    /// The complete artifact would exceed the caller's total byte budget.
    PayloadExceedsMaxSize {
        declared: u64,
        max_allowed: usize,
    },
    /// Historical spelling of `PayloadExceedsMaxSize` (same machine code).
    PayloadTooLarge {
        declared: u64,
        max_allowed: usize,
    },
    UnexpectedEof {
        needed: usize,
        remaining: usize,
    },
    VectorLengthExceeded {
        declared: usize,
        max_allowed: usize,
    },
    /// A section was missing, repeated, or requested out of order.
    UnexpectedSectionId {
        expected: u8,
        actual: u8,
    },
    /// A v1 section carries undefined flag bits.
    UnexpectedSectionFlags {
        section_id: u8,
        flags: u8,
    },
    /// One or both reserved bytes in a section header are nonzero.
    NonZeroSectionReserved {
        section_id: u8,
        bytes: [u8; 2],
    },
    /// The section has fewer bytes than the scalar width selected by its arithmetic profile.
    ProfileScalarWidthMismatch {
        expected: usize,
        remaining: usize,
    },
    /// The declared Circle randomizer tail has even length.
    EvenCircleTail {
        r_rand: u32,
    },
    /// A length-prefixed URI exceeds its bound or is not a valid UTF-8 path.
    InvalidUtf8OrUri,
    ZeroElementWidth,
    NonCanonicalM31 {
        raw: u32,
    },
    TrailingPayloadBytes {
        remaining: usize,
    },
    TrailingSectionBytes {
        section_id: u8,
        remaining: usize,
    },
}

impl fmt::Display for WireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooShort { actual } => {
                write!(f, "wire buffer length {} < 16 bytes", actual)
            }
            Self::InvalidMagic { expected, actual } => {
                write!(f, "invalid magic {:?}, expected {:?}", actual, expected)
            }
            Self::UnsupportedVersion { version } => {
                write!(f, "unsupported protocol version 0x{version:02x}")
            }
            Self::UnknownProfile { profile } => {
                write!(f, "unknown arithmetic profile byte 0x{profile:02x}")
            }
            Self::InvalidRegimeFlags { flags } => {
                write!(f, "unknown bits set in regime flags 0x{flags:02x}")
            }
            Self::InvalidRegimeCombination { reason } => {
                write!(f, "invalid regime combination: {reason}")
            }
            Self::MissingMandatoryZkTv0Flag => {
                write!(f, "ZK proof header missing mandatory ZK_TV0 flag (bit 3)")
            }
            Self::NonZeroReservedByte { byte } => {
                write!(f, "reserved header byte[7] must be 0x00, got 0x{byte:02x}")
            }
            Self::PayloadExceedsMaxSize {
                declared,
                max_allowed,
            }
            | Self::PayloadTooLarge {
                declared,
                max_allowed,
            } => {
                write!(f, "artifact length {declared} exceeds {max_allowed} bytes")
            }
            Self::UnexpectedEof { needed, remaining } => {
                write!(f, "need {needed} bytes with {remaining} remaining")
            }
            Self::VectorLengthExceeded {
                declared,
                max_allowed,
            } => {
                write!(f, "element count {declared} exceeds limit {max_allowed}")
            }
            Self::UnexpectedSectionId { expected, actual } => {
                write!(f, "expected section {expected}, found {actual}")
            }
            Self::UnexpectedSectionFlags { section_id, flags } => {
                write!(f, "section {section_id} has unknown flags 0x{flags:02x}")
            }
            Self::NonZeroSectionReserved { section_id, bytes } => write!(
                f,
                "section {section_id} reserved bytes must be zero, got {bytes:02x?}"
            ),
            Self::ProfileScalarWidthMismatch {
                expected,
                remaining,
            } => write!(
                f,
                "profile requires {expected} scalar bytes, only {remaining} remaining"
            ),
            Self::EvenCircleTail { r_rand } => {
                write!(f, "Circle randomizer tail {r_rand} must be odd")
            }
            Self::InvalidUtf8OrUri => write!(f, "invalid length-prefixed UTF-8 URI"),
            Self::ZeroElementWidth => write!(f, "wire elements must consume at least one byte"),
            Self::NonCanonicalM31 { raw } => write!(f, "non-canonical M31 value {raw}"),
            Self::TrailingPayloadBytes { remaining } => {
                write!(f, "{remaining} trailing payload bytes")
            }
            Self::TrailingSectionBytes {
                section_id,
                remaining,
            } => {
                write!(f, "{remaining} trailing bytes in section {section_id}")
            }
            Self::PayloadLengthMismatch { declared, actual } => write!(
                f,
                "payload length mismatch: header declares {} bytes, got {} bytes",
                declared, actual
            ),
        }
    }
}

impl std::error::Error for WireError {}

/// Forward-only reader over an untrusted artifact or section body.
pub struct WireCursor<'a> {
    buf: &'a [u8],
    next_section_id: u8,
}

impl<'a> WireCursor<'a> {
    /// Starts reading at the first byte. Section envelopes start at ID zero.
    pub const fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            next_section_id: 0,
        }
    }

    /// Returns the number of unread bytes.
    pub const fn remaining(&self) -> usize {
        self.buf.len()
    }

    /// Returns a read-only view of the unread bytes without advancing the cursor.
    pub const fn remaining_bytes(&self) -> &'a [u8] {
        self.buf
    }

    /// Requires exact consumption. Supply the section ID for an inner cursor.
    pub fn ensure_empty(&self, section_id: Option<u8>) -> Result<(), WireError> {
        let remaining = self.remaining();
        if remaining == 0 {
            Ok(())
        } else if let Some(section_id) = section_id {
            Err(WireError::TrailingSectionBytes {
                section_id,
                remaining,
            })
        } else {
            Err(WireError::TrailingPayloadBytes { remaining })
        }
    }

    /// Consumes exactly `n` bytes or reports the number still available.
    pub fn read_exact(&mut self, n: usize) -> Result<&'a [u8], WireError> {
        if n > self.remaining() {
            return Err(WireError::UnexpectedEof {
                needed: n,
                remaining: self.remaining(),
            });
        }
        let (bytes, rest) = self.buf.split_at(n);
        self.buf = rest;
        Ok(bytes)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], WireError> {
        let mut bytes = [0; N];
        bytes.copy_from_slice(self.read_exact(N)?);
        Ok(bytes)
    }

    /// Reads an unsigned byte.
    pub fn read_u8(&mut self) -> Result<u8, WireError> {
        Ok(self.read_exact(1)?[0])
    }

    /// Reads a little-endian 16-bit integer.
    pub fn read_u16(&mut self) -> Result<u16, WireError> {
        Ok(u16::from_le_bytes(self.read_array()?))
    }

    /// Reads a little-endian 32-bit integer.
    pub fn read_u32(&mut self) -> Result<u32, WireError> {
        Ok(u32::from_le_bytes(self.read_array()?))
    }

    /// Reads a little-endian 64-bit integer.
    pub fn read_u64(&mut self) -> Result<u64, WireError> {
        Ok(u64::from_le_bytes(self.read_array()?))
    }

    /// Reads the 64 bytes of a SHA-512 digest or Merkle salt.
    pub fn read_digest512(&mut self) -> Result<[u8; 64], WireError> {
        self.read_array()
    }

    /// Reads one canonical M31 limb. Values at or above the modulus are rejected.
    pub fn read_m31(&mut self) -> Result<M31, WireError> {
        let raw = self.read_u32()?;
        M31::from_canonical_checked(raw).ok_or(WireError::NonCanonicalM31 { raw })
    }

    /// Reads the twelve canonical limbs of an extension element in basis order.
    pub fn read_ext12(&mut self) -> Result<Ext12M31, WireError> {
        let mut limbs = [M31::ZERO; 12];
        for limb in &mut limbs {
            *limb = self.read_m31()?;
        }
        Ok(Ext12M31::from_m31_limbs(limbs))
    }

    /// Reads the field width selected by header byte 5. All limbs must be canonical.
    pub fn read_ext_scalar(&mut self, profile: ArithmeticProfile) -> Result<ExtScalar, WireError> {
        let width = match profile {
            ArithmeticProfile::ExactCqis16M31Td => 64,
            ArithmeticProfile::ExactCqis12M31WorldB
            | ArithmeticProfile::NativeFp8Ziv
            | ArithmeticProfile::NativeBf16Ziv
            | ArithmeticProfile::NativeMxfp4Ziv => 48,
        };
        if self.remaining() < width {
            return Err(WireError::ProfileScalarWidthMismatch {
                expected: width,
                remaining: self.remaining(),
            });
        }
        if width == 48 {
            return Ok(ExtScalar::Ext12(self.read_ext12()?));
        }
        let mut limbs = [M31::ZERO; 16];
        for limb in &mut limbs {
            *limb = self.read_m31()?;
        }
        Ok(ExtScalar::Ext16(Ext16M31::from_m31_limbs(limbs)))
    }

    /// Reads a u16-length-prefixed UTF-8 URI bounded by both `max_bytes` and 1024 bytes.
    /// Validates percent escapes once and rejects NUL and parent path segments
    /// in both literal and escaped form. Returns the original URI for the host resolver.
    pub fn read_uri(&mut self, max_bytes: usize) -> Result<&'a str, WireError> {
        let n = usize::from(self.read_u16()?);
        if n > max_bytes.min(1024) {
            return Err(WireError::InvalidUtf8OrUri);
        }
        let uri =
            core::str::from_utf8(self.read_exact(n)?).map_err(|_| WireError::InvalidUtf8OrUri)?;
        validate_uri(uri, max_bytes)?;
        Ok(uri)
    }

    /// Reads the next contiguous v1 section and returns its flags and bounded body.
    /// Call `body.ensure_empty(Some(id))` after decoding the section. The artifact
    /// decoder determines the section count and then calls `ensure_empty(None)`.
    pub fn read_section(&mut self, expected_id: u8) -> Result<(u8, WireCursor<'a>), WireError> {
        self.read_section_allowing_flags(expected_id, 0)
    }

    /// Reads an envelope whose caller implements the specified section-local flag bits.
    pub fn read_section_allowing_flags(
        &mut self,
        expected_id: u8,
        allowed_flags: u8,
    ) -> Result<(u8, WireCursor<'a>), WireError> {
        if self.next_section_id > 5 && self.remaining() != 0 {
            return Err(WireError::TrailingPayloadBytes {
                remaining: self.remaining(),
            });
        }
        if expected_id != self.next_section_id {
            return Err(WireError::UnexpectedSectionId {
                expected: self.next_section_id,
                actual: expected_id,
            });
        }
        let mut envelope = Self::new(self.buf);
        let id = envelope.read_u8()?;
        if id != expected_id {
            return Err(WireError::UnexpectedSectionId {
                expected: expected_id,
                actual: id,
            });
        }
        let flags = envelope.read_u8()?;
        if flags & !allowed_flags != 0 {
            return Err(WireError::UnexpectedSectionFlags {
                section_id: id,
                flags,
            });
        }
        let reserved = envelope.read_array()?;
        if reserved != [0, 0] {
            return Err(WireError::NonZeroSectionReserved {
                section_id: id,
                bytes: reserved,
            });
        }
        let n = envelope.read_u32()? as usize;
        let body = envelope.read_exact(n)?;
        self.buf = envelope.buf;
        self.next_section_id += 1;
        Ok((flags, Self::new(body)))
    }

    /// Check the count limit and available encoded bytes before decoding any element.
    pub fn read_count_bounded(
        &mut self,
        max_len: usize,
        min_elem_wire_bytes: usize,
    ) -> Result<usize, WireError> {
        if min_elem_wire_bytes == 0 {
            return Err(WireError::ZeroElementWidth);
        }
        let len = self.read_u32()? as usize;
        if len > max_len {
            return Err(WireError::VectorLengthExceeded {
                declared: len,
                max_allowed: max_len,
            });
        }
        let remaining = self.remaining();
        if len > remaining / min_elem_wire_bytes {
            return Err(WireError::UnexpectedEof {
                needed: len.saturating_mul(min_elem_wire_bytes),
                remaining,
            });
        }
        Ok(len)
    }

    /// Reads a count-prefixed sequence, preflighting its minimum encoded size before allocation.
    pub fn read_vec_bounded<T>(
        &mut self,
        max_len: usize,
        min_elem_wire_bytes: usize,
        mut decode_elem: impl FnMut(&mut Self) -> Result<T, WireError>,
    ) -> Result<Vec<T>, WireError> {
        let len = self.read_count_bounded(max_len, min_elem_wire_bytes)?;
        (0..len).map(|_| decode_elem(self)).collect()
    }
}

/// Validates the canonical UTF-8 URI content shared by manifest readers and writers.
pub fn validate_uri(uri: &str, max_bytes: usize) -> Result<(), WireError> {
    if uri.len() > max_bytes.min(1024) {
        return Err(WireError::InvalidUtf8OrUri);
    }
    let mut bytes = uri.bytes();
    let mut decoded_path = Vec::with_capacity(uri.len());
    let mut in_path = true;
    while let Some(byte) = bytes.next() {
        if matches!(byte, b'?' | b'#') {
            in_path = false;
        }
        let decoded = if byte == b'%' {
            let mut nibble = || {
                bytes
                    .next()
                    .and_then(|b| char::from(b).to_digit(16))
                    .ok_or(WireError::InvalidUtf8OrUri)
            };
            ((nibble()? << 4) | nibble()?) as u8
        } else {
            byte
        };
        if decoded == 0 {
            return Err(WireError::InvalidUtf8OrUri);
        }
        if in_path {
            decoded_path.push(decoded);
        }
    }
    if decoded_path
        .split(|byte| matches!(byte, b'/' | b'\\'))
        .any(|part| part == b"..")
    {
        return Err(WireError::InvalidUtf8OrUri);
    }
    Ok(())
}

/// 16-byte `.obp` (`OBRO`) proof header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObroHeader {
    pub version: u8,
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub payload_len: u64,
}

impl ObroHeader {
    pub fn new(profile: ArithmeticProfile, flags: RegimeFlags, payload_len: u64) -> Self {
        Self {
            version: PROTOCOL_VERSION_V1,
            profile,
            flags,
            payload_len,
        }
    }

    pub fn encode(self) -> [u8; WIRE_HEADER_LEN] {
        let mut out = [0u8; WIRE_HEADER_LEN];
        out[0..4].copy_from_slice(&OBRO_MAGIC);
        out[4] = self.version;
        out[5] = self.profile as u8;
        out[6] = self.flags.bits();
        out[7] = 0x00;
        out[8..16].copy_from_slice(&self.payload_len.to_le_bytes());
        out
    }

    pub fn decode_prefix(buf: &[u8], require_zk_tv0: bool) -> Result<(Self, &[u8]), WireError> {
        Self::decode_prefix_with_limits(buf, require_zk_tv0, &WireLimits::default())
    }

    pub fn decode_prefix_with_limits<'a>(
        buf: &'a [u8],
        require_zk_tv0: bool,
        limits: &WireLimits,
    ) -> Result<(Self, &'a [u8]), WireError> {
        Self::decode_version(buf, require_zk_tv0, limits, PROTOCOL_VERSION_V1)
    }

    /// Strict header and transport checks for the V2 private inference prefix.
    pub fn decode_private_v2_prefix<'a>(
        buf: &'a [u8],
        limits: &WireLimits,
    ) -> Result<(Self, &'a [u8]), WireError> {
        Self::decode_version(buf, true, limits, PROTOCOL_VERSION_V2)
    }

    fn decode_version<'a>(
        buf: &'a [u8],
        require_zk_tv0: bool,
        limits: &WireLimits,
        version: u8,
    ) -> Result<(Self, &'a [u8]), WireError> {
        let (hdr, rest) = decode_raw(buf, OBRO_MAGIC, version, limits.max_obp_bytes)?;
        if require_zk_tv0 && !hdr.flags.contains(RegimeFlags::ZK_TV0) {
            return Err(WireError::MissingMandatoryZkTv0Flag);
        }
        Ok((hdr, rest))
    }
}

/// 16-byte `.obm` (`OBRM`) certified model header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObrmHeader {
    pub version: u8,
    pub profile: ArithmeticProfile,
    pub flags: RegimeFlags,
    pub payload_len: u64,
}

impl ObrmHeader {
    pub fn new(profile: ArithmeticProfile, flags: RegimeFlags, payload_len: u64) -> Self {
        Self {
            version: PROTOCOL_VERSION_V1,
            profile,
            flags,
            payload_len,
        }
    }

    pub fn encode(self) -> [u8; WIRE_HEADER_LEN] {
        let mut out = [0u8; WIRE_HEADER_LEN];
        out[0..4].copy_from_slice(&OBRM_MAGIC);
        out[4] = self.version;
        out[5] = self.profile as u8;
        out[6] = self.flags.bits();
        out[7] = 0x00;
        out[8..16].copy_from_slice(&self.payload_len.to_le_bytes());
        out
    }

    pub fn decode_prefix(buf: &[u8]) -> Result<(Self, &[u8]), WireError> {
        Self::decode_prefix_with_limits(buf, &WireLimits::default())
    }

    pub fn decode_prefix_with_limits<'a>(
        buf: &'a [u8],
        limits: &WireLimits,
    ) -> Result<(Self, &'a [u8]), WireError> {
        let (hdr, rest) = decode_raw(buf, OBRM_MAGIC, PROTOCOL_VERSION_V1, limits.max_obm_bytes)?;
        Ok((
            Self {
                version: hdr.version,
                profile: hdr.profile,
                flags: hdr.flags,
                payload_len: hdr.payload_len,
            },
            rest,
        ))
    }
}

fn decode_raw(
    buf: &[u8],
    expected_magic: [u8; 4],
    expected_version: u8,
    max_bytes: usize,
) -> Result<(ObroHeader, &[u8]), WireError> {
    if buf.len() < WIRE_HEADER_LEN {
        return Err(WireError::BufferTooShort { actual: buf.len() });
    }
    if buf.len() > max_bytes {
        return Err(WireError::PayloadExceedsMaxSize {
            declared: buf.len() as u64,
            max_allowed: max_bytes,
        });
    }
    let mut magic = [0u8; 4];
    magic.copy_from_slice(&buf[0..4]);
    if magic != expected_magic {
        return Err(WireError::InvalidMagic {
            expected: expected_magic,
            actual: magic,
        });
    }
    let version = buf[4];
    if version != expected_version {
        return Err(WireError::UnsupportedVersion { version });
    }
    let profile =
        ArithmeticProfile::from_u8(buf[5]).ok_or(WireError::UnknownProfile { profile: buf[5] })?;
    let flags = RegimeFlags::from_bits_checked(buf[6])
        .ok_or(WireError::InvalidRegimeFlags { flags: buf[6] })?;
    if buf[7] != 0x00 {
        return Err(WireError::NonZeroReservedByte { byte: buf[7] });
    }
    let mut len_bytes = [0u8; 8];
    len_bytes.copy_from_slice(&buf[8..16]);
    let payload_len = u64::from_le_bytes(len_bytes);
    let payload = &buf[WIRE_HEADER_LEN..];
    if payload.len() as u64 != payload_len {
        return Err(WireError::PayloadLengthMismatch {
            declared: payload_len,
            actual: payload.len() as u64,
        });
    }
    Ok((
        ObroHeader {
            version,
            profile,
            flags,
            payload_len,
        },
        payload,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn little_endian_canonical_primitives() {
        let bytes = (0..80u8).collect::<Vec<_>>();
        let mut cur = WireCursor::new(&bytes);
        assert_eq!(cur.read_u8(), Ok(0));
        assert_eq!(cur.read_u16(), Ok(0x0201));
        assert_eq!(cur.read_u32(), Ok(0x0605_0403));
        assert_eq!(cur.read_u64(), Ok(0x0e0d_0c0b_0a09_0807));
        assert_eq!(cur.read_digest512().unwrap().as_slice(), &bytes[15..79]);
        assert_eq!(cur.read_u8(), Ok(79));
        assert_eq!(cur.ensure_empty(None), Ok(()));
        for raw in [crate::M31_PRIME, 1 << 31, u32::MAX] {
            assert_eq!(
                WireCursor::new(&raw.to_le_bytes()).read_m31(),
                Err(WireError::NonCanonicalM31 { raw })
            );
        }

        for profile in [
            ArithmeticProfile::ExactCqis12M31WorldB,
            ArithmeticProfile::NativeFp8Ziv,
            ArithmeticProfile::NativeBf16Ziv,
            ArithmeticProfile::NativeMxfp4Ziv,
        ] {
            let bytes = Ext12M31::W.to_le_bytes();
            let mut cur = WireCursor::new(&bytes);
            assert_eq!(
                cur.read_ext_scalar(profile),
                Ok(ExtScalar::Ext12(Ext12M31::W))
            );
            assert_eq!(cur.remaining(), 0);
        }
        let profile = ArithmeticProfile::ExactCqis16M31Td;
        let mut bytes = Ext16M31::Z.to_le_bytes();
        let mut cur = WireCursor::new(&bytes);
        assert_eq!(
            cur.read_ext_scalar(profile),
            Ok(ExtScalar::Ext16(Ext16M31::Z))
        );
        assert_eq!(cur.remaining(), 0);
        assert_eq!(
            WireCursor::new(&bytes[..48]).read_ext_scalar(profile),
            Err(WireError::ProfileScalarWidthMismatch {
                expected: 64,
                remaining: 48
            })
        );
        bytes[60..].copy_from_slice(&crate::M31_PRIME.to_le_bytes());
        assert_eq!(
            WireCursor::new(&bytes).read_ext_scalar(profile),
            Err(WireError::NonCanonicalM31 {
                raw: crate::M31_PRIME
            })
        );
    }

    #[test]
    fn section_envelopes_bound_each_body_and_require_consecutive_ids() {
        let wire = [0, 0, 0, 0, 1, 0, 0, 0, 42, 1, 0, 0, 0, 0, 0, 0, 0, 0xff];
        let mut cur = WireCursor::new(&wire);
        let (flags, mut first) = cur.read_section(0).unwrap();
        assert_eq!(flags, 0);
        assert_eq!(
            first.ensure_empty(Some(0)),
            Err(WireError::TrailingSectionBytes {
                section_id: 0,
                remaining: 1
            })
        );
        assert_eq!(first.read_u8(), Ok(42));
        assert_eq!(first.ensure_empty(Some(0)), Ok(()));
        assert!(first.read_u8().is_err());
        assert!(cur.read_section(0).is_err());
        assert!(cur.read_section(2).is_err());
        cur.read_section(1)
            .unwrap()
            .1
            .ensure_empty(Some(1))
            .unwrap();
        assert_eq!(
            cur.ensure_empty(None),
            Err(WireError::TrailingPayloadBytes { remaining: 1 })
        );

        for (offset, value, error) in [
            (
                0,
                1,
                WireError::UnexpectedSectionId {
                    expected: 0,
                    actual: 1,
                },
            ),
            (
                1,
                1,
                WireError::UnexpectedSectionFlags {
                    section_id: 0,
                    flags: 1,
                },
            ),
            (
                2,
                1,
                WireError::NonZeroSectionReserved {
                    section_id: 0,
                    bytes: [1, 0],
                },
            ),
            (
                3,
                1,
                WireError::NonZeroSectionReserved {
                    section_id: 0,
                    bytes: [0, 1],
                },
            ),
            (
                4,
                2,
                WireError::UnexpectedEof {
                    needed: 2,
                    remaining: 1,
                },
            ),
        ] {
            let mut bad = wire[..9].to_vec();
            bad[offset] = value;
            assert_eq!(WireCursor::new(&bad).read_section(0).err(), Some(error));
        }
        let mut duplicate = wire;
        duplicate[9] = 0;
        let mut cur = WireCursor::new(&duplicate);
        cur.read_section(0).unwrap();
        assert_eq!(
            cur.read_section(1).err(),
            Some(WireError::UnexpectedSectionId {
                expected: 1,
                actual: 0
            })
        );
    }

    #[test]
    fn rejects_length_bomb_before_vector_decoder_runs() {
        let bytes = [0xff; 64];
        assert_eq!(
            WireCursor::new(&bytes).read_vec_bounded::<u8>(4096, 1, |_| panic!(
                "unexpected allocation or element decode"
            )),
            Err(WireError::VectorLengthExceeded {
                declared: u32::MAX as usize,
                max_allowed: 4096
            })
        );
    }

    #[test]
    fn uri_is_bounded_utf8_without_nul_or_parent_segments() {
        fn wire(bytes: &[u8]) -> Vec<u8> {
            let mut wire = (bytes.len() as u16).to_le_bytes().to_vec();
            wire.extend_from_slice(bytes);
            wire
        }
        let good = "file:///data/朧..v1/weights%20shard?name=../x";
        assert_eq!(
            WireCursor::new(&wire(good.as_bytes())).read_uri(512),
            Ok(good)
        );
        for bad in [
            b"../data".as_slice(),
            b"data/..",
            b"data/../weights",
            b"data/..?v=1",
            b"dir/%2e%2E/file",
            b"dir%2f.%2e%5cfile",
            b"dir%3f/%2e%2e/file",
            b"x?q=%00",
            b"x%2",
            b"x%zz",
            b"data\\..\\weights",
            b"data\0",
            &[0xff],
        ] {
            assert_eq!(
                WireCursor::new(&wire(bad)).read_uri(512),
                Err(WireError::InvalidUtf8OrUri)
            );
        }
        let at_limit = wire(&[b'a'; 1024]);
        assert!(WireCursor::new(&at_limit).read_uri(1024).is_ok());
        assert_eq!(
            WireCursor::new(&at_limit).read_uri(512),
            Err(WireError::InvalidUtf8OrUri)
        );
        assert_eq!(
            WireCursor::new(&wire(&[b'a'; 1025])).read_uri(usize::MAX),
            Err(WireError::InvalidUtf8OrUri)
        );
    }

    #[test]
    fn cursor_validates_length_and_remaining_bytes_before_decoding() {
        let bytes = [2, 0, 0, 0, 42, 0, 0, 0, 21, 0, 0, 0];
        let mut cur = WireCursor::new(&bytes);
        assert_eq!(
            cur.read_vec_bounded(2, 4, WireCursor::read_u32).unwrap(),
            [42, 21]
        );
        assert_eq!(cur.ensure_empty(None), Ok(()));
        assert_eq!(
            WireCursor::new(&bytes).read_count_bounded(1, 4),
            Err(WireError::VectorLengthExceeded {
                declared: 2,
                max_allowed: 1
            })
        );
        assert_eq!(
            WireCursor::new(&bytes[..11])
                .read_vec_bounded::<u32>(2, 4, |_| panic!("decoder invoked before preflight")),
            Err(WireError::UnexpectedEof {
                needed: 8,
                remaining: 7
            })
        );
        assert!(WireCursor::new(&bytes)
            .read_count_bounded(2, usize::MAX)
            .is_err());
    }

    #[test]
    fn cursor_rejects_noncanonical_extension_limb() {
        let mut bytes = Ext12M31::W.to_le_bytes();
        assert_eq!(WireCursor::new(&bytes).read_ext12(), Ok(Ext12M31::W));
        bytes[44..].copy_from_slice(&crate::M31_PRIME.to_le_bytes());
        assert_eq!(
            WireCursor::new(&bytes).read_ext12(),
            Err(WireError::NonCanonicalM31 {
                raw: crate::M31_PRIME
            })
        );
    }

    #[test]
    fn artifact_byte_limits_include_the_header() {
        let limits = WireLimits {
            max_obp_bytes: 16,
            max_obm_bytes: 16,
            ..Default::default()
        };
        let profile = ArithmeticProfile::ExactCqis12M31WorldB;
        let flags = RegimeFlags::default_zk_cached();
        let short = ObroHeader::new(profile, flags, 0).encode();
        assert!(ObroHeader::decode_prefix_with_limits(&short, true, &limits).is_ok());
        let mut proof = Vec::from(ObroHeader::new(profile, flags, 1).encode());
        proof.push(0);
        let mut model = Vec::from(ObrmHeader::new(profile, flags, 1).encode());
        model.push(0);
        let expected = WireError::PayloadExceedsMaxSize {
            declared: 17,
            max_allowed: 16,
        };
        assert_eq!(
            ObroHeader::decode_prefix_with_limits(&proof, true, &limits).unwrap_err(),
            expected
        );
        assert_eq!(
            ObrmHeader::decode_prefix_with_limits(&model, &limits).unwrap_err(),
            expected
        );
    }

    #[test]
    fn obro_and_obrm_roundtrip_and_tamper_rejection() {
        let payload = b"sample-proof-payload";
        let hdr = ObroHeader::new(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::default_zk_cached(),
            payload.len() as u64,
        );
        let mut wire = Vec::from(hdr.encode());
        wire.extend_from_slice(payload);

        let (decoded, body) = ObroHeader::decode_prefix(&wire, true).unwrap();
        assert_eq!(decoded, hdr);
        assert_eq!(body, payload);

        // Tamper reserved byte[7].
        let mut bad_res = wire.clone();
        bad_res[7] = 0x01;
        assert_eq!(
            ObroHeader::decode_prefix(&bad_res, true),
            Err(WireError::NonZeroReservedByte { byte: 0x01 })
        );

        // Tamper magic.
        let mut bad_magic = wire.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            ObroHeader::decode_prefix(&bad_magic, true),
            Err(WireError::InvalidMagic { .. })
        ));
    }
}
