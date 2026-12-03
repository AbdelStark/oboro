//! 16-byte wire headers for `.obp` (`OBRO` proof) and `.obm` (`OBRM` certified model) artifacts.
//!
//! Layout (`16` bytes fixed prefix):
//! - `0..4`: `"OBRO"` (`[0x4F, 0x42, 0x52, 0x4F]`) or `"OBRM"` (`[0x4F, 0x42, 0x52, 0x4D]`)
//! - `4`: `0x01` (`PROTOCOL_VERSION_V1`)
//! - `5`: `ArithmeticProfile` (`0x01..=0x05`)
//! - `6`: `RegimeFlags` bitmask (`M_CACHED`, `B_SYNC`, `ACTIVE_MOE`, `ZK_TV0`)
//! - `7`: `0x00` reserved (strictly enforced zero; non-zero rejected)
//! - `8..16`: `u64` little-endian payload byte length

use crate::{Ext12M31, M31};
use core::fmt;

pub const OBRO_MAGIC: [u8; 4] = *b"OBRO";
pub const OBRM_MAGIC: [u8; 4] = *b"OBRM";
pub const PROTOCOL_VERSION_V1: u8 = 0x01;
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

/// Public inputs for a proof over the supplied model certificate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicStatement<C> {
    pub model: C,
    pub epoch_index: u32,
    pub public_io_digest: [u8; 64],
    pub world_b_numerator: u64,
}

/// RFC-0001 limits for untrusted artifacts. Byte caps include the fixed header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WireLimits {
    pub max_obp_bytes: usize,
    pub max_obm_bytes: usize,
    pub max_batch_size: u16,
    pub max_sumcheck_rounds: u8,
    pub max_sumcheck_blocks: usize,
    pub max_q44_siblings: usize,
    pub max_q44_unique_leaves: usize,
    pub max_active_rows: u32,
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

#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WireError {
    BufferTooShort { actual: usize },
    InvalidMagic { expected: [u8; 4], actual: [u8; 4] },
    UnsupportedVersion { version: u8 },
    UnknownProfile { profile: u8 },
    InvalidRegimeFlags { flags: u8 },
    MissingMandatoryZkTv0Flag,
    NonZeroReservedByte { byte: u8 },
    PayloadLengthMismatch { declared: u64, actual: u64 },
    PayloadTooLarge { declared: u64, max_allowed: usize },
    UnexpectedEof { needed: usize, remaining: usize },
    VectorLengthExceeded { declared: usize, max_allowed: usize },
    ZeroElementWidth,
    NonCanonicalM31 { raw: u32 },
    TrailingPayloadBytes { remaining: usize },
    TrailingSectionBytes { section_id: u8, remaining: usize },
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
            Self::MissingMandatoryZkTv0Flag => {
                write!(f, "ZK proof header missing mandatory ZK_TV0 flag (bit 3)")
            }
            Self::NonZeroReservedByte { byte } => {
                write!(f, "reserved header byte[7] must be 0x00, got 0x{byte:02x}")
            }
            Self::PayloadTooLarge {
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
}

impl<'a> WireCursor<'a> {
    pub const fn new(buf: &'a [u8]) -> Self {
        Self { buf }
    }

    pub const fn remaining(&self) -> usize {
        self.buf.len()
    }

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

    pub fn read_u8(&mut self) -> Result<u8, WireError> {
        Ok(self.read_exact(1)?[0])
    }

    pub fn read_u16(&mut self) -> Result<u16, WireError> {
        Ok(u16::from_le_bytes(self.read_array()?))
    }

    pub fn read_u32(&mut self) -> Result<u32, WireError> {
        Ok(u32::from_le_bytes(self.read_array()?))
    }

    pub fn read_u64(&mut self) -> Result<u64, WireError> {
        Ok(u64::from_le_bytes(self.read_array()?))
    }

    pub fn read_digest512(&mut self) -> Result<[u8; 64], WireError> {
        self.read_array()
    }

    pub fn read_m31(&mut self) -> Result<M31, WireError> {
        let raw = self.read_u32()?;
        M31::from_canonical_checked(raw).ok_or(WireError::NonCanonicalM31 { raw })
    }

    pub fn read_ext12(&mut self) -> Result<Ext12M31, WireError> {
        let mut limbs = [M31::ZERO; 12];
        for limb in &mut limbs {
            *limb = self.read_m31()?;
        }
        Ok(Ext12M31::from_m31_limbs(limbs))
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
        let (hdr, rest) = decode_raw(buf, OBRO_MAGIC, limits.max_obp_bytes)?;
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
        let (hdr, rest) = decode_raw(buf, OBRM_MAGIC, limits.max_obm_bytes)?;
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
    max_bytes: usize,
) -> Result<(ObroHeader, &[u8]), WireError> {
    if buf.len() < WIRE_HEADER_LEN {
        return Err(WireError::BufferTooShort { actual: buf.len() });
    }
    if buf.len() > max_bytes {
        return Err(WireError::PayloadTooLarge {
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
    if version != PROTOCOL_VERSION_V1 {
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
        let expected = WireError::PayloadTooLarge {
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
