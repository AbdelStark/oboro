//! RFC-0001 Section 0 public statement anchor.

use super::{ArithmeticProfile, ObroHeader, RegimeFlags, WireCursor, WireError, WireLimits};
use crate::WORLD_B_MAX_TOTAL_NUMERATOR;

mod escrow;
mod private_v2;
pub use escrow::{bucket_padded_t_act, IoCommitmentV1, PZK_PAD_WORD};
pub use private_v2::{PrivateInferenceInputV2, PrivateTokenSourceV2};

pub(super) const MAX_TOKENS: u32 = 1 << 20;
const FIXED_BODY_BYTES: usize = 2 * 32 + 8 + 2 + 3 * 4 + 8 + 7 * 64 + 2;

fn invalid(reason: &'static str) -> WireError {
    WireError::InvalidRegimeCombination { reason }
}

/// Privacy regime for expert routing, bound to the header's MoE and ZK flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MoeSubMode {
    /// Dense inference without expert routing.
    DenseNone = 0,
    /// All expert commitments remain bound and selection remains private.
    MoePrivateZk = 1,
    /// Public audit of the selected experts.
    MoeActiveTouch = 2,
}

impl TryFrom<u8> for MoeSubMode {
    type Error = WireError;
    fn try_from(raw: u8) -> Result<Self, WireError> {
        match raw {
            0 => Ok(Self::DenseNone),
            1 => Ok(Self::MoePrivateZk),
            2 => Ok(Self::MoeActiveTouch),
            _ => Err(invalid("unknown MoE sub-mode")),
        }
    }
}

/// Wire tag describing how each request binds its prompt and checked outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum IoBindingMode {
    /// Prompt token IDs and checked output claims appear in the Section 0 descriptor.
    PPub = 1,
    /// Section 0 carries a salted private IO commitment and public length bucket.
    /// The escrow holder can check the token stream using [`IoCommitmentV1::verify_preimage`].
    PZk = 2,
}

impl TryFrom<u8> for IoBindingMode {
    type Error = WireError;
    fn try_from(raw: u8) -> Result<Self, WireError> {
        match raw {
            1 => Ok(Self::PPub),
            2 => Ok(Self::PZk),
            _ => Err(invalid("unknown IO binding mode")),
        }
    }
}

/// Public IO for a single request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicRequestIo {
    /// Token IDs in prompt order.
    pub prompt_tokens: Vec<u32>,
    /// Checked (output position, token ID) pairs in statement order.
    pub checked_claims: Vec<(u32, u32)>,
}

/// Public descriptor for a request with private IO.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrivateRequestIo {
    /// SHA-512 commitment to salted request IO under [`IoCommitmentV1`].
    pub io_commitment: [u8; 64],
    /// Public padded token count. The verifier must check membership in its configured buckets.
    pub padded_t_act: u32,
}

/// Batch-wide IO mode and its request-ordered descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IoDescriptors {
    /// One public token descriptor per request.
    PPub(Vec<PublicRequestIo>),
    /// One commitment descriptor per request.
    PZk(Vec<PrivateRequestIo>),
}

/// Canonical public inputs of an RFC-0001 sectioned proof.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublicStatement {
    /// Proving session identifier.
    pub session_id: [u8; 32],
    /// Prefix-trie causal edge identifier.
    pub trie_edge_id: [u8; 32],
    /// Model epoch index, checked against the manifest during verification.
    pub e_epoch: u64,
    /// Newly proved tokens per request.
    pub t_new: u32,
    /// Prior KV-cache length, aligned to a 1024-token boundary.
    pub t_ctx: u32,
    /// Number of checked positions per request.
    pub t_chk: u32,
    /// Declared GR-4 numerator, re-derived by the verifier.
    pub world_b_numerator: u64,
    /// Digest of the verifier-visible model manifest.
    pub model_manifest_digest: [u8; 64],
    /// Static IR graph and architecture digest.
    pub ir_static_digest: [u8; 64],
    /// Static lookup table digest.
    pub lut_digest: [u8; 64],
    /// Broadcast RoPE commitment.
    pub rope_2d_root: [u8; 64],
    /// System-prompt KV prefix root.
    pub kv_sys_root: [u8; 64],
    /// Prior-turn KV root.
    pub kv_prev_root: [u8; 64],
    /// Resulting post-turn KV root.
    pub kv_next_root: [u8; 64],
    /// Dense or routed privacy regime.
    pub moe_sub_mode: MoeSubMode,
    /// IO commitments or public claims for every request.
    pub io_descriptors: IoDescriptors,
}

impl PublicStatement {
    /// Number of requests encoded in this anchor.
    pub fn batch_size(&self) -> usize {
        match &self.io_descriptors {
            IoDescriptors::PPub(requests) => requests.len(),
            IoDescriptors::PZk(requests) => requests.len(),
        }
    }

    /// The common tag for all request descriptors.
    pub fn io_mode(&self) -> IoBindingMode {
        match self.io_descriptors {
            IoDescriptors::PPub(_) => IoBindingMode::PPub,
            IoDescriptors::PZk(_) => IoBindingMode::PZk,
        }
    }

    /// Checks each P-ZK descriptor against the default V1 escrow bucket schedule.
    /// P-Pub descriptors have no private length buckets. The structural wire codec
    /// accepts other in-range sizes for callers with a separately configured policy.
    /// Escrow holders check token preimages separately.
    pub fn validate_pzk_buckets(&self) -> Result<(), WireError> {
        if let IoDescriptors::PZk(requests) = &self.io_descriptors {
            for request in requests {
                escrow::validate_bucket(request.padded_t_act)?;
            }
        }
        Ok(())
    }

    pub(crate) fn validate_geometry(
        &self,
        batch: usize,
        header: &ObroHeader,
        limits: &WireLimits,
    ) -> Result<(), WireError> {
        if header.version != super::PROTOCOL_VERSION_V1 {
            return Err(WireError::UnsupportedVersion {
                version: header.version,
            });
        }
        self.validate_dimensions(batch, header, limits)
    }

    fn validate_dimensions(
        &self,
        batch: usize,
        header: &ObroHeader,
        limits: &WireLimits,
    ) -> Result<(), WireError> {
        let max_batch = usize::from(limits.max_batch_size.min(64));
        if batch == 0 || batch > max_batch {
            return Err(invalid("batch size outside configured range"));
        }
        if batch == 1 && header.flags.contains(RegimeFlags::B_SYNC) {
            return Err(invalid("B-Sync requires multiple requests"));
        }
        if !(1..=MAX_TOKENS).contains(&self.t_new) || self.t_chk == 0 || self.t_chk > self.t_new {
            return Err(invalid("invalid new or checked token count"));
        }
        if self.t_ctx > MAX_TOKENS || self.t_ctx % 1024 != 0 {
            return Err(invalid("invalid KV-cache context length"));
        }
        if header.profile != ArithmeticProfile::ExactCqis16M31Td
            && self.world_b_numerator > WORLD_B_MAX_TOTAL_NUMERATOR
        {
            return Err(invalid("12-M31 World B numerator exceeds the GR-4 cap"));
        }
        let active = header.flags.contains(RegimeFlags::ACTIVE_MOE);
        if active != (self.moe_sub_mode != MoeSubMode::DenseNone) {
            return Err(invalid("MoE sub-mode disagrees with ACTIVE_MOE"));
        }
        if (self.moe_sub_mode == MoeSubMode::MoePrivateZk || self.io_mode() == IoBindingMode::PZk)
            && !header.flags.contains(RegimeFlags::ZK_TV0)
        {
            return Err(invalid("private routing or IO requires ZK_TV0"));
        }
        Ok(())
    }

    /// Decodes exactly one Section 0 body. The caller supplies its enclosing proof header.
    pub fn decode_section_body(
        mut body: WireCursor<'_>,
        header: &ObroHeader,
        limits: &WireLimits,
    ) -> Result<Self, WireError> {
        check_size(body.remaining() as u64, limits)?;
        let session_id = body.read_array()?;
        let trie_edge_id = body.read_array()?;
        let e_epoch = body.read_u64()?;
        let batch = usize::from(body.read_u16()?);
        let mut stmt = Self {
            session_id,
            trie_edge_id,
            e_epoch,
            t_new: body.read_u32()?,
            t_ctx: body.read_u32()?,
            t_chk: body.read_u32()?,
            world_b_numerator: body.read_u64()?,
            model_manifest_digest: body.read_digest512()?,
            ir_static_digest: body.read_digest512()?,
            lut_digest: body.read_digest512()?,
            rope_2d_root: body.read_digest512()?,
            kv_sys_root: body.read_digest512()?,
            kv_prev_root: body.read_digest512()?,
            kv_next_root: body.read_digest512()?,
            moe_sub_mode: body.read_u8()?.try_into()?,
            io_descriptors: match body.read_u8()?.try_into()? {
                IoBindingMode::PPub => IoDescriptors::PPub(Vec::new()),
                IoBindingMode::PZk => IoDescriptors::PZk(Vec::new()),
            },
        };
        stmt.validate_geometry(batch, header, limits)?;
        for _ in 0..batch {
            match &mut stmt.io_descriptors {
                IoDescriptors::PPub(requests) => {
                    let prompt_tokens =
                        body.read_vec_bounded(MAX_TOKENS as usize, 4, WireCursor::read_u32)?;
                    let checked_claims = body.read_vec_bounded(stmt.t_chk as usize, 8, |cur| {
                        Ok((cur.read_u32()?, cur.read_u32()?))
                    })?;
                    if checked_claims.len() != stmt.t_chk as usize {
                        return Err(invalid("checked claim count differs from t_chk"));
                    }
                    requests.push(PublicRequestIo {
                        prompt_tokens,
                        checked_claims,
                    });
                }
                IoDescriptors::PZk(requests) => {
                    let io_commitment = body.read_digest512()?;
                    let padded_t_act = body.read_u32()?;
                    validate_padding(padded_t_act)?;
                    requests.push(PrivateRequestIo {
                        io_commitment,
                        padded_t_act,
                    });
                }
            }
        }
        body.ensure_empty(Some(0))?;
        Ok(stmt)
    }

    /// Encodes the Section 0 body after validating the header flags, counts and byte budget.
    pub fn encode_section_body(
        &self,
        header: &ObroHeader,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, WireError> {
        let batch = self.batch_size();
        self.validate_geometry(batch, header, limits)?;
        let mut size = FIXED_BODY_BYTES as u64;
        match &self.io_descriptors {
            IoDescriptors::PPub(requests) => {
                for request in requests {
                    if request.checked_claims.len() != self.t_chk as usize {
                        return Err(invalid("checked claim count differs from t_chk"));
                    }
                    if request.prompt_tokens.len() > MAX_TOKENS as usize {
                        return Err(WireError::VectorLengthExceeded {
                            declared: request.prompt_tokens.len(),
                            max_allowed: MAX_TOKENS as usize,
                        });
                    }
                    size += 8 + 4 * request.prompt_tokens.len() as u64 + 8 * u64::from(self.t_chk);
                }
            }
            IoDescriptors::PZk(requests) => {
                size += batch as u64 * 68;
                for request in requests {
                    validate_padding(request.padded_t_act)?;
                }
            }
        }
        check_size(size, limits)?;
        let mut out = Vec::with_capacity(size as usize);
        self.encode_fixed_fields(&mut out);
        match &self.io_descriptors {
            IoDescriptors::PPub(requests) => {
                for request in requests {
                    out.extend_from_slice(&(request.prompt_tokens.len() as u32).to_le_bytes());
                    for token in &request.prompt_tokens {
                        out.extend_from_slice(&token.to_le_bytes());
                    }
                    out.extend_from_slice(&self.t_chk.to_le_bytes());
                    for (pos, token) in &request.checked_claims {
                        out.extend_from_slice(&pos.to_le_bytes());
                        out.extend_from_slice(&token.to_le_bytes());
                    }
                }
            }
            IoDescriptors::PZk(requests) => {
                for request in requests {
                    out.extend_from_slice(&request.io_commitment);
                    out.extend_from_slice(&request.padded_t_act.to_le_bytes());
                }
            }
        }
        Ok(out)
    }

    fn encode_fixed_fields(&self, out: &mut Vec<u8>) {
        let batch = self.batch_size();
        out.extend_from_slice(&self.session_id);
        out.extend_from_slice(&self.trie_edge_id);
        out.extend_from_slice(&self.e_epoch.to_le_bytes());
        out.extend_from_slice(&(batch as u16).to_le_bytes());
        out.extend_from_slice(&self.t_new.to_le_bytes());
        out.extend_from_slice(&self.t_ctx.to_le_bytes());
        out.extend_from_slice(&self.t_chk.to_le_bytes());
        out.extend_from_slice(&self.world_b_numerator.to_le_bytes());
        for digest in [
            &self.model_manifest_digest,
            &self.ir_static_digest,
            &self.lut_digest,
            &self.rope_2d_root,
            &self.kv_sys_root,
            &self.kv_prev_root,
            &self.kv_next_root,
        ] {
            out.extend_from_slice(digest);
        }
        out.push(self.moe_sub_mode as u8);
        out.push(self.io_mode() as u8);
    }
}

fn validate_padding(padded: u32) -> Result<(), WireError> {
    if !(1..=MAX_TOKENS).contains(&padded) {
        return Err(invalid("padded request length outside the supported range"));
    }
    Ok(())
}

fn check_size(body_bytes: u64, limits: &WireLimits) -> Result<(), WireError> {
    // At minimum the proof must also carry its header and this section envelope.
    let declared = body_bytes.saturating_add(16 + 8);
    if declared > limits.max_obp_bytes as u64 {
        return Err(WireError::PayloadExceedsMaxSize {
            declared,
            max_allowed: limits.max_obp_bytes,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(bits: u8) -> ObroHeader {
        ObroHeader::new(
            ArithmeticProfile::ExactCqis12M31WorldB,
            RegimeFlags::from_bits_checked(bits).unwrap(),
            0,
        )
    }

    fn public_statement() -> PublicStatement {
        PublicStatement {
            session_id: [1; 32],
            trie_edge_id: [2; 32],
            e_epoch: 0x0807_0605_0403_0201,
            t_new: 5,
            t_ctx: 1024,
            t_chk: 1,
            world_b_numerator: WORLD_B_MAX_TOTAL_NUMERATOR,
            model_manifest_digest: [3; 64],
            ir_static_digest: [4; 64],
            lut_digest: [5; 64],
            rope_2d_root: [6; 64],
            kv_sys_root: [7; 64],
            kv_prev_root: [8; 64],
            kv_next_root: [9; 64],
            moe_sub_mode: MoeSubMode::DenseNone,
            io_descriptors: IoDescriptors::PPub(vec![PublicRequestIo {
                prompt_tokens: vec![111, 222],
                checked_claims: vec![(3, 333)],
            }]),
        }
    }

    #[test]
    fn synced_statement_accepts_sixty_four_ordered_requests_and_rejects_sixty_five() {
        let limits = WireLimits::default();
        let hdr = header(RegimeFlags::B_SYNC | RegimeFlags::ZK_TV0);
        let mut stmt = public_statement();
        stmt.io_descriptors = IoDescriptors::PPub(
            (0..64)
                .map(|i| PublicRequestIo {
                    prompt_tokens: vec![111, 222 + i],
                    checked_claims: vec![(3, 333 + i)],
                })
                .collect(),
        );
        let mut bytes = stmt.encode_section_body(&hdr, &limits).unwrap();
        let decoded =
            PublicStatement::decode_section_body(WireCursor::new(&bytes), &hdr, &limits).unwrap();
        assert_eq!(decoded, stmt);
        assert_eq!(decoded.encode_section_body(&hdr, &limits).unwrap(), bytes);
        bytes[72..74].copy_from_slice(&65u16.to_le_bytes());
        assert!(matches!(
            PublicStatement::decode_section_body(WireCursor::new(&bytes), &hdr, &limits),
            Err(WireError::InvalidRegimeCombination {
                reason: "batch size outside configured range"
            })
        ));
    }

    #[test]
    fn section_zero_public_wire_layout_and_trailing_bytes() {
        let limits = WireLimits::default();
        let hdr = header(RegimeFlags::ZK_TV0);
        let stmt = public_statement();
        let mut bytes = stmt.encode_section_body(&hdr, &limits).unwrap();
        assert_eq!(&bytes[..32], &[1; 32]);
        assert_eq!(&bytes[32..64], &[2; 32]);
        assert_eq!(&bytes[64..74], &[1, 2, 3, 4, 5, 6, 7, 8, 1, 0]);
        assert_eq!(&bytes[74..86], &[5, 0, 0, 0, 0, 4, 0, 0, 1, 0, 0, 0]);
        for (i, digest) in bytes[94..542].chunks_exact(64).enumerate() {
            assert_eq!(digest, &[3 + i as u8; 64]);
        }
        assert_eq!(&bytes[542..544], &[0, 1]);
        let descriptor: Vec<u8> = [2u32, 111, 222, 1, 3, 333]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        assert_eq!(&bytes[544..], descriptor);
        assert_eq!(
            PublicStatement::decode_section_body(WireCursor::new(&bytes), &hdr, &limits),
            Ok(stmt)
        );
        bytes.push(0);
        assert_eq!(
            PublicStatement::decode_section_body(WireCursor::new(&bytes), &hdr, &limits),
            Err(WireError::TrailingSectionBytes {
                section_id: 0,
                remaining: 1
            })
        );
    }

    #[test]
    fn default_pzk_bucket_admission_is_stricter_than_wire_geometry() {
        let hdr = header(RegimeFlags::B_SYNC | RegimeFlags::ZK_TV0);
        let limits = WireLimits::default();
        let mut stmt = public_statement();
        assert!(stmt.validate_pzk_buckets().is_ok());
        let request = PrivateRequestIo {
            io_commitment: [42; 64],
            padded_t_act: 16,
        };
        for (last_bucket, admitted) in [(64, true), (32, false), (17, false)] {
            stmt.io_descriptors = IoDescriptors::PZk(vec![
                request.clone(),
                PrivateRequestIo {
                    padded_t_act: last_bucket,
                    ..request.clone()
                },
            ]);
            let bytes = stmt.encode_section_body(&hdr, &limits).unwrap();
            let decoded =
                PublicStatement::decode_section_body(WireCursor::new(&bytes), &hdr, &limits)
                    .unwrap();
            assert_eq!(decoded.validate_pzk_buckets().is_ok(), admitted);
        }
    }

    #[test]
    fn private_io_batch_contains_only_fixed_width_commitment_descriptors() {
        let mut stmt = public_statement();
        stmt.moe_sub_mode = MoeSubMode::MoePrivateZk;
        stmt.io_descriptors = IoDescriptors::PZk(vec![
            PrivateRequestIo {
                io_commitment: [42; 64],
                padded_t_act: 64,
            },
            PrivateRequestIo {
                io_commitment: [43; 64],
                padded_t_act: 256,
            },
        ]);
        let hdr = header(RegimeFlags::ZK_TV0 | RegimeFlags::ACTIVE_MOE | RegimeFlags::B_SYNC);
        let limits = WireLimits::default();
        let bytes = stmt.encode_section_body(&hdr, &limits).unwrap();
        assert_eq!(&bytes[72..74], &[2, 0]);
        assert_eq!(&bytes[542..544], &[1, 2]);
        assert_eq!(bytes.len(), 544 + 2 * 68);
        assert_eq!(
            PublicStatement::decode_section_body(WireCursor::new(&bytes), &hdr, &limits),
            Ok(stmt)
        );
        for bits in [RegimeFlags::ZK_TV0, RegimeFlags::ACTIVE_MOE] {
            assert!(matches!(
                PublicStatement::decode_section_body(
                    WireCursor::new(&bytes),
                    &header(bits),
                    &limits
                ),
                Err(WireError::InvalidRegimeCombination { .. })
            ));
        }
        let small_limits = WireLimits {
            max_batch_size: 1,
            ..limits
        };
        assert!(
            PublicStatement::decode_section_body(WireCursor::new(&bytes), &hdr, &small_limits)
                .is_err()
        );
    }

    #[test]
    fn single_request_and_mode_tags_fail_closed() {
        let stmt = public_statement();
        let limits = WireLimits::default();
        let hdr = header(RegimeFlags::ZK_TV0);
        let bytes = stmt.encode_section_body(&hdr, &limits).unwrap();
        for bits in [
            RegimeFlags::B_SYNC | RegimeFlags::ZK_TV0,
            RegimeFlags::ACTIVE_MOE,
        ] {
            assert!(stmt.encode_section_body(&header(bits), &limits).is_err());
            assert!(PublicStatement::decode_section_body(
                WireCursor::new(&bytes),
                &header(bits),
                &limits
            )
            .is_err());
        }
        for i in [542, 543] {
            let mut bad = bytes.clone();
            bad[i] = 3;
            assert!(
                PublicStatement::decode_section_body(WireCursor::new(&bad), &hdr, &limits).is_err()
            );
        }
    }

    #[test]
    fn geometry_and_limits_apply_on_encode_and_decode() {
        let mut stmt = public_statement();
        let hdr = header(RegimeFlags::ZK_TV0);
        let limits = WireLimits::default();
        let bytes = stmt.encode_section_body(&hdr, &limits).unwrap();
        let small = WireLimits {
            max_obp_bytes: bytes.len() + 23,
            ..limits
        };
        assert!(matches!(
            stmt.encode_section_body(&hdr, &small),
            Err(WireError::PayloadExceedsMaxSize { .. })
        ));
        assert!(matches!(
            PublicStatement::decode_section_body(WireCursor::new(&bytes), &hdr, &small),
            Err(WireError::PayloadExceedsMaxSize { .. })
        ));
        stmt.t_ctx += 1;
        assert!(stmt.encode_section_body(&hdr, &limits).is_err());
        stmt.t_ctx = 0;
        stmt.t_chk = 2;
        assert!(stmt.encode_section_body(&hdr, &limits).is_err());
        stmt.t_chk = 1;
        stmt.world_b_numerator += 1;
        assert!(stmt.encode_section_body(&hdr, &limits).is_err());
        let td = ObroHeader {
            profile: ArithmeticProfile::ExactCqis16M31Td,
            ..hdr
        };
        assert!(stmt.encode_section_body(&td, &limits).is_ok());
    }
}
