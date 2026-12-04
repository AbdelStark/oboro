//! OBMI v1 is the 8-byte header, 459 ordinary raw SHA-512 digests by full
//! text tensor name in ASCII order, then 48 consecutive 128-digest bank tapes.
//! Tapes are ordered by odd layer ascending, gate_up then down. Within each
//! tape the digest covers the complete physical slab for expert 0 through 127.

use super::*;
use crate::public_bf16_maverick::{norm_name, FfnMatrix};
use oboro_core::sha512;

const HEADER: &[u8; 8] = b"OBMI\x01\0\0\0";
const ORDINARY: usize = 459;
const EMBEDDING: &str = "language_model.model.embed_tokens.weight";
pub const INVENTORY_BYTES: usize = 8 + 64 * (ORDINARY + 48 * 128);

pub struct MaverickRawInventory<'a> {
    pub(super) bytes: &'a [u8],
    names: Vec<String>,
}

impl<'a> MaverickRawInventory<'a> {
    pub fn decode(bytes: &'a [u8], expected_digest: [u8; 64]) -> Result<Self, OboroError> {
        if bytes.len() != INVENTORY_BYTES
            || &bytes[..8] != HEADER
            || sha512(bytes) != expected_digest
        {
            return Err(invalid("invalid or unauthorized Maverick raw inventory"));
        }
        let mut names = Vec::with_capacity(ORDINARY);
        names.push(EMBEDDING.to_string());
        for i in 0..NORM_COUNT {
            names.push(norm_name(norm_role(i)?));
        }
        let route = [0; 24];
        for i in 0..PROJECTION_COUNT {
            if let Some(name) = projection_role(i, &route)?.tensor_name() {
                names.push(name);
            }
        }
        names.sort_unstable();
        if names.len() != ORDINARY || names.windows(2).any(|p| p[0] == p[1]) {
            return Err(invalid("Maverick inventory role set mismatch"));
        }
        Ok(Self { bytes, names })
    }

    fn digest(&self, idx: usize) -> [u8; 64] {
        self.bytes[8 + 64 * idx..8 + 64 * (idx + 1)]
            .try_into()
            .expect("fixed OBMI extent")
    }
    fn ordinary(&self, name: &str) -> Result<[u8; 64], OboroError> {
        let idx = self
            .names
            .binary_search_by(|s| s.as_str().cmp(name))
            .map_err(|_| invalid("unregistered Maverick tensor"))?;
        Ok(self.digest(idx))
    }
    pub fn embedding(&self) -> Result<[u8; 64], OboroError> {
        self.ordinary(EMBEDDING)
    }
    pub fn norm(&self, role: NormRole) -> Result<[u8; 64], OboroError> {
        norm_slot(role)?;
        self.ordinary(&norm_name(role))
    }
    pub fn projection(&self, role: ProjectionRole) -> Result<[u8; 64], OboroError> {
        projection_slot(role)?;
        if let ProjectionRole::Routed(l, e, m) = role {
            let tape = 2 * (l / 2) + usize::from(m == FfnMatrix::Down);
            Ok(self.digest(ORDINARY + 128 * tape + usize::from(e)))
        } else {
            self.ordinary(&role.tensor_name().expect("ordinary projection name"))
        }
    }
}
