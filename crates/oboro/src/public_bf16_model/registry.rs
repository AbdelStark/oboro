//! OBLR v1 contains a 16-byte header (magic, version, three zero bytes, LE64
//! payload length), embedding raw SHA-512 and salted root, then the 65 full
//! gamma vectors in graph order, stored as LE16. Each of the 225 matrix
//! slots carries its complete raw SHA-512, LE32 signed grid exponent, one
//! digit-count byte and a 64-byte salted root per deterministic row tile.
//! The fixed model, graph, epsilon, tiling rule and source IDs are part of v1.

use super::*;
use oboro_core::{sha512, transcript::round_error_up, Ext16M31, WireCursor};
use oboro_ir::native_fp::Bf16DigitGrid;
use oboro_pcs::{interlevel::composed_recursive_error, udr::require_policy3_security};

pub const MAX_REGISTRY_BYTES: usize = 2 << 20;
const HEADER: &[u8; 8] = b"OBLR\x01\0\0\0";
const INVENTORY_DOMAIN: &[u8] = b"OBORO-llama31-8b-instruct-4699cc75-tensors-v1";
// SHA-512 over the domain and 291 ordered raw tensor digests, independently
// recorded in the complete Llama 3.1 singleton checkpoint measurement.
const PINNED_INVENTORY: [u8; 64] = [
    0x6c, 0x3f, 0x1f, 0x39, 0x5f, 0x56, 0x8c, 0x5d, 0x7c, 0xf5, 0x89, 0x0d, 0x7b, 0x05, 0x67, 0x01,
    0xfe, 0xc3, 0xd5, 0xc4, 0x28, 0x78, 0x98, 0x70, 0x72, 0x5f, 0x3f, 0xc0, 0x6a, 0x2f, 0xfe, 0xc0,
    0x3e, 0xc7, 0x97, 0x1a, 0x30, 0x21, 0x86, 0xce, 0x36, 0x23, 0x62, 0x7f, 0x52, 0xbe, 0x73, 0x01,
    0xd7, 0x4a, 0xd8, 0x50, 0x0e, 0x3e, 0x11, 0x16, 0x6f, 0xd7, 0xc2, 0x34, 0x83, 0x68, 0xa5, 0xa3,
];

pub struct ModelRegistry {
    embedding_raw: [u8; 64],
    embedding_root: [u8; 64],
    norms: Vec<Vec<u16>>,
    projections: Vec<Vec<Bf16ProjectionAnchor>>,
    digest: [u8; 64],
    pub(super) interactive_error: f64,
}

impl ModelRegistry {
    /// Seal registrations for revision 4699cc75. The registrar must derive
    /// each salted root from the exact complete raw tensor identified here.
    pub fn seal(
        embedding_raw: [u8; 64],
        embedding_root: [u8; 64],
        norms: Vec<Vec<u16>>,
        projections: Vec<Vec<Bf16ProjectionAnchor>>,
    ) -> Result<Self, OboroError> {
        Self::admit(
            embedding_raw,
            embedding_root,
            norms,
            projections,
            &PINNED_INVENTORY,
        )
    }

    /// Encode the RFC-0018 AD-5 single-weight negative control. The digest below
    /// covers the same 291 ordered raw tensor digests as PINNED_INVENTORY, with
    /// only layer zero `K[0,0]` changed from 0xbdd6 to 0xbdd5. Return bytes only.
    /// The public decoder and all verification entry points retain their usual pin.
    #[cfg(feature = "proving")]
    pub fn encode_changed_k_control(
        embedding_raw: [u8; 64],
        embedding_root: [u8; 64],
        norms: Vec<Vec<u16>>,
        projections: Vec<Vec<Bf16ProjectionAnchor>>,
    ) -> Result<Vec<u8>, OboroError> {
        const CHANGED_K_INVENTORY: [u8; 64] = [
            0xd9, 0x17, 0xae, 0xb3, 0xf4, 0x3a, 0x89, 0xf9, 0x1d, 0x7a, 0xc9, 0xaa, 0x08, 0x84,
            0x52, 0xe7, 0x60, 0xb2, 0xd0, 0xcc, 0xc6, 0x9e, 0x1a, 0xe2, 0x71, 0x2f, 0x8f, 0xc0,
            0x06, 0x74, 0x99, 0xc2, 0x90, 0x26, 0x5e, 0x67, 0x28, 0x7a, 0xc9, 0x58, 0xab, 0x59,
            0x9f, 0xb6, 0xa9, 0x04, 0x64, 0xde, 0x03, 0x06, 0x43, 0xdb, 0x4f, 0x63, 0x1a, 0xeb,
            0xfc, 0xa6, 0xb2, 0xa2, 0xb8, 0x04, 0x3b, 0xc3,
        ];
        Self::admit(
            embedding_raw,
            embedding_root,
            norms,
            projections,
            &CHANGED_K_INVENTORY,
        )?
        .encode()
    }

    fn admit(
        embedding_raw: [u8; 64],
        embedding_root: [u8; 64],
        norms: Vec<Vec<u16>>,
        projections: Vec<Vec<Bf16ProjectionAnchor>>,
        expected_inventory: &[u8; 64],
    ) -> Result<Self, OboroError> {
        let shape = model_shape()?;
        if norms.len() != NORM_COUNT || projections.len() != PROJECTION_COUNT {
            return Err(invalid(
                "model requires all 65 norm and 225 projection roles",
            ));
        }
        let mut inventory = Sha512::new();
        inventory.update(INVENTORY_DOMAIN);
        inventory.update(&embedding_raw);
        for words in &norms {
            if words.len() != shape.width || words.iter().any(|w| w & 0x7f80 == 0x7f80) {
                return Err(invalid(
                    "model norm must contain a complete finite BF16 row",
                ));
            }
            let mut raw = Sha512::new();
            for w in words {
                raw.update(&w.to_le_bytes());
            }
            inventory.update(&raw.finalize());
        }
        let mut interactive_error = 0.0;
        for (slot, tiles) in projections.iter().enumerate() {
            let first = tiles
                .first()
                .ok_or_else(|| invalid("missing model projection"))?;
            let templates =
                tile_templates(projection_role(slot)?, first.weight_grid, first.raw_sha512)?;
            inventory.update(&first.raw_sha512);
            charge_registered_tiles(&mut interactive_error, tiles, &templates)?;
        }
        if inventory.finalize() != *expected_inventory {
            return Err(invalid(
                "raw tensor inventory differs from pinned checkpoint",
            ));
        }
        require_policy3_security(interactive_error).map_err(VerifyError::from)?;
        let mut registry = Self {
            embedding_raw,
            embedding_root,
            norms,
            projections,
            digest: [0; 64],
            interactive_error,
        };
        registry.digest = sha512(&registry.encode()?);
        Ok(registry)
    }

    pub fn digest(&self) -> [u8; 64] {
        self.digest
    }
    /// Registered raw checkpoint identity, independent of the leaf salts.
    pub fn embedding_raw_sha512(&self) -> [u8; 64] {
        self.embedding_raw
    }
    pub fn embedding_root(&self) -> [u8; 64] {
        self.embedding_root
    }
    pub fn gamma(&self, role: NormRole) -> Result<&[u16], OboroError> {
        Ok(&self.norms[norm_slot(role)?])
    }
    pub fn tiles(&self, role: ProjectionRole) -> Result<&[Bf16ProjectionAnchor], OboroError> {
        Ok(&self.projections[projection_slot(role)?])
    }
    /// Negative base-two logarithm of the upward-rounded interactive union bound.
    pub fn interactive_bits(&self) -> f64 {
        -self.interactive_error.log2()
    }

    /// Union bound on all projection reductions at both causal positions.
    pub fn pair_interactive_bits(&self) -> Result<f64, OboroError> {
        self.interactive_bits_for_copies(2)
    }

    pub(super) fn interactive_bits_for_copies(
        &self,
        power_of_two: usize,
    ) -> Result<f64, OboroError> {
        debug_assert!(power_of_two.is_power_of_two());
        let error = self.interactive_error * power_of_two as f64;
        require_policy3_security(error).map_err(VerifyError::from)?;
        Ok(-error.log2())
    }

    pub fn encode(&self) -> Result<Vec<u8>, OboroError> {
        let mut bytes = Vec::new();
        bytes.extend(HEADER);
        bytes.extend([0; 8]);
        bytes.extend(self.embedding_raw);
        bytes.extend(self.embedding_root);
        for row in &self.norms {
            for word in row {
                bytes.extend(word.to_le_bytes());
            }
        }
        for tiles in &self.projections {
            let first = &tiles[0];
            bytes.extend(first.raw_sha512);
            bytes.extend(first.weight_grid.exponent().to_le_bytes());
            bytes.push(first.weight_grid.len() as u8);
            for tile in tiles {
                bytes.extend(tile.root);
            }
        }
        if bytes.len() > MAX_REGISTRY_BYTES {
            return Err(invalid("model registry exceeds byte limit"));
        }
        let payload = (bytes.len() - 16) as u64;
        bytes[8..16].copy_from_slice(&payload.to_le_bytes());
        Ok(bytes)
    }

    /// Authenticate the entire file against an independently supplied SHA-512
    /// before interpreting the salted roots or allocating any variable rows.
    pub fn decode(bytes: &[u8], expected_digest: [u8; 64]) -> Result<Self, OboroError> {
        Self::decode_inventory(bytes, expected_digest, &PINNED_INVENTORY)
    }

    fn decode_inventory(
        bytes: &[u8],
        expected_digest: [u8; 64],
        inventory: &[u8; 64],
    ) -> Result<Self, OboroError> {
        if bytes.len() > MAX_REGISTRY_BYTES {
            return Err(invalid("model registry exceeds byte limit"));
        }
        if sha512(bytes) != expected_digest {
            return Err(invalid("model registry SHA-512 mismatch"));
        }
        let mut r = WireCursor::new(bytes);
        if r.read_exact(8)? != HEADER || r.read_u64()? != r.remaining() as u64 {
            return Err(invalid("invalid model registry header"));
        }
        let embedding_raw = r.read_digest512()?;
        let embedding_root = r.read_digest512()?;
        let width = model_shape()?.width;
        let norms = r
            .read_exact(2 * width * NORM_COUNT)?
            .chunks_exact(2 * width)
            .map(|row| {
                row.chunks_exact(2)
                    .map(|p| u16::from_le_bytes([p[0], p[1]]))
                    .collect()
            })
            .collect();
        let mut projections = Vec::with_capacity(PROJECTION_COUNT);
        for slot in 0..PROJECTION_COUNT {
            let raw = r.read_digest512()?;
            let grid =
                Bf16DigitGrid::from_descriptor(r.read_u32()? as i32, usize::from(r.read_u8()?))?;
            let mut tiles = tile_templates(projection_role(slot)?, grid, raw)?;
            for tile in &mut tiles {
                tile.root = r.read_digest512()?;
            }
            projections.push(tiles);
        }
        r.ensure_empty(None)?;
        Self::admit(embedding_raw, embedding_root, norms, projections, inventory)
    }
}

/// Check every tile against its intended role and accumulate the interactive
/// error for the complete contraction and all recursive openings.
pub(crate) fn charge_registered_tiles(
    interactive_error: &mut f64,
    tiles: &[Bf16ProjectionAnchor],
    templates: &[Bf16ProjectionAnchor],
) -> Result<(), OboroError> {
    if tiles.len() != templates.len() {
        return Err(invalid("incorrect model tile count"));
    }

    for (tile, template) in tiles.iter().zip(templates) {
        if tile.raw_sha512 != template.raw_sha512
            || tile.weight_grid != template.weight_grid
            || tile.rows != template.rows
            || tile.k != template.k
            || tile.low_output_bits != template.low_output_bits
            || tile.levels != template.levels
            || tile.source_ids != template.source_ids
        {
            return Err(invalid(
                "projection tile differs from canonical role or geometry",
            ));
        }
        // A finite BF16 activation occupies at most 38 radix-128 digits.
        // Charge every tile's enclosing relation, sampled columns,
        // folds, and interlevel reductions even for adaptive graph inputs.
        let degree = tile.rows.next_power_of_two().ilog2() + tile.weight_grid.len() as u32 - 1 + 37;
        let bound = composed_recursive_error::<Ext16M31>(&tile.levels, degree)?;
        *interactive_error = round_error_up(*interactive_error + bound);
    }

    Ok(())
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
