//! Private opening index for a freshly committed, complete Llama 3.1 embedding.
use super::*;
use crate::zeroize::SecretVec;
use oboro_core::Vocabulary;
use std::io::{self, Read, Write};

const MAGIC: &[u8; 8] = b"OBEI\x01\0\0\0";
const HEADER_BYTES: usize = 8 + 4 * 4 + 2 * 64;
const LEAVES: usize = Vocabulary::Llama3_8B.padded();
/// Exact private file extent, including every salt and all binary tree levels.
pub const LLAMA31_EMBEDDING_INDEX_BYTES: usize = HEADER_BYTES + (3 * LEAVES - 1) * 64;

/// Private precomputation for arbitrary future token openings under one public
/// embedding root. Registration streams the raw tensor once. The trusted raw
/// digest identifies the released tensor, and the trusted salted root authorizes
/// each served row. The private file digest checks the entire saved index.
pub struct Llama31EmbeddingIndex {
    source_id: u32,
    width: usize,
    vocabulary: usize,
    raw_sha512: [u8; 64],
    root: [u8; 64],
    salts: SecretVec<[u8; 64]>,
    // Leaf level first, root last. Each level has half the preceding extent.
    nodes: Vec<[u8; 64]>,
}

impl Llama31Bf16Checkpoint {
    /// Register the actual embedding before any prompt, checking its raw digest
    /// against an independently authenticated value before returning the index.
    pub fn register_public_embedding_table(
        &mut self,
        source_id: u32,
        expected_raw: [u8; 64],
        backend: &dyn GpuKernelBackend,
        entropy: &mut impl EntropySource,
    ) -> Result<Llama31EmbeddingIndex, ProverError> {
        let m = llama3_1_8b();
        Llama31EmbeddingIndex::register(
            source_id,
            m.d_model,
            m.vocab_size,
            expected_raw,
            backend,
            entropy,
            |consume| self.visit_tensor("model.embed_tokens.weight", consume),
        )
    }
}

impl EmbeddingRetention for Llama31EmbeddingIndex {
    fn rows(&mut self, _: usize, _: &[u8], salts: &[[u8; 64]]) {
        self.salts.extend_from_slice(salts);
    }
    fn level(&mut self, hashes: &[[u8; 64]]) {
        self.nodes.extend_from_slice(hashes);
    }
}

impl Llama31EmbeddingIndex {
    fn empty(
        source_id: u32,
        width: usize,
        vocabulary: usize,
        raw_sha512: [u8; 64],
        root: [u8; 64],
    ) -> Self {
        Self {
            source_id,
            width,
            vocabulary,
            raw_sha512,
            root,
            salts: SecretVec::salts(Vec::new()),
            nodes: Vec::new(),
        }
    }

    fn reserve_body(&mut self) -> Result<(), ProverError> {
        let leaves = self.vocabulary.next_power_of_two();
        self.salts
            .try_reserve_exact(leaves)
            .map_err(|_| ShardError::MemoryLimit)?;
        self.nodes
            .try_reserve_exact(2 * leaves - 1)
            .map_err(|_| ShardError::MemoryLimit)?;
        Ok(())
    }

    fn register(
        source_id: u32,
        width: usize,
        vocabulary: usize,
        expected_raw: [u8; 64],
        backend: &dyn GpuKernelBackend,
        entropy: &mut impl EntropySource,
        stream: impl FnOnce(&mut dyn FnMut(&[u8]) -> Result<(), ProverError>) -> Result<(), ProverError>,
    ) -> Result<Self, ProverError> {
        let mut index = Self::empty(source_id, width, vocabulary, expected_raw, [0; 64]);
        index.reserve_body()?;
        let (raw, root) = commit_table(
            source_id, width, vocabulary, backend, entropy, &mut index, stream,
        )?;
        if raw != expected_raw {
            return Err(ShardError::ShardChecksumMismatch.into());
        }
        index.root = root;
        Ok(index)
    }

    pub fn raw_sha512(&self) -> [u8; 64] {
        self.raw_sha512
    }
    pub fn root(&self) -> [u8; 64] {
        self.root
    }

    fn header(&self) -> [u8; HEADER_BYTES] {
        let mut result = [0; HEADER_BYTES];
        result[..8].copy_from_slice(MAGIC);
        for (dst, value) in result[8..24].chunks_exact_mut(4).zip([
            self.source_id,
            self.width as u32,
            self.vocabulary as u32,
            self.vocabulary.next_power_of_two() as u32,
        ]) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        result[24..88].copy_from_slice(&self.raw_sha512);
        result[88..].copy_from_slice(&self.root);
        result
    }

    /// SHA-512 of the exact private artifact. Supply this pin independently to `read`.
    pub fn digest(&self) -> [u8; 64] {
        let mut h = Sha512::new();
        for part in [
            &self.header()[..],
            self.salts.as_flattened(),
            self.nodes.as_flattened(),
        ] {
            h.update(part);
        }
        h.finalize()
    }

    /// Write to the caller's private staging file. Publish only after success.
    pub fn write(&self, mut out: impl Write) -> Result<(), ProverError> {
        for part in [
            &self.header()[..],
            self.salts.as_flattened(),
            self.nodes.as_flattened(),
        ] {
            out.write_all(part).map_err(ShardError::from)?;
        }
        Ok(())
    }

    /// Decode exactly one 8B index against caller-supplied public and private
    /// pins. Geometry and allocation sizes are derived from the blueprint.
    pub fn read(
        input: impl Read,
        source_id: u32,
        raw: [u8; 64],
        root: [u8; 64],
        index_sha512: [u8; 64],
    ) -> Result<Self, ProverError> {
        let model = llama3_1_8b();
        Self::read_shape(
            input,
            source_id,
            model.d_model,
            model.vocab_size,
            raw,
            root,
            index_sha512,
        )
    }

    fn read_shape(
        mut input: impl Read,
        source_id: u32,
        width: usize,
        vocabulary: usize,
        raw: [u8; 64],
        root: [u8; 64],
        index_sha512: [u8; 64],
    ) -> Result<Self, ProverError> {
        let mut header = [0; HEADER_BYTES];
        input.read_exact(&mut header).map_err(ShardError::from)?;
        let mut index = Self::empty(source_id, width, vocabulary, raw, root);
        if header != index.header() {
            return Err(invalid("incorrect private embedding index header"));
        }
        index.reserve_body()?;
        let leaves = vocabulary.next_power_of_two();
        index.salts.resize(leaves, [0; 64]);
        input
            .read_exact(index.salts.as_flattened_mut())
            .map_err(ShardError::from)?;
        index.nodes.resize(2 * leaves - 1, [0; 64]);
        input
            .read_exact(index.nodes.as_flattened_mut())
            .map_err(ShardError::from)?;
        if io::copy(&mut input.take(1), &mut io::sink()).map_err(ShardError::from)? != 0
            || index.nodes.last() != Some(&root)
            || index.digest() != index_sha512
        {
            return Err(invalid(
                "incorrect private embedding index extent or digest",
            ));
        }
        Ok(index)
    }

    /// Read only the requested row from the retained checkpoint handle and
    /// authenticate its BF16 words and index under the previously saved root.
    pub fn open(
        &self,
        checkpoint: &mut Llama31Bf16Checkpoint,
        token: u32,
    ) -> Result<PublicEmbeddingRow, ProverError> {
        let token = token as usize;
        let bytes = checkpoint.embedding_row_bytes(token)?;
        self.open_bytes(token, &bytes)
    }

    fn open_bytes(&self, token: usize, bytes: &[u8]) -> Result<PublicEmbeddingRow, ProverError> {
        if token >= self.vocabulary || bytes.len() != 2 * self.width {
            return Err(invalid("invalid physical embedding row"));
        }
        let words: Vec<_> = bytes
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .collect();
        if words.iter().any(|w| w & 0x7f80 == 0x7f80) {
            return Err(invalid("nonfinite public embedding word"));
        }
        let mut len = self.salts.len();
        let depth = len.ilog2();
        let mut row = token;
        let mut start = 0;
        let mut siblings = Vec::with_capacity(depth as usize);
        while len > 1 {
            siblings.push(self.nodes[start + (row ^ 1)]);
            start += len;
            len /= 2;
            row /= 2;
        }
        let opening = PublicEmbeddingRow {
            raw_sha512: self.raw_sha512,
            root: self.root,
            words,
            path: MerkleAuthPath512 {
                leaf_index: token,
                salt: self.salts[token],
                siblings,
            },
        };
        opening.verify(self.source_id, self.width, depth)?;
        Ok(opening)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::certify::embedding::tests::{feed_irregular, SaltTape};
    use oboro_core::sha512;

    #[test]
    fn before_prompt_registration_round_trips_every_real_row_of_a_padded_tree() {
        let (source, width, vocab) = (4, 3, 5);
        let rows: Vec<[u16; 3]> = vec![
            [0, 0x8000, 1],
            [0x3f80, 0x4000, 0xc000],
            [7, 8, 9],
            [0x7f7f, 0xff7f, 0x807f],
            [12, 13, 14],
        ];
        let payload: Vec<u8> = rows
            .iter()
            .flatten()
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let salts: Vec<[u8; 64]> = (0..8u8).map(|i| [i + 1; 64]).collect();
        let register = |pin| {
            Llama31EmbeddingIndex::register(
                source,
                width,
                vocab,
                pin,
                &CpuReferenceGpuBackend,
                &mut SaltTape(salts.as_flattened()),
                |consume| feed_irregular(&payload, consume),
            )
        };
        assert!(register([0; 64]).is_err());
        let index = register(sha512(&payload)).unwrap();
        let mut columns: Vec<Vec<_>> = rows
            .iter()
            .map(|row| row.iter().map(|w| M31::new(u32::from(*w))).collect())
            .collect();
        columns.resize(8, vec![M31::new(0); width]);
        let reference = SaltedMerkleTree512::build(source, &columns, salts.clone()).unwrap();
        assert_eq!(index.root(), reference.root());
        assert_eq!(index.raw_sha512(), sha512(&payload));
        let mut encoded = Vec::new();
        index.write(&mut encoded).unwrap();
        assert_eq!(encoded.len(), HEADER_BYTES + (8 + 15) * 64);
        assert_eq!(LLAMA31_EMBEDDING_INDEX_BYTES, 25_165_912);
        assert_eq!(sha512(&encoded), index.digest());
        let read = |bytes: &[u8], file_pin| {
            Llama31EmbeddingIndex::read_shape(
                bytes,
                source,
                width,
                vocab,
                index.raw_sha512(),
                reference.root(),
                file_pin,
            )
        };
        let restored = read(&encoded, index.digest()).unwrap();
        for token in [4, 0, 2, 1, 3, 4] {
            let opening = restored
                .open_bytes(token, &payload[2 * width * token..2 * width * (token + 1)])
                .unwrap();
            let expected = reference.open(token).unwrap();
            assert_eq!(opening.words, rows[token]);
            assert_eq!(opening.path.leaf_index, expected.leaf_index);
            assert_eq!(opening.path.salt, expected.salt);
            assert_eq!(opening.path.siblings, expected.siblings);
        }
        assert!(restored.open_bytes(vocab, &[0; 6]).is_err());
        assert!(restored.open_bytes(1, &payload[..6]).is_err());
        assert!(restored.open_bytes(1, &[0x80, 0x7f, 0, 0, 0, 0]).is_err());
        assert!(restored.open_bytes(0, &payload[..5]).is_err());
        assert!(read(&encoded, [0; 64]).is_err());
        for k in [
            0,
            HEADER_BYTES - 1,
            HEADER_BYTES,
            HEADER_BYTES + 8 * 64,
            encoded.len() - 1,
        ] {
            assert!(read(&encoded[..k], sha512(&encoded[..k])).is_err());
        }
        let mut extra = encoded.clone();
        extra.push(0);
        assert!(read(&extra, sha512(&extra)).is_err());
        for off in [0, 5, 8, 12, 16, 20, 24, 88, encoded.len() - 1] {
            let mut altered = encoded.clone();
            altered[off] ^= 1;
            assert!(read(&altered, sha512(&altered)).is_err());
        }
        // Even a replacement of both the private file and its digest cannot
        // open a forged sibling or leaf salt under the original public root.
        for off in [
            HEADER_BYTES,
            HEADER_BYTES + (8 + 1) * 64,
            HEADER_BYTES + (8 + 8 + 1) * 64,
        ] {
            let mut bad = encoded.clone();
            bad[off] ^= 1;
            assert!(read(&bad, index.digest()).is_err());
            let forged = read(&bad, sha512(&bad)).unwrap();
            assert!(forged.open_bytes(0, &payload[..6]).is_err());
        }
    }
}
