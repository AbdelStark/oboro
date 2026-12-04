//! Layer-zero benchmark with externally authenticated public residual inputs.
//! The caller supplies both digest pins independently of the untrusted proof.
use super::*;
use crate::public_bf16_singleton::{execute_first_block, write_words, BlockAudit};
use oboro_core::{sha512, WireCursor};

const WIDTH: usize = 4096;
const MAX_POSITIONS: usize = 32;
const HEADER: &[u8; 8] = b"OBBI\x01\0\0\0";
const ROW_BYTES: usize = 4 + WIDTH * 2;
pub const MAX_BLOCK_INPUT_BYTES: usize = 12 + MAX_POSITIONS * ROW_BYTES;

/// OBBI v1 binds a LE32 position count, followed by each LE32 token ID and its
/// 4096 LE16 input words. These are public block inputs supplied by the
/// application. A full-model statement would also authenticate their embedding.
pub struct BlockInputs {
    pub(super) digest: [u8; 64],
    tokens: Vec<u32>,
    pub(super) rows: Vec<Vec<u16>>,
}

impl BlockInputs {
    pub fn decode(bytes: &[u8], pin: [u8; 64]) -> Result<Self, OboroError> {
        if bytes.len() > MAX_BLOCK_INPUT_BYTES || sha512(bytes) != pin {
            return Err(invalid("wrong block input size or digest"));
        }
        let mut r = WireCursor::new(bytes);
        if r.read_exact(8)? != HEADER {
            return Err(invalid("invalid block input header"));
        }
        let count = r.read_u32()? as usize;
        if !(1..=MAX_POSITIONS).contains(&count) || r.remaining() != count * ROW_BYTES {
            return Err(invalid("invalid block input extent"));
        }
        let vocabulary = crate::llama3_1_8b().vocab_size;
        let mut tokens = Vec::with_capacity(count);
        let mut rows = Vec::with_capacity(count);
        for _ in 0..count {
            let token = r.read_u32()?;
            if token as usize >= vocabulary {
                return Err(invalid("block input token outside vocabulary"));
            }
            let mut row = Vec::with_capacity(WIDTH);
            for _ in 0..WIDTH {
                let w = r.read_u16()?;
                if w & 0x7f80 == 0x7f80 {
                    return Err(invalid("nonfinite public block input"));
                }
                row.push(w);
            }
            tokens.push(token);
            rows.push(row);
        }
        Ok(Self {
            digest: pin,
            tokens,
            rows,
        })
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    fn position_digest(&self, position: usize) -> Result<[u8; 64], OboroError> {
        if position >= self.tokens.len() {
            return Err(invalid("block position outside request"));
        }
        let mut h = Sha512::new();
        h.update(b"OBORO-llama31-first-block-scalar-v1");
        h.update(&self.digest);
        h.update(&(position as u32).to_le_bytes());
        Ok(h.finalize())
    }

    /// The enclosing OBPR v1 context additionally binds the registered model,
    /// projection role, tile interval and the actual graph-derived activation.
    pub fn context(
        &self,
        registry: &ModelRegistry,
        position: usize,
        slot: u32,
        offset: u32,
    ) -> Result<PublicProjectionContext, OboroError> {
        if slot >= 7 {
            return Err(invalid("projection is outside layer zero"));
        }
        Ok(registry.projection_context(self.position_digest(position)?, slot, offset))
    }
}

impl ModelRegistry {
    /// Conservative union bound. Per position we charge the admitted error of
    /// the entire registered 32-layer model, which includes the seven executed
    /// projections. Scaling by the next power of two is exact in binary64.
    pub fn first_block_interactive_bits(&self, positions: usize) -> Result<f64, OboroError> {
        if !(1..=MAX_POSITIONS).contains(&positions) {
            return Err(invalid("invalid block position count"));
        }
        self.interactive_bits_for_copies(positions.next_power_of_two())
    }

    /// Verify the whole layer-zero computation for every supplied public row.
    /// The expected digest covers every outgoing residual as raw LE16 words in
    /// position order. Each position consumes its own independent OBPR stream.
    pub fn verify_first_block(
        &self,
        inputs: &BlockInputs,
        expected_residuals: [u8; 64],
        receipts: &mut [impl SingletonReceipts],
        limits: &WireLimits,
    ) -> Result<Vec<BlockAudit>, OboroError> {
        let n = inputs.tokens.len();
        if receipts.len() != n {
            return Err(invalid("expected one receipt stream per block position"));
        }
        self.first_block_interactive_bits(n)?;
        let mut streams = receipts.iter_mut().enumerate();
        let results = execute_first_block(
            &model_shape()?,
            &inputs.tokens,
            EPSILON_BITS,
            &inputs.rows,
            |position| {
                let (index, stream) = streams
                    .next()
                    .ok_or_else(|| invalid("missing block receipts"))?;
                if index != position {
                    return Err(invalid("unexpected block position"));
                }
                Ok(Replay {
                    registry: self,
                    next_slot: 0,
                    input_token: inputs.tokens[position],
                    request_sha512: inputs.position_digest(position)?,
                    embedding: &inputs.rows[position],
                    receipts: stream,
                    limits,
                })
            },
        )?;
        for stream in receipts {
            stream.finish()?;
        }
        check_residuals(results, n, expected_residuals)
    }
}

pub(super) fn check_residuals(
    results: Vec<(Vec<u16>, BlockAudit)>,
    positions: usize,
    expected: [u8; 64],
) -> Result<Vec<BlockAudit>, OboroError> {
    let mut hash = Sha512::new();
    let mut audits = Vec::with_capacity(positions);
    for (words, audit) in results {
        write_words(&mut hash, &words);
        audits.push(audit);
    }
    if audits.len() != positions || hash.finalize() != expected {
        return Err(invalid("layer-zero residual differs from expected output"));
    }
    Ok(audits)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(tokens: &[u32]) -> Vec<u8> {
        let mut b = HEADER.to_vec();
        b.extend((tokens.len() as u32).to_le_bytes());
        for t in tokens {
            b.extend(t.to_le_bytes());
            b.resize(b.len() + 2 * WIDTH, 0);
        }
        b
    }

    #[test]
    fn statement_binds_the_ordered_tokens_residuals_and_position() {
        let b = frame(&[128000, 9906]);
        let pin = sha512(&b);
        let request = BlockInputs::decode(&b, pin).unwrap();
        let p0 = request.position_digest(0).unwrap();
        assert_ne!(p0, request.position_digest(1).unwrap());
        assert!(request.position_digest(2).is_err());
        let mut changed_row = b.clone();
        changed_row[16] ^= 1;
        for alt in [frame(&[9906, 128000]), changed_row, frame(&[128000])] {
            assert!(BlockInputs::decode(&alt, pin).is_err());
            let other = BlockInputs::decode(&alt, sha512(&alt)).unwrap();
            assert_ne!(other.position_digest(0).unwrap(), p0);
        }
    }

    #[test]
    fn rejects_invalid_even_when_digest_matches() {
        let b = frame(&[1]);
        let mut trailing = b.clone();
        trailing.push(0);
        let mut special = b.clone();
        special[16..18].copy_from_slice(&0xff80u16.to_le_bytes());
        let mut version = b.clone();
        version[4] = 2;
        for alt in [
            version,
            trailing,
            b[..15].to_vec(),
            special,
            frame(&[]),
            frame(&[128256]),
            frame(&[1; 33]),
        ] {
            assert!(BlockInputs::decode(&alt, sha512(&alt)).is_err());
        }
    }
}
