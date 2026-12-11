//! Pure-Rust FIPS 180-4 `SHA-512` (`w_hash = 512`, `208`-bit BHT quantum collision security
//! at `Q_RO = 2^100`).

use oboro_zeroize::{zeroize_bytes, zeroize_with};

/// FIPS 180-4 section 5.3.5 initial hash value.
pub const SHA512_INITIAL_STATE: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

/// FIPS 180-4 section 4.2.3 round constants in round order.
pub const SHA512_ROUND_CONSTANTS: [u64; 80] = [
    0x428a2f98d728ae22,
    0x7137449123ef65cd,
    0xb5c0fbcfec4d3b2f,
    0xe9b5dba58189dbbc,
    0x3956c25bf348b538,
    0x59f111f1b605d019,
    0x923f82a4af194f9b,
    0xab1c5ed5da6d8118,
    0xd807aa98a3030242,
    0x12835b0145706fbe,
    0x243185be4ee4b28c,
    0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f,
    0x80deb1fe3b1696b1,
    0x9bdc06a725c71235,
    0xc19bf174cf692694,
    0xe49b69c19ef14ad2,
    0xefbe4786384f25e3,
    0x0fc19dc68b8cd5b5,
    0x240ca1cc77ac9c65,
    0x2de92c6f592b0275,
    0x4a7484aa6ea6e483,
    0x5cb0a9dcbd41fbd4,
    0x76f988da831153b5,
    0x983e5152ee66dfab,
    0xa831c66d2db43210,
    0xb00327c898fb213f,
    0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2,
    0xd5a79147930aa725,
    0x06ca6351e003826f,
    0x142929670a0e6e70,
    0x27b70a8546d22ffc,
    0x2e1b21385c26c926,
    0x4d2c6dfc5ac42aed,
    0x53380d139d95b3df,
    0x650a73548baf63de,
    0x766a0abb3c77b2a8,
    0x81c2c92e47edaee6,
    0x92722c851482353b,
    0xa2bfe8a14cf10364,
    0xa81a664bbc423001,
    0xc24b8b70d0f89791,
    0xc76c51a30654be30,
    0xd192e819d6ef5218,
    0xd69906245565a910,
    0xf40e35855771202a,
    0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8,
    0x1e376c085141ab53,
    0x2748774cdf8eeb99,
    0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63,
    0x4ed8aa4ae3418acb,
    0x5b9cca4f7763e373,
    0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc,
    0x78a5636f43172f60,
    0x84c87814a1f0ab72,
    0x8cc702081a6439ec,
    0x90befffa23631e28,
    0xa4506cebde82bde9,
    0xbef9a3f7b2c67915,
    0xc67178f2e372532b,
    0xca273eceea26619c,
    0xd186b8c721c0c207,
    0xeada7dd6cde0eb1e,
    0xf57d4f7fee6ed178,
    0x06f067aa72176fba,
    0x0a637dc5a2c898a6,
    0x113f9804bef90dae,
    0x1b710b35131c471b,
    0x28db77f523047d84,
    0x32caab7b40c72493,
    0x3c9ebe0a15c9bebc,
    0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6,
    0x597f299cfc657e2a,
    0x5fcb6fab3ad6faec,
    0x6c44198c4a475817,
];

/// Compression interface for FIPS 180-4 SHA-512 and domain-separated Merkle nodes.
pub trait Sha512Compress: Send + Sync {
    /// Apply each consecutive, already padded or intermediate block to the supplied state.
    fn compress_blocks(state: &mut [u64; 8], blocks: &[[u8; 128]]);

    /// Advance one hash chain through consecutive complete blocks in wire order.
    fn compress_consecutive(state: &mut [u64; 8], bytes: &[u8; 512]) {
        for block in bytes.chunks_exact(128) {
            let block = block.try_into().expect("complete SHA-512 block");
            Self::compress_blocks(state, core::slice::from_ref(block));
        }
    }

    /// Advance one hash chain through all complete 128-byte blocks at the start
    /// of `data`, returning the number of consumed bytes (`data.len() / 128 * 128`).
    fn compress_bytes(state: &mut [u64; 8], mut data: &[u8]) -> usize {
        let total = data.len() / 128 * 128;
        while data.len() >= 512 {
            let bytes = data[..512]
                .try_into()
                .expect("four complete SHA-512 blocks");
            Self::compress_consecutive(state, bytes);
            data = &data[512..];
        }
        while data.len() >= 128 {
            let block = data[..128].try_into().expect("exact SHA-512 block");
            Self::compress_blocks(state, core::slice::from_ref(block));
            data = &data[128..];
        }
        total
    }

    /// Advance each of four independent hash states by its corresponding block.
    /// The caller supplies complete 128-byte blocks, including any required padding.
    fn compress_four_blocks(states: &mut [[u64; 8]; 4], blocks: &[[u8; 128]; 4]) {
        for (state, block) in states.iter_mut().zip(blocks) {
            Self::compress_blocks(state, core::slice::from_ref(block));
        }
    }

    /// Advance each of four independent hash states across `blocks` consecutive
    /// 128-byte blocks read from `messages`, keeping SIMD state transposed across
    /// the entire shared prefix.
    ///
    /// # Panics
    /// Every message slice must contain at least `blocks * 128` bytes.
    fn compress_four_streams(states: &mut [[u64; 8]; 4], messages: [&[u8]; 4], blocks: usize) {
        let byte_len = blocks
            .checked_mul(128)
            .expect("SHA-512 four-stream byte length overflow");
        assert!(
            messages.iter().all(|m| m.len() >= byte_len),
            "every message must cover the requested block prefix"
        );
        let mut block_buf = [[0u8; 128]; 4];
        for offset in (0..byte_len).step_by(128) {
            for (dst, data) in block_buf.iter_mut().zip(messages) {
                dst.copy_from_slice(&data[offset..offset + 128]);
            }
            Self::compress_four_blocks(states, &block_buf);
        }
        for block in &mut block_buf {
            zeroize_bytes(block);
        }
    }

    /// Hash each ordered pair into its corresponding output slot.
    ///
    /// # Panics
    /// The input and output slices must have the same length.
    fn compress_merkle_pairs(pairs: &[([u8; 64], [u8; 64])], out: &mut [[u8; 64]]) {
        assert_eq!(
            pairs.len(),
            out.len(),
            "one output is required per Merkle pair"
        );
        for ((left, right), dst) in pairs.iter().zip(out) {
            *dst = sha512_merkle_pair::<Self>(left, right);
        }
    }
}

/// Safe portable compressor used by the default verifier and transcript.
pub struct ScalarSha512;

impl Sha512Compress for ScalarSha512 {
    fn compress_blocks(state: &mut [u64; 8], blocks: &[[u8; 128]]) {
        for block in blocks {
            compress_block(state, block);
        }
    }
}

/// Two canonical SHA-512 blocks for the 129-byte Merkle node `0x01 || left || right`.
pub fn merkle_pair_blocks(left: &[u8; 64], right: &[u8; 64]) -> [[u8; 128]; 2] {
    let mut blocks = [[0; 128]; 2];
    blocks[0][0] = 1;
    blocks[0][1..65].copy_from_slice(left);
    blocks[0][65..].copy_from_slice(&right[..63]);
    blocks[1][0] = right[63];
    blocks[1][1] = 0x80;
    blocks[1][112..].copy_from_slice(&(129u128 * 8).to_be_bytes());
    blocks
}

/// Hash one ordered internal node with the selected block compressor.
pub fn sha512_merkle_pair<C: Sha512Compress + ?Sized>(
    left: &[u8; 64],
    right: &[u8; 64],
) -> [u8; 64] {
    let mut state = SHA512_INITIAL_STATE;
    C::compress_blocks(&mut state, &merkle_pair_blocks(left, right));
    let mut digest = [0; 64];
    for (out, word) in digest.chunks_exact_mut(8).zip(state) {
        out.copy_from_slice(&word.to_be_bytes());
    }
    digest
}

/// SHA-512 of four independent messages. Compress their shared full-block prefix in parallel,
/// then finish each message with its own length, remaining bytes and standard padding.
pub fn sha512_four_with<C: Sha512Compress>(messages: [&[u8]; 4]) -> [[u8; 64]; 4] {
    let blocks = messages.iter().map(|data| data.len() / 128).min().unwrap();
    let prefix = blocks * 128;
    let mut states = [SHA512_INITIAL_STATE; 4];
    if blocks > 0 {
        C::compress_four_streams(&mut states, messages, blocks);
    }
    let digests = core::array::from_fn(|i| {
        let mut hash = Sha512::new();
        hash.state = states[i];
        hash.total_bytes = prefix as u128;
        hash.update_with::<C>(&messages[i][prefix..]);
        hash.finalize()
    });
    for state in &mut states {
        zeroize_with(state, 0);
    }
    digests
}

/// Streaming FIPS 180-4 `SHA-512` state.
#[derive(Clone)]
pub struct Sha512 {
    state: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_bytes: u128,
}

impl core::fmt::Debug for Sha512 {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Sha512").finish_non_exhaustive()
    }
}

impl Drop for Sha512 {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.buf);
        zeroize_with(&mut self.state, 0);
    }
}

impl Default for Sha512 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha512 {
    pub const fn new() -> Self {
        Self {
            state: SHA512_INITIAL_STATE,
            buf: [0u8; 128],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, data: &[u8]) {
        self.update_with::<ScalarSha512>(data);
    }

    /// Append bytes using a FIPS 180-4 compressor for complete blocks.
    /// Padding and partial-block state are shared with the scalar implementation.
    pub fn update_with<C: Sha512Compress>(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(data.len() as u128);

        if self.buf_len > 0 {
            let need = 128 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..128].copy_from_slice(&data[..need]);
            C::compress_blocks(&mut self.state, core::slice::from_ref(&self.buf));
            self.buf_len = 0;
            data = &data[need..];
        }

        if data.len() >= 128 {
            let consumed = C::compress_bytes(&mut self.state, data);
            data = &data[consumed..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 64] {
        let mut out = [0; 64];
        self.finalize_into(&mut out);
        out
    }

    /// Finalize secret input in the caller's guarded storage.
    pub(crate) fn finalize_into(&mut self, out: &mut [u8; 64]) {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 112 {
            self.buf[self.buf_len..128].fill(0);
            compress_block(&mut self.state, &self.buf);
            self.buf_len = 0;
        }

        self.buf[self.buf_len..112].fill(0);
        self.buf[112..128].copy_from_slice(&bit_len.to_be_bytes());
        compress_block(&mut self.state, &self.buf);

        for (i, word) in self.state.iter().enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&word.to_be_bytes());
        }
    }
}

/// Computes the 64-byte `SHA-512` digest of `data`.
pub fn sha512(data: &[u8]) -> [u8; 64] {
    let mut hasher = Sha512::new();
    hasher.update(data);
    hasher.finalize()
}

fn compress_block(state: &mut [u64; 8], block: &[u8; 128]) {
    let mut w = [0u64; 80];
    for (slot, chunk) in w.iter_mut().take(16).zip(block.chunks_exact(8)) {
        *slot = u64::from_be_bytes(chunk.try_into().expect("one SHA-512 word"));
    }
    for i in 16..80 {
        let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
        let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }

    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    macro_rules! round {
        ($a:ident, $b:ident, $c:ident, $d:ident, $e:ident, $f:ident, $g:ident, $h:ident, $w:expr, $k:expr) => {{
            let hw = $h.wrapping_add($k.wrapping_add($w));
            let ch = $g ^ ($e & ($f ^ $g));
            let big1 = $e.rotate_right(14) ^ $e.rotate_right(18) ^ $e.rotate_right(41);
            let t1 = hw.wrapping_add(ch).wrapping_add(big1);
            let big0 = $a.rotate_right(28) ^ $a.rotate_right(34) ^ $a.rotate_right(39);
            let maj = ($a & $b) | ($c & ($a | $b));
            let t2 = big0.wrapping_add(maj);
            $d = $d.wrapping_add(t1);
            $h = t1.wrapping_add(t2);
        }};
    }
    for (ws, ks) in w
        .chunks_exact(8)
        .zip(SHA512_ROUND_CONSTANTS.chunks_exact(8))
    {
        round!(a, b, c, d, e, f, g, h, ws[0], ks[0]);
        round!(h, a, b, c, d, e, f, g, ws[1], ks[1]);
        round!(g, h, a, b, c, d, e, f, ws[2], ks[2]);
        round!(f, g, h, a, b, c, d, e, ws[3], ks[3]);
        round!(e, f, g, h, a, b, c, d, ws[4], ks[4]);
        round!(d, e, f, g, h, a, b, c, ws[5], ks[5]);
        round!(c, d, e, f, g, h, a, b, ws[6], ks[6]);
        round!(b, c, d, e, f, g, h, a, ws[7], ks[7]);
    }

    // The expanded schedule includes the original secret block words.
    zeroize_with(&mut w, 0);
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_encode(bytes: &[u8]) -> String {
        let mut s = String::with_capacity(bytes.len() * 2);
        for b in bytes {
            use core::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    #[test]
    fn fips_180_4_sha512_vectors() {
        assert_eq!(
            hex_encode(&sha512(b"")),
            "cf83e1357eefb8bdf1542850d66d8007d620e4050b5715dc83f4a921d36ce9ce\
             47d0d13c5d85f2b0ff8318d2877eec2f63b931bd47417a81a538327af927da3e"
        );
        assert_eq!(
            hex_encode(&sha512(b"abc")),
            "ddaf35a193617abacc417349ae20413112e6fa4e89a97ea20a9eeee64b55d39a\
             2192992a274fc1a836ba3c23a3feebbd454d4423643ce80e2a9ac94fa54ca49f"
        );
        let msg = b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
        assert_eq!(
            hex_encode(&sha512(msg)),
            "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018\
             501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909"
        );
    }
}
