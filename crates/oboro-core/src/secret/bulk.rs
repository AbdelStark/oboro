//! Independent HMAC outputs under one key. No batch crosses a rekey boundary.

use super::{os_seed, EntropyError, EntropySource, OsCsprng, BLOCK_BYTES, OUTPUT_DOMAIN};
use crate::sha512::{ScalarSha512, Sha512Compress, SHA512_INITIAL_STATE};
use crate::Redacted;
use std::{io, marker::PhantomData, thread};

pub(super) const GROUP: usize = 4 * BLOCK_BYTES;

struct Parallel<C>(OsCsprng, PhantomData<C>);

impl OsCsprng {
    /// Start a fresh OS stream for large salt arrays. The trusted SHA-512
    /// compressor receives both HMAC pad states, equivalent to access to
    /// the entire 16 MiB epoch. It must erase its scratch. No existing
    /// source can be redirected to a different compressor.
    pub fn parallel_with_trusted_compressor<C: Sha512Compress>(
    ) -> Result<impl EntropySource, EntropyError> {
        Ok(Parallel::<C>(Self::new()?, PhantomData))
    }
}

impl<C: Sha512Compress> EntropySource for Parallel<C> {
    fn fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), EntropyError> {
        self.0.stream.fill::<C>(dst, |_, next| os_seed(next), true)
    }
}

pub(super) fn fill<C: Sha512Compress>(
    key: &[u8; 64],
    start: u128,
    dst: &mut [u8],
) -> io::Result<()> {
    debug_assert_eq!(dst.len() % GROUP, 0);
    let mut pads = Redacted::new([SHA512_INITIAL_STATE; 2]);
    for (state, byte) in pads.expose_secret_mut().iter_mut().zip([0x36, 0x5c]) {
        let mut pad = Redacted::new([byte; 128]);
        for (p, k) in pad.expose_secret_mut().iter_mut().zip(key) {
            *p ^= k;
        }
        ScalarSha512::compress_blocks(state, std::slice::from_ref(pad.expose_secret()));
    }
    let pads = pads.expose_secret();
    let workers = if cfg!(miri) || dst.len() < 512 * 1024 {
        1
    } else {
        thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16)
            .min(dst.len() / (256 * 1024))
    };
    if workers == 1 {
        expand::<C>(pads, start, dst);
        return Ok(());
    }
    let chunk = (dst.len() / GROUP).div_ceil(workers) * GROUP;
    thread::scope(|scope| {
        let (first, rest) = dst.split_at_mut(chunk);
        for (i, out) in rest.chunks_mut(chunk).enumerate() {
            let at = start + ((i + 1) * chunk / BLOCK_BYTES) as u128;
            thread::Builder::new().spawn_scoped(scope, move || expand::<C>(pads, at, out))?;
        }
        expand::<C>(pads, start, first);
        Ok(())
    })
}

fn tail(bytes: usize) -> [u8; 128] {
    let mut block = [0; 128];
    block[bytes] = 0x80;
    block[112..].copy_from_slice(&((128 + bytes as u128) * 8).to_be_bytes());
    block
}

fn write_digest(dst: &mut [u8], state: &[u64; 8]) {
    for (out, word) in dst.chunks_exact_mut(8).zip(state) {
        out.copy_from_slice(&word.to_be_bytes());
    }
}

fn expand<C: Sha512Compress>(pads: &[[u64; 8]; 2], mut at: u128, dst: &mut [u8]) {
    let n = OUTPUT_DOMAIN.len();
    let mut inner = [tail(n + 16); 4];
    for block in &mut inner {
        block[..n].copy_from_slice(OUTPUT_DOMAIN);
    }
    let mut states = Redacted::new([[0; 8]; 4]);
    let mut outer = Redacted::new([tail(BLOCK_BYTES); 4]);
    for group in dst.chunks_exact_mut(GROUP) {
        for block in &mut inner {
            block[n..n + 16].copy_from_slice(&at.to_le_bytes());
            at += 1;
        }
        let states = states.expose_secret_mut();
        states.fill(pads[0]);
        C::compress_four_blocks(states, &inner);
        for (block, state) in outer.expose_secret_mut().iter_mut().zip(states.iter()) {
            write_digest(&mut block[..BLOCK_BYTES], state);
        }
        states.fill(pads[1]);
        C::compress_four_blocks(states, outer.expose_secret());
        for (out, state) in group.chunks_exact_mut(BLOCK_BYTES).zip(states.iter()) {
            write_digest(out, state);
        }
    }
}
