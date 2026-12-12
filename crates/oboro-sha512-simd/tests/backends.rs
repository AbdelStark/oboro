//! SHA-512 compression, dispatch and Merkle known-answer and differential checks.
//! The expected data come from NIST's byte-oriented SHA-2 response files (CAVS 11.0 / 11.1).
//! <https://csrc.nist.gov/CSRC/media/Projects/Cryptographic-Algorithm-Validation-Program/documents/shs/shabytetestvectors.zip>
//! The archive's SHA-256 is 929ef80b7b3418aca026643f6f248815913b60e01741a44bba9e118067f4c9b8.

#![forbid(unsafe_code)]

use oboro_core::sha512::{sha512, ScalarSha512, Sha512Compress, SHA512_INITIAL_STATE};
use oboro_sha512_simd::{RuntimeSha512, Sha512Backend};

fn finish<B: Sha512Compress>(mut state: [u64; 8], tail: &[u8], message_len: usize) -> [u8; 64] {
    assert_eq!(tail.len(), message_len % 128);
    let mut pad = [[0; 128]; 2];
    let last = usize::from(tail.len() >= 112);
    pad[0][..tail.len()].copy_from_slice(tail);
    pad[0][tail.len()] = 0x80;
    pad[last][112..].copy_from_slice(&((message_len as u128) * 8).to_be_bytes());
    B::compress_blocks(&mut state, &pad[..=last]);
    let mut digest = [0; 64];
    for (out, word) in digest.chunks_exact_mut(8).zip(state) {
        out.copy_from_slice(&word.to_be_bytes());
    }
    digest
}

fn digest<B: Sha512Compress>(message: &[u8]) -> [u8; 64] {
    let mut state = SHA512_INITIAL_STATE;
    let mut chunks = message.chunks_exact(128);
    for chunk in &mut chunks {
        B::compress_blocks(&mut state, std::slice::from_ref(chunk.try_into().unwrap()));
    }
    finish::<B>(state, chunks.remainder(), message.len())
}

fn hex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn four_independent_messages_keep_their_own_lengths_and_slots() {
    use oboro_core::sha512::sha512_four_with;

    let cases: Vec<_> = include_str!("nist-sha512.txt")
        .trim()
        .split("\n\n")
        .map(|case| {
            let mut lines = case.lines().skip(1);
            (hex(lines.next().unwrap()), hex(lines.next().unwrap()))
        })
        .collect();
    for i in 0..cases.len() {
        let group = core::array::from_fn(|lane| &cases[(i + lane) % cases.len()]);
        let got = sha512_four_with::<RuntimeSha512>(group.map(|(m, _)| m.as_slice()));
        for (hash, (_, expected)) in got.iter().zip(group) {
            assert_eq!(hash.as_slice(), expected);
        }
    }
    for lengths in [
        [0, 111, 112, 127],
        [128, 239, 240, 255],
        [256, 511, 4096, 16385],
    ] {
        let rows: [Vec<u8>; 4] = core::array::from_fn(|lane| {
            (0..lengths[lane])
                .map(|i| (i * 13 + 19 * lane) as u8)
                .collect()
        });
        let messages = rows.each_ref().map(Vec::as_slice);
        assert_eq!(
            sha512_four_with::<RuntimeSha512>(messages),
            messages.map(sha512)
        );
    }
}

#[test]
fn nist_cavp_short_and_long_messages() {
    for case in include_str!("nist-sha512.txt").trim().split("\n\n") {
        let mut lines = case.lines();
        let name = lines.next().unwrap();
        let message = hex(lines.next().unwrap());
        let expected = hex(lines.next().unwrap());
        assert_eq!(lines.next(), None);
        assert_eq!(sha512(&message).as_slice(), expected, "{name}");
        assert_eq!(
            digest::<RuntimeSha512>(&message).as_slice(),
            expected,
            "{name}"
        );
        for width in [1, 111, 112, 127, 128, 129, 257] {
            let mut stream = oboro_core::Sha512::new();
            for (i, chunk) in message.chunks(width).enumerate() {
                if i % 2 == 0 {
                    stream.update_with::<RuntimeSha512>(chunk);
                } else {
                    stream.update(chunk);
                }
            }
            assert_eq!(
                stream.finalize().as_slice(),
                expected,
                "{name} width {width}"
            );
        }
    }
}

#[test]
#[cfg_attr(
    miri,
    ignore = "100,000 hashes; short and long CAVP cases run under Miri"
)]
fn nist_cavp_monte_carlo() {
    // SHA512Monte.rsp. Each outer iteration starts with three copies of
    // the previous seed and advances the three-digest window 1,000 times.
    let mut seed: [u8; 64] = hex(
        "5c337de5caf35d18ed90b5cddfce001ca1b8ee8602f367e7c24ccca6f893802\
         fb1aca7a3dae32dcd60800a59959bc540d63237876b799229ae71a2526fbc52cd",
    )
    .try_into()
    .unwrap();
    let mut checkpoints = [
        (
            0,
            "ada69add0071b794463c8806a177326735fa624b68ab7bcab2388b9276c036e4\
             eaaff87333e83c81c0bca0359d4aeebcbcfd314c0630e0c2af68c1fb19cc470e",
        ),
        (
            1,
            "ef219b37c24ae507a2b2b26d1add51b31fb5327eb8c3b19b882fe38049433db\
             eccd63b3d5b99ba2398920bcefb8aca98cd28a1ee5d2aaf139ce58a15d71b06b4",
        ),
        (
            99,
            "4aa7dad74eb51d09a6ae7735c4b795b078f51c314f14f42a0d63071e13bdc5fd\
              9f51612e77b36d44567502a3b5eb66c609ec017e51d8df93e58d1a44f3c1e375",
        ),
    ]
    .into_iter()
    .peekable();
    for count in 0..100 {
        let mut message = [0; 192];
        for chunk in message.chunks_exact_mut(64) {
            chunk.copy_from_slice(&seed);
        }
        for _ in 0..1_000 {
            seed = digest::<RuntimeSha512>(&message);
            message.copy_within(64.., 0);
            message[128..].copy_from_slice(&seed);
        }
        if let Some((_, expected)) = checkpoints.next_if(|(i, _)| *i == count) {
            assert_eq!(seed.as_slice(), hex(expected), "COUNT = {count}");
        }
    }
    assert!(checkpoints.next().is_none());
}

fn sample_byte(index: usize) -> u8 {
    ((index * 37) ^ (index >> 2) ^ (index >> 8)) as u8
}

#[test]
fn differential_digest_for_every_prefix_length() {
    let length = if cfg!(miri) { 256 } else { 16_384 };
    let bytes: Vec<_> = (0..length).map(sample_byte).collect();
    let mut scalar = SHA512_INITIAL_STATE;
    let mut runtime = scalar;
    // Each prefix has an independent digest. Reuse its complete-block state
    // so the exhaustive length sweep performs linear work.
    for len in 0..=length {
        let start = len / 128 * 128;
        if len != 0 && len == start {
            let block = std::slice::from_ref(bytes[len - 128..len].try_into().unwrap());
            ScalarSha512::compress_blocks(&mut scalar, block);
            RuntimeSha512::compress_blocks(&mut runtime, block);
        }
        // Miri runs the scalar fallback. Cover each padding transition there;
        // the native test above spans every length on the selected backend.
        if cfg!(miri) && !matches!(len % 128, 0 | 1 | 111 | 112 | 127) {
            continue;
        }
        let tail = &bytes[start..len];
        assert_eq!(
            finish::<RuntimeSha512>(runtime, tail, len),
            finish::<ScalarSha512>(scalar, tail, len),
            "length {len}"
        );
    }
}

// Keep each payload at its natural alignment while deliberately offsetting it
// from a SIMD-aligned base. Only safe Rust references cross the backend API.
#[repr(C, align(64))]
struct OffsetBuffer<T> {
    prefix: u8,
    data: T,
}

#[test]
fn four_independent_blocks_preserve_per_lane_chaining() {
    let mut expected: [[u64; 8]; 4] = core::array::from_fn(|lane| {
        core::array::from_fn(|i| {
            SHA512_INITIAL_STATE[(i + lane) % 8] ^ ((i as u64 + 1) << ((lane + 1) * 7))
        })
    });
    let mut actual = expected;
    for step in 0..5 {
        let blocks: [[u8; 128]; 4] = core::array::from_fn(|lane| {
            core::array::from_fn(|i| sample_byte(i + step * 173 + lane * 301))
        });
        for (s, b) in expected.iter_mut().zip(&blocks) {
            ScalarSha512::compress_blocks(s, core::slice::from_ref(b));
        }
        RuntimeSha512::compress_four_blocks(&mut actual, &blocks);
        assert_eq!(actual, expected, "step {step}");
    }
}

#[test]
fn unaligned_blocks_continue_a_non_iv_state() {
    let input: OffsetBuffer<[[u8; 128]; 7]> = OffsetBuffer {
        prefix: 0,
        data: std::array::from_fn(|b| std::array::from_fn(|i| sample_byte(b * 128 + i))),
    };
    let mut state = OffsetBuffer {
        prefix: 0,
        data: std::array::from_fn(|i| (i as u64 + 19).wrapping_mul(0x9e3779b97f4a7c15)),
    };
    assert_eq!(input.data.as_ptr() as usize % 64, 1);
    assert_eq!(
        state.data.as_ptr() as usize % 64,
        std::mem::align_of::<u64>()
    );
    let initial = state.data;
    let mut expected = initial;
    for block in &input.data {
        ScalarSha512::compress_blocks(&mut expected, std::slice::from_ref(block));
    }
    RuntimeSha512::compress_blocks(&mut state.data, &[]);
    assert_eq!(state.data, initial);
    RuntimeSha512::compress_blocks(&mut state.data, &input.data);
    assert_eq!(state.data, expected);
}

#[test]
fn every_merkle_pair_uses_the_node_domain_and_preserves_input_order() {
    let pairs: [_; 17] = std::array::from_fn(|p| {
        (
            std::array::from_fn(|i| sample_byte(p * 128 + i)),
            std::array::from_fn(|i| sample_byte(p * 128 + 64 + i)),
        )
    });
    let input = OffsetBuffer {
        prefix: 0,
        data: pairs,
    };
    assert_eq!(input.data.as_ptr() as usize % 64, 1);
    let expected = input.data.map(|(left, right)| {
        let mut message = [0; 129];
        message[0] = 1;
        message[1..65].copy_from_slice(&left);
        message[65..].copy_from_slice(&right);
        sha512(&message)
    });
    let mut output = OffsetBuffer {
        prefix: 0,
        data: [[0xa5; 64]; 19],
    };
    assert_eq!(output.data.as_ptr() as usize % 64, 1);
    for n in 0..=input.data.len() {
        if cfg!(miri) && !matches!(n, 0 | 1 | 3 | 4 | 5 | 17) {
            continue;
        }
        output.data.fill([0xa5; 64]);
        RuntimeSha512::compress_merkle_pairs(&input.data[..n], &mut output.data[1..=n]);
        assert_eq!(output.data[1..=n], expected[..n], "pair count {n}");
        assert_eq!(output.data[0], [0xa5; 64]);
        assert_eq!(output.data[n + 1], [0xa5; 64]);
    }
}

#[test]
fn mismatched_merkle_output_lengths_are_rejected() {
    let pairs = [([0; 64], [0; 64])];
    for len in [0, 2] {
        assert!(std::panic::catch_unwind(|| {
            RuntimeSha512::compress_merkle_pairs(&pairs, &mut vec![[0; 64]; len]);
        })
        .is_err());
    }
}

#[test]
fn dispatch_matches_the_available_instructions() {
    let actual = RuntimeSha512::backend();
    #[cfg(all(feature = "simd-sha512", not(miri), target_arch = "aarch64"))]
    if std::arch::is_aarch64_feature_detected!("sha3") {
        assert_eq!(actual, Sha512Backend::ArmSha512);
        return;
    }
    #[cfg(all(feature = "simd-sha512", not(miri), target_arch = "x86_64"))]
    if std::arch::is_x86_feature_detected!("avx2") {
        #[cfg(oboro_x86_sha512_intrinsics)]
        if std::arch::is_x86_feature_detected!("sha512") {
            assert_eq!(actual, Sha512Backend::X86Sha512);
            return;
        }
        assert_eq!(actual, Sha512Backend::Avx2);
        return;
    }
    assert_eq!(actual, Sha512Backend::Scalar);
}

#[test]
#[cfg_attr(
    miri,
    ignore = "one million bytes; smaller non-IV vectors run under Miri"
)]
fn consecutive_schedules_match_the_million_a_sha512_vector() {
    // NIST SHA-512 example, one million repetitions of the ASCII letter a.
    let mut hash = oboro_core::Sha512::new();
    let chunk = [b'a'; 1000];
    for _ in 0..1000 {
        hash.update_with::<RuntimeSha512>(&chunk);
    }
    let pin = hex(concat!(
        "e718483d0ce769644e2e42c7bc15b4638e1f98b13b2044285632a803afa973eb",
        "de0ff244877ea60a4cb0432ce577c31beb009c5c2c49aa2e4eadb217ad8cc09b",
    ));
    assert_eq!(hash.finalize().as_slice(), pin);
}

#[test]
fn consecutive_schedules_preserve_block_order_and_partial_updates() {
    let input = OffsetBuffer {
        prefix: 0,
        data: std::array::from_fn::<_, 2051, _>(sample_byte),
    };
    assert_eq!(input.data.as_ptr() as usize % 64, 1);
    let mut actual = SHA512_INITIAL_STATE.map(|word| !word);
    let mut expected = actual;
    for batch in input.data.chunks_exact(512) {
        for block in batch.chunks_exact(128) {
            ScalarSha512::compress_blocks(
                &mut expected,
                std::slice::from_ref(block.try_into().unwrap()),
            );
        }
        RuntimeSha512::compress_consecutive(&mut actual, batch.try_into().unwrap());
        assert_eq!(actual, expected);
    }
    let mut shuffled = input.data;
    let (a, b) = shuffled.split_at_mut(128);
    a.swap_with_slice(&mut b[..128]);
    let mut reordered = SHA512_INITIAL_STATE.map(|word| !word);
    for batch in shuffled.chunks_exact(512) {
        RuntimeSha512::compress_consecutive(&mut reordered, batch.try_into().unwrap());
    }
    assert_ne!(reordered, expected);

    let pin = oboro_core::sha512(&input.data);
    for split in [0, 1, 127, 128, 129, 511, 512, 513, 1024, 2049] {
        let mut hash = oboro_core::Sha512::new();
        hash.update_with::<RuntimeSha512>(&input.data[..split]);
        hash.update_with::<RuntimeSha512>(&input.data[split..]);
        assert_eq!(hash.finalize(), pin, "split at {split}");
    }
}

#[test]
fn compress_bytes_and_four_streams_match_scalar_on_unaligned_inputs() {
    let input = OffsetBuffer {
        prefix: 0,
        data: std::array::from_fn::<_, 2307, _>(sample_byte),
    };
    assert_eq!(input.data.as_ptr() as usize % 64, 1);
    let init = SHA512_INITIAL_STATE.map(|w| w.rotate_left(13) ^ 0xa5a5_5a5a_0f0f_f0f0);
    for len in [
        0usize, 1, 127, 128, 129, 255, 256, 384, 511, 512, 513, 640, 1024, 1535, 1536, 2307,
    ] {
        let mut expected = init;
        let mut actual = init;
        let exp_n = ScalarSha512::compress_bytes(&mut expected, &input.data[..len]);
        let act_n = RuntimeSha512::compress_bytes(&mut actual, &input.data[..len]);
        assert_eq!(act_n, len / 128 * 128);
        assert_eq!(act_n, exp_n);
        assert_eq!(actual, expected, "compress_bytes len={len}");
    }

    let streams: [OffsetBuffer<[u8; 2179]>; 4] = core::array::from_fn(|lane| OffsetBuffer {
        prefix: lane as u8,
        data: std::array::from_fn(|i| sample_byte(i * 5 + lane * 97)),
    });
    let init4: [[u64; 8]; 4] = core::array::from_fn(|lane| {
        core::array::from_fn(|w| init[w].wrapping_add((lane * 17 + w * 3) as u64))
    });
    for blocks in [0usize, 1, 2, 3, 4, 5, 8, 9, 17] {
        let mut expected = init4;
        let mut actual = init4;
        let refs: [&[u8]; 4] = core::array::from_fn(|lane| &streams[lane].data[..]);
        ScalarSha512::compress_four_streams(&mut expected, refs, blocks);
        RuntimeSha512::compress_four_streams(&mut actual, refs, blocks);
        assert_eq!(actual, expected, "compress_four_streams blocks={blocks}");
    }
}

#[test]
#[should_panic(expected = "every message must cover the requested block prefix")]
fn compress_four_streams_rejects_short_lane() {
    let mut states = [SHA512_INITIAL_STATE; 4];
    let full = [0u8; 256];
    let short = [0u8; 255];
    RuntimeSha512::compress_four_streams(&mut states, [&full, &full, &short, &full], 2);
}

#[cfg(unix)]
#[test]
#[ignore = "interleaved throughput comparison for 2^22 fresh 64-byte salts"]
fn fresh_salt_draws() {
    use oboro_core::{EntropySource, OsCsprng, Redacted};
    use std::time::Instant;

    fn draw(mut rng: impl EntropySource) -> u128 {
        let mut salts = Redacted::new(vec![[0u8; 64]; 1 << 22]);
        let start = Instant::now();
        rng.fill_bytes(salts.expose_secret_mut().as_flattened_mut())
            .unwrap();
        std::hint::black_box(salts.expose_secret());
        start.elapsed().as_micros()
    }

    println!("backend {}", RuntimeSha512::backend().as_str());
    for parallel in [false, true, true, false].repeat(2) {
        let us = if parallel {
            draw(OsCsprng::parallel_with_trusted_compressor::<RuntimeSha512>().unwrap())
        } else {
            draw(OsCsprng::new().unwrap())
        };
        println!("parallel={parallel} time_us={us}");
    }
}
