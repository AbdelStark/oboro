use super::*;
use crate::public_bf16_singleton::{execute_singleton, NormRole, ProjectionRole};

const SHAPE: SingletonShape = SingletonShape {
    layers: 2,
    width: HEAD,
    ffn_width: HEAD,
    query_heads: 1,
    kv_heads: 1,
    head_width: HEAD,
    vocabulary_size: 3,
};
const EPS: u32 = 0x3727_c5ac;

#[test]
fn position_one_rotates_half_split_lanes_at_all_frequency_regimes() {
    let mut impulses = vec![0; 2 * HEAD];
    impulses[..HALF].fill(0x3f80);
    impulses[HEAD + HALF..].fill(0x3f80);
    let y = rotate(&impulses, 1).unwrap();
    // High frequency, two interpolated frequencies, and a fully scaled low frequency.
    for (j, c, s) in [
        (0, 0x3f0a, 0x3f57),
        (30, 0x3f80, 0x3ab4),
        (34, 0x3f80, 0x393b),
        (63, 0x3f80, 0x34a5),
    ] {
        assert_eq!(
            (y[j], y[j + HALF], y[HEAD + j], y[HEAD + HALF + j]),
            (c, s, s | 0x8000, c)
        );
    }
}

#[test]
fn rotary_rounds_each_product_before_adding() {
    let mut x = [0; HEAD];
    x[0] = 0x3f81;
    x[HALF] = 0x3f81;
    let y = rotate(&x, 1).unwrap();
    // Inputs 129/128; cos = 138/256, sin = 215/256. A fused
    // (cos-sin)*129/128 rounds to 0xbe9b instead of the two BF16 operations.
    assert_eq!((y[0], y[HALF]), (0xbe9c, 0x3fb2));
}

#[test]
fn normalized_weights_round_each_rational_independently() {
    assert_eq!(softmax(&[0, 0x8000]).unwrap(), [0x3f00; 2]);
    assert_eq!(softmax(&[0xff7f, 0x7f7f]).unwrap(), [0, 0x3f80]);
    assert_eq!(softmax(&[0x7f7f, 0xff7f]).unwrap(), [0x3f80, 0]);
    // Independent historic pair reference: compare both adjacent midpoints
    // using the exact sign of n-m versus m*e. In the nontrivial range,
    // Sterbenz's lemma makes n-m exact, and m*e has at most 17 bits.
    for e in 0..=0x3f80 {
        let mut p = [e, 0x3f80];
        normalize_bf16_exp_terms(&mut p).unwrap();
        let e = widened(e);
        for (y, n) in p.into_iter().zip([e, 1.0]) {
            let midpoint = |i| (widened(i) + widened(i + 1)) * 0.5;
            let above = |i| {
                let m = midpoint(i);
                n > 2.0 * m || (n >= m && (n - m > m * e || (n - m == m * e && i & 1 != 0)))
            };
            assert!(y == 0 || above(y - 1));
            assert!(!above(y));
        }
    }
}

#[test]
fn grouped_query_heads_select_chronological_values_with_their_own_keys() {
    let shape = SingletonShape {
        query_heads: 4,
        kv_heads: 2,
        width: 4 * HEAD,
        ..SHAPE
    };
    let mut query = vec![0; shape.width];
    for (i, h) in query.chunks_exact_mut(HEAD).enumerate() {
        h[0] = if i % 2 == 0 { 0x4300 } else { 0xc300 }; // ±128
    }
    let mut key = vec![0; 2 * HEAD];
    key[0] = 0x4200;
    key[HEAD] = 0xc200; // ±32
    let prior = KeyValue {
        key: key.iter().map(|w| w ^ 0x8000).collect(),
        value: [vec![0x4000; HEAD], vec![0x4080; HEAD]].concat(),
    };
    let value = [vec![0x3f80; HEAD], vec![0x4040; HEAD]].concat();
    let out = causal_attention(&shape, &query, &[prior], &KeyValue { key, value }).unwrap();
    assert_eq!(
        out.probabilities,
        [0, 0x3f80, 0x3f80, 0, 0x3f80, 0, 0, 0x3f80]
    );
    for (head, expected) in out
        .context
        .chunks_exact(HEAD)
        .zip([0x3f80, 0x4000, 0x4080, 0x4040])
    {
        assert_eq!(head, [expected; HEAD]);
    }
    assert!(out.scores[0] & 0x8000 != 0 && out.scores[1] & 0x8000 == 0);
}

#[test]
fn causal_dot_retains_midpoint_tails_and_cancellation() {
    let mut q = [0; HEAD];
    let mut k = [0; HEAD];
    q[..3].copy_from_slice(&[0x3f80, 0x3b80, 1]); // 1 + 1/256 + 2^-133
    k[..3].fill(0x3f80);
    assert_eq!(nearest(1.0 + 1.0 / 256.0).unwrap(), 0x3f80);
    assert_eq!(score_dot(&q, &k).unwrap(), 0x3f81);
    q[2] = 0x8001;
    assert_eq!(score_dot(&q, &k).unwrap(), 0x3f80);
    q[..3].copy_from_slice(&[0x7f7f, 0x8001, 0xff7f]);
    k[1] = 1;
    assert_eq!(score_dot(&q, &k).unwrap(), 0x8000);
    k[1] = 0;
    assert_eq!(score_dot(&q, &k).unwrap(), 0);
    k[1] = 0x7f80;
    assert_eq!(score_dot(&q, &k), Err(NativeFpError::NonFinite));
    q[..3].copy_from_slice(&[0x7f7f, 0, 0]);
    k[..3].copy_from_slice(&[0x4000, 0, 0]);
    assert_eq!(score_dot(&q, &k), Err(NativeFpError::Overflow));
}

#[test]
fn chronological_value_lanes_match_independent_integer_dots() {
    let mut state = 0xf8a42673u32;
    let mut word = || {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        (state as u16 & 0x807f) | ((((state >> 16) % 150) as u16) << 7)
    };
    let score_input = |w: u16| (w & 0x807f) | ((121 + ((w >> 7) % 8)) << 7);
    let query: Vec<_> = (0..HEAD).map(|_| score_input(word())).collect();
    let history: Vec<_> = (0..1024)
        .map(|_| KeyValue {
            key: (0..HEAD).map(|_| score_input(word())).collect(),
            value: (0..HEAD).map(|_| word()).collect(),
        })
        .collect();
    for n in [2, 31, 257, 1024] {
        let out = causal_attention(&SHAPE, &query, &history[..n - 1], &history[n - 1]).unwrap();
        let scores: Vec<_> = history[..n]
            .iter()
            .map(|kv| scaled_score(bf16_dot(&query, &kv.key).unwrap().bits, HEAD))
            .collect();
        assert_eq!(out.scores, scores);
        let probs = softmax(&scores).unwrap();
        assert_eq!(out.probabilities, probs);
        for lane in 0..HEAD {
            let values: Vec<_> = history[..n].iter().map(|kv| kv.value[lane]).collect();
            assert_eq!(out.context[lane], bf16_dot(&probs, &values).unwrap().bits);
        }
    }
}

#[derive(Default)]
struct Source {
    contexts: Vec<Vec<u16>>,
    values: Vec<Vec<u16>>,
    fail_head: bool,
}
impl SingletonSource for Source {
    type Error = NativeFpError;
    fn embedding(&mut self, token: u32) -> Result<Vec<u16>, Self::Error> {
        let mut out = vec![0; HEAD];
        out[token as usize] = 0x3f80;
        Ok(out)
    }
    fn norm(&mut self, _: NormRole) -> Result<Vec<u16>, Self::Error> {
        Ok(vec![0x3f80; HEAD])
    }
    fn project(
        &mut self,
        role: ProjectionRole,
        x: &[u16],
        outputs: usize,
    ) -> Result<Vec<u16>, Self::Error> {
        use ProjectionRole::*;
        Ok(match role {
            Value(_) => {
                self.values.push(x.to_vec());
                x[..outputs].to_vec()
            }
            Head if self.fail_head => return Err(NativeFpError::ClaimMismatch),
            Head => x[..outputs].to_vec(),
            AttentionOutput(_) => {
                self.contexts.push(x.to_vec());
                x.to_vec()
            }
            Query(_) | Key(_) | Gate(_) | Up(_) | Down(_) => vec![0; outputs],
        })
    }
}

impl ReplaySource for Source {}

#[test]
fn replay_traces_match_the_original_sequence_encoding() {
    // At 699697a, collect the four ordered trace digests after each of
    // positions 0, 1 and 2. These cover the three domain prefixes.
    let mut replay = ReplaySequence::new(&SingletonShape { layers: 4, ..SHAPE }, EPS).unwrap();
    replay.traces = Some(Default::default());
    let mut hashes = Vec::new();
    for token in 0..3 {
        let result = replay.append(token, &mut Source::default()).unwrap();
        for block in result.blocks {
            hashes.extend_from_slice(&block.trace_sha512);
        }
    }
    assert_eq!(
        oboro_core::sha512(&hashes),
        [
            0xf8, 0x74, 0x24, 0xbc, 0x2f, 0x4c, 0x41, 0xdc, 0x75, 0xcc, 0x58, 0x61, 0x95, 0xf2,
            0xed, 0xb6, 0x73, 0x0e, 0xd8, 0x33, 0x6a, 0xb9, 0x52, 0x84, 0xf0, 0xd0, 0x56, 0x6b,
            0x88, 0x75, 0x32, 0x31, 0x7a, 0x53, 0x00, 0xf9, 0xd3, 0xcb, 0x25, 0xdb, 0x26, 0x23,
            0xc4, 0xfa, 0x41, 0xa0, 0xd1, 0x39, 0xd5, 0x03, 0x5b, 0x24, 0x9b, 0xe2, 0xfe, 0xd8,
            0x07, 0x00, 0x66, 0x13, 0x05, 0x18, 0x39, 0x62
        ]
    );
}

#[test]
fn replay_traces_match_streaming_across_layers_positions_and_failed_appends() {
    for layers in [3, 4, 5, 8, 11, 32] {
        let shape = SingletonShape { layers, ..SHAPE };
        let mut serial = CausalSequence::new(&shape, EPS).unwrap();
        let mut replay = ReplaySequence::new(&shape, EPS).unwrap();
        // Exercise the same four-message framing on scalar and SIMD builders.
        replay.traces = Some(Default::default());
        let positions = if layers == 8 { 34 } else { 4 };
        for p in 0..positions {
            if p == 2 {
                let mut failed = Source {
                    fail_head: true,
                    ..Default::default()
                };
                assert!(matches!(
                    replay.append(0, &mut failed),
                    Err(NativeFpError::ClaimMismatch)
                ));
                assert_eq!(serial.tokens(), replay.graph.tokens());
                assert!(replay.graph.history.iter().all(|l| l.len() == p));
            }
            let token = (p % 3) as u32;
            let want = serial.append(token, &mut Source::default()).unwrap();
            let got = replay.append(token, &mut Source::default()).unwrap();
            assert_eq!(got.blocks, want.blocks, "layers={layers} position={p}");
            assert_eq!(got.logits, want.logits);
            assert_eq!(got.token_id, want.token_id);
        }
        let (mut original, mut actual) = (Vec::new(), Vec::new());
        serial.encode_kv(&mut original);
        replay.graph.encode_kv(&mut actual);
        assert_eq!(actual, original);
    }
}

#[test]
fn prefix_matches_singleton_and_only_the_suffix_can_read_history() {
    let mut alone = Source::default();
    let single = execute_singleton(&SHAPE, 0, EPS, &mut alone).unwrap();
    let mut first = Source::default();
    let mut second = Source::default();
    let [prefix, suffix] = execute_pair(&SHAPE, [0, 1], EPS, &mut first, &mut second).unwrap();
    assert_eq!(prefix.logits, single.logits);
    assert_eq!(prefix.blocks, single.blocks);
    assert_eq!(first.contexts, alone.contexts);
    // Equal scores force a mean of the earlier V on lane zero and local V on lane one.
    let half = product(first.contexts[0][0], 0x3f00).unwrap();
    assert_ne!(half, 0);
    assert_eq!(second.contexts[0][..2], [half, half]);
    assert_eq!(second.contexts[0][2..], [0; HEAD - 2]);
    let mut other_first = Source::default();
    let mut other_second = Source::default();
    let [_, changed] =
        execute_pair(&SHAPE, [2, 1], EPS, &mut other_first, &mut other_second).unwrap();
    assert_eq!(other_second.contexts[0][..3], [0, half, half]);
    assert_ne!(suffix.logits, changed.logits);
    assert_ne!(
        suffix.blocks[0].trace_sha512,
        changed.blocks[0].trace_sha512
    );
    assert!(execute_pair(
        &SingletonShape {
            head_width: 64,
            ..SHAPE
        },
        [0, 1],
        EPS,
        &mut first,
        &mut second
    )
    .is_err());
}

#[test]
fn block_prefix_reuses_pair_arithmetic_and_preserves_every_earlier_residual() {
    const N: usize = 32;
    let tokens: Vec<_> = (0..N).map(|i| (i % 3) as u32).collect();
    let mut first = Source::default();
    let mut second = Source::default();
    let states: Vec<_> = tokens
        .iter()
        .map(|&token| first.embedding(token).unwrap())
        .collect();
    let [a, b] = execute_pair(&SHAPE, [0, 1], EPS, &mut first, &mut second).unwrap();
    let run = |t: &[u32], s: &[Vec<u16>]| {
        let mut count = 0;
        let result = execute_first_block(&SHAPE, t, EPS, s, |p| {
            assert_eq!(p, count);
            count += 1;
            Ok(Source::default())
        })
        .unwrap();
        assert_eq!(count, t.len());
        result
    };
    let full = run(&tokens, &states);
    assert_eq!(full[0].1, a.blocks[0]);
    assert_eq!(full[1].1, b.blocks[0]);
    for n in [1, 8] {
        assert_eq!(run(&tokens[..n], &states[..n]), full[..n]);
    }
    // Zero Q and K make all three attention probabilities equal BF16(1/3).
    // For positions 0..2 the sole nonzero V lanes are respectively 0,1,2.
    let third = product(first.contexts[0][0], 0x3eab).unwrap();
    assert_eq!(
        &full[2].0[..3],
        &[third, third, nearest(widened(third) + 1.0).unwrap()]
    );
    let mut changed = states.clone();
    changed[7].rotate_left(1);
    let alternative = run(&tokens, &changed);
    assert_eq!(&full[..7], &alternative[..7]);
    assert_ne!(full[31].0, alternative[31].0);
}

#[test]
fn block_rejects_bad_inputs_and_rope_requires_all_128_lanes() {
    let source = |_| Ok(Source::default());
    let row = vec![0; HEAD];
    for n in [0, 33] {
        assert!(
            execute_first_block(&SHAPE, &vec![0; n], EPS, &vec![row.clone(); n], source).is_err()
        );
    }
    assert!(execute_first_block(&SHAPE, &[0], EPS, &[], source).is_err());
    assert!(execute_first_block(&SHAPE, &[0], EPS, &[vec![0; HEAD - 1]], source).is_err());
    for eps in [0, 0x80000000, 0x7f800000, 0x7fc00000] {
        assert!(
            execute_first_block(&SHAPE, &[0], eps, std::slice::from_ref(&row), source).is_err()
        );
    }
    assert!(execute_first_block(&SHAPE, &[3], EPS, std::slice::from_ref(&row), source).is_err());
    assert!(execute_first_block(&SHAPE, &[0], EPS, &[vec![0x7f80; HEAD]], source).is_err());
    assert!(execute_first_block(
        &SingletonShape {
            width: 64,
            head_width: 64,
            ..SHAPE
        },
        &[0],
        EPS,
        &[vec![0; 64]],
        source
    )
    .is_err());
}

#[test]
fn last_position_uses_both_signs_of_scaled_rotary_coefficients() {
    let mut x = [0; HEAD];
    x[..HALF].fill(0x3f80);
    let rotated = rotate(&x, 31).unwrap();
    // Independent scalar values at 31 radians, at an intermediate frequency
    // with negative cosine, and in the released smooth/fully divided regions.
    for (i, c, s) in [
        (0, 0x3f6a, 0xbecf),
        (3, 0xbeff, 0xbf5e),
        (30, 0x3f80, 0x3d2e),
        (63, 0x3f80, 0x3720),
    ] {
        assert_eq!((rotated[i], rotated[i + HALF]), (c, s));
    }
}

#[test]
fn sequence_reuses_pair_and_keeps_each_layers_full_causal_history_after_retry() {
    let pair = execute_pair(
        &SHAPE,
        [0, 1],
        EPS,
        &mut Source::default(),
        &mut Source::default(),
    )
    .unwrap();
    let mut seq = CausalSequence::new(&SHAPE, EPS).unwrap();
    let mut history: Vec<Vec<Vec<u16>>> = vec![Vec::new(); SHAPE.layers];
    let mut source = Source::default();
    // 40 positions cross the 32-position cohort extent without a boundary.
    for p in 0..40 {
        if p == 2 {
            let mut failed = Source {
                fail_head: true,
                ..Source::default()
            };
            assert!(seq.append(0, &mut failed).is_err());
            assert_eq!(failed.contexts.len(), SHAPE.layers);
            assert!(seq.history.iter().all(|layer| layer.len() == p));
        }
        source.contexts.clear();
        source.values.clear();
        let result = seq.append((p % 3) as u32, &mut source).unwrap();
        if let Some(expected) = pair.get(p) {
            assert_eq!(result.token_id, expected.token_id);
            assert_eq!(result.logits, expected.logits);
            assert_eq!(result.blocks, expected.blocks);
        }
        let prob = vec![nearest(1.0 / (p + 1) as f64).unwrap(); p + 1];
        for (l, values) in history.iter_mut().enumerate() {
            values.push(source.values[l].clone());
            // With fixed zero queries/keys all probabilities are equal. Each
            // layer exposes its own true values, including the current position.
            for lane in 0..3 {
                let v: Vec<_> = values.iter().map(|row| row[lane]).collect();
                assert_eq!(source.contexts[l][lane], bf16_dot(&prob, &v).unwrap().bits);
            }
        }
        assert!(seq.history.iter().all(|layer| layer.len() == p + 1));
    }
    // The rotary table ends at absolute position 1,023.
    let kv = |n: usize| vec![0u8; 4 * HEAD * n * SHAPE.layers];
    let full = MAX_SEQUENCE_POSITIONS;
    let mut seq = CausalSequence::from_prefix(&SHAPE, EPS, vec![0; full], &kv(full)).unwrap();
    assert!(seq.append(0, &mut source).is_err());
    assert!(CausalSequence::from_prefix(&SHAPE, EPS, vec![0; full + 1], &kv(full + 1)).is_err());
}

#[test]
fn long_rotary_table_is_pinned_extends_the_short_table_and_matches_binary64() {
    let hex: String = oboro_core::sha512(COEFFICIENTS)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(hex, "ad04882c2ea633c0aae7edc9d8109acf10b47226d36ce14abaed8f50a0237c216549ce2b7073f716808e7d644a09b28710cacf637963aeffda3368df1255d229");
    assert_eq!(
        COEFFICIENTS[..8192],
        include_bytes!("../rope-positions-0-31.bin")[..]
    );
    // Independent of the directed-interval generator: released Llama 3.1 scaling
    // (factor 8, low 1, high 4, original context 8,192) evaluated in binary64.
    for position in [32usize, 33, 511, 512, 1000, 1023] {
        for lane in 0..HALF {
            let base = 500000f64.powf(-(lane as f64) / 64.0);
            let z = base * 8192.0 / (2.0 * std::f64::consts::PI);
            let omega = base * (1.0 + 7.0 * ((z - 1.0) / 3.0).clamp(0.0, 1.0)) / 8.0;
            let (sin, cos) = (position as f64 * omega).sin_cos();
            assert_eq!(coefficient(position, lane), nearest(cos).unwrap());
            assert_eq!(coefficient(position, lane + HALF), nearest(sin).unwrap());
        }
    }
}

#[test]
fn restoring_both_prefix_lengths_preserves_two_appends_at_all_layers() {
    // Nonzero, distinguishable K/V rows exercise rotation as well as serialized row order.
    struct Rotating(Source);
    impl SingletonSource for Rotating {
        type Error = NativeFpError;
        fn embedding(&mut self, t: u32) -> Result<Vec<u16>, Self::Error> {
            self.0.embedding(t)
        }
        fn norm(&mut self, r: NormRole) -> Result<Vec<u16>, Self::Error> {
            self.0.norm(r)
        }
        fn project(
            &mut self,
            r: ProjectionRole,
            x: &[u16],
            rows: usize,
        ) -> Result<Vec<u16>, Self::Error> {
            if matches!(r, ProjectionRole::Key(_) | ProjectionRole::Query(_)) {
                return Ok(x[..rows].to_vec());
            }
            self.0.project(r, x, rows)
        }
    }
    let tokens: Vec<_> = (0..18).map(|p| (p % 3) as u32).collect();
    let mut original = CausalSequence::new(&SHAPE, EPS).unwrap();
    let mut source = Rotating(Source::default());
    let reference: Vec<_> = tokens
        .iter()
        .map(|&token| original.append(token, &mut source).unwrap())
        .collect();
    for n in [8, 16] {
        let saved = original.prefix(n).unwrap();
        let mut encoded = vec![];
        saved.encode_kv(&mut encoded);
        assert!(
            CausalSequence::from_prefix(&SHAPE, EPS, tokens[..n].to_vec(), &encoded[2..]).is_err()
        );
        let mut resumed =
            CausalSequence::from_prefix(&SHAPE, EPS, tokens[..n].to_vec(), &encoded).unwrap();
        for p in n..n + 2 {
            let got = resumed.append(tokens[p], &mut source).unwrap();
            assert_eq!(got.logits, reference[p].logits);
            assert_eq!(got.blocks, reference[p].blocks);
            assert_eq!(got.token_id, reference[p].token_id);
        }
        let mut expected = Vec::new();
        original.prefix(n + 2).unwrap().encode_kv(&mut expected);
        let mut computed = Vec::new();
        resumed.encode_kv(&mut computed);
        assert_eq!(computed, expected);
    }
}

#[test]
fn cached_gqa4_sequence_matches_direct_causal_attention_and_trace() {
    // 4 query heads sharing 1 KV head exercises the specialized `group == 4`
    // fast path, zero-probability skip, pre-encoded trace bytes, and prefix restore.
    let gqa4 = SingletonShape {
        layers: 1,
        width: 4 * HEAD,
        ffn_width: HEAD,
        query_heads: 4,
        kv_heads: 1,
        head_width: HEAD,
        vocabulary_size: 8,
    };
    let tokens: Vec<u32> = (0..10).map(|p| (p % 5) as u32).collect();
    let residuals: Vec<Vec<u16>> = (0..tokens.len())
        .map(|p| {
            (0..gqa4.width)
                .map(|j| {
                    let sign = if (p + j) % 3 == 0 { 0x8000 } else { 0 };
                    sign | (0x3e80 + (((p * 19 + j * 7) % 160) as u16))
                })
                .collect()
        })
        .collect();

    struct GqaSource<'a> {
        residuals: &'a [Vec<u16>],
        pos: usize,
    }
    impl SingletonSource for GqaSource<'_> {
        type Error = NativeFpError;
        fn embedding(&mut self, _token: u32) -> Result<Vec<u16>, Self::Error> {
            Ok(self.residuals[self.pos].clone())
        }
        fn norm(&mut self, _role: NormRole) -> Result<Vec<u16>, Self::Error> {
            Ok(vec![0x3f80; 4 * HEAD])
        }
        fn project(
            &mut self,
            role: ProjectionRole,
            x: &[u16],
            outputs: usize,
        ) -> Result<Vec<u16>, Self::Error> {
            let p = self.pos;
            let shift = match role {
                ProjectionRole::Query(_) => 3,
                ProjectionRole::Key(_) => 17,
                ProjectionRole::Value(_) => 41,
                ProjectionRole::AttentionOutput(_) => 5,
                ProjectionRole::Gate(_) => 11,
                ProjectionRole::Up(_) => 23,
                ProjectionRole::Down(_) => 29,
                ProjectionRole::Head => 7,
            };
            Ok((0..outputs)
                .map(|i| {
                    // Produce large scores on alternating positions so some softmax terms hit 0.
                    let w = x[(i + shift + p * 5) % x.len()];
                    if matches!(role, ProjectionRole::Query(_) | ProjectionRole::Key(_))
                        && (p % 4 == 0)
                    {
                        (w & 0x8000) | 0x4180
                    } else {
                        w
                    }
                })
                .collect())
        }
    }

    // `execute_first_block` uses the uncached `KeyValue` + `trace_row` + `causal_attention` path.
    let direct = execute_first_block(&gqa4, &tokens, EPS, &residuals, |pos| {
        Ok(GqaSource {
            residuals: &residuals,
            pos,
        })
    })
    .unwrap();

    let mut seq = CausalSequence::new(&gqa4, EPS).unwrap();
    for (pos, &tok) in tokens.iter().enumerate() {
        let mut src = GqaSource {
            residuals: &residuals,
            pos,
        };
        let res = seq.append(tok, &mut src).unwrap();
        assert_eq!(res.blocks.len(), 1);
        assert_eq!(
            res.blocks[0], direct[pos].1,
            "cached GQA4 trace/state diverged at position {pos}"
        );
    }

    // Verify prefix + encode_kv + from_prefix roundtrip on the same GQA4 sequence.
    let saved = seq.prefix(6).unwrap();
    let mut kv_bytes = Vec::new();
    saved.encode_kv(&mut kv_bytes);
    let mut resumed =
        CausalSequence::from_prefix(&gqa4, EPS, tokens[..6].to_vec(), &kv_bytes).unwrap();
    for (pos, &tok) in tokens.iter().enumerate().skip(6) {
        let mut src = GqaSource {
            residuals: &residuals,
            pos,
        };
        let res = resumed.append(tok, &mut src).unwrap();
        assert_eq!(res.blocks[0], direct[pos].1, "resumed pos {pos}");
    }
}

#[test]
#[cfg(feature = "proving")]
fn cpu_projection_matches_integer_dots_at_ties_cancellation_and_extremes() {
    let input = [0x3f80; 8];
    let mut rows = [
        [0x3f80, 0x3b80, 0, 0, 0, 0, 0, 0],
        [0x3f81, 0x3b80, 0, 0, 0, 0, 0, 0],
        [0x3f80, 0x3b80, 1, 0, 0, 0, 0, 0],
        [0x7f7f, 0xff7f, 0x8001, 0, 0, 0, 0, 0],
        [0x8000; 8],
    ];
    let got = super::project_cpu(rows.as_flattened(), &input).unwrap();
    assert_eq!(got, [0x3f80, 0x3f82, 0x3f81, 0x8001, 0]);
    rows[0][7] = 0xff80;
    assert!(matches!(
        super::project_cpu(rows.as_flattened(), &input),
        Err(NativeFpError::NonFinite)
    ));
    for k in [3, 8, 24, 4096, 14336, 16384] {
        let values = |n, b| {
            (0..n)
                .map(|i| {
                    (0x3980 + ((i * b + i / 7) & 0x7ff)) as u16
                        | if (i ^ b) & 1 == 0 { 0x8000 } else { 0 }
                })
                .collect::<Vec<_>>()
        };
        let w = values(17 * k, 13);
        let x = values(k, 37);
        let got = super::project_cpu(&w, &x).unwrap();
        for (out, row) in got.iter().zip(w.chunks_exact(k)) {
            assert_eq!(*out, bf16_dot(row, &x).unwrap().bits);
        }
    }
}

#[test]
#[ignore = "CPU diagnostic with synthetic positions at the registered dense dimensions"]
fn trace_lane_timing() {
    struct Synthetic;
    impl SingletonSource for Synthetic {
        type Error = NativeFpError;
        fn embedding(&mut self, token: u32) -> Result<Vec<u16>, Self::Error> {
            Ok(row(4096, token as usize))
        }
        fn norm(&mut self, _: NormRole) -> Result<Vec<u16>, Self::Error> {
            Ok(vec![0x3f80; 4096])
        }
        fn project(
            &mut self,
            role: ProjectionRole,
            x: &[u16],
            outputs: usize,
        ) -> Result<Vec<u16>, Self::Error> {
            use ProjectionRole::*;
            let shift = match role {
                Query(i) => 3 * i + 4,
                Key(i) => 5 * i + 2,
                Value(i) => 9 * i + 3,
                AttentionOutput(i) => i + 1,
                Gate(i) => i + 5,
                Up(i) => i + 9,
                Down(i) => i + 4,
                Head => 1,
            };
            Ok((0..outputs).map(|i| x[(i + shift) % x.len()]).collect())
        }
    }
    impl ReplaySource for Synthetic {}
    fn row(n: usize, seed: usize) -> Vec<u16> {
        let mut v = (seed as u32).wrapping_add(1).wrapping_mul(0x9e3779b9);
        (0..n)
            .map(|_| {
                v ^= v << 13;
                v ^= v >> 17;
                v ^= v << 5;
                ((v >> 16) as u16 & 0x807f) | 0x3e00
            })
            .collect()
    }
    let variant = std::env::var("TRACE_MODE").unwrap();
    let shape = SingletonShape::from_blueprint(&oboro_ir::llama3_1_8b()).unwrap();
    assert_eq!(shape.layers, 32);
    assert_eq!(shape.width, 4096);
    assert_eq!(shape.kv_heads * shape.head_width, 1024);
    let mut r = ReplaySequence::new(&shape, EPS).unwrap();
    let native = r.traces.is_some();
    match variant.as_str() {
        "A" => r.traces = None,
        "B" => assert!(native),
        "F" => r.traces = Some(Default::default()),
        _ => panic!(),
    }
    let mut hashes = oboro_core::Sha512::new();
    let mut costs = Vec::new();
    let mut capacity = 0;
    let mut bytes = 0;
    let mut max_len = 0;
    let mut max_stored = 0;
    for p in [0, 1, 2, 31, 32, 127, 128, 255, 511, 512, 767, 1022] {
        while r.graph.tokens.len() < p {
            let at = r.graph.tokens.len();
            for (layer, h) in r.graph.history.iter_mut().enumerate() {
                let k = 2 * (at * shape.layers + layer);
                h.push(&KeyValue {
                    key: row(1024, k),
                    value: row(1024, k + 1),
                });
            }
            r.graph.tokens.push((at % 123) as u32);
        }
        assert_eq!(r.graph.tokens.len(), p);
        assert!(r.graph.history.iter().all(|l| l.len() == p));
        let t = std::time::Instant::now();
        let reply = r.append((p % 123) as u32, &mut Synthetic).unwrap();
        costs.push(t.elapsed().as_micros());
        assert_eq!(reply.blocks.len(), 32);
        hashes.update(&reply.token_id.to_le_bytes());
        for v in reply.logits {
            hashes.update(&v.to_le_bytes())
        }
        for b in reply.blocks {
            hashes.update(&(b.layer as u64).to_le_bytes());
            hashes.update(&b.trace_sha512);
            hashes.update(&b.state_sha512);
        }
        if let Some(traces) = r.traces.as_ref() {
            max_len = max_len.max(traces[0].len());
            max_stored = max_stored.max(traces.iter().map(Vec::len).sum::<usize>());
            assert!(traces.iter().all(|t| t.len() == traces[0].len()));
            bytes += traces[0].len() * 32;
            capacity = capacity.max(traces.iter().map(Vec::capacity).sum::<usize>());
        }
    }
    let mut image = Vec::new();
    r.graph.encode_kv(&mut image);
    hashes.update(&image);
    let digest: String = hashes
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let total: u128 = costs.iter().sum();
    println!("lane_replay {variant} {native} {total} {bytes} {capacity} {max_len} {max_stored} {digest} {costs:?}");
}
