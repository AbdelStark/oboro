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
    let y = rotate(&impulses).unwrap();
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
    let y = rotate(&x).unwrap();
    // Inputs 129/128; cos = 138/256, sin = 215/256. A fused
    // (cos-sin)*129/128 rounds to 0xbe9b instead of the two BF16 operations.
    assert_eq!((y[0], y[HALF]), (0xbe9c, 0x3fb2));
}

#[test]
fn normalized_weights_round_each_rational_independently() {
    assert_eq!(softmax([0, 0x8000]).unwrap(), [0x3f00; 2]);
    assert_eq!(softmax([0xff7f, 0x7f7f]).unwrap(), [0, 0x3f80]);
    assert_eq!(softmax([0x7f7f, 0xff7f]).unwrap(), [0x3f80, 0]);
    assert_eq!(probability(0.5, 0.5), 0x3eab); // 1/3
    assert_eq!(probability(1.0, 0.5), 0x3f2b); // 2/3
    assert_eq!(probability(widened(1), widened(1)), 1);
    // All nonnegative BF16 exponential terms up to 1. Check both choices
    // against the midpoint on either side using exact dyadic inequalities.
    for e in 0..=0x3f80 {
        let e = widened(e);
        for n in [e, 1.0] {
            let y = probability(n, e);
            let m = |i| (widened(i) + widened(i + 1)) * 0.5;
            if y != 0 {
                let low = m(y - 1);
                assert!(n - low >= low * e);
            }
            let high = m(y);
            assert!(n - high <= high * e);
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
    let out = two_key_attention(&shape, &query, &key, &value, &prior).unwrap();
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

#[derive(Default)]
struct Source {
    contexts: Vec<Vec<u16>>,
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
            Value(_) | Head => x[..outputs].to_vec(),
            AttentionOutput(_) => {
                self.contexts.push(x.to_vec());
                x.to_vec()
            }
            Query(_) | Key(_) | Gate(_) | Up(_) | Down(_) => vec![0; outputs],
        })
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
