use super::arithmetic::attention;
use super::*;

use oboro_core::sha512;
use oboro_ir::{llama3_1_8b, llama4_maverick_17b_128e};

const SHAPE: SingletonShape = SingletonShape {
    layers: 2,
    width: 8,
    ffn_width: 6,
    query_heads: 4,
    kv_heads: 2,
    head_width: 2,
    vocabulary_size: 6,
};
const EMB: [u16; 8] = [
    0x3f80, 0x4000, 0xbf80, 0xc000, 0x4040, 0xc040, 0x4080, 0xc080,
];
const EPS: u32 = 0x3e80_0000;

#[derive(Default)]
struct Fixture {
    roles: Vec<ProjectionRole>,
    norms: Vec<NormRole>,
    audits: Vec<BlockAudit>,
    altered_query: bool,
    altered_value: bool,
    bad_role: Option<ProjectionRole>,
    logits: Option<Vec<u16>>,
}

impl SingletonSource for Fixture {
    type Error = NativeFpError;
    fn embedding(&mut self, token: u32) -> Result<Vec<u16>, Self::Error> {
        let mut row = EMB;
        row.rotate_left(token as usize);
        Ok(row.to_vec())
    }
    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>, Self::Error> {
        self.norms.push(role);
        Ok(vec![
            match role {
                NormRole::Input(_) => 0x3f80,
                NormRole::PostAttention(_) => 0x3f00,
                NormRole::Final => 0x4000,
            };
            8
        ])
    }
    fn project(
        &mut self,
        role: ProjectionRole,
        x: &[u16],
        outputs: usize,
    ) -> Result<Vec<u16>, Self::Error> {
        use ProjectionRole::*;
        self.roles.push(role);
        if Some(role) == self.bad_role {
            return Ok(vec![]);
        }
        if role == Head {
            if let Some(logits) = &self.logits {
                return Ok(logits.clone());
            }
        }
        // Every row of each fixture matrix selects exactly one input coordinate.
        let shift = match role {
            Query(l) => l + usize::from(self.altered_query),
            Key(l) => l + 1,
            Value(l) => l + 3 + usize::from(self.altered_value),
            AttentionOutput(l) => l + 2,
            Gate(l) => l + 2,
            Up(l) => l + 4,
            Down(l) => l + 1,
            Head => 1,
        };
        Ok((0..outputs).map(|i| x[(i + shift) % x.len()]).collect())
    }
    fn completed_block(&mut self, audit: &BlockAudit) -> Result<(), Self::Error> {
        self.audits.push(audit.clone());
        Ok(())
    }
}

fn digest(row: &[u16]) -> [u8; 64] {
    sha512(&row.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>())
}

#[test]
fn two_blocks_match_independent_residuals_and_logits() {
    use ProjectionRole::*;
    let mut source = Fixture::default();
    let result = execute_singleton(&SHAPE, 0, EPS, &mut source).unwrap();
    // Independent scalar reference: enumerate finite BF16 values and minimize
    // distance with ties to an even encoding, evaluate SiLU in binary64, and
    // select the smallest magnitude within half a served ULP. Duplicate each
    // two-lane value head twice before applying the output projection.
    let first = [
        0x3e9a, 0x4051, 0xbffe, 0xbf08, 0x3fe3, 0xbfd2, 0x4053, 0xc02f,
    ];
    let last = [
        0xbec7, 0x4096, 0xc056, 0x3f73, 0x3f0d, 0xbf54, 0x4027, 0xbffe,
    ];
    assert_eq!(result.blocks.len(), 2);
    assert_eq!(result.blocks[0].state_sha512, digest(&first));
    assert_eq!(result.blocks[1].state_sha512, digest(&last));
    assert_eq!(result.blocks, source.audits);
    assert_eq!(
        result.logits,
        [0x4075, 0xc02f, 0x3f47, 0x3ee6, 0xbf2d, 0x4008]
    );
    assert_eq!(result.token_id, 0);
    assert_eq!(
        source.roles,
        [
            Query(0),
            Key(0),
            Value(0),
            AttentionOutput(0),
            Gate(0),
            Up(0),
            Down(0),
            Query(1),
            Key(1),
            Value(1),
            AttentionOutput(1),
            Gate(1),
            Up(1),
            Down(1),
            Head
        ]
    );
    assert_eq!(
        source.norms,
        [
            NormRole::Input(0),
            NormRole::PostAttention(0),
            NormRole::Input(1),
            NormRole::PostAttention(1),
            NormRole::Final
        ]
    );

    let changed_q = execute_singleton(
        &SHAPE,
        0,
        EPS,
        &mut Fixture {
            altered_query: true,
            ..Fixture::default()
        },
    )
    .unwrap();
    assert_eq!(changed_q.logits, result.logits);
    assert_ne!(
        changed_q.blocks[0].trace_sha512,
        result.blocks[0].trace_sha512
    );
    let changed_v = execute_singleton(
        &SHAPE,
        0,
        EPS,
        &mut Fixture {
            altered_value: true,
            ..Fixture::default()
        },
    )
    .unwrap();
    assert_ne!(changed_v.logits, result.logits);
    let changed_token = execute_singleton(&SHAPE, 1, EPS, &mut Fixture::default()).unwrap();
    assert_ne!(changed_token.logits, result.logits);
}

#[test]
fn rejects_bad_shapes_and_nonfinite_values_before_selecting_winner() {
    assert_eq!(
        SingletonShape::from_blueprint(&llama3_1_8b())
            .unwrap()
            .ffn_width,
        14_336
    );
    assert_eq!(
        SingletonShape::from_blueprint(&llama4_maverick_17b_128e()),
        Err(NativeFpError::Shape)
    );
    for shape in [
        SingletonShape {
            query_heads: 3,
            ..SHAPE
        },
        SingletonShape {
            kv_heads: 0,
            ..SHAPE
        },
        SingletonShape {
            head_width: usize::MAX,
            ..SHAPE
        },
    ] {
        assert!(execute_singleton(&shape, 0, EPS, &mut Fixture::default()).is_err());
    }
    for eps in [0, 0xbf80_0000, 0x7f80_0000, 0x7fc0_0000] {
        assert!(execute_singleton(&SHAPE, 0, eps, &mut Fixture::default()).is_err());
    }
    assert!(execute_singleton(&SHAPE, 6, EPS, &mut Fixture::default()).is_err());
    for role in [
        ProjectionRole::Query(1),
        ProjectionRole::Key(0),
        ProjectionRole::Value(1),
        ProjectionRole::AttentionOutput(0),
        ProjectionRole::Gate(1),
        ProjectionRole::Up(0),
        ProjectionRole::Down(1),
        ProjectionRole::Head,
    ] {
        assert!(matches!(
            execute_singleton(
                &SHAPE,
                0,
                EPS,
                &mut Fixture {
                    bad_role: Some(role),
                    ..Fixture::default()
                }
            ),
            Err(NativeFpError::Shape)
        ));
    }
    let mut nonfinite = Fixture {
        logits: Some(vec![0, 0, 0, 0, 0, 0x7f81]),
        ..Fixture::default()
    };
    assert!(matches!(
        execute_singleton(&SHAPE, 0, EPS, &mut nonfinite),
        Err(NativeFpError::NonFinite)
    ));
    let mut tie = Fixture {
        logits: Some(vec![0x8000, 0, 0xbf80, 0x8000, 0, 0]),
        ..Fixture::default()
    };
    assert_eq!(
        execute_singleton(&SHAPE, 0, EPS, &mut tie)
            .unwrap()
            .token_id,
        0
    );
}

#[test]
fn rounds_signed_zeros_subnormal_midpoints_and_residuals() {
    assert_eq!(
        multiply(&[0x8000, 0, 1, 3], &[0x3f80, 0xbf80, 0x3f00, 0x3f00]).unwrap(),
        [0x8000, 0x8000, 0, 2]
    );
    assert_eq!(
        add(
            &[0x8000, 0x8000, 0x3f80, 0x3f80, 0x3f81],
            &[0x8000, 0, 0xbf80, 0x3b80, 0x3b80]
        )
        .unwrap(),
        [0x8000, 0, 0, 0x3f80, 0x3f82]
    );
    assert_eq!(multiply(&[0x7f7f], &[0x4000]), Err(NativeFpError::Overflow));
    assert_eq!(
        silu(&[0x8000, 0, 0x3f80, 0xbf80]).unwrap(),
        [0x8000, 0, 0x3f3b, 0xbe8a]
    );
    let (scores, context) = attention(
        SHAPE.query_heads,
        SHAPE.kv_heads,
        SHAPE.head_width,
        &[0x3f80; 8],
        &[0x3f80, 0x3f80, 0xc000, 0xc000],
        &[1, 2, 0x8000, 4],
    )
    .unwrap();
    assert_eq!(scores, [0x3fb5, 0x3fb5, 0xc035, 0xc035]);
    assert_eq!(context, [1, 2, 1, 2, 0x8000, 4, 0x8000, 4]);
    assert!(attention(
        SHAPE.query_heads,
        SHAPE.kv_heads,
        SHAPE.head_width,
        &[0x7f7f; 8],
        &[0x7f7f; 4],
        &[0; 4]
    )
    .is_err());
}

#[test]
fn streamed_word_hash_preserves_unaligned_prefixed_rows() {
    let words: Vec<_> = (0..4097).map(|i| (i * 193) as u16).collect();
    for n in [0, 1, 63, 64, 65, 1023, 1024, 1025, words.len()] {
        let row = &words[..n];
        let mut h = Sha512::new();
        h.update(b"trace");
        write_words(&mut h, row);
        let mut expected = b"trace".to_vec();
        expected.extend(row.iter().flat_map(|w| w.to_le_bytes()));
        assert_eq!(h.finalize(), sha512(&expected));
    }
}
