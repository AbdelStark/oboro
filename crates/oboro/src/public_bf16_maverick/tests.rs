use super::*;
use FfnMatrix::*;
use ProjectionRole::*;

const TEST: Shape = Shape {
    layers: 48,
    width: 20,
    dense_width: 8,
    expert_width: 4,
    experts: 3,
    query_heads: 10,
    kv_heads: 2,
    head_width: 2,
    vocab: 5,
};

struct Fixture {
    logits: Vec<u16>,
    available_expert: u8,
    gains: Vec<u16>,
    roles: Vec<ProjectionRole>,
    norms: Vec<NormRole>,
    malformed: Option<ProjectionRole>,
    routed_input: Vec<u16>,
    shared_input: Vec<u16>,
    shared_identity: bool,
}

impl Default for Fixture {
    fn default() -> Self {
        Self {
            logits: vec![0xbf80, 0x8000, 0],
            available_expert: 1,
            gains: vec![0x3f80; TEST.width],
            roles: vec![],
            norms: vec![],
            malformed: None,
            routed_input: vec![],
            shared_input: vec![],
            shared_identity: false,
        }
    }
}

impl MaverickSource for Fixture {
    type Error = NativeFpError;
    fn embedding(&mut self, _: u32) -> Result<Vec<u16>, Self::Error> {
        Ok(vec![0x3f80; TEST.width])
    }
    fn norm(&mut self, role: NormRole) -> Result<Vec<u16>, Self::Error> {
        self.norms.push(role);
        Ok(self.gains.clone())
    }
    fn project(
        &mut self,
        role: ProjectionRole,
        input: &[u16],
        outputs: usize,
    ) -> Result<Vec<u16>, Self::Error> {
        self.roles.push(role);
        if self.malformed == Some(role) {
            return Ok(vec![0x7f80; outputs]);
        }
        match role {
            Router(_) => Ok(self.logits.clone()),
            Routed(_, id, _) if id != self.available_expert => Err(NativeFpError::ClaimMismatch),
            Routed(_, _, m) => {
                if m == Gate {
                    self.routed_input = input.to_vec();
                }
                // Unit coordinate selectors, repeated or restricted to the requested width.
                Ok((0..outputs).map(|i| input[i % input.len()]).collect())
            }
            Shared(_, m) => {
                if m == Gate {
                    self.shared_input = input.to_vec();
                }
                if self.shared_identity {
                    Ok((0..outputs).map(|i| input[i % input.len()]).collect())
                } else {
                    Ok(vec![0; outputs])
                }
            }
            Head => Ok(vec![0, 0x8000, 0x3f80, 0x3f80, 0xbf80]),
            _ => Ok(vec![0; outputs]),
        }
    }
}

#[test]
fn signed_router_tie_selects_registered_expert_and_scales_before_gating() {
    // At x=(2,-2) the router logits tie at signed zero; the lower tied ID
    // receives (1,-1). An identity-coordinate SwiGLU produces
    // (SiLU(1),-SiLU(-1)), with the shared branch identically zero.
    let x = [0x4000, 0xc000];
    let shape = Shape {
        width: 2,
        expert_width: 2,
        ..TEST
    };
    let mut source = Fixture::default();
    let (out, id) = moe(&shape, 1, &mut source, &x, &mut Sha512::new()).unwrap();
    assert_eq!((id, source.routed_input), (1, vec![0x3f80, 0xbf80]));
    assert_eq!(source.shared_input, x);
    assert_eq!(out, [0x3f3b, 0x3e8a]);
    // The forged placement sigmoid(router)*expert(x) gives SiLU(2) at
    // coordinate zero, BF16 0x3fe1. It cannot satisfy the replayed graph.
    assert_ne!(out[0], 0x3fe1);
    assert_eq!(
        source.roles,
        [
            Router(1),
            Routed(1, 1, Gate),
            Routed(1, 1, Up),
            Routed(1, 1, Down),
            Shared(1, Gate),
            Shared(1, Up),
            Shared(1, Down)
        ]
    );
    let mut wrong = Fixture {
        available_expert: 2,
        ..Default::default()
    };
    assert_eq!(
        moe(&shape, 1, &mut wrong, &x, &mut Sha512::new()),
        Err(NativeFpError::ClaimMismatch)
    );
    assert_eq!(wrong.roles, [Router(1), Routed(1, 1, Gate)]);
}

#[test]
fn shared_and_routed_ffns_round_separately_then_sum() {
    // At x=2 the independent shared identity FFN yields 3.515625
    // (BF16 0x4061), and the routed identity FFN at x/2 yields
    // 0.73046875 (0x3f3b). Their sum rounds to 4.25.
    let mut source = Fixture {
        shared_identity: true,
        ..Default::default()
    };
    let (out, _) = moe(
        &TEST,
        1,
        &mut source,
        &[0x4000; TEST.width],
        &mut Sha512::new(),
    )
    .unwrap();
    assert_eq!(out, [0x4088; TEST.width]);
}

#[test]
fn compare_router_logits_before_bf16_sigmoid_saturation() {
    // Sigmoid(16) and sigmoid(32) both serve as 1 in BF16. Ranking their
    // served sigmoid outputs would incorrectly select index zero.
    let mut source = Fixture {
        logits: vec![0x4180, 0x4200, 0x4200],
        ..Default::default()
    };
    let (out, id) = moe(
        &TEST,
        3,
        &mut source,
        &[0x3f80; TEST.width],
        &mut Sha512::new(),
    )
    .unwrap();
    assert_eq!(id, 1);
    assert_eq!(out, [0x3f3b; TEST.width]);
    assert_eq!(source.routed_input, source.shared_input);
}

#[test]
fn rms_normalization_cast_precedes_gain() {
    let mut source = Fixture {
        gains: vec![0x3f24, 0x3f80],
        ..Default::default()
    };
    // First coordinate: 1/sqrt(2.5+epsilon) rounds to 0x3f22. Its
    // rounded product with 0x3f24 is 0x3ed0. Fusing the gain gives 0x3ecf.
    let out = normalize(
        &mut source,
        NormRole::Final,
        &[0x3f80, 0x4000],
        &mut Sha512::new(),
    )
    .unwrap();
    assert_eq!(out[0], 0x3ed0);
    assert_ne!(out[0], 0x3ecf);
}

#[test]
fn groups_five_consecutive_query_heads_per_kv_head() {
    let (scores, context) = attention(
        10,
        2,
        2,
        &[0x3f80; 20],
        &[0x3f80, 0x3f80, 0xc000, 0xc000],
        &[1, 2, 3, 4],
    )
    .unwrap();
    assert_eq!(&scores[..5], &[0x3fb5; 5]);
    assert_eq!(&scores[5..], &[0xc035; 5]);
    assert_eq!(&context[..10], &[1, 2].repeat(5));
    assert_eq!(&context[10..], &[3, 4].repeat(5));
    for (q, k, v) in [(19, 4, 4), (20, 2, 4), (20, 4, 3)] {
        assert_eq!(
            attention(10, 2, 2, &vec![0; q], &vec![0; k], &vec![0; v]),
            Err(NativeFpError::Shape)
        );
    }
}

#[test]
fn full_layer_schedule_checks_every_projection_and_hashes_raw_router_logits() {
    let mut source = Fixture::default();
    let ok = execute(&TEST, 0, &mut source).unwrap();
    assert_eq!((source.roles.len(), source.norms.len()), (433, 97));
    assert_eq!(ok.experts, vec![1; 24]);
    assert_eq!(ok.blocks.len(), 48);
    assert_eq!(ok.token_id, 2);
    for (l, b) in ok.blocks.iter().enumerate() {
        assert_eq!(b.layer, l);
        assert_eq!(b.expert, (l % 2 == 1).then_some(1));
    }
    let mut edited = Fixture {
        logits: vec![0xc000, 0x8000, 0],
        ..Default::default()
    };
    let other = execute(&TEST, 0, &mut edited).unwrap();
    assert_eq!(other.logits, ok.logits);
    assert_eq!(other.experts, ok.experts);
    assert_eq!(other.blocks[1].state_sha512, ok.blocks[1].state_sha512);
    assert_ne!(other.blocks[1].trace_sha512, ok.blocks[1].trace_sha512);
    assert_ne!(other.trace_sha512, ok.trace_sha512);
    for bad in [
        Query(0),
        Value(0),
        Dense(0, Up),
        Router(1),
        Shared(1, Down),
        Routed(1, 1, Gate),
        Head,
    ] {
        let mut malformed = Fixture {
            malformed: Some(bad),
            ..Default::default()
        };
        assert!(matches!(
            execute(&TEST, 0, &mut malformed),
            Err(NativeFpError::NonFinite)
        ));
    }
    assert!(matches!(
        execute(&TEST, 5, &mut source),
        Err(NativeFpError::Shape)
    ));
    let mut truncated = Fixture {
        logits: vec![0; 2],
        ..Default::default()
    };
    assert!(matches!(
        execute(&TEST, 0, &mut truncated),
        Err(NativeFpError::Shape)
    ));
}

#[test]
fn official_geometry_and_physical_roles() {
    let m = Shape::maverick().unwrap();
    assert_eq!(
        (m.layers, m.width, m.dense_width, m.expert_width, m.experts),
        (48, 5120, 16384, 8192, 128)
    );
    assert_eq!(
        (m.query_heads, m.kv_heads, m.head_width, m.vocab),
        (40, 8, 128, 202048)
    );
    assert_eq!(EPSILON_BITS, 1.0e-5_f32.to_bits());
    assert_eq!(
        norm_name(NormRole::Final),
        "language_model.model.norm.weight"
    );
    assert_eq!(
        Dense(0, Gate).tensor_name().unwrap(),
        "language_model.model.layers.0.feed_forward.gate_proj.weight"
    );
    assert_eq!(
        Shared(1, Up).tensor_name().unwrap(),
        "language_model.model.layers.1.feed_forward.shared_expert.up_proj.weight"
    );
    assert_eq!(Routed(1, 127, Down).tensor_name(), None);
    assert_eq!(Head.tensor_name().unwrap(), "language_model.lm_head.weight");
}
