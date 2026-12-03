use oboro_core::wire::MoeSubMode::{self, MoeActiveTouch, MoePrivateZk};
use oboro_core::{
    sha512, ArithmeticProfile, ChallengePhase, ErrorCode, Ext12M31, OboroErrorCode, ObroHeader,
    RegimeFlags, Transcript512, TranscriptError,
};
use oboro_moe::{
    ExpertRoot, ExpertWeightRoots, MoeError, RegisteredExpertLayer, NUM_MAVERICK_EXPERTS,
};

const PRIVATE_FLAGS: u8 = RegimeFlags::ACTIVE_MOE | RegimeFlags::ZK_TV0;

fn registered_roots() -> [ExpertWeightRoots; NUM_MAVERICK_EXPERTS] {
    std::array::from_fn(|e| {
        let root = |role| {
            let mut digest = [0; 64];
            digest[0] = e as u8;
            digest[1] = role;
            digest
        };
        ExpertWeightRoots {
            gate: root(1),
            up: root(2),
            down: root(3),
        }
    })
}

fn presented(roots: &[ExpertWeightRoots; NUM_MAVERICK_EXPERTS], ids: &[u8]) -> Vec<ExpertRoot> {
    ids.iter()
        .map(|&expert| ExpertRoot {
            expert,
            weights: roots[usize::from(expert)],
        })
        .collect()
}

fn transcript(bits: u8) -> Transcript512 {
    let mut tr = Transcript512::new(b"expert-roots-integration");
    let flags = RegimeFlags::from_bits_checked(bits).unwrap();
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis12M31WorldB, flags, 0);
    tr.absorb_wire_header(&header.encode()).unwrap();
    tr
}

#[test]
fn private_layer_binds_384_roots_for_each_request_history() {
    let roots = registered_roots();
    let layer = RegisteredExpertLayer {
        layer: 47,
        roots: &roots,
    };
    let all = presented(&roots, &(0..128).collect::<Vec<_>>());
    // Two public test prefixes stand in for different upstream witnesses.
    // The expected registered model and its root schedule are identical.
    for history in [[0, 0, 0, 0], [1, 62, 64, 127]] {
        let mut tr = transcript(PRIVATE_FLAGS);
        tr.absorb_phase1_root(b"test-request", &sha512(&history))
            .unwrap();
        let before = tr.sequence();
        layer.bind(&mut tr, MoePrivateZk, None, &all).unwrap();
        assert_eq!(tr.sequence() - before, 128 * 3);
    }
}

#[test]
fn active_touch_binds_authorized_experts_in_explicit_role_order() {
    let roots = registered_roots();
    let layer = RegisteredExpertLayer {
        layer: 1,
        roots: &roots,
    };
    let ids = [0, 63, 64, 127];
    let mask = Some([1 | (1 << 63), 1 | (1 << 63)]);
    let records = presented(&roots, &ids);
    for bits in [RegimeFlags::ACTIVE_MOE, PRIVATE_FLAGS] {
        let mut tr = transcript(bits);
        let before = tr.sequence();
        layer.bind(&mut tr, MoeActiveTouch, mask, &records).unwrap();
        assert_eq!(tr.sequence() - before, 12);

        let mut reference = transcript(bits);
        for id in ids {
            let entry = roots[usize::from(id)];
            for (role, root) in [(1, entry.gate), (2, entry.up), (3, entry.down)] {
                let mut label = b"moe-root-v1".to_vec();
                label.extend([2, 1, role, id]); // public touch, layer 1, projection, expert
                reference.absorb_phase1_root(&label, &root).unwrap();
            }
        }
        assert_eq!(
            tr.squeeze_ext12(ChallengePhase::Sumcheck, b"k").unwrap(),
            reference
                .squeeze_ext12(ChallengePhase::Sumcheck, b"k")
                .unwrap()
        );
    }
}

#[test]
fn each_registered_role_and_layer_affects_later_challenges() {
    let challenge = |index, roots: &[ExpertWeightRoots; NUM_MAVERICK_EXPERTS]| {
        let layer = RegisteredExpertLayer {
            layer: index,
            roots,
        };
        let mut tr = transcript(PRIVATE_FLAGS);
        layer
            .bind(
                &mut tr,
                MoeActiveTouch,
                Some([0, 1 << 63]),
                &presented(roots, &[127]),
            )
            .unwrap();
        tr.squeeze_ext12(ChallengePhase::Sumcheck, b"j").unwrap()
    };
    let mut roots = registered_roots();
    let expected = challenge(1, &roots);
    assert_ne!(expected, challenge(3, &roots));
    let original = roots[127];
    for role in 0..3 {
        let expert = &mut roots[127];
        let digest = match role {
            0 => &mut expert.gate,
            1 => &mut expert.up,
            _ => &mut expert.down,
        };
        digest[63] ^= 1;
        assert_ne!(expected, challenge(1, &roots));
        roots[127] = original;
    }
}

#[test]
fn a_mismatch_anywhere_leaves_the_transcript_untouched() {
    let roots = registered_roots();
    let layer = RegisteredExpertLayer {
        layer: 3,
        roots: &roots,
    };
    let mut all = presented(&roots, &(0..128).collect::<Vec<_>>());
    let mut tr = transcript(PRIVATE_FLAGS);
    let before = tr.sequence();
    let mut reject = |records: &[ExpertRoot], code| {
        assert_eq!(
            layer
                .bind(&mut tr, MoePrivateZk, None, records)
                .unwrap_err()
                .code(),
            code
        );
        assert_eq!(tr.sequence(), before);
    };
    reject(&all[..127], ErrorCode::MOE_002);
    let original = all[127];
    for role in 0..3 {
        let weights = &mut all[127].weights;
        match role {
            0 => weights.gate[63] ^= 1,
            1 => weights.up[63] ^= 1,
            _ => weights.down[63] ^= 1,
        }
        reject(&all, ErrorCode::MOE_012);
        all[127] = original;
    }
    let weights = &mut all[127].weights;
    std::mem::swap(&mut weights.gate, &mut weights.up);
    reject(&all, ErrorCode::MOE_012);
    all[127] = all[126];
    reject(&all, ErrorCode::MOE_012);
    all[127] = original;
    all.swap(126, 127);
    reject(&all, ErrorCode::MOE_012);
}

#[test]
fn declared_mode_layer_and_touch_set_must_match() {
    let roots = registered_roots();
    let records = presented(&roots, &[0]);
    for (index, bits, mode, mask) in [
        (0, PRIVATE_FLAGS, MoeActiveTouch, Some([1, 0])),
        (48, PRIVATE_FLAGS, MoeActiveTouch, Some([1, 0])),
        (1, RegimeFlags::ZK_TV0, MoeActiveTouch, Some([1, 0])),
        (1, PRIVATE_FLAGS, MoeSubMode::DenseNone, None),
        (1, RegimeFlags::ACTIVE_MOE, MoePrivateZk, None),
        (1, PRIVATE_FLAGS, MoePrivateZk, Some([1, 0])),
        (1, PRIVATE_FLAGS, MoeActiveTouch, None),
        (1, PRIVATE_FLAGS, MoeActiveTouch, Some([0, 0])),
        (1, PRIVATE_FLAGS, MoeActiveTouch, Some([2, 0])),
        (1, PRIVATE_FLAGS, MoeActiveTouch, Some([3, 0])),
    ] {
        let layer = RegisteredExpertLayer {
            layer: index,
            roots: &roots,
        };
        let mut tr = transcript(bits);
        let before = tr.sequence();
        assert_eq!(
            layer.bind(&mut tr, mode, mask, &records),
            Err(MoeError::InvalidExpertRoots)
        );
        assert_eq!(tr.sequence(), before);
    }
}

#[test]
fn roots_precede_both_sumcheck_axes_and_require_a_bound_header() {
    let roots = registered_roots();
    let layer = RegisteredExpertLayer {
        layer: 1,
        roots: &roots,
    };
    let records = presented(&roots, &[0]);
    let bind = |tr: &mut Transcript512| layer.bind(tr, MoeActiveTouch, Some([1, 0]), &records);
    let mut unbound = Transcript512::new(b"no-header");
    assert_eq!(
        bind(&mut unbound),
        Err(MoeError::Transcript(TranscriptError::HeaderNotBound))
    );
    assert_eq!(unbound.sequence(), 0);
    for axis in [b"k", b"j"] {
        let mut tr = transcript(PRIVATE_FLAGS);
        tr.absorb_phase1_root(b"test-prefix", &[0; 64]).unwrap();
        let _: Ext12M31 = tr.squeeze_ext12(ChallengePhase::Sumcheck, axis).unwrap();
        let before = tr.sequence();
        assert!(matches!(
            bind(&mut tr),
            Err(MoeError::Transcript(
                TranscriptError::InvalidStageTransition { .. }
            ))
        ));
        assert_eq!(tr.sequence(), before);
    }
}
