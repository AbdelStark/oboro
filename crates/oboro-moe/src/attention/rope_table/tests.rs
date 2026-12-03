use super::*;
use oboro_core::{ArithmeticProfile, ChallengePhase, ObroHeader, RegimeFlags};

fn header_bound() -> Transcript512 {
    let mut tr = Transcript512::new(b"public RoPE source");
    let header = ObroHeader::new(
        ArithmeticProfile::ExactCqis12M31WorldB,
        RegimeFlags::default_zk_cached(),
        0,
    );
    tr.absorb_wire_header(&header.encode()).unwrap();
    tr
}

#[test]
fn signed_position_major_pairs_have_a_stable_root_and_one_root_barrier() {
    let model = Vocabulary::Llama3_8B;
    let layout = RopePairLayout::AdjacentBit0;
    let plan = RopeLanePlan::new(layout, 6).unwrap();
    let cos: Vec<i16> = (0..128)
        .map(|i| (1000 * (i / 64) + i % 64) as i16)
        .collect();
    let sin: Vec<_> = cos.iter().map(|&x| -x).collect();
    let table = RopeQ14Table::new(model, layout, 2, 6, &cos, &sin).unwrap();
    // Independently computed SHA-512 using <IBBI for the header and <hh for the pairs.
    let hex = "093102ff9af666c261bea2c4fae5c7d3cd74c808d684922e1ed4400c88efa4d7c29a03eacfbd80385544b0d15c016d9be01577b918d2f714fdd02201f065c746";
    let expected =
        core::array::from_fn(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap());
    assert_eq!(table.root(), expected);

    let mut tr = header_bound();
    let original = tr.sequence();
    let bound = table.bind(&mut tr, model, plan, 2, &expected).unwrap();
    for layer in 0..32 {
        let (c, s) = bound.row(layer, 1).unwrap().unwrap();
        assert_eq!(c, &[1000, 1001, 1002]);
        assert_eq!(s, &[-1000, -1001, -1002]);
        assert_eq!(c.as_ptr(), cos[64..].as_ptr());
        assert_eq!(s.as_ptr(), sin[64..].as_ptr());
    }
    assert_eq!(bound.row(32, 0), Err(MoeError::InvalidRopeGeometry));
    assert_eq!(bound.row(0, 2), Err(MoeError::InvalidRopeGeometry));
    assert_eq!(tr.sequence(), original + 1);
    let mut replay = header_bound();
    replay
        .absorb_phase1_root(b"rope_2d_root", &expected)
        .unwrap();
    assert_eq!(
        tr.squeeze_ext12(ChallengePhase::Sumcheck, b"after RoPE")
            .unwrap(),
        replay
            .squeeze_ext12(ChallengePhase::Sumcheck, b"after RoPE")
            .unwrap()
    );
}

#[test]
fn all_36_local_layers_reuse_the_same_rows_and_12_nope_layers_skip_them() {
    let model = Vocabulary::Maverick;
    let layout = RopePairLayout::HalfHeadBit6;
    let plan = RopeLanePlan::new(layout, 128).unwrap();
    let cos: Vec<_> = (0..IROPE_CHUNK_SIZE * 64)
        .map(|i| (i / 64) as i16)
        .collect();
    let sin: Vec<_> = (0..IROPE_CHUNK_SIZE * 64)
        .map(|i| (i % 64) as i16)
        .collect();
    let table = RopeQ14Table::new(model, layout, IROPE_CHUNK_SIZE, 128, &cos, &sin).unwrap();
    let expected = table.root();
    let mut tr = header_bound();
    let bound = table
        .bind(&mut tr, model, plan, 1 << 20, &expected)
        .unwrap();
    let mut active = 0;
    for layer in 0..48 {
        let at_wrap = bound.row(layer, IROPE_CHUNK_SIZE).unwrap();
        if layer % 4 == 3 {
            assert!(at_wrap.is_none());
            assert!(bound.row(layer, (1 << 20) - 1).unwrap().is_none());
        } else {
            active += 1;
            let (c, s) = at_wrap.unwrap();
            assert_eq!(c.as_ptr(), cos.as_ptr());
            assert_eq!(s.as_ptr(), sin.as_ptr());
            assert_eq!(bound.row(layer, 0).unwrap().unwrap().0.as_ptr(), c.as_ptr());
            let (end, _) = bound.row(layer, (1 << 20) - 1).unwrap().unwrap();
            assert_eq!(end, &[8191; 64]);
        }
    }
    assert_eq!(active, 36);
    let mut input = [0; 128];
    input[7] = -321;
    assert_eq!(
        bound.rotate_head(3, IROPE_CHUNK_SIZE, &input).unwrap(),
        input
    );
    assert_eq!(bound.row(48, 0), Err(MoeError::InvalidRopeGeometry));
    assert_eq!(bound.row(3, usize::MAX), Err(MoeError::InvalidRopeGeometry));
}

#[test]
fn receipt_rejects_bad_coefficients_shape_schedule_and_untrusted_substitution_before_absorption() {
    let model = Vocabulary::Llama3_8B;
    let layout = RopePairLayout::AdjacentBit0;
    let plan = RopeLanePlan::new(layout, 2).unwrap();
    let cos = [16_384; 128];
    let sin = [0; 128];
    let make = |sin| RopeQ14Table::new(model, layout, 2, 2, &cos, sin);
    let root = make(&sin).unwrap().root();
    let mut tr = header_bound();
    let seq = tr.sequence();
    for (other_model, other_plan, context) in [
        (Vocabulary::Maverick, plan, 2),
        (model, RopeLanePlan::new(layout, 4).unwrap(), 2),
        (
            model,
            RopeLanePlan::new(RopePairLayout::HalfHeadBit6, 128).unwrap(),
            2,
        ),
        (model, plan, 3),
        (model, plan, 0),
        (model, plan, usize::MAX),
    ] {
        assert_eq!(
            make(&sin)
                .unwrap()
                .bind(&mut tr, other_model, other_plan, context, &root)
                .unwrap_err(),
            MoeError::InvalidRopeGeometry
        );
    }
    // Changing even an inactive entry must alter the registered identity.
    let mut changed = sin;
    changed[127] = 1;
    assert_eq!(
        make(&changed)
            .unwrap()
            .bind(&mut tr, model, plan, 2, &root)
            .unwrap_err(),
        MoeError::RopeRootMismatch
    );
    let mut invalid = sin;
    invalid[127] = 16_384;
    assert_eq!(
        make(&invalid).unwrap_err(),
        MoeError::InvalidRopeCoefficient
    );
    assert_eq!(
        RopeQ14Table::new(model, layout, usize::MAX, 2, &[], &[]).unwrap_err(),
        MoeError::InvalidRopeGeometry
    );
    assert_eq!(
        RopeQ14Table::new(model, layout, 1, 2, &cos[..63], &sin[..63]).unwrap_err(),
        MoeError::InvalidRopeGeometry
    );
    assert_eq!(
        RopeQ14Table::new(model, layout, 1, 2, &cos[..64], &sin[..63]).unwrap_err(),
        MoeError::InvalidRopeGeometry
    );
    assert_eq!(tr.sequence(), seq);
    let mut unbound = Transcript512::new(b"header missing");
    let sin = [0; 128];
    assert!(matches!(
        make(&sin)
            .unwrap()
            .bind(&mut unbound, model, plan, 2, &root),
        Err(MoeError::Transcript(_))
    ));
    tr.absorb_phase1_root(b"other", &[1; 64]).unwrap();
    tr.squeeze_ext12(ChallengePhase::Sumcheck, b"early challenge")
        .unwrap();
    assert!(matches!(
        make(&sin).unwrap().bind(&mut tr, model, plan, 2, &root),
        Err(MoeError::Transcript(_))
    ));
}

#[test]
fn metadata_changes_identity_and_shorter_contexts_can_share_a_longer_registered_table() {
    let model = Vocabulary::Maverick;
    let layout = RopePairLayout::AdjacentBit0;
    let cos = [10; 128];
    let sin = [-10; 128];
    let make = |m, l, n, w| RopeQ14Table::new(m, l, n, w, &cos[..64 * n], &sin[..64 * n]).unwrap();
    let root = make(model, layout, 2, 128).root();
    for other in [
        make(Vocabulary::Llama3_8B, layout, 2, 128),
        make(model, RopePairLayout::HalfHeadBit6, 2, 128),
        make(model, layout, 2, 126),
        make(model, layout, 1, 128),
    ] {
        assert_ne!(other.root(), root);
    }
    let bound = make(model, layout, 2, 128)
        .bind(
            &mut header_bound(),
            model,
            RopeLanePlan::new(layout, 128).unwrap(),
            1,
            &root,
        )
        .unwrap();
    assert_eq!(bound.row(0, 1), Err(MoeError::InvalidRopeGeometry));
    assert_eq!(bound.row(0, 0).unwrap().unwrap().0, &cos[..64]);
    let zero = make(model, layout, 2, 0);
    let zero_root = zero.root();
    let pass = zero
        .bind(
            &mut header_bound(),
            model,
            RopeLanePlan::new(layout, 0).unwrap(),
            1,
            &zero_root,
        )
        .unwrap();
    assert!(pass.row(0, 0).unwrap().is_none());
}

#[test]
fn bound_q14_rotation_accepts_only_the_two_exact_profiles() {
    use ArithmeticProfile::*;
    let plan = RopeLanePlan::new(RopePairLayout::AdjacentBit0, 128).unwrap();
    let model = Vocabulary::Llama3_8B;
    for profile in [
        ExactCqis12M31WorldB,
        ExactCqis16M31Td,
        NativeFp8Ziv,
        NativeBf16Ziv,
        NativeMxfp4Ziv,
    ] {
        let mut tr = Transcript512::new(b"CQIS-only rotary");
        let header = ObroHeader::new(profile, RegimeFlags::default_zk_cached(), 0);
        tr.absorb_wire_header(&header.encode()).unwrap();
        let before = tr.sequence();
        let table =
            RopeQ14Table::new(model, plan.layout(), 1, 128, &[16384; 64], &[0; 64]).unwrap();
        let expected = table.root();
        let result = table.bind(&mut tr, model, plan, 1, &expected);
        if matches!(profile, ExactCqis12M31WorldB | ExactCqis16M31Td) {
            assert!(result.is_ok());
            assert_eq!(tr.sequence(), before + 1);
        } else {
            assert_eq!(result.unwrap_err(), MoeError::UnsupportedRopeProfile);
            assert_eq!(tr.sequence(), before);
        }
    }
}
