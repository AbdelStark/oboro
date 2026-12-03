use oboro::core::{Ext12M31, Ext16M31, ExtensionField, M31};
use oboro::ir::cqis::{PublicBooleanGate, ResidualPacking};

fn cubic<F: ExtensionField>(evals: [F; 4], r: F) -> F {
    (0..4)
        .map(|i| {
            (0..4).filter(|&j| j != i).fold(evals[i], |prod, j| {
                prod * (r - F::from_i64(j as i64)) * F::from_i64(i as i64 - j as i64).inv().unwrap()
            })
        })
        .fold(F::ZERO, |a, b| a + b)
}

fn folded<F: ExtensionField>(w: F) {
    // The existing gate uses two columns over the same three rounds. E1 adds their
    // contributions to the round already broadcast to both, with one public mix.
    let tau = [w, F::from_i64(3), w + F::ONE];
    let flag0 = [1, 0, 1, 1, 0].map(M31::new);
    let flag1 = [0, 1, 1, 0, 1].map(M31::new);
    let mut a = PublicBooleanGate::new(&flag0, &tau).unwrap();
    let mut b = PublicBooleanGate::new(&flag1, &tau).unwrap();
    assert!(a.terminal().is_err());
    let mut claim = F::ZERO;
    let rs = [w + F::from_i64(2), F::from_i64(5), w];
    for r in rs {
        let ga = a.round_evaluations().unwrap();
        let gb = b.round_evaluations().unwrap();
        let combined = std::array::from_fn(|i| ga[i] + w * gb[i]);
        assert_eq!(combined[0] + combined[1], claim);
        claim = cubic(combined, r);
        a.fold(r).unwrap();
        b.fold(r).unwrap();
    }
    assert_eq!(claim, a.terminal().unwrap() + w * b.terminal().unwrap());
    assert!(a.round_evaluations().is_err());
    assert!(b.fold(F::ZERO).is_err());
    let eval = |col: &[M31]| {
        col.iter().enumerate().fold(F::ZERO, |sum, (i, &v)| {
            sum + rs.iter().enumerate().fold(F::from_m31(v), |p, (j, &r)| {
                p * if (i >> j) & 1 == 1 { r } else { F::ONE - r }
            })
        })
    };
    let eq = (0..3).fold(F::ONE, |prod, i| {
        prod * (rs[i] * tau[i] + (F::ONE - rs[i]) * (F::ONE - tau[i]))
    });
    let (a, b) = (eval(&flag0), eval(&flag1));
    assert_eq!(claim, eq * (a * (a - F::ONE) + w * b * (b - F::ONE)));
    assert!(PublicBooleanGate::new(&[M31::ONE; 3], &[w]).is_err());
    assert!(PublicBooleanGate::new(&[], &[w; 31]).is_err());
    assert_eq!(
        PublicBooleanGate::<F>::new(&[M31::TWO], &[])
            .unwrap()
            .terminal()
            .unwrap(),
        F::from_i64(2)
    );
}

#[test]
fn boolean_flags_share_rounds_and_have_no_range_lookup() {
    folded(Ext12M31::W);
    folded(Ext16M31::Z);
}

#[test]
fn both_int24_layouts_preserve_signed_high_bytes_and_virtual_twos() {
    for byte in 0..=255 {
        for lower in [0, 1, 127, 255, 256, 32_768, 65_535] {
            let high = byte as u8 as i8;
            let x = i32::from(high) * 65_536 + lower;
            for packing in [ResidualPacking::Low16High8, ResidualPacking::Low8High16] {
                let v = packing.encode(x).unwrap();
                assert_eq!(
                    (v.value(), v.rmsnorm_high_byte(), v.virtual_twos()),
                    (x, high, byte as u8)
                );
            }
        }
    }
    for x in [-(1 << 23) - 1, 1 << 23, i32::MAX] {
        assert!(ResidualPacking::Low16High8.encode(x).is_err());
    }
}

#[test]
fn registered_statement_rejects_a_different_ffn_layout() {
    use oboro::core::wire::{IoDescriptors, MoeSubMode, PublicRequestIo, PublicStatement};
    use oboro::core::{ArithmeticProfile, ObroHeader, RegimeFlags, WireLimits};
    use oboro::ir::weights::{
        dyadic::{Llama3WeightLayout, WeightLayoutProfile},
        StorageRegime,
    };
    use oboro::public_cqis::bind_public_cqis_layout;
    let storage = StorageRegime::MStream {
        blowup_bits: 1,
        q_open: 871,
    };
    let exact = Llama3WeightLayout::new(WeightLayoutProfile::ExactDyadic, storage).unwrap();
    let padded = Llama3WeightLayout::new(WeightLayoutProfile::Padded, storage).unwrap();
    let base = [42; 64];
    let limits = WireLimits::default();
    let stm = PublicStatement {
        session_id: [1; 32],
        trie_edge_id: [0; 32],
        e_epoch: 3,
        t_new: 1,
        t_ctx: 0,
        t_chk: 1,
        world_b_numerator: 1,
        model_manifest_digest: [4; 64],
        ir_static_digest: exact.static_digest(&base),
        lut_digest: [6; 64],
        rope_2d_root: [7; 64],
        kv_sys_root: [0; 64],
        kv_prev_root: [0; 64],
        kv_next_root: [9; 64],
        moe_sub_mode: MoeSubMode::DenseNone,
        io_descriptors: IoDescriptors::PPub(vec![PublicRequestIo {
            prompt_tokens: vec![0],
            checked_claims: vec![(0, 1)],
        }]),
    };
    for profile in [
        ArithmeticProfile::ExactCqis12M31WorldB,
        ArithmeticProfile::ExactCqis16M31Td,
    ] {
        let header = ObroHeader::new(profile, RegimeFlags::from_bits_checked(0).unwrap(), 123);
        assert!(bind_public_cqis_layout(&header, &stm, &base, &exact, &limits).is_ok());
        assert!(bind_public_cqis_layout(&header, &stm, &base, &padded, &limits).is_err());
        assert!(bind_public_cqis_layout(&header, &stm, &[0; 64], &exact, &limits).is_err());
        assert!(bind_public_cqis_layout(
            &ObroHeader {
                version: 2,
                ..header
            },
            &stm,
            &base,
            &exact,
            &limits
        )
        .is_err());
        assert!(bind_public_cqis_layout(
            &ObroHeader {
                profile: ArithmeticProfile::NativeFp8Ziv,
                ..header
            },
            &stm,
            &base,
            &exact,
            &limits
        )
        .is_err());
        assert!(bind_public_cqis_layout(
            &ObroHeader {
                flags: RegimeFlags::default_zk_cached(),
                ..header
            },
            &stm,
            &base,
            &exact,
            &limits
        )
        .is_err());
    }
}
