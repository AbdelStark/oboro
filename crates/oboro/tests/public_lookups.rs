use oboro::core::wire::{IoDescriptors, MoeSubMode, PublicRequestIo, PublicStatement};
use oboro::core::{
    ArithmeticProfile, Ext12M31, Ext16M31, ExtensionField, ObroHeader, RegimeFlags,
    TranscriptStage, WireLimits, M31,
};
use oboro::ir::bdt_gkr::{
    check_pole_free_margin, evaluate_public_range_lookup, CheckInstanceId, ColData,
    PublicRangeCheck, PublicRangeRows,
};
use oboro::public_lookups::replay_public_range_epoch;

fn statement() -> PublicStatement {
    PublicStatement {
        session_id: [11; 32],
        trie_edge_id: [0; 32],
        e_epoch: 8,
        t_ctx: 0,
        t_new: 1,
        t_chk: 1,
        world_b_numerator: 1,
        model_manifest_digest: [1; 64],
        ir_static_digest: [2; 64],
        lut_digest: [3; 64],
        rope_2d_root: [4; 64],
        kv_sys_root: [0; 64],
        kv_prev_root: [0; 64],
        kv_next_root: [9; 64],
        moe_sub_mode: MoeSubMode::DenseNone,
        io_descriptors: IoDescriptors::PPub(vec![PublicRequestIo {
            prompt_tokens: vec![0],
            checked_claims: vec![(0, 1)],
        }]),
    }
}

fn check_epoch<F: ExtensionField>(profile: ArithmeticProfile) {
    let a = ColData::Narrow(vec![2, 1, 1, 3, 1, 0, 2, 2, 2]);
    let b = ColData::BaseM31(vec![M31::ONE, M31::ONE]);
    let c1 = [1, 3, 4, 1, 0].map(M31::new);
    let c2 = [0, 2].map(M31::new);
    let plan = [
        PublicRangeCheck {
            start: 0,
            id: CheckInstanceId(1),
            positions: 9,
            table_len: 5,
        },
        PublicRangeCheck {
            start: 0,
            id: CheckInstanceId((1 << 32) + 1),
            positions: 2,
            table_len: 2,
        },
    ];
    let rows = [
        PublicRangeRows {
            start: 0,
            id: plan[0].id,
            queries: &a,
            counts: &c1,
        },
        PublicRangeRows {
            start: 0,
            id: plan[1].id,
            queries: &b,
            counts: &c2,
        },
    ];
    let hdr = ObroHeader::new(profile, RegimeFlags::from_bits_checked(0).unwrap(), 123);
    let stmt = statement();
    let bounds = WireLimits::default();
    let check = |h: &ObroHeader,
                 s: &PublicStatement,
                 shapes: &[PublicRangeCheck],
                 inputs: &[PublicRangeRows<'_>]| {
        replay_public_range_epoch::<F>(h, s, shapes, inputs, &bounds).map_err(|e| e.to_string())
    };
    let (tr, actual) = check(&hdr, &stmt, &plan, &rows).unwrap();
    // Header, relation, statement, query stack, multiplicity stack and three shared draws.
    assert_eq!(tr.sequence(), 8);
    assert_eq!(tr.stage(), TranscriptStage::VirtualClaims);
    for ((shape, root), row) in actual.roots.iter().zip(&rows) {
        assert_eq!((shape.id, shape.start), (row.id, row.start));
        let independent =
            evaluate_public_range_lookup(row.queries, row.counts, actual.alpha).unwrap();
        assert_eq!(root.query.numerator, independent.query.numerator);
        assert_eq!(root.table.denominator, independent.table.denominator);
    }
    let (_, alternate_length) = check(
        &ObroHeader {
            payload_len: 8192,
            ..hdr
        },
        &stmt,
        &plan,
        &rows,
    )
    .unwrap();
    assert_eq!(
        (actual.beta, actual.alpha, actual.gamma),
        (
            alternate_length.beta,
            alternate_length.alpha,
            alternate_length.gamma
        )
    );
    let mut next = stmt.clone();
    next.e_epoch += 1;
    assert_ne!(
        check(&hdr, &next, &plan, &rows).unwrap().1.alpha,
        actual.alpha
    );
    let other_first = ColData::Narrow(vec![1, 2, 1, 3, 1, 0, 2, 2, 2]); // same histogram
    let mut alternate = [
        PublicRangeRows {
            start: 0,
            id: plan[0].id,
            queries: &other_first,
            counts: &c1,
        },
        PublicRangeRows {
            start: 0,
            id: plan[1].id,
            queries: &b,
            counts: &c2,
        },
    ];
    assert_ne!(
        check(&hdr, &stmt, &plan, &alternate).unwrap().1.beta,
        actual.beta
    );
    let other_last = ColData::Narrow(vec![0, 0]);
    let other_mu = [M31::TWO, M31::ZERO];
    alternate[0].queries = &a;
    alternate[1].queries = &other_last;
    alternate[1].counts = &other_mu;
    assert_ne!(
        check(&hdr, &stmt, &plan, &alternate).unwrap().1.beta,
        actual.beta
    );
    alternate[1].counts = &c2;
    assert!(check(&hdr, &stmt, &plan, &alternate).is_err());
    assert!(check(&hdr, &stmt, &plan, &rows[..1]).is_err());
    let mut wrong = plan;
    wrong[1].id = wrong[0].id;
    assert!(check(&hdr, &stmt, &wrong, &rows).is_err());
    let mut shards = [
        PublicRangeCheck {
            id: plan[0].id,
            start: 0,
            positions: 9,
            table_len: 5,
        },
        PublicRangeCheck {
            id: plan[0].id,
            start: 9,
            positions: 2,
            table_len: 5,
        },
        plan[1],
    ];
    let tail_mu = [0, 2, 0, 0, 0].map(M31::new);
    let mut split_rows = [
        PublicRangeRows {
            start: 0,
            id: plan[0].id,
            queries: &a,
            counts: &c1,
        },
        PublicRangeRows {
            start: 9,
            id: plan[0].id,
            queries: &b,
            counts: &tail_mu,
        },
        PublicRangeRows {
            start: 0,
            id: plan[1].id,
            queries: &b,
            counts: &c2,
        },
    ];
    let (split_tr, split) = check(&hdr, &stmt, &shards, &split_rows).unwrap();
    assert_eq!(split_tr.sequence(), tr.sequence());
    assert_eq!(split.roots[1].0, shards[1]);
    assert_ne!(split.beta, actual.beta);
    for incorrect in [8, 10] {
        shards[1].start = incorrect;
        split_rows[1].start = incorrect;
        assert!(check(&hdr, &stmt, &shards, &split_rows).is_err());
    }
    let bad = ObroHeader { version: 2, ..hdr };
    assert!(check(&bad, &stmt, &plan, &rows).is_err());
    assert!(check(
        &ObroHeader {
            flags: RegimeFlags::default_zk_cached(),
            ..hdr
        },
        &stmt,
        &plan,
        &rows
    )
    .is_err());
    assert!(check(
        &ObroHeader {
            profile: ArithmeticProfile::NativeBf16Ziv,
            ..hdr
        },
        &stmt,
        &plan,
        &rows
    )
    .is_err());
}

#[test]
fn one_triplet_binds_the_last_instance_and_full_width_ids_in_both_fields() {
    check_epoch::<Ext12M31>(ArithmeticProfile::ExactCqis12M31WorldB);
    check_epoch::<Ext16M31>(ArithmeticProfile::ExactCqis16M31Td);
}

#[test]
fn guardrail_requires_strict_room_after_poles() {
    assert!(check_pole_free_margin(5, 3, 2).is_err());
    assert!(check_pole_free_margin(5, 3, 1).is_ok());
    assert!(check_pole_free_margin(2, u64::MAX, u64::MAX).is_err());
    assert!(check_pole_free_margin(u128::MAX, u64::MAX, u64::MAX).is_ok());
}

#[test]
fn historical_cost_checkpoint_uses_eight_limbs_and_shared_openings() {
    // At t=16,385 the padded table has 2^15 rows and two A9 pieces.
    let a9_min = (0..=15)
        .filter_map(|log_rows| {
            let rows = 1u64 << log_rows;
            let columns = (1u64 << 15) * 8 / rows;
            if columns < 512 {
                return None;
            }
            let depth = columns.ilog2() as u64 + 1;
            Some(3 * 32 * columns + (730 + 2 * 329) * (4 * rows + 64 * depth + 64))
        })
        .min()
        .unwrap();
    assert_eq!(80 * a9_min, 159_375_360);
    let bytes = |limbs: u64| {
        let log_limbs = limbs.next_power_of_two().ilog2() as u64;
        80 * ((15 + log_limbs) * 4 + 5 + 2) * limbs * 4
    };
    assert_eq!(bytes(8), 202_240);
    assert_eq!(bytes(Ext12M31::DEGREE as u64), 318_720);
    assert_eq!(bytes(Ext16M31::DEGREE as u64), 424_960);
}

fn check_fraction_handoff<F: ExtensionField>(profile: ArithmeticProfile, n: usize) {
    use oboro::ir::bdt_gkr::PublicFractionSide::{Multiplicities, Queries};
    use oboro::public_lookups::begin_public_range_fraction_tree;
    let values: Vec<_> = (0..n).map(|i| (i * i / 7 + 3) % 43).collect();
    let mut counts = [M31::ZERO; 43];
    for &id in &values {
        counts[id] += M31::ONE;
    }
    let col = ColData::Narrow(values.iter().map(|&v| v as i32).collect());
    let id = CheckInstanceId(23);
    let plan = [PublicRangeCheck {
        id,
        start: 0,
        positions: n,
        table_len: 43,
    }];
    let rows = [PublicRangeRows {
        id,
        start: 0,
        queries: &col,
        counts: &counts,
    }];
    let hdr = ObroHeader::new(profile, RegimeFlags::from_bits_checked(0).unwrap(), 123);
    let stmt = statement();
    let limits = WireLimits::default();
    let (_, epoch) = replay_public_range_epoch::<F>(&hdr, &stmt, &plan, &rows, &limits).unwrap();
    for side in [Queries, Multiplicities] {
        let begin = || {
            begin_public_range_fraction_tree::<F>(&hdr, &stmt, &plan, &rows, 0, side, &limits)
                .unwrap()
        };
        let (proof, mut issued) = begin().prove().unwrap();
        let mut checked = begin().verify(&proof).unwrap();
        assert_eq!(issued.claim, checked.claim);
        assert_eq!(
            issued
                .transcript
                .squeeze_ext::<F>(oboro::core::ChallengePhase::Sumcheck, b"after-layer")
                .unwrap(),
            checked
                .transcript
                .squeeze_ext::<F>(oboro::core::ChallengePhase::Sumcheck, b"after-layer")
                .unwrap()
        );
        let entries: Vec<_> = match side {
            Queries => values.iter().map(|&v| (v, M31::ONE)).collect(),
            Multiplicities => counts.iter().copied().enumerate().collect(),
        };
        let r = &checked.claim.point_lsb;
        let (mut n_mle, mut d_mle) = (F::ZERO, F::ZERO);
        for group in 0..1usize << r.len() {
            let start = (8 * group).min(entries.len());
            let stop = (start + 8).min(entries.len());
            // Direct rational sum on each eight-leaf group, independent of the
            // symbolic coefficient tree and the sumcheck's folded tables.
            let (mut den, mut sum) = (F::ONE, F::ZERO);
            for &(id, w) in &entries[start..stop] {
                let divisor = epoch.alpha - F::from_i64(id as i64);
                den *= divisor;
                sum += F::from_m31(w) * divisor.inv().unwrap();
            }
            let mass = r.iter().enumerate().fold(F::ONE, |acc, (j, &coord)| {
                acc * if group & (1 << j) == 0 {
                    F::ONE - coord
                } else {
                    coord
                }
            });
            n_mle += mass * sum * den;
            d_mle += mass * den;
        }
        assert_eq!(
            (n_mle, d_mle),
            (
                checked.claim.value.numerator,
                checked.claim.value.denominator
            )
        );
    }
}

#[test]
fn public_fraction_handoff_ends_at_the_registered_eight_leaf_groups() {
    for n in [1, 8, 9, 16, 19, 65] {
        check_fraction_handoff::<Ext12M31>(ArithmeticProfile::ExactCqis12M31WorldB, n);
    }
    check_fraction_handoff::<Ext16M31>(ArithmeticProfile::ExactCqis16M31Td, 63);
}

#[test]
fn a_shared_nonzero_scale_cannot_hide_a_fraction_root() {
    let alpha = Ext12M31::W;
    for mask in [Ext12M31::ONE, alpha, alpha + Ext12M31::ONE] {
        let masked_ratio = |id: i32, counts: [M31; 2]| {
            let r = evaluate_public_range_lookup(&ColData::Narrow(vec![id, id]), &counts, alpha)
                .unwrap()
                .query;
            (mask * r.numerator) * (mask * r.denominator).inv().unwrap()
        };
        let a = masked_ratio(0, [M31::new(2), M31::ZERO]);
        let b = masked_ratio(1, [M31::ZERO, M31::new(2)]);
        assert_eq!(a, Ext12M31::from_i64(2) * alpha.inv().unwrap());
        assert_eq!(
            b,
            Ext12M31::from_i64(2) * (alpha - Ext12M31::ONE).inv().unwrap()
        );
        assert_ne!(a, b);
    }
}
