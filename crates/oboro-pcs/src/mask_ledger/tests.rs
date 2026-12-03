use super::*;
use oboro_core::Ext16M31;

fn payloads() -> Vec<MaskPayload<Ext12M31>> {
    let tape = Ext12M31::from_i64(0x1337_beef);
    vec![
        MaskPayload::Scalar(tape),
        MaskPayload::BaseCoeffRow(vec![M31::new(0x1337_beef)]),
        MaskPayload::CoeffRow(vec![tape]),
        MaskPayload::SteleU(SteleUMask::new_checked(vec![vec![tape; 3]]).unwrap()),
        MaskPayload::PscRow {
            row: vec![tape],
            claim_blind: tape,
        },
        MaskPayload::OodRow(vec![tape]),
    ]
}

#[test]
fn epoch_request_identity_and_single_use_cover_every_payload_kind() {
    for payload in payloads() {
        let kind = payload.kind();
        let mut ledger = MaskLedger::new(7);
        let id = ledger.register(1, payload);
        let other = ledger.register(0, MaskPayload::Scalar(Ext12M31::ZERO));
        assert!(matches!(
            ledger.consume_once(id, 8, 1),
            Err(MaskLedgerError::CrossEpochOrRequestReuse { .. })
        ));
        assert!(matches!(
            ledger.consume_once(id, 7, 0),
            Err(MaskLedgerError::CrossEpochOrRequestReuse { .. })
        ));
        // Relabeling a handle must also disagree with the original slot entry.
        assert!(matches!(
            ledger.consume_once(
                MaskSlotId {
                    index: id.index,
                    ..other
                },
                7,
                0
            ),
            Err(MaskLedgerError::CrossEpochOrRequestReuse { .. })
        ));
        let unknown = MaskSlotId { index: 92, ..id };
        assert_eq!(
            ledger.consume_once(unknown, 7, 1).unwrap_err(),
            MaskLedgerError::UnregisteredSlot { slot: unknown }
        );
        assert_eq!(format!("{ledger:?}"), "MaskLedger(<REDACTED>)");
        let moved = ledger.consume_once(id, 7, 1).unwrap();
        assert_eq!(moved.kind(), kind);
        assert_eq!(format!("{moved:?}"), "MaskPayload(<REDACTED>)");
        assert_eq!(
            ledger.consume_once(id, 7, 1).unwrap_err(),
            MaskLedgerError::DoubleReadLeakTv1 { slot: id }
        );
        ledger.consume_scalar_once(other, 7, 0).unwrap();
        ledger.finalize_epoch().unwrap();
    }
}

#[test]
fn incomplete_epoch_discards_each_armed_payload() {
    for payload in payloads() {
        let mut ledger = MaskLedger::new(56);
        let id = ledger.register(2, payload);
        assert_eq!(
            ledger.finalize_epoch().unwrap_err(),
            MaskLedgerError::UnconsumedObligation { slot: id }
        );
    }
}

#[test]
fn kind_mismatch_preserves_original_allocation_for_typed_consumer() {
    let mut ledger = MaskLedger::<Ext16M31>::new(0);
    let row = vec![Ext16M31::from_i64(11), Ext16M31::from_i64(17)];
    let allocation = row.as_ptr();
    let slot = ledger.register(
        1,
        MaskPayload::PscRow {
            row,
            claim_blind: Ext16M31::from_i64(7),
        },
    );
    assert_eq!(
        ledger.consume_row_once(slot, 0, 1).unwrap_err(),
        MaskLedgerError::PayloadKindMismatch {
            slot,
            expected: MaskKind::CoeffRow,
            actual: MaskKind::PscRow,
        }
    );
    let (row, blind) = ledger.consume_psc_once(slot, 0, 1).unwrap();
    assert_eq!(row.as_ptr(), allocation);
    assert_eq!(
        (row[1], blind),
        (Ext16M31::from_i64(17), Ext16M31::from_i64(7))
    );
    ledger.finalize_epoch().unwrap();
}

#[test]
fn coupled_fold_scales_both_message_and_tail_for_either_field() {
    fn check<F: ExtensionField>() {
        let rows = [[M31::new(2), M31::new(7)], [M31::new(3), M31::new(8)]];
        let weights = [F::from_i64(3), F::from_i64(2)];
        let mask = [F::from_i64(5), F::from_i64(6)];
        assert_eq!(
            combine_coupled_u1_row(&rows, &weights, &mask, F::from_i64(4)).unwrap(),
            vec![F::from_i64(32), F::from_i64(61)]
        );
        assert!(combine_coupled_u1_row(&rows, &weights, &mask, F::ZERO).is_err());
        assert!(combine_coupled_u1_row(&rows, &weights[..1], &mask, F::ONE).is_err());
        assert!(combine_coupled_u1_row(&rows, &weights, &mask[..1], F::ONE).is_err());
    }
    check::<Ext12M31>();
    check::<Ext16M31>();
}

#[test]
fn phase_one_commits_exact_rows_without_consuming_their_masks() {
    use crate::wire::{WITNESS_COMMITTED_ROWS, WITNESS_MERKLE_SOURCE_ID};
    use crate::{eval_circle_coeff_row, CirclePoint, SaltedMerkleTree512};

    type F = Ext12M31;
    const C: usize = 8;
    const N: usize = 128;
    let d0: Vec<M31> = (0..C as u32).map(M31::new).collect();
    let d1: Vec<M31> = (4..4 + C as u32).map(M31::new).collect();
    let cd0 = F::from_m31_limbs(std::array::from_fn(|i| M31::new(i as u32 + 1)));
    let cd1 = F::from_m31_limbs(std::array::from_fn(|i| M31::new(21 - i as u32)));
    // One Plain round: 2*w0 + w1 + w2 = 0.
    let prefix = [F::from_i64(-2), F::ONE, F::from_i64(3)];
    let tail: Vec<_> = (10..15).map(F::from_i64).collect();
    let u: Vec<_> = prefix.into_iter().chain(tail.iter().copied()).collect();
    let ood: Vec<_> = u.iter().map(|&v| v + v).collect();
    let mut ledger = MaskLedger::new(9);
    let reg = |l: &mut MaskLedger<F>, p| l.register(1, p);
    let d0_ptr = d0.as_ptr();
    let slots = WitnessMaskSlots {
        base: [
            reg(&mut ledger, MaskPayload::BaseCoeffRow(d0)),
            reg(&mut ledger, MaskPayload::BaseCoeffRow(d1)),
        ],
        digits: [
            reg(&mut ledger, MaskPayload::CoeffRow(vec![cd0; C])),
            reg(&mut ledger, MaskPayload::CoeffRow(vec![cd1; C])),
        ],
        stele: reg(
            &mut ledger,
            MaskPayload::SteleU(SteleUMask::new_checked(vec![prefix.to_vec()]).unwrap()),
        ),
        packed_tail: reg(&mut ledger, MaskPayload::CoeffRow(tail)),
        ood: reg(&mut ledger, MaskPayload::OodRow(ood.clone())),
    };
    let salts: Vec<_> = (0..N as u8).map(|i| [i; 64]).collect();
    assert!(matches!(
        ledger.commit_witness_rows(9, 0, slots, 7, salts.clone()),
        Err(MaskLedgerError::CrossEpochOrRequestReuse { .. })
    ));
    assert!(matches!(
        ledger.commit_witness_rows(9, 1, slots, 6, salts.clone()),
        Err(MaskLedgerError::MaskCodeRateTooHigh { .. })
    ));
    let mut duplicate = slots;
    duplicate.digits[1] = duplicate.digits[0];
    assert!(matches!(
        ledger.commit_witness_rows(9, 1, duplicate, 7, salts.clone()),
        Err(MaskLedgerError::InvalidMaskGeometry { .. })
    ));
    // Failure after inspecting all seven rows must not spend any registration.
    assert!(matches!(
        ledger.commit_witness_rows(9, 1, slots, 7, vec![[0; 64]; N - 1]),
        Err(MaskLedgerError::Merkle(
            crate::MerkleError::SaltCountMismatch { .. }
        ))
    ));
    let committed = ledger
        .commit_witness_rows(9, 1, slots, 7, salts.clone())
        .unwrap();
    assert_eq!(
        ledger
            .commit_witness_rows(9, 1, slots, 7, salts.clone())
            .unwrap_err(),
        MaskLedgerError::AlreadyCommitted {
            slot: slots.base[0]
        },
    );
    let moved_d0 = ledger.consume_base_row_once(slots.base[0], 9, 1).unwrap();
    assert_eq!(moved_d0.as_ptr(), d0_ptr);
    let mut raw = vec![
        moved_d0,
        ledger.consume_base_row_once(slots.base[1], 9, 1).unwrap(),
    ];
    for extension_row in [vec![cd0; C], vec![cd1; C], u, ood] {
        for limb in 0..12 {
            raw.push(
                extension_row
                    .iter()
                    .map(|v| v.to_m31_limbs()[limb])
                    .collect(),
            );
        }
    }
    assert_eq!(raw.len(), WITNESS_COMMITTED_ROWS);
    let expected_columns: Vec<Vec<_>> = CirclePoint::standard_coset_domain(7)
        .unwrap()
        .into_iter()
        .map(|point| {
            raw.iter()
                .map(|row| eval_circle_coeff_row(row, 3, point))
                .collect()
        })
        .collect();
    let expected =
        SaltedMerkleTree512::build(WITNESS_MERKLE_SOURCE_ID, &expected_columns, salts).unwrap();
    assert_eq!(committed.domain_size(), N);
    assert_eq!(committed.root(), expected.root());
    let (column, path) = committed.open(11).unwrap();
    assert_eq!(column, expected_columns[11]);
    assert_eq!(path, expected.open(11).unwrap());
    assert!(committed.open(N).is_err());
    for id in slots
        .digits
        .into_iter()
        .chain([slots.stele, slots.ood, slots.packed_tail])
    {
        ledger.consume_once(id, 9, 1).unwrap();
    }
    ledger.finalize_epoch().unwrap();
}

#[test]
fn replacing_the_other_six_slots_cannot_recommit_a_used_row() {
    fn register(ledger: &mut MaskLedger, n: i64) -> WitnessMaskSlots {
        let v = Ext12M31::from_i64(n);
        let mut add = |payload| ledger.register(0, payload);
        WitnessMaskSlots {
            base: [
                add(MaskPayload::BaseCoeffRow(vec![M31::from_i64(n); 8])),
                add(MaskPayload::BaseCoeffRow(vec![M31::from_i64(n + 1); 8])),
            ],
            digits: [
                add(MaskPayload::CoeffRow(vec![v; 8])),
                add(MaskPayload::CoeffRow(vec![-v; 8])),
            ],
            stele: add(MaskPayload::SteleU(
                SteleUMask::new_checked(vec![vec![v, -v, -v]]).unwrap(),
            )),
            packed_tail: add(MaskPayload::CoeffRow(vec![v; 5])),
            ood: add(MaskPayload::OodRow(vec![-v, v, v, v, v, v, v, v])),
        }
    }

    let mut ledger = MaskLedger::new(2);
    let spent = register(&mut ledger, 5);
    let fresh = register(&mut ledger, 7);
    let salts = || vec![[55; 64]; 128];
    ledger.commit_witness_rows(2, 0, spent, 7, salts()).unwrap();
    for (mixed, reused) in [
        (
            WitnessMaskSlots {
                base: [spent.base[0], fresh.base[1]],
                ..fresh
            },
            spent.base[0],
        ),
        (
            WitnessMaskSlots {
                base: [fresh.base[0], spent.base[1]],
                ..fresh
            },
            spent.base[1],
        ),
        (
            WitnessMaskSlots {
                digits: [spent.digits[0], fresh.digits[1]],
                ..fresh
            },
            spent.digits[0],
        ),
        (
            WitnessMaskSlots {
                digits: [fresh.digits[0], spent.digits[1]],
                ..fresh
            },
            spent.digits[1],
        ),
        (
            WitnessMaskSlots {
                stele: spent.stele,
                ..fresh
            },
            spent.stele,
        ),
        (
            WitnessMaskSlots {
                packed_tail: spent.packed_tail,
                ..fresh
            },
            spent.packed_tail,
        ),
        (
            WitnessMaskSlots {
                ood: spent.ood,
                ..fresh
            },
            spent.ood,
        ),
    ] {
        assert_eq!(
            ledger
                .commit_witness_rows(2, 0, mixed, 7, salts())
                .unwrap_err(),
            MaskLedgerError::AlreadyCommitted { slot: reused }
        );
    }
    ledger.commit_witness_rows(2, 0, fresh, 7, salts()).unwrap();
    for set in [fresh, spent] {
        for slot in
            set.base
                .into_iter()
                .chain(set.digits)
                .chain([set.stele, set.packed_tail, set.ood])
        {
            ledger.consume_once(slot, 2, 0).unwrap();
        }
    }
    ledger.finalize_epoch().unwrap();
}
