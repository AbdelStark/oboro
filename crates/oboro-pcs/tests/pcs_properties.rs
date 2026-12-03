//! Fixed-seed properties over the public FFT, mask ledger, and Merkle opening APIs.

#[path = "../../../tests/support/seeded.rs"]
mod seeded;

use oboro_core::{ErrorCode, Ext12M31, OboroErrorCode, WireCursor, WireLimits, M31};
use oboro_pcs::{
    eval_circle_coeff_row, CircleFftPlan, CirclePoint, MaskLedger, MaskLedgerError, MaskPayload,
    MaskSlotId, Q44OpeningBundle, Q44SegmentGeometry, SaltedMerkleTree512, LEAF_SALT_BYTES,
};
use seeded::{cases, Seeded};

// Expand the coefficients of ∏(a_h + b_h X_h), with bit zero indexing y.
fn product_coefficients(factors: &[(M31, M31)]) -> Vec<M31> {
    let mut row = vec![M31::ONE; 1 << factors.len()];
    for (bit, &(a, b)) in factors.iter().enumerate() {
        let half = 1 << bit;
        for i in 0..half {
            row[half + i] = row[i] * b;
            row[i] *= a;
        }
    }
    row
}

// Directly substitute (y, x, 2x²−1, …) into the product at this circle point.
fn product_at(point: CirclePoint, factors: &[(M31, M31)]) -> M31 {
    let mut value = factors[0].0 + factors[0].1 * point.y;
    let mut x = point.x;
    for &(a, b) in &factors[1..] {
        value *= a + b * x;
        x = (x * x).double() - M31::ONE;
    }
    value
}

#[test]
fn circle_fft_agrees_with_direct_evaluation_across_depths() {
    let depths = if cfg!(miri) { 4 } else { 14 };
    for log in 1..=depths {
        let plan = CircleFftPlan::new(log as u32).unwrap();
        let domain = CirclePoint::standard_coset_domain(log as u32).unwrap();
        let n = domain.len();
        let mut evals = vec![M31::ZERO; n];
        let mut inverse = vec![M31::ZERO; n];
        for case in (log - 1..cases()).step_by(depths) {
            let mut rng = Seeded::new("circle-fft", case);
            let factors: Vec<_> = (0..log)
                .map(|_| (M31::new(rng.next_u32()), M31::new(rng.next_u32())))
                .collect();
            plan.forward_eval_m31(&product_coefficients(&factors), &mut evals)
                .unwrap();
            for (j, point) in domain.iter().enumerate() {
                assert_eq!(
                    evals[j],
                    product_at(*point, &factors),
                    "case {case}, point {j}"
                );
            }

            let dense: Vec<_> = (0..n).map(|_| M31::new(rng.next_u32())).collect();
            if case == log - 1 {
                // At each depth also compare the library's direct evaluator at *every*
                // point for an arbitrary row of at most five coefficients.
                let short = &dense[..n.min(5)];
                plan.forward_eval_m31(short, &mut evals).unwrap();
                for (j, &point) in domain.iter().enumerate() {
                    assert_eq!(
                        evals[j],
                        eval_circle_coeff_row(short, log as u32, point),
                        "case {case}, short row, point {j}"
                    );
                }
            }
            plan.forward_eval_m31(&dense, &mut evals).unwrap();
            let check_point = |j: usize| {
                assert_eq!(
                    evals[j],
                    eval_circle_coeff_row(&dense, log as u32, domain[j]),
                    "case {case}, dense row, point {j}"
                );
            };
            if n <= 32 {
                (0..n).for_each(check_point);
            } else {
                // Sample both halves of an arbitrary dense row at large sizes.
                check_point(rng.index(n / 2));
                check_point(n / 2 + rng.index(n / 2));
            }
            plan.inverse_coeff_m31(&evals, &mut inverse).unwrap();
            assert!(inverse == dense, "case {case}, inverse transform");
        }
    }
}

struct Slot {
    id: MaskSlotId,
    remaining: Option<Ext12M31>,
}

fn finish_epoch(ledger: MaskLedger, slots: &[Slot], case: usize) -> bool {
    let result = ledger.finalize_epoch();
    if slots.iter().all(|slot| slot.remaining.is_none()) {
        assert_eq!(result, Ok(()), "case {case}");
        true
    } else {
        let err = result.unwrap_err();
        assert_eq!(err.code(), ErrorCode::MASK_003, "case {case}");
        let MaskLedgerError::UnconsumedObligation { slot: id } = err else {
            panic!("case {case}: expected an unconsumed slot");
        };
        assert!(slots
            .iter()
            .any(|slot| slot.id == id && slot.remaining.is_some()));
        false
    }
}

#[test]
fn mask_ledger_matches_registered_and_consumed_slots() {
    let mut seen = [false; 6]; // G1, G2, G3, G4, successful read, successful finalize.
    for case in 0..cases() {
        let mut rng = Seeded::new("mask-ledger", case);
        let mut epoch = u64::from(rng.next_u32());
        let mut ledger = MaskLedger::new(epoch);
        let mut slots: Vec<Slot> = Vec::new();
        let mut previous: Option<MaskSlotId> = None;
        for _ in 0..64 {
            match rng.index(8) {
                7 => {
                    let completed = finish_epoch(ledger, &slots, case);
                    seen[if completed { 5 } else { 2 }] = true;
                    if let Some(slot) = slots.last() {
                        previous = Some(slot.id);
                    }
                    slots.clear();
                    epoch += 1;
                    ledger = MaskLedger::new(epoch);
                }
                6 => {
                    let absent = MaskSlotId {
                        epoch,
                        request_idx: 0,
                        index: u32::MAX,
                    };
                    let err = ledger.consume_scalar_once(absent, epoch, 0).unwrap_err();
                    assert_eq!(err.code(), ErrorCode::MASK_002, "case {case}");
                    assert_eq!(err, MaskLedgerError::UnregisteredSlot { slot: absent });
                    seen[1] = true;
                }
                4 | 5 if !slots.is_empty() => {
                    let slot = slots[rng.index(slots.len())].id;
                    let (id, issued_epoch, req) = match rng.index(3) {
                        0 => (slot, epoch + 1, slot.request_idx),
                        1 => (slot, epoch, slot.request_idx + 1),
                        _ => {
                            let stale = previous.unwrap_or(MaskSlotId {
                                epoch: epoch + 1,
                                ..slot
                            });
                            (stale, stale.epoch, stale.request_idx)
                        }
                    };
                    let err = ledger
                        .consume_scalar_once(id, issued_epoch, req)
                        .unwrap_err();
                    assert_eq!(err.code(), ErrorCode::MASK_004, "case {case}");
                    assert!(matches!(
                        err,
                        MaskLedgerError::CrossEpochOrRequestReuse { .. }
                    ));
                    seen[3] = true;
                }
                2 | 3 if !slots.is_empty() => {
                    let index = rng.index(slots.len());
                    let slot = &mut slots[index];
                    let result = ledger.consume_scalar_once(slot.id, epoch, slot.id.request_idx);
                    if let Some(value) = slot.remaining.take() {
                        assert_eq!(result, Ok(value), "case {case}");
                        seen[4] = true;
                    } else {
                        let err = result.unwrap_err();
                        assert_eq!(err.code(), ErrorCode::MASK_001, "case {case}");
                        assert_eq!(err, MaskLedgerError::DoubleReadLeakTv1 { slot: slot.id });
                        seen[0] = true;
                    }
                }
                _ => {
                    let req = rng.index(4) as u16;
                    let value = Ext12M31::from_i64(i64::from(rng.next_u32()));
                    let id = ledger.register(req, MaskPayload::Scalar(value));
                    assert_eq!((id.epoch, id.request_idx), (epoch, req));
                    assert!(!slots.iter().any(|slot| slot.id == id));
                    slots.push(Slot {
                        id,
                        remaining: Some(value),
                    });
                }
            }
        }
        let completed = finish_epoch(ledger, &slots, case);
        seen[if completed { 5 } else { 2 }] = true;
    }
    assert_eq!(seen, [true; 6]);
}

#[test]
fn q44_wire_round_trip_agrees_with_single_leaf_openings() {
    let limits = WireLimits::default();
    for case in 0..cases() {
        let mut rng = Seeded::new("q44-segment", case);
        let depth = 1 + case % if cfg!(miri) { 3 } else { 6 };
        let n = 1 << depth;
        let rows = 1 + rng.index(3);
        let geometry = Q44SegmentGeometry {
            tree_depth: depth as u8,
            cap_depth: rng.index(depth + 1) as u8,
            source_id: rng.next_u32(),
            active_rows: rows as u32,
        };
        let columns: Vec<Vec<_>> = (0..n)
            .map(|_| (0..rows).map(|_| M31::new(rng.next_u32())).collect())
            .collect();
        let salts = (0..n)
            .map(|_| {
                let mut salt = [0; LEAF_SALT_BYTES];
                for chunk in salt.chunks_exact_mut(4) {
                    chunk.copy_from_slice(&rng.next_u32().to_le_bytes());
                }
                salt
            })
            .collect();
        let tree = SaltedMerkleTree512::build(geometry.source_id, &columns, salts).unwrap();
        let mut queries: Vec<_> = (0..1 + rng.index(8)).map(|_| rng.index(n)).collect();
        if case % 2 == 0 {
            queries.extend([queries[0], n - 1, 0]);
        }
        let bundle = tree
            .open_q44(geometry.cap_depth, &queries, &columns)
            .unwrap();
        let wire = bundle.encode_segment(geometry, &queries, &limits).unwrap();
        let mut cursor = WireCursor::new(&wire);
        let decoded =
            Q44OpeningBundle::decode_segment(&mut cursor, geometry, &queries, &limits).unwrap();
        cursor.ensure_empty(Some(5)).unwrap();
        assert_eq!(
            decoded.encode_segment(geometry, &queries, &limits).unwrap(),
            wire,
            "case {case}"
        );

        let root = tree.root();
        let mut other_root = root;
        other_root[0] ^= 1;
        decoded
            .verify_segment(geometry, &queries, &root, &limits)
            .unwrap();
        assert!(
            decoded
                .verify_segment(geometry, &queries, &other_root, &limits)
                .is_err(),
            "case {case}"
        );
        queries.sort_unstable();
        queries.dedup();
        assert_eq!(decoded.opened_columns.len(), queries.len());
        assert_eq!(decoded.leaf_salts.len(), queries.len());
        for (i, &leaf) in queries.iter().enumerate() {
            let path = tree.open(leaf).unwrap();
            assert_eq!(
                decoded.opened_columns[i], columns[leaf],
                "case {case}, leaf {leaf}"
            );
            assert_eq!(decoded.leaf_salts[i], path.salt, "case {case}, leaf {leaf}");
            let verify_path = |root| {
                SaltedMerkleTree512::verify_opening(
                    root,
                    geometry.source_id,
                    geometry.active_rows,
                    depth as u32,
                    &columns[leaf],
                    &path,
                )
            };
            verify_path(&root).unwrap();
            assert!(
                verify_path(&other_root).is_err(),
                "case {case}, leaf {leaf}"
            );
        }
    }
}
