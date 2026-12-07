use super::*;
use oboro_core::{secret::EntropyError, Ext12M31, Ext16M31};
use oboro_pcs::SaltedMerkleTree512;
use oboro_pcs::{circle::eval_circle_coeff_row, CirclePoint};

// Synthetic independent words in canonical limb order, followed by public salts.
pub(super) struct Words(pub(super) u32);
impl EntropySource for Words {
    fn fill_bytes(&mut self, bytes: &mut [u8]) -> Result<(), EntropyError> {
        for w in bytes.chunks_exact_mut(4) {
            self.0 += 1;
            w.copy_from_slice(&self.0.to_le_bytes());
        }
        Ok(())
    }
}
fn root_and_slots<F: ExtensionField>() {
    let layout = MaskPrefixLayout::new(4, 3, 5, 0, 1, 2).unwrap();
    let count = 2 + 4 * F::DEGREE;
    let n = 1 << layout.log_domain();
    let epoch = 19;
    let geom = Q44SegmentGeometry {
        source_id: 83,
        active_rows: count as u32,
        tree_depth: 5,
        cap_depth: 2,
    };
    let base: Vec<Vec<_>> = (0..2)
        .map(|r| (0..4).map(|c| M31::new(7 * r + c + 1)).collect())
        .collect();
    let (mut created, _) = commit_blocks::<F>(geom, layout, epoch, &base, &mut Words(0)).unwrap();
    let occupied = layout.mask_len() + layout.message_len();
    let mut rows = base;
    for (role, slot) in created.slots.into_iter().enumerate() {
        let actual = created.ledger.consume_row_once(slot, epoch, 0).unwrap();
        assert!(created.ledger.consume_row_once(slot, epoch, 0).is_err());
        let mut limbs = vec![vec![M31::ZERO; layout.width()]; F::DEGREE];
        for (c, &v) in actual.iter().enumerate() {
            let mut wire = Vec::new();
            v.write_le_bytes(&mut wire);
            for (limb, w) in wire.chunks_exact(4).enumerate() {
                let expected = if c < occupied {
                    1 + ((role * occupied + c) * F::DEGREE + limb) as u32
                } else {
                    0
                };
                assert_eq!(u32::from_le_bytes(w.try_into().unwrap()), expected);
                limbs[limb][c] = M31::new(expected);
            }
        }
        rows.extend(limbs);
    }
    created.ledger.finalize_epoch().unwrap();
    let gen = CirclePoint::subgroup_generator(layout.log_domain() + 1).unwrap();
    let cols = (0..n)
        .map(|q| {
            let p = gen.mul_scalar(2 * q as u64 + 1);
            rows.iter()
                .map(|r| eval_circle_coeff_row(r, r.len().ilog2(), p))
                .collect()
        })
        .collect::<Vec<Vec<M31>>>();
    let salt_offset = (4 * occupied * F::DEGREE) as u32;
    let mut salts = vec![[0; 64]; n];
    for (i, salt) in salts.iter_mut().enumerate() {
        for (j, w) in salt.chunks_exact_mut(4).enumerate() {
            w.copy_from_slice(&(1 + salt_offset + (16 * i + j) as u32).to_le_bytes());
        }
    }
    assert_eq!(
        SaltedMerkleTree512::build(83, &cols, salts).unwrap().root(),
        created.witness_root
    );
}
#[test]
fn fresh_block_commitment_matches_independent_canonical_source_evaluations() {
    root_and_slots::<Ext12M31>();
    root_and_slots::<Ext16M31>();
}
