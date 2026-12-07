//! Client-side complete opening of the four RFC-0004 private token rows.
use super::PzkIoWitness;
use crate::{sample_leaf_salts, ProverError};
use oboro_core::{sample_uniform_m31, OsCsprng, Redacted, Vocabulary, M31};
use oboro_pcs::{
    mask_prefix::MaskPrefixLayout,
    merkle_q44::{hash_internal_node, hash_salted_leaf},
    CircleFftPlan,
};

/// Source assignment and geometry from the independently authenticated static plan.
/// The request number must match the V1 escrow owner.
#[derive(Clone, Copy, Debug)]
pub struct PrivateTokenPlan {
    pub request_index: u16,
    pub source_id: u32,
    pub vocabulary: Vocabulary,
    /// Public maximum number of checked outputs in the request context.
    pub checked_capacity: u32,
    pub layout: MaskPrefixLayout,
}

/// Which completion slots the client expects the inference relation to check.
#[derive(Clone, Copy)]
pub enum PrivateOutputChecks<'a> {
    FullCompletion,
    /// Distinct zero-based offsets into the completion.
    Subset(&'a [u32]),
}

/// Complete secret opening randomness, for use by the authorized client and
/// prover. Each independently authorized source requires fresh randomness.
#[derive(Debug)]
pub struct PrivateTokenOpening {
    pub masks: Redacted<[Vec<M31>; 4]>,
    pub salts: Redacted<Vec<[u8; 64]>>,
}

impl PrivateTokenOpening {
    /// Sample four independent mask prefixes and one salt per Circle column
    /// using the public geometry of the trusted plan.
    pub fn fresh(layout: &MaskPrefixLayout) -> Result<Self, ProverError> {
        let mut entropy = OsCsprng::new()?;
        let mut masks = Redacted::new(std::array::from_fn(|_| vec![M31::ZERO; layout.mask_len()]));
        for row in masks.expose_secret_mut() {
            for value in row {
                *value = sample_uniform_m31(&mut entropy)?;
            }
        }
        let salts = sample_leaf_salts(&mut entropy, 1 << layout.log_domain())?;
        Ok(Self {
            masks,
            salts: Redacted::new(salts),
        })
    }
}

fn invalid(reason: &'static str) -> ProverError {
    ProverError::InvalidGeometry { reason }
}

/// Keep four contiguous FFT buffers. Only the actually queried columns are
/// gathered. A large domain requires no per-coordinate vector allocation.
pub(super) struct TokenSourceTree {
    tree: oboro_pcs::SaltedMerkleTree512,
    code: Redacted<[Vec<M31>; 4]>,
}
impl TokenSourceTree {
    pub(super) fn root(&self) -> [u8; 64] {
        self.tree.root()
    }
    pub(super) fn open(
        &self,
        cap: u8,
        draws: &[usize],
    ) -> Result<oboro_pcs::Q44OpeningBundle, ProverError> {
        let mut positions = draws.to_vec();
        positions.sort_unstable();
        positions.dedup();
        let rows = self.code.expose_secret();
        let mut cols = Redacted::new(Vec::with_capacity(positions.len()));
        for q in positions {
            if q >= rows[0].len() {
                return Err(invalid("token coordinate exceeds original domain"));
            }
            cols.expose_secret_mut()
                .push(rows.iter().map(|r| r[q]).collect());
        }
        Ok(self
            .tree
            .open_q44_selected(cap, draws, cols.expose_secret())?)
    }
}

impl PzkIoWitness {
    /// Compute or recompute the V2 root from the same words as the V1 escrow,
    /// under the static plan's mask-prefix layout. The application supplies the
    /// private boundary and intended selection from its own request/response.
    /// This client-side operation precedes authorization. Checking model output
    /// decisions and proving a masked opening are subsequent protocol steps.
    pub fn token_source_root(
        &self,
        plan: &PrivateTokenPlan,
        prompt_len: usize,
        checks: PrivateOutputChecks<'_>,
        opening: &PrivateTokenOpening,
    ) -> Result<[u8; 64], ProverError> {
        let layout = &plan.layout;
        let n = 1 << layout.log_domain();
        if opening.salts.expose_secret().len() != n {
            return Err(invalid("private token salts disagree with source geometry"));
        }
        let code = self.codewords(plan, prompt_len, checks, opening)?;
        let codewords = code.expose_secret();
        // A completed right subtree consumes the left subtree of the same height.
        let mut peaks = Vec::with_capacity(layout.log_domain() as usize + 1);
        for (i, salt) in opening.salts.expose_secret().iter().enumerate() {
            let column: Redacted<[M31; 4]> =
                Redacted::new(std::array::from_fn(|row| codewords[row][i]));
            let mut node =
                hash_salted_leaf(plan.source_id, 4, i as u64, salt, column.expose_secret());
            for _ in 0..i.trailing_ones() {
                node = hash_internal_node(&peaks.pop().expect("complete left subtree"), &node);
            }
            peaks.push(node);
        }
        Ok(peaks[0])
    }

    fn codewords(
        &self,
        plan: &PrivateTokenPlan,
        prompt_len: usize,
        checks: PrivateOutputChecks<'_>,
        opening: &PrivateTokenOpening,
    ) -> Result<Redacted<[Vec<M31>; 4]>, ProverError> {
        let layout = &plan.layout;
        let n = 1 << layout.log_domain();
        let rows = self.physical_token_rows(plan, prompt_len, checks, opening)?;
        let fft = CircleFftPlan::new(layout.log_domain())?;
        let mut code = Redacted::new(std::array::from_fn(|_| vec![M31::ZERO; n]));
        let codewords: &mut [Vec<M31>; 4] = code.expose_secret_mut();
        for (row, out) in rows.expose_secret().iter().zip(codewords.iter_mut()) {
            fft.forward_eval_m31(row, out)?;
        }
        Ok(code)
    }

    /// Local custody reconstructs the original salted four-row source only.
    pub(super) fn committed_token_rows(
        &self,
        plan: &PrivateTokenPlan,
        prompt_len: usize,
        checks: PrivateOutputChecks<'_>,
        opening: &PrivateTokenOpening,
    ) -> Result<TokenSourceTree, ProverError> {
        let code = self.codewords(plan, prompt_len, checks, opening)?;
        let n = 1 << plan.layout.log_domain();
        let tree = oboro_pcs::SaltedMerkleTree512::build_from_leaves::<oboro_pcs::MerkleError>(
            plan.source_id,
            n,
            4,
            opening.salts.expose_secret().clone(),
            |id, rows, salts, leaves| {
                let code = code.expose_secret();
                for (q, (salt, leaf)) in salts.iter().zip(leaves).enumerate() {
                    let c: Redacted<[M31; 4]> = Redacted::new(std::array::from_fn(|r| code[r][q]));
                    *leaf = hash_salted_leaf(id, rows, q as u64, salt, c.expose_secret());
                }
                Ok(())
            },
            |children, parents| {
                for (pair, p) in children.chunks_exact(2).zip(parents) {
                    *p = hash_internal_node(&pair[0], &pair[1]);
                }
                Ok(())
            },
        )?;
        Ok(TokenSourceTree { code, tree })
    }

    pub(super) fn physical_token_rows(
        &self,
        plan: &PrivateTokenPlan,
        prompt_len: usize,
        checks: PrivateOutputChecks<'_>,
        opening: &PrivateTokenOpening,
    ) -> Result<Redacted<[Vec<M31>; 4]>, ProverError> {
        let layout = &plan.layout;
        let words = self.escrow_active_tokens();
        let k = self.descriptor().padded_t_act as usize;
        if self.request_index() != plan.request_index
            || k != layout.message_len()
            || opening
                .masks
                .expose_secret()
                .iter()
                .any(|m| m.len() != layout.mask_len())
        {
            return Err(invalid(
                "private token opening disagrees with source geometry",
            ));
        }
        if prompt_len >= words.len() || words.iter().any(|&w| w >= plan.vocabulary.size() as u32) {
            return Err(invalid(
                "invalid private completion or out-of-vocabulary token",
            ));
        }

        // All inactive cells, including the field token, start at zero.
        let mut rows = Redacted::new(std::array::from_fn(|_| vec![M31::ZERO; layout.width()]));
        let [active, completion, checked, tokens]: &mut [_; 4] = rows.expose_secret_mut();
        let start = layout.mask_len();
        let end = start + words.len();
        active[start..end].fill(M31::ONE);
        completion[start + prompt_len..end].fill(M31::ONE);
        let selected = &mut checked[start + prompt_len..end];
        let check_count = match checks {
            PrivateOutputChecks::FullCompletion => selected.len(),
            PrivateOutputChecks::Subset(indices) => indices.len(),
        };
        if check_count == 0
            || check_count > selected.len()
            || check_count > plan.checked_capacity as usize
        {
            return Err(invalid("invalid private checked output count"));
        }
        match checks {
            PrivateOutputChecks::FullCompletion => selected.fill(M31::ONE),
            PrivateOutputChecks::Subset(indices) => {
                for &index in indices {
                    let Some(bit) = selected.get_mut(index as usize) else {
                        return Err(invalid("invalid private checked output selection"));
                    };
                    if *bit != M31::ZERO {
                        return Err(invalid("invalid private checked output selection"));
                    }
                    *bit = M31::ONE;
                }
            }
        }
        for (cell, &word) in tokens[start..end].iter_mut().zip(words) {
            *cell = M31::new(word);
        }
        for (row, masks) in rows
            .expose_secret_mut()
            .iter_mut()
            .zip(opening.masks.expose_secret())
        {
            row[..start].copy_from_slice(masks);
        }
        Ok(rows)
    }
}

#[cfg(test)]
mod retained_tests {
    use super::*;
    use oboro_core::WireLimits;
    use oboro_pcs::{
        circle::eval_circle_coeff_row, CirclePoint, Q44SegmentGeometry, SaltedMerkleTree512,
    };

    #[test]
    fn sampled_flat_token_source_has_identical_complete_q44_bytes() {
        let owner = PzkIoWitness::new([6; 32], 0, vec![6, 11, 8]).unwrap();
        let layout = MaskPrefixLayout::new(16, 5, 6, 0, 1, 4).unwrap();
        let plan = PrivateTokenPlan {
            request_index: 0,
            source_id: 83,
            vocabulary: Vocabulary::Llama3_8B,
            checked_capacity: 2,
            layout,
        };
        let n = 1 << layout.log_domain();
        let salts: Vec<_> = (0..n)
            .map(|q| std::array::from_fn(|b| (31 * q + 7 * b) as u8))
            .collect();
        let op = PrivateTokenOpening {
            masks: Redacted::new(std::array::from_fn(|r| {
                (0..layout.mask_len())
                    .map(|i| M31::new((53 * r + 7 * i + 11) as u32))
                    .collect()
            })),
            salts: Redacted::new(salts.clone()),
        };
        let policy = PrivateOutputChecks::Subset(&[1]);
        let held = owner.committed_token_rows(&plan, 1, policy, &op).unwrap();
        assert_eq!(
            held.root(),
            owner.token_source_root(&plan, 1, policy, &op).unwrap()
        );
        let rows = owner.physical_token_rows(&plan, 1, policy, &op).unwrap();
        let gen = CirclePoint::subgroup_generator(layout.log_domain() + 1).unwrap();
        let dense = (0..n)
            .map(|i| {
                let p = gen.mul_scalar(2 * i as u64 + 1);
                rows.expose_secret()
                    .iter()
                    .map(|r| eval_circle_coeff_row(r, 5, p))
                    .collect()
            })
            .collect::<Vec<Vec<M31>>>();
        let original = SaltedMerkleTree512::build(83, &dense, salts).unwrap();
        assert_eq!(original.root(), held.root());
        let geom = Q44SegmentGeometry {
            source_id: 83,
            active_rows: 4,
            tree_depth: 6,
            cap_depth: 2,
        };
        let q = [19, 0, 19, 3];
        let limits = WireLimits::default();
        let expected = original
            .open_q44(2, &q, &dense)
            .unwrap()
            .encode_segment(geom, &q, &limits)
            .unwrap();
        let actual = held
            .open(2, &q)
            .unwrap()
            .encode_segment(geom, &q, &limits)
            .unwrap();
        assert_eq!(actual, expected);
        assert!(held.open(2, &[64]).is_err());
    }
}
