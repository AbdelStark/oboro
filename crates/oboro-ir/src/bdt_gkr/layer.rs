//! Clear fraction-tree sumcheck above the eight-leaf symbolic groups. The
//! verifier derives every child table from the original public epoch rows.

pub mod masked_root;

use super::{check_public_lookup_epoch, tree, FractionRoot, PublicRangeCheck, PublicRangeRows};
use crate::IrError;
use oboro_core::{ChallengePhase, ExtensionField, RegimeFlags, Transcript512, M31};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PublicFractionSide {
    Queries,
    Multiplicities,
}

/// The two MLEs at a common point, with the least significant address bit first.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublicFractionClaim<F> {
    pub point_lsb: Vec<F>,
    pub value: FractionRoot<F>,
}

/// Linear continuation for the next virtual layer. Its caller carries both
/// the evolved transcript and the derived claim into the next step.
pub struct PublicFractionHandoff<F> {
    pub transcript: Transcript512,
    pub claim: PublicFractionClaim<F>,
}

/// Cubic evaluations at 0,1,2,3 and the two child MLEs at the sumcheck point.
/// Both child numerators and denominators are clear.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PublicFractionLayerProof<F> {
    pub rounds: Vec<[F; 4]>,
    pub children: [FractionRoot<F>; 2],
}

/// Adjacent pairs are the children at addresses (2i, 2i+1). The independent
/// public table is the verifier's input. No proof-supplied digest can replace it.
struct PublicFractionLayer<'a, F> {
    expected_parent: &'a PublicFractionClaim<F>,
    child_pairs: &'a [[FractionRoot<F>; 2]],
}

fn invalid(reason: &'static str) -> IrError {
    IrError::InvalidLookup { reason }
}

fn combine<F: ExtensionField>(v: FractionRoot<F>, eta: F) -> F {
    v.numerator + eta * v.denominator
}

fn mix<F: ExtensionField>(a: FractionRoot<F>, b: FractionRoot<F>, r: F) -> FractionRoot<F> {
    FractionRoot {
        numerator: a.numerator + (b.numerator - a.numerator) * r,
        denominator: a.denominator + (b.denominator - a.denominator) * r,
    }
}

fn mix_pairs<F: ExtensionField>(
    a: [FractionRoot<F>; 2],
    b: [FractionRoot<F>; 2],
    r: F,
) -> [FractionRoot<F>; 2] {
    [mix(a[0], b[0], r), mix(a[1], b[1], r)]
}

fn eq_bit<F: ExtensionField>(a: F, b: F) -> F {
    a * b + (F::ONE - a) * (F::ONE - b)
}

fn cubic<F: ExtensionField>([a, b, c, d]: [F; 4], x: F) -> F {
    // Newton interpolation on four consecutive base-field nodes.
    let one = b - a;
    let two = (c - b) - one;
    let three = (d - c) - (c - b) - two;
    let choose_two = (x * (x - F::ONE)).halve();
    let inv_three = M31::new(3).inv().expect("three is nonzero in M31");
    a + x * one + choose_two * (two + ((x - F::from_i64(2)) * three).scale_m31(inv_three))
}

fn scalars<F: ExtensionField>(values: impl IntoIterator<Item = F>) -> Vec<u8> {
    let mut bytes = Vec::new();
    for value in values {
        value.write_le_bytes(&mut bytes);
    }
    bytes
}

fn endpoints<F: ExtensionField>(
    pairs: &[[FractionRoot<F>; 2]],
    point: &[F],
) -> [FractionRoot<F>; 2] {
    if let Some((&high, low)) = point.split_last() {
        let (left, right) = pairs.split_at(pairs.len() / 2);
        mix_pairs(endpoints(left, low), endpoints(right, low), high)
    } else {
        pairs[0]
    }
}

// Sum each Boolean suffix with its multilinear equality weight by successive
// interpolation. At a leaf the next round variable lies between two rows.
fn suffix_round<F: ExtensionField>(rows: &[[FractionRoot<F>; 2]], suffix: &[F], eta: F) -> [F; 4] {
    if let Some((&high, low)) = suffix.split_last() {
        let (left, right) = rows.split_at(rows.len() / 2);
        let a = suffix_round(left, low, eta);
        let b = suffix_round(right, low, eta);
        std::array::from_fn(|i| a[i] + high * (b[i] - a[i]))
    } else {
        std::array::from_fn(|i| {
            let [left, right] = mix_pairs(rows[0], rows[1], F::from_i64(i as i64));
            combine(left.join(right), eta)
        })
    }
}

impl<F: ExtensionField> PublicFractionLayer<'_, F> {
    fn begin(&self, tr: &mut Transcript512) -> Result<F, IrError> {
        let parent = self.expected_parent;
        tr.absorb_bytes(
            b"public-fraction-parent-point-lsb",
            &scalars(parent.point_lsb.iter().copied()),
        )?;
        if parent.point_lsb.is_empty() {
            // The first parent pair is the real RLC batch that opens the IOP
            // phase. Its typed barrier consumes both obligations before eta.
            tr.begin_typed_claim_batch::<F>(2)?;
            tr.absorb_virtual_claim(b"public-fraction-root-N", parent.value.numerator)?;
            tr.absorb_virtual_claim(b"public-fraction-root-D", parent.value.denominator)?;
            return Ok(tr.squeeze_batch_rlc_challenge(b"public-fraction-parent-eta")?);
        }
        tr.absorb_bytes(
            b"public-fraction-parent-N-D",
            &scalars([parent.value.numerator, parent.value.denominator]),
        )?;
        Ok(tr.squeeze_ext(ChallengePhase::Rlc, b"public-fraction-parent-eta")?)
    }

    /// Construct messages for the independently supplied clear table. No PCS
    /// interior commitments are built. Scratch is linear in this layer's width.
    fn prove(
        &self,
        mut tr: Transcript512,
    ) -> Result<(PublicFractionLayerProof<F>, PublicFractionHandoff<F>), IrError> {
        let eta = self.begin(&mut tr)?;
        let tau = &self.expected_parent.point_lsb;
        let mut folded = self.child_pairs.to_vec();
        let mut fixed = F::ONE;
        let mut claim = combine(self.expected_parent.value, eta);
        let mut rounds = Vec::with_capacity(tau.len());
        let mut point = Vec::with_capacity(tau.len() + 1);
        for (i, &target) in tau.iter().enumerate() {
            let mut msg = suffix_round(&folded, &tau[i + 1..], eta);
            for (i, value) in msg.iter_mut().enumerate() {
                *value *= fixed * eq_bit(target, F::from_i64(i as i64));
            }
            let r = round(&mut tr, &mut claim, msg)?;
            for j in 0..folded.len() / 2 {
                folded[j] = mix_pairs(folded[2 * j], folded[2 * j + 1], r);
            }
            folded.truncate(folded.len() / 2);
            fixed *= eq_bit(target, r);
            rounds.push(msg);
            point.push(r);
        }
        let [left, right] = folded[0];
        if claim != fixed * combine(left.join(right), eta) {
            return Err(invalid("public fraction terminal gate mismatch"));
        }
        let next = handoff(tr, point, folded[0])?;
        Ok((
            PublicFractionLayerProof {
                rounds,
                children: folded[0],
            },
            next,
        ))
    }

    /// Check the sumcheck and both public child endpoints, then bind all four
    /// child scalars before drawing the coordinate between the two branches.
    /// A successful call reports one clear layer only.
    fn verify(
        &self,
        mut tr: Transcript512,
        proof: &PublicFractionLayerProof<F>,
    ) -> Result<PublicFractionHandoff<F>, IrError> {
        let tau = &self.expected_parent.point_lsb;
        if proof.rounds.len() != tau.len() {
            return Err(invalid("public fraction layer round count mismatch"));
        }
        let eta = self.begin(&mut tr)?;
        let mut claim = combine(self.expected_parent.value, eta);
        let mut fixed = F::ONE;
        let mut point = Vec::with_capacity(tau.len() + 1);
        for (&target, &msg) in tau.iter().zip(&proof.rounds) {
            let r = round(&mut tr, &mut claim, msg)?;
            fixed *= eq_bit(target, r);
            point.push(r);
        }
        let [left, right] = proof.children;
        if claim != fixed * combine(left.join(right), eta)
            || proof.children != endpoints(self.child_pairs, &point)
        {
            return Err(invalid(
                "public fraction terminal gate or child source mismatch",
            ));
        }
        handoff(tr, point, proof.children)
    }
}

fn handoff<F: ExtensionField>(
    mut tr: Transcript512,
    mut point: Vec<F>,
    [left, right]: [FractionRoot<F>; 2],
) -> Result<PublicFractionHandoff<F>, IrError> {
    tr.absorb_bytes(
        b"public-fraction-child-N0-D0-N1-D1",
        &scalars([
            left.numerator,
            left.denominator,
            right.numerator,
            right.denominator,
        ]),
    )?;
    let branch = tr.squeeze_ext(ChallengePhase::Rlc, b"public-fraction-child-coordinate")?;
    point.insert(0, branch);
    Ok(PublicFractionHandoff {
        transcript: tr,
        claim: PublicFractionClaim {
            point_lsb: point,
            value: mix(left, right, branch),
        },
    })
}

fn round<F: ExtensionField>(
    tr: &mut Transcript512,
    claim: &mut F,
    msg: [F; 4],
) -> Result<F, IrError> {
    if msg[0] + msg[1] != *claim {
        return Err(invalid("public fraction cubic endpoint sum mismatch"));
    }
    tr.absorb_bytes(b"public-fraction-cubic-at-0-1-2-3", &scalars(msg))?;
    let r = tr.squeeze_ext(ChallengePhase::Sumcheck, b"public-fraction-coordinate")?;
    *claim = cubic(msg, r);
    Ok(r)
}

/// One range partition's public fraction-tree reduction, above the three
/// symbolic base levels. Construction verifies the original epoch, including
/// every registered partition and the ordered, public query and count stacks.
/// The owned linear transcript and frontier cannot be substituted by proof bytes.
pub struct PublicFractionTree<F> {
    transcript: Transcript512,
    root: FractionRoot<F>,
    frontier: Vec<FractionRoot<F>>,
}

impl<F: ExtensionField> PublicFractionTree<F> {
    /// Enter on a public, statement-bound transcript before its lookup barriers.
    pub fn begin(
        tr: Transcript512,
        epoch: u64,
        registered: &[PublicRangeCheck],
        rows: &[PublicRangeRows<'_>],
        selected: usize,
        side: PublicFractionSide,
    ) -> Result<Self, IrError> {
        if tr
            .regime_flags()
            .is_some_and(|flags| flags.contains(RegimeFlags::B_SYNC))
        {
            return Err(invalid(
                "one public fraction tree cannot supply a synchronized digit-claim batch",
            ));
        }
        let plan = *registered
            .get(selected)
            .ok_or_else(|| invalid("public fraction partition is outside the registered plan"))?;
        let (mut transcript, result) = check_public_lookup_epoch(tr, epoch, registered, rows)?;
        let roots = result.roots[selected].1;
        let root = match side {
            PublicFractionSide::Queries => roots.query,
            PublicFractionSide::Multiplicities => roots.table,
        };
        let frontier = tree::public_frontier(&rows[selected], side, result.alpha)?;
        transcript.absorb_u64(b"public-fraction-tree-instance-v1", plan.id.0)?;
        transcript.absorb_u64(b"public-fraction-tree-partition-start", plan.start)?;
        transcript.absorb_bytes(
            b"public-fraction-tree-role",
            match side {
                PublicFractionSide::Queries => b"query",
                PublicFractionSide::Multiplicities => b"table",
            },
        )?;
        Ok(Self {
            transcript,
            root,
            frontier,
        })
    }

    /// Issue every public virtual layer, ending at an MLE of the authorized
    /// base groups. No interior node is sent to a PCS or encoded in Section 3.
    pub fn prove(
        self,
    ) -> Result<(Vec<PublicFractionLayerProof<F>>, PublicFractionHandoff<F>), IrError> {
        let mut proofs = Vec::new();
        let end = self.replay(|layer, tr, _| {
            let (proof, next) = layer.prove(tr)?;
            proofs.push(proof);
            Ok(next)
        })?;
        Ok((proofs, end))
    }

    /// Read exactly the scheduled virtual layers from the true tree root.
    pub fn verify(
        self,
        proofs: &[PublicFractionLayerProof<F>],
    ) -> Result<PublicFractionHandoff<F>, IrError> {
        if proofs.len() != self.frontier.len().ilog2() as usize {
            return Err(invalid("public fraction tree depth mismatch"));
        }
        self.replay(|layer, tr, i| layer.verify(tr, &proofs[i]))
    }

    fn replay(
        self,
        mut apply: impl FnMut(
            &PublicFractionLayer<'_, F>,
            Transcript512,
            usize,
        ) -> Result<PublicFractionHandoff<F>, IrError>,
    ) -> Result<PublicFractionHandoff<F>, IrError> {
        let Self {
            transcript,
            root,
            frontier,
        } = self;
        let mut next = PublicFractionHandoff {
            transcript,
            claim: PublicFractionClaim {
                point_lsb: vec![],
                value: root,
            },
        };
        // Clear reference. Rebuild only the active layer and release its scratch
        // at the handoff. The source remains the epoch's symbolic base groups.
        for depth in 0..frontier.len().ilog2() as usize {
            let width = frontier.len() >> (depth + 1);
            let fold = |slice: &[FractionRoot<F>]| {
                slice
                    .iter()
                    .copied()
                    .reduce(FractionRoot::join)
                    .expect("nonempty dyadic subtree")
            };
            let child_pairs: Vec<_> = frontier
                .chunks_exact(2 * width)
                .map(|pair| {
                    let (left, right) = pair.split_at(width);
                    [fold(left), fold(right)]
                })
                .collect();
            let layer = PublicFractionLayer {
                expected_parent: &next.claim,
                child_pairs: &child_pairs,
            };
            next = apply(&layer, next.transcript, depth)?;
        }
        Ok(next)
    }
}
