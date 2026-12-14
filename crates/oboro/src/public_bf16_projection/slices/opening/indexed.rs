//! RFC 0023. Check row-dependent schedules by extracting a coefficient
//! and reducing the product of two multilinear extensions to one opening.
use super::*;
use oboro_ir::native_fp::input_slices::{DiagonalGroups, GroupedDiagonals};
use oboro_pcs::{interlevel::row_equality, wire::eval_deg2_from_012};
use std::collections::BTreeMap;

mod codec;
#[cfg(feature = "proving")]
mod prover;

pub(super) const CLAIMS: [u8; 4] = *b"OBIC";
const OPENING: [u8; 4] = *b"OBIO";
const MIDDLE: usize = MAX_GROUPS - 1;
const COEFFICIENTS: usize = 2 * MIDDLE + 1;

struct Position<'a> {
    lambda: F,
    input: &'a [u16],
    grid: Bf16DigitGrid,
    // Original row -> local rank -> tile-wide schedule.
    ranks: Vec<u16>,
    ids: Vec<u16>,
}

impl Position<'_> {
    // All rows in one rank share a multiplier, even when their weights cancel.
    fn mask_dot(&self, weights: &[F], multipliers: &[F]) -> F {
        let mut sums = vec![F::ZERO; self.ids.len()];
        for (&rank, &w) in self.ranks.iter().zip(weights) {
            sums[rank as usize] += w;
        }
        let mut value = F::ZERO;
        for (&id, sum) in self.ids.iter().zip(sums) {
            value += multipliers[id as usize] * sum;
        }
        value
    }
}

struct Batch<'a> {
    transcript: Transcript512,
    alpha: Vec<F>,
    gamma: [F; MAX_GROUPS],
    schedules: Vec<DiagonalGroups>,
    positions: Vec<Position<'a>>,
    middle: F,
    rounds: usize,
}

struct Product {
    z: F,
    multipliers: Vec<F>,
    sum: F,
    point: Vec<F>,
}

impl RegisteredTile<'_> {
    fn indexed_batch<'a>(
        &self,
        replies: &[&'a [Cohort<'a>]],
        limits: &WireLimits,
        mut visit: impl FnMut(
            usize,
            F,
            DiagonalGroups,
            &[usize],
            &[[u32; 16]],
        ) -> Result<(), OboroError>,
    ) -> Result<(Batch<'a>, TileOutputs), OboroError> {
        let a = self.anchor;
        let (mut transcript, mut bound) = self.absorb(Protocol::Indexed, replies, limits)?;
        let count = bound
            .iter()
            .map(|b| b.cohort.activations.len())
            .sum::<usize>();
        let bits = a.row_bits()?;
        let rounds = bits + count.next_power_of_two().ilog2();
        if rounds > u32::from(limits.max_sumcheck_rounds) {
            return Err(invalid("indexed sumcheck exceeds round cap"));
        }
        let degree = bits + 2 + 2 * MIDDLE as u32 + 2 * rounds;
        require_composed_recursive_budget::<F>(&a.levels, degree)?;
        let (lo, hi) = row_challenges(a, &mut transcript)?;
        let alpha = F::outer_product(&hi, &lo);
        let limbs: Vec<_> = alpha
            .iter()
            .map(|v| v.to_m31_limbs().map(M31::value))
            .collect();
        draw_positions(&mut transcript, &mut bound)?;
        let mut gamma = [F::ONE; MAX_GROUPS];
        for g in &mut gamma[1..] {
            *g = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"group-start")?;
        }

        let mut dictionary = BTreeMap::new();
        let mut schedules = Vec::new();
        let mut positions = Vec::with_capacity(count);
        let mut middle = F::ZERO;
        let mut outputs = Vec::with_capacity(bound.len());
        let cap = cap(limits);
        for b in bound {
            if sha512(b.cohort.frame) != b.digest {
                return Err(invalid("indexed claims changed after absorption"));
            }
            let mut r = open_frame(b.cohort.frame, CLAIMS, VERSION, cap)?;
            let mut remaining = cap - HEADER_BYTES;
            let mut words = Vec::with_capacity(b.positions.len());
            for (input, lambda) in b.cohort.activations.iter().zip(b.positions) {
                let plan = GroupedDiagonals::new(a.weight_grid, &self.norms, input)?;
                let mut ranks = vec![0; a.rows];
                let mut ids = Vec::new();
                let mut weighted = [F::ZERO; MAX_GROUPS];
                words.push(codec::read_position(
                    &mut r,
                    &mut remaining,
                    &plan,
                    a.rows,
                    |s, members, sums| {
                        let id = *dictionary.entry(s).or_insert_with(|| {
                            schedules.push(s);
                            schedules.len() - 1
                        });
                        // There are fewer than 2^16 pairs (width, nonzero mask) for widths 1..=15.
                        let id =
                            u16::try_from(id).map_err(|_| invalid("too many indexed schedules"))?;
                        // One nonempty group per rank and at most MAX_ROWS live rows.
                        let rank = ids.len() as u16;
                        ids.push(id);
                        let weights: Vec<_> = members
                            .iter()
                            .map(|&o| {
                                ranks[o] = rank;
                                limbs[o]
                            })
                            .collect();
                        let width = s.mask().count_ones() as usize;
                        let (values, _) = joint::fold_rows_with_max(&weights, sums, width);
                        for (range, value) in s.ranges().zip(values) {
                            weighted[range.start] += value;
                        }
                        visit(positions.len(), lambda, s, members, &weights)
                    },
                )?);
                middle += lambda * F::dot(&gamma, &weighted);
                positions.push(Position {
                    lambda,
                    input,
                    grid: Bf16DigitGrid::from_words(input)?,
                    ranks,
                    ids,
                });
            }
            if r.remaining() != 0 {
                return Err(invalid("trailing indexed claims"));
            }
            outputs.push(words);
        }
        let mut outputs = outputs.into_iter();
        let words = replies
            .iter()
            .map(|r| outputs.by_ref().take(r.len()).collect())
            .collect();
        Ok((
            Batch {
                transcript,
                alpha,
                gamma,
                schedules,
                positions,
                middle,
                rounds: rounds as usize,
            },
            words,
        ))
    }

    /// Check the entire public batch, including the original row assignment,
    /// against a single registered source. Return words only after the PCS.
    pub fn verify_indexed_opening(
        &self,
        replies: &[&[Cohort<'_>]],
        opening: &[u8],
        limits: &WireLimits,
    ) -> Result<TileOutputs, OboroError> {
        let cap = cap(limits);
        let limits = opening_limits(limits)?;
        let mut r = open_frame(opening, OPENING, VERSION, cap)?;
        // Reject proofs below the fixed minimum before expanding claims.
        self.anchor.validate_portable_compact(&WireLimits {
            max_obp_bytes: r.remaining().saturating_sub((COEFFICIENTS + 1) * EXT_BYTES),
            ..limits
        })?;
        let (mut batch, outputs) = self.indexed_batch(replies, &limits, |_, _, _, _, _| Ok(()))?;
        let encoded = r.read_exact(batch.word_count() * EXT_BYTES)?;
        let body = r.remaining_bytes();
        let (wire, restored) = wire::compact_budgets(&limits, cap, opening, body);
        let a = self.anchor;
        let layout = a.validate_portable_compact(&wire)?;
        let message = encoded
            .chunks_exact(EXT_BYTES)
            .map(|w| {
                F::from_le_bytes(w.try_into().expect("Ext16 byte length"))
                    .ok_or_else(|| invalid("noncanonical indexed proof word"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (q, tail) = message.split_at(COEFFICIENTS);
        let mut check = batch.start(q)?;
        for round in tail[..batch.rounds * 2].chunks_exact(2) {
            batch.advance(&mut check, [round[0], round[1]])?;
        }
        let terminal = tail[batch.rounds * 2];
        let Prepared {
            mut transcript,
            rows,
            columns,
            value,
        } = batch.finish(a, check, terminal)?;
        a.claim(&rows, &columns, value).verify_encoded_compact(
            &mut transcript,
            body,
            Some(layout),
            &restored,
        )?;
        Ok(outputs)
    }
}

impl Batch<'_> {
    fn word_count(&self) -> usize {
        COEFFICIENTS + 2 * self.rounds + 1
    }

    // Reversing the mask polynomial puts matching products at degree 14.
    fn mask(&self, s: DiagonalGroups) -> [F; MAX_GROUPS] {
        let mut m = [F::ZERO; MAX_GROUPS];
        for range in s.ranges() {
            let mut g = self.gamma[range.start];
            for j in range {
                m[MIDDLE - j] = g;
                g = g.scale_m31(M31::new(128));
            }
        }
        m
    }

    fn start(&mut self, q: &[F]) -> Result<Product, OboroError> {
        if q.len() != COEFFICIENTS || q[MIDDLE] != self.middle {
            return Err(invalid("indexed middle coefficient mismatch"));
        }
        let bytes: Vec<_> = q.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.transcript
            .absorb_bytes(b"indexed-polynomial", &bytes)?;
        let z = self
            .transcript
            .squeeze_ext(ChallengePhase::Sumcheck, b"indexed-point")?;
        let powers = powers(z, COEFFICIENTS);
        let multipliers = self
            .schedules
            .iter()
            .map(|&s| F::dot(&self.mask(s), &powers[..MAX_GROUPS]))
            .collect();
        Ok(Product {
            z,
            multipliers,
            sum: F::dot(q, &powers),
            point: Vec::with_capacity(self.rounds),
        })
    }

    fn advance(&mut self, check: &mut Product, pair: [F; 2]) -> Result<F, OboroError> {
        for v in pair {
            self.transcript
                .absorb_bytes(b"indexed-round", &v.to_le_bytes())?;
        }
        let r = self
            .transcript
            .squeeze_ext(ChallengePhase::Sumcheck, b"indexed-coordinate")?;
        check.sum = eval_deg2_from_012(&[pair[0], check.sum - pair[0], pair[1]], r);
        check.point.push(r);
        Ok(r)
    }

    fn finish(
        mut self,
        a: &Bf16ProjectionAnchor,
        check: Product,
        terminal: F,
    ) -> Result<Prepared, OboroError> {
        self.transcript
            .absorb_bytes(b"indexed-terminal", &terminal.to_le_bytes())?;
        let (row, position) = check.point.split_at(a.row_bits()? as usize);
        let mut weights = row_equality(row);
        for (w, &v) in weights.iter_mut().zip(&self.alpha) {
            *w *= v;
        }
        let mut factor = F::ZERO;
        let mut inputs = Vec::with_capacity(self.positions.len());
        for (p, coeff) in self.positions.iter().zip(row_equality(position)) {
            factor += coeff * p.lambda * p.mask_dot(&weights, &check.multipliers);
            inputs.push((coeff, p.input, p.grid));
        }
        // A zero factor does not authorize skipping the registered opening.
        if factor * terminal != check.sum {
            return Err(invalid("indexed product sumcheck mismatch"));
        }
        let (l, h) = row.split_at(a.low_output_bits as usize);
        let p = powers(check.z, MAX_GROUPS);
        let mut rows = F::outer_product(&p[..a.weight_grid.len()], &row_equality(h));
        rows.resize(rows.len().next_power_of_two(), F::ZERO);
        let mut acc = vec![[0i64; 16]; a.k];
        joint::fold_activations_tiled(&mut acc, &inputs, &p)?;
        let mut input: Vec<_> = acc
            .into_iter()
            .map(|x| F::from_m31_limbs(x.map(M31::from_i64)))
            .collect();
        input.resize(a.k.next_power_of_two(), F::ZERO);
        Ok(Prepared {
            transcript: self.transcript,
            rows,
            columns: F::outer_product(&row_equality(l), &input),
            value: terminal,
        })
    }
}

#[test]
fn ranked_dot_matches_dense_rows_with_padding_and_cancellation() {
    let element = |i: usize| {
        F::from_m31_limbs(std::array::from_fn(|j| {
            M31::from_i64((i * 37 + j * 7 + 1) as i64)
        }))
    };
    let masks: Vec<_> = (0..MAX_ROWS).map(element).collect();
    for (n, k) in [(1usize, 1usize), (17, 3), (255, 16), (MAX_ROWS, MAX_ROWS)] {
        let p = Position {
            input: &[0x3f80],
            grid: Bf16DigitGrid::from_words(&[0x3f80]).unwrap(),
            lambda: F::ONE,
            ranks: (0..n).map(|i| (i % k) as u16).collect(),
            ids: (0..k).map(|i| (MAX_ROWS - 1 - i) as u16).collect(),
        };
        let mut weights: Vec<_> = (0..n.next_power_of_two()).map(|i| element(i + 3)).collect();
        if n > k {
            weights[k] = F::ZERO - weights[0];
        }
        let dense: Vec<_> = p
            .ranks
            .iter()
            .map(|&r| masks[p.ids[r as usize] as usize])
            .collect();
        assert_eq!(p.mask_dot(&weights, &masks), F::dot(&weights[..n], &dense));
    }
}
