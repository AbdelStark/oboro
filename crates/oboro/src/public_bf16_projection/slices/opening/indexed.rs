//! RFC 0023. Check row-dependent schedules by extracting a coefficient
//! and reducing the product of two multilinear extensions to one opening.
use super::*;
use oboro_ir::native_fp::input_slices::{DiagonalGroups, GroupedDiagonals};
use oboro_pcs::{interlevel::row_equality, wire::eval_deg2_from_012};
use std::collections::BTreeMap;

mod codec;
#[cfg(feature = "proving")]
pub use codec::{IndexedActivationCache, RetainedIndexed};
#[cfg(all(test, feature = "cuda"))]
mod device_tests;
#[cfg(feature = "proving")]
mod prover;

pub(super) const CLAIMS: [u8; 4] = *b"OBIC";
pub(super) const OPENING: [u8; 4] = *b"OBIO";
const MIDDLE: usize = MAX_GROUPS - 1;
const COEFFICIENTS: usize = 2 * MIDDLE + 1;

type Activation<'a> = (F, &'a [u16], Bf16DigitGrid);

fn cpu_input(k: usize, inputs: &[Activation<'_>], powers: &[F]) -> Result<Vec<F>, OboroError> {
    let mut acc = vec![[0i64; 16]; k];
    joint::fold_activations_tiled(&mut acc, inputs, powers)?;
    let mut input: Vec<_> = acc
        .into_iter()
        .map(|x| F::from_m31_limbs(x.map(M31::from_i64)))
        .collect();
    input.resize(k.next_power_of_two(), F::ZERO);
    Ok(input)
}

struct Position<'a> {
    lambda: F,
    input: &'a [u16],
    grid: Bf16DigitGrid,
    // Original row -> local rank -> tile-wide schedule.
    ranks: Vec<u16>,
    ids: Vec<u16>,
}

impl Position<'_> {
    // The total includes only live rows. Recover rank zero from the other ranks.
    fn mask_dot(&self, weights: &[F], mut live: F, multipliers: &[F]) -> F {
        debug_assert_eq!(self.ranks.len(), weights.len());
        debug_assert!(self.ranks.len() <= MAX_ROWS);
        let mut sums = vec![[0u64; 16]; self.ids.len()];
        for (&rank, w) in self.ranks.iter().zip(weights) {
            if rank == 0 {
                continue;
            }
            // At most MAX_ROWS canonical limbs per sum, below 2^44.
            for (dst, x) in sums[rank as usize].iter_mut().zip(w.to_m31_limbs()) {
                *dst += u64::from(x.value());
            }
        }
        let mut value = F::ZERO;
        for (&id, sum) in self.ids.iter().zip(sums).skip(1) {
            let weight = F::from_m31_limbs(sum.map(M31::from_u64));
            live -= weight;
            value += multipliers[id as usize] * weight;
        }
        value + multipliers[self.ids[0] as usize] * live
    }
}

#[derive(Default)]
struct Schedules {
    ids: BTreeMap<DiagonalGroups, u16>,
    entries: Vec<DiagonalGroups>,
}

impl Schedules {
    fn intern(&mut self, s: DiagonalGroups) -> Result<u16, OboroError> {
        if let Some(&id) = self.ids.get(&s) {
            return Ok(id);
        }
        // Fewer than 2^16 pairs (width, nonzero mask) for widths 1..=15.
        let id =
            u16::try_from(self.entries.len()).map_err(|_| invalid("too many indexed schedules"))?;
        self.entries.push(s);
        self.ids.insert(s, id);
        Ok(id)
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

impl Bf16ProjectionAnchor {
    fn indexed_parameters(
        &self,
        count: usize,
        limits: &WireLimits,
    ) -> Result<(u32, u32), OboroError> {
        if self.rows > MAX_ROWS || self.weight_grid.len() > MAX_PLANES {
            return Err(invalid("unsupported indexed geometry"));
        }
        if !(1..=MAX_SESSION_REPLIES * MAX_REPLY_COHORTS * MAX_POSITIONS).contains(&count) {
            return Err(invalid("invalid indexed position count"));
        }
        let bits = self.row_bits()?;
        let rounds = bits + count.next_power_of_two().ilog2();
        if rounds > u32::from(limits.max_sumcheck_rounds) {
            return Err(invalid("indexed sumcheck exceeds round cap"));
        }
        let degree = bits + 2 + 2 * MIDDLE as u32 + 2 * rounds;
        Ok((rounds, degree))
    }

    pub(crate) fn indexed_interactive_error(
        &self,
        count: usize,
        limits: &WireLimits,
    ) -> Result<f64, OboroError> {
        let reduced = opening_limits(limits)?;
        let (_, degree) = self.indexed_parameters(count, &reduced)?;
        self.validate_portable_compact(&reduced)?;
        Ok(oboro_pcs::interlevel::composed_recursive_error::<F>(
            &self.levels,
            degree,
        )?)
    }
}

/// Provisional decoder for causal replay. The session authenticates
/// all of these words together on its second pass.
pub(crate) struct IndexedReader<'a> {
    tile: &'a RegisteredTile<'a>,
    cursor: WireCursor<'a>,
    remaining: usize,
}

impl IndexedReader<'_> {
    pub(crate) fn read(&mut self, input: &[u16]) -> Result<Vec<u16>, OboroError> {
        let a = self.tile.anchor;
        if input.len() != a.k {
            return Err(invalid("wrong indexed replay input width"));
        }
        let plan = GroupedDiagonals::new(a.weight_grid, &self.tile.norms, input)?;
        codec::read_position(
            &mut self.cursor,
            &mut self.remaining,
            &plan,
            a.rows,
            |_, _, _| Ok(()),
        )
    }

    pub(crate) fn finish(self) -> Result<(), OboroError> {
        if self.cursor.remaining() != 0 {
            return Err(invalid("trailing indexed claims"));
        }
        Ok(())
    }
}

impl RegisteredTile<'_> {
    pub(crate) fn indexed_reader<'a>(
        &'a self,
        bytes: &'a [u8],
        limits: &WireLimits,
    ) -> Result<IndexedReader<'a>, OboroError> {
        let cap = cap(limits);
        let cursor = open_frame(bytes, CLAIMS, VERSION, cap)?;
        Ok(IndexedReader {
            tile: self,
            cursor,
            remaining: cap - HEADER_BYTES,
        })
    }

    fn indexed_challenges<'a>(
        &self,
        replies: &[&'a [Cohort<'a>]],
        limits: &WireLimits,
        prepared: Option<&[CohortDigests]>,
    ) -> Result<(Batch<'a>, Vec<BoundCohort<'a>>), OboroError> {
        let a = self.anchor;
        let (mut transcript, mut bound) =
            self.absorb(Protocol::Indexed(prepared), replies, limits)?;
        let count = bound
            .iter()
            .map(|b| b.cohort.activations.len())
            .sum::<usize>();
        let (rounds, degree) = a.indexed_parameters(count, limits)?;
        require_composed_recursive_budget::<F>(&a.levels, degree)?;
        let (lo, hi) = row_challenges(a, &mut transcript)?;
        let alpha = F::outer_product(&hi, &lo);
        draw_positions(&mut transcript, &mut bound)?;
        let mut gamma = [F::ONE; MAX_GROUPS];
        for g in &mut gamma[1..] {
            *g = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"group-start")?;
        }

        Ok((
            Batch {
                transcript,
                alpha,
                gamma,
                schedules: Vec::new(),
                positions: Vec::new(),
                middle: F::ZERO,
                rounds: rounds as usize,
            },
            bound,
        ))
    }

    fn indexed_batch<'a, D: Default + Send>(
        &self,
        replies: &[&'a [Cohort<'a>]],
        limits: &WireLimits,
        prepared: Option<&[CohortDigests]>,
        visit: impl Fn(&mut D, usize, F, DiagonalGroups, &[usize], &[[u32; 16]]) -> Result<(), OboroError>
            + Sync,
    ) -> Result<(Batch<'a>, TileOutputs, Vec<D>), OboroError> {
        let a = self.anchor;
        let (mut batch, bound) = self.indexed_challenges(replies, limits, prepared)?;
        let limbs: Vec<_> = batch
            .alpha
            .iter()
            .map(|v| v.to_m31_limbs().map(M31::value))
            .collect();
        // Challenges are global. A cohort may contain several positions.
        let mut start = 0;
        let work: Vec<_> = bound
            .into_iter()
            .map(|b| {
                let at = start;
                start += b.positions.len();
                (at, b)
            })
            .collect();
        batch.positions.reserve_exact(start);
        let parts = joint::ordered_chunks(&work, cohort_workers(work.len()), |chunk| {
            let mut local = D::default();
            let mut schedules = Schedules::default();
            let mut middle = F::ZERO;
            let mut positions = Vec::new();
            let mut outputs = Vec::with_capacity(chunk.len());
            let cap = cap(limits);
            let digests = frame_digests(chunk, |(_, b)| b.cohort.frame);
            for ((base, b), digest) in chunk.iter().zip(digests) {
                if digest != b.digest {
                    return Err(invalid("indexed claims changed after absorption"));
                }
                let mut r = open_frame(b.cohort.frame, CLAIMS, VERSION, cap)?;
                let mut remaining = cap - HEADER_BYTES;
                let mut words = Vec::with_capacity(b.positions.len());
                for (i, (input, &lambda)) in
                    b.cohort.activations.iter().zip(&b.positions).enumerate()
                {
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
                            // One nonempty group per rank and at most MAX_ROWS live rows.
                            let rank = ids.len() as u16;
                            ids.push(schedules.intern(s)?);
                            for &o in members {
                                ranks[o] = rank;
                            }
                            let weights = members.iter().map(|&o| &limbs[o]);
                            let width = s.mask().count_ones() as usize;
                            let (values, _) = joint::fold_rows_with_max(weights, sums, width);
                            for (range, value) in s.ranges().zip(values) {
                                weighted[range.start] += value;
                            }
                            visit(&mut local, base + i, lambda, s, members, &limbs)
                        },
                    )?);
                    middle += lambda * F::dot(&batch.gamma, &weighted);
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

            Ok((local, middle, schedules.entries, positions, outputs))
        })?;

        // Remap only the small directory of schedule IDs. Ranks stay local
        // to each position and never expand into a schedule per output.
        let mut schedules = Schedules::default();
        let mut outputs = Vec::with_capacity(work.len());
        let mut partials = Vec::with_capacity(parts.len());
        for (local, value, entries, mut chunk, words) in parts {
            batch.middle += value;
            outputs.extend(words);
            partials.push(local);
            let remap = entries
                .into_iter()
                .map(|s| schedules.intern(s))
                .collect::<Result<Vec<_>, _>>()?;
            for p in &mut chunk {
                for id in &mut p.ids {
                    *id = remap[*id as usize];
                }
            }
            batch.positions.append(&mut chunk);
        }
        let mut outputs = outputs.into_iter();
        let words = replies
            .iter()
            .map(|r| outputs.by_ref().take(r.len()).collect())
            .collect();
        batch.schedules = schedules.entries;
        Ok((batch, words, partials))
    }

    // The second pass already derived these grids and SHA-512 row hashes
    // from the exact graph inputs. Never accept prehashed claims from the caller.
    fn replay_digests(
        &self,
        replies: &[&[Cohort<'_>]],
        shared: &SharedCohortActivations,
        limits: &WireLimits,
    ) -> Result<Vec<CohortDigests>, OboroError> {
        let n = shared.activations().len();
        if n != replies.iter().map(|r| r.len()).sum::<usize>() {
            return Err(invalid("wrong indexed reply group count"));
        }
        let anchor = sha512(&self.anchor.canonical_payload());
        let all: Vec<_> = replies.iter().flat_map(|r| r.iter()).enumerate().collect();
        let parts = joint::ordered_chunks(&all, cohort_workers(n), |chunk| {
            let mut contexts = Vec::with_capacity(chunk.len());
            for &(i, c) in chunk {
                self.check_location(&c.context)?;
                check_cohort(c.activations, self.anchor.k, limits)?;
                open_frame(c.frame, CLAIMS, VERSION, cap(limits))?;
                let hashes = shared.hashes(i, c.activations)?;
                let grids = &shared.grids()[i];
                if grids.iter().any(|g| g.len() > MAX_PLANES) {
                    return Err(invalid("unsupported activation width"));
                }
                contexts.push(
                    self.anchor
                        .joint_context_with_digests(&c.context, &anchor, hashes, grids),
                );
            }
            Ok(contexts
                .into_iter()
                .zip(frame_digests(chunk, |(_, c)| c.frame)))
        })?;
        Ok(parts.into_iter().flatten().collect())
    }

    /// Check the entire public batch, including the original row assignment,
    /// against a single registered source. Return words only after the PCS.
    pub fn verify_indexed_opening(
        &self,
        replies: &[&[Cohort<'_>]],
        opening: &[u8],
        limits: &WireLimits,
    ) -> Result<TileOutputs, OboroError> {
        self.verify_indexed_replay(replies, opening, limits, None)
    }

    pub(crate) fn verify_indexed_replay(
        &self,
        replies: &[&[Cohort<'_>]],
        opening: &[u8],
        limits: &WireLimits,
        shared: Option<&SharedCohortActivations>,
    ) -> Result<TileOutputs, OboroError> {
        let cap = cap(limits);
        let limits = opening_limits(limits)?;
        let mut r = open_frame(opening, OPENING, VERSION, cap)?;
        // Reject proofs below the fixed minimum before expanding claims.
        self.anchor.validate_portable_compact(&WireLimits {
            max_obp_bytes: r.remaining().saturating_sub((COEFFICIENTS + 1) * EXT_BYTES),
            ..limits
        })?;
        let digests = shared
            .map(|s| self.replay_digests(replies, s, &limits))
            .transpose()?;
        let (mut batch, outputs, _) = self.indexed_batch(
            replies,
            &limits,
            digests.as_deref(),
            |_: &mut (), _, _, _, _, _| Ok(()),
        )?;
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
        } = batch.finish(a, check, terminal, cpu_input)?;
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
        fold: impl FnOnce(usize, &[Activation<'_>], &[F]) -> Result<Vec<F>, OboroError>,
    ) -> Result<Prepared, OboroError> {
        self.transcript
            .absorb_bytes(b"indexed-terminal", &terminal.to_le_bytes())?;
        let (row, position) = check.point.split_at(a.row_bits()? as usize);
        let mut weights = row_equality(row);
        for (w, &v) in weights.iter_mut().zip(&self.alpha) {
            *w *= v;
        }
        let weights = &weights[..a.rows];
        let live = weights.iter().copied().fold(F::ZERO, |s, w| s + w);
        let mut factor = F::ZERO;
        let mut inputs = Vec::with_capacity(self.positions.len());
        for (p, coeff) in self.positions.iter().zip(row_equality(position)) {
            factor += coeff * p.lambda * p.mask_dot(weights, live, &check.multipliers);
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
        let input = fold(a.k, &inputs, &p)?;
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
    for (n, k) in [
        (1usize, 1usize),
        (17, 3),
        (255, 16),
        (MAX_ROWS, 1),
        (MAX_ROWS, MAX_ROWS),
    ] {
        let p = Position {
            input: &[0x3f80],
            grid: Bf16DigitGrid::from_words(&[0x3f80]).unwrap(),
            lambda: F::ONE,
            ranks: (0..n).map(|i| (i % k) as u16).collect(),
            ids: (0..k).map(|i| (MAX_ROWS - 1 - i) as u16).collect(),
        };
        let mut weights: Vec<_> = (0..n.next_power_of_two()).map(|i| element(i + 3)).collect();
        if n == MAX_ROWS && k == 1 {
            weights.fill(F::from_m31_limbs([M31::from_i64(-1); 16]));
        } else if n > k {
            weights[k] = F::ZERO - weights[0];
        }
        let dense: Vec<_> = p
            .ranks
            .iter()
            .map(|&r| masks[p.ids[r as usize] as usize])
            .collect();
        let live = weights[..n].iter().copied().fold(F::ZERO, |s, w| s + w);
        assert_eq!(
            p.mask_dot(&weights[..n], live, &masks),
            F::dot(&weights[..n], &dense)
        );
    }
}

#[test]
fn shared_indexed_contexts_keep_location_order_and_signed_zero() {
    let a = Bf16ProjectionAnchor {
        root: [1; 64],
        raw_sha512: [2; 64],
        weight_grid: Bf16DigitGrid::from_words(&[0x3f80]).unwrap(),
        rows: 1,
        k: 2,
        low_output_bits: 0,
        levels: vec![],
        source_ids: vec![],
    };
    let mut tile = RegisteredTile {
        anchor: &a,
        registry: [3; 64],
        pin: [4; 64],
        slot: 1,
        offset: 2,
        norms: vec![],
    };
    let owner = SharedCohortActivations::new(
        [0, 0x8000, 0x3e00, 0x3f80, 0xbf80]
            .map(|w| vec![vec![w, 0x3f80]; 4])
            .into(),
    )
    .unwrap();
    let ctx = PublicProjectionContext {
        registry_sha512: tile.registry,
        request_sha512: [5; 64],
        source_slot: 1,
        output_row_offset: 2,
    };
    let frame = b"OBIC\x01\0\0\0\x01\0\0\0\0\0\0\0x";
    let mut cs: Vec<_> = owner
        .activations()
        .iter()
        .map(|xs| Cohort {
            context: ctx,
            activations: xs,
            frame,
        })
        .collect();
    let limits = WireLimits::default();
    let run = |t: &RegisteredTile<'_>, cohorts: &[Cohort<'_>]| {
        t.replay_digests(&[&cohorts[..2], &cohorts[2..]], &owner, &limits)
    };
    let first = run(&tile, &cs).unwrap();
    assert_ne!(first[0].0, first[1].0);
    for (i, c) in cs.iter().enumerate() {
        let fresh = a.joint_context(&ctx, c.activations, &owner.grids()[i]);
        assert_eq!(first[i], (fresh, sha512(frame)));
    }
    cs.swap(0, 1);
    assert!(run(&tile, &cs).is_err());
    cs.swap(0, 1);
    assert!(run(&tile, &cs[..4]).is_err());
    tile.offset += 1;
    assert!(run(&tile, &cs).is_err());
    for c in &mut cs {
        c.context.output_row_offset += 1;
    }
    let next = run(&tile, &cs).unwrap();
    assert!(first
        .iter()
        .zip(next)
        .all(|(a, b)| a.0 != b.0 && a.1 == b.1));
    let wide = SharedCohortActivations::new(vec![vec![vec![1, 0x3f80]]]).unwrap();
    let over = [Cohort {
        context: cs[0].context,
        activations: &wide.activations()[0],
        frame,
    }];
    assert!(tile.replay_digests(&[&over], &wide, &limits).is_err());
    cs[4].frame = &frame[..16];
    assert!(run(&tile, &cs).is_err());
}
