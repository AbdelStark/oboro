//! RFC 0022. A public projection tile with one grouped frame per cohort
//! and one opening per lockstep batch. No session receipt accepts these bytes.

use super::*;
use oboro_ir::native_fp::input_slices::{DiagonalGroups, GroupedDiagonals};
use std::collections::BTreeMap;

pub(super) const CLAIMS: [u8; 4] = *b"OBDC";
const OPENING: [u8; 4] = *b"OBDO";

/// One folded vector per schedule. A verifier fills the start entries
/// from the claims. A prover with retained products fills the others.
struct Bucket<'a> {
    terms: Vec<F>,
    positions: Vec<(F, &'a [u16], Bf16DigitGrid)>,
}

type Buckets<'a> = BTreeMap<DiagonalGroups, Bucket<'a>>;

struct GroupedFold<'a> {
    transcript: Transcript512,
    lo: Vec<F>,
    hi: Vec<F>,
    buckets: Buckets<'a>,
}

/// Temporary prover data for one cohort. The entries contain only
/// the public integer products missing from the transmitted groups.
/// Charged separately from the frame, never serialized or trusted.
#[cfg(feature = "proving")]
pub struct RetainedDiagonals {
    digest: [u8; 64],
    positions: Vec<(DiagonalGroups, Vec<i32>)>,
}

#[cfg(feature = "proving")]
impl RetainedDiagonals {
    /// Coefficient storage in bytes, excluding vector and schedule metadata.
    pub fn coefficient_bytes(&self) -> usize {
        self.positions
            .iter()
            .map(|(_, cells)| cells.len() * 4)
            .sum()
    }
}

fn free(s: DiagonalGroups) -> impl Iterator<Item = usize> {
    (0..s.width()).filter(move |j| s.mask() & (1 << j) == 0)
}

impl RegisteredTile<'_> {
    /// Compress complete public diagonal products for one cohort.
    /// The caller must still check the opening against the registered tile.
    #[cfg(feature = "proving")]
    pub fn grouped_claims(
        &self,
        activations: &[Vec<u16>],
        diagonals: &[Vec<i32>],
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        self.encode_grouped(activations, diagonals, limits, |_, _| {})
    }

    /// Issue the same OBDC bytes, saving the free coordinates until
    /// every frame is bound. Call once per cohort in wire order.
    #[cfg(feature = "proving")]
    pub fn retain_grouped_claims(
        &self,
        activations: &[Vec<u16>],
        diagonals: &[impl AsRef<[i32]>],
        limits: &WireLimits,
    ) -> Result<(Vec<u8>, RetainedDiagonals), OboroError> {
        let mut positions = Vec::new();
        let frame = self.encode_grouped(activations, diagonals, limits, |s, full| {
            let indices: Vec<_> = free(s).collect();
            let mut cells = Vec::with_capacity(indices.len() * self.anchor.rows);
            for row in full.chunks_exact(s.width()) {
                cells.extend(indices.iter().map(|&j| row[j]));
            }
            positions.push((s, cells));
        })?;
        let digest = sha512(&frame);
        Ok((frame, RetainedDiagonals { digest, positions }))
    }

    #[cfg(feature = "proving")]
    fn encode_grouped(
        &self,
        activations: &[Vec<u16>],
        diagonals: &[impl AsRef<[i32]>],
        limits: &WireLimits,
        mut retain: impl FnMut(DiagonalGroups, &[i32]),
    ) -> Result<Vec<u8>, OboroError> {
        let a = self.anchor;
        check_cohort(activations, a.k, limits)?;
        if activations.len() != diagonals.len() {
            return Err(invalid("wrong grouped diagonal count"));
        }
        let cap = cap(limits);
        let mut out = wire::begin_frame(CLAIMS, VERSION, 0, cap)?;
        let mut remaining = cap - HEADER_BYTES;
        for (x, full) in activations.iter().zip(diagonals) {
            let full = full.as_ref();
            let plan = GroupedDiagonals::new(a.weight_grid, &self.norms, x)?;
            let (schedule, sums) = plan.group(a.rows, full)?;
            charge_position(&mut remaining, 0, sums.len())?;
            check_size(out.len() + 2, cap)?;
            out.extend(schedule.mask().to_le_bytes());
            // The hybrid OBPC encoder stops on equality with its budget.
            if !packed::write(
                &mut out,
                &sums,
                schedule.mask().count_ones() as usize,
                cap + 1,
            ) {
                return Err(invalid("encoded grouped frame exceeds limit"));
            }
            retain(schedule, full);
        }
        let size = (out.len() - HEADER_BYTES) as u64;
        out[8..16].copy_from_slice(&size.to_le_bytes());
        Ok(out)
    }

    fn begin_grouped<'a>(
        &self,
        replies: &[&'a [Cohort<'a>]],
        limits: &WireLimits,
    ) -> Result<(GroupedFold<'a>, Vec<BoundCohort<'a>>), OboroError> {
        let a = self.anchor;
        // Row coordinates plus one position coefficient, then one
        // schedule coefficient and at most fourteen powers of z.
        require_composed_recursive_budget::<F>(&a.levels, a.row_bits()? + 16)?;
        let (mut transcript, mut bound) = self.absorb(Protocol::Grouped, replies, limits)?;
        let (lo, hi) = row_challenges(a, &mut transcript)?;
        draw_positions(&mut transcript, &mut bound)?;
        Ok((
            GroupedFold {
                transcript,
                lo,
                hi,
                buckets: BTreeMap::new(),
            },
            bound,
        ))
    }

    fn fold_grouped<'a>(
        &self,
        replies: &[&'a [Cohort<'a>]],
        limits: &WireLimits,
    ) -> Result<(GroupedFold<'a>, TileOutputs), OboroError> {
        let a = self.anchor;
        let (mut fold, bound) = self.begin_grouped(replies, limits)?;
        let alpha = fold.alpha(a.rows);
        let parts = joint::ordered_chunks(&bound, cohort_workers(bound.len()), |chunk| {
            let mut buckets = Buckets::new();
            let mut sums = Vec::new();
            let mut outputs = Vec::with_capacity(chunk.len());
            let cap = cap(limits);
            let digests = frame_digests(chunk, |b| b.cohort.frame);
            for (item, digest) in chunk.iter().zip(digests) {
                let c = item.cohort;
                if item.digest != digest {
                    return Err(invalid("grouped claims changed after absorption"));
                }
                let mut r = open_frame(c.frame, CLAIMS, VERSION, cap)?;
                let mut remaining = cap - HEADER_BYTES;
                let mut words = Vec::with_capacity(c.activations.len());
                for (x, &lambda) in c.activations.iter().zip(&item.positions) {
                    let plan = GroupedDiagonals::new(a.weight_grid, &self.norms, x)?;
                    let schedule = plan.schedule(r.read_u16()?)?;
                    let n = schedule.mask().count_ones() as usize;
                    charge_position(&mut remaining, 0, a.rows * n)?;
                    check_size(n * a.rows.div_ceil(packed::BLOCK_ROWS), r.remaining())?;
                    packed::read_into(&mut r, a.rows, n, &mut sums)?;
                    words.push(plan.unverified_outputs(a.rows, schedule, &sums)?);
                    let bucket =
                        Bucket::record(&mut buckets, schedule, lambda, x, a.weight_grid.len())?;
                    let (folded, _) = joint::fold_rows_with_max(&alpha, &sums, n);
                    for (range, y) in schedule.ranges().zip(folded) {
                        bucket.terms[range.start] += lambda * y;
                    }
                }
                if r.remaining() != 0 {
                    return Err(invalid("trailing grouped claims"));
                }
                outputs.push(words);
            }
            Ok((buckets, outputs))
        })?;
        let mut outputs = Vec::with_capacity(bound.len());
        for (buckets, rows) in parts {
            fold.merge(buckets);
            outputs.extend(rows);
        }
        let mut outputs = outputs.into_iter();
        let words = replies
            .iter()
            .map(|reply| outputs.by_ref().take(reply.len()).collect())
            .collect();
        Ok((fold, words))
    }

    /// Verify a grouped public tile for caller-authorized activations and
    /// contexts. No outputs are returned before the compact opening passes.
    pub fn verify_grouped_opening(
        &self,
        replies: &[&[Cohort<'_>]],
        opening: &[u8],
        limits: &WireLimits,
    ) -> Result<TileOutputs, OboroError> {
        let cap = cap(limits);
        let mut r = open_frame(opening, OPENING, VERSION, cap)?;
        let a = self.anchor;
        a.validate_portable_compact(&WireLimits {
            max_obp_bytes: r.remaining(),
            ..*limits
        })?;
        let (fold, outputs) = self.fold_grouped(replies, limits)?;
        let encoded = r.read_exact(fold.count() * EXT_BYTES)?;
        let body = r.remaining_bytes();
        let (wire, restored) = wire::compact_budgets(limits, cap, opening, body);
        let layout = a.validate_portable_compact(&wire)?;
        let message = encoded
            .chunks_exact(EXT_BYTES)
            .map(|bytes| {
                F::from_le_bytes(bytes.try_into().expect("Ext16 byte length"))
                    .ok_or_else(|| invalid("noncanonical grouped auxiliary"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let Prepared {
            mut transcript,
            rows,
            columns,
            value,
        } = fold.reduce(a, &message)?;
        a.claim(&rows, &columns, value).verify_encoded_compact(
            &mut transcript,
            body,
            Some(layout),
            &restored,
        )?;
        Ok(outputs)
    }

    /// Prove a lockstep public batch from the registered source and fresh
    /// successor salts. The full diagonal products can be discarded after
    /// producing each cohort's claims.
    #[cfg(feature = "proving")]
    pub fn prove_grouped_opening(
        &self,
        replies: &[&[Cohort<'_>]],
        backend: &dyn GpuKernelBackend,
        source: TileSource<'_>,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        let a = self.anchor;
        a.validate_portable_compact(limits)?;
        let (fold, _) = self.fold_grouped(replies, limits)?;
        source.open(
            a,
            backend,
            successor_salts,
            limits,
            (OPENING, fold.count()),
            |packed| {
                let message = fold.message(a, packed, backend)?;
                Ok((fold.reduce(a, &message)?, message))
            },
        )
    }

    /// Use retained coordinates instead of a separate projection of
    /// every registered weight plane. Consume one record per cohort
    /// across all replies and release the records before opening the source.
    #[cfg(feature = "proving")]
    pub fn prove_retained_grouped_opening(
        &self,
        replies: &[&[Cohort<'_>]],
        retained: Vec<RetainedDiagonals>,
        backend: &dyn GpuKernelBackend,
        source: TileSource<'_>,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        let a = self.anchor;
        a.validate_portable_compact(limits)?;
        let (mut fold, bound) = self.begin_grouped(replies, limits)?;
        if retained.len() != bound.len() {
            return Err(invalid("incorrect retained cohort count"));
        }
        let alpha = fold.alpha(a.rows);
        let work: Vec<_> = bound.into_iter().zip(retained).collect();
        let parts = joint::ordered_chunks(&work, cohort_workers(work.len()), |chunk| {
            let mut buckets = Buckets::new();
            for (c, cache) in chunk {
                let mut remaining = cap(limits) - HEADER_BYTES;
                if cache.digest != c.digest || cache.positions.len() != c.positions.len() {
                    return Err(invalid("retained diagonals belong to a different cohort"));
                }
                for ((x, &lambda), &(s, ref cells)) in c
                    .cohort
                    .activations
                    .iter()
                    .zip(&c.positions)
                    .zip(&cache.positions)
                {
                    let groups = s.mask().count_ones() as usize;
                    charge_position(&mut remaining, 0, a.rows * groups)?;
                    let bucket = Bucket::record(&mut buckets, s, lambda, x, a.weight_grid.len())?;
                    let width = s.width() - groups;
                    if cells.len() != a.rows * width {
                        return Err(invalid("wrong retained row count"));
                    }
                    if width != 0 {
                        let (values, _) = joint::fold_rows_with_max(&alpha, cells, width);
                        for (j, u) in free(s).zip(values) {
                            bucket.terms[j] += lambda * u;
                        }
                    }
                }
            }
            Ok(buckets)
        })?;
        drop(work);
        for buckets in parts {
            fold.merge(buckets);
        }
        let count = fold.count();
        source.open(
            a,
            backend,
            successor_salts,
            limits,
            (OPENING, count),
            |_| {
                let mut message = Vec::with_capacity(count);
                for (&s, bucket) in &fold.buckets {
                    message.extend(free(s).map(|j| bucket.terms[j]));
                }
                // Only the verifier computes its scalar from reported groups.
                // Prepared::open_selected obtains it from the actual source.
                Ok((fold.reduce(a, &message)?, message))
            },
        )
    }
}

impl<'a> Bucket<'a> {
    fn record<'b>(
        buckets: &'b mut Buckets<'a>,
        schedule: DiagonalGroups,
        lambda: F,
        x: &'a [u16],
        weight_width: usize,
    ) -> Result<&'b mut Bucket<'a>, OboroError> {
        let grid = Bf16DigitGrid::from_words(x)?;
        if schedule.width() != weight_width + grid.len() - 1 {
            return Err(invalid("wrong grouped diagonal width"));
        }
        let bucket = buckets.entry(schedule).or_insert_with(|| Bucket {
            terms: vec![F::ZERO; schedule.width()],
            positions: Vec::new(),
        });
        bucket.positions.push((lambda, x, grid));
        Ok(bucket)
    }
}

impl<'a> GroupedFold<'a> {
    fn alpha(&self, rows: usize) -> Vec<[u32; 16]> {
        F::outer_product(&self.hi, &self.lo)
            .into_iter()
            .take(rows)
            .map(|w| w.to_m31_limbs().map(M31::value))
            .collect()
    }

    // Position coefficients are already global. Join same-schedule sums
    // and append their activation references in the original chunk order.
    fn merge(&mut self, chunk: Buckets<'a>) {
        if self.buckets.is_empty() {
            self.buckets = chunk;
            return;
        }
        for (schedule, part) in chunk {
            if let Some(bucket) = self.buckets.get_mut(&schedule) {
                for (sum, term) in bucket.terms.iter_mut().zip(part.terms) {
                    *sum += term;
                }
                bucket.positions.extend(part.positions);
            } else {
                self.buckets.insert(schedule, part);
            }
        }
    }

    fn count(&self) -> usize {
        self.buckets
            .keys()
            .map(|s| s.width() - s.mask().count_ones() as usize)
            .sum()
    }

    fn reduce(mut self, a: &Bf16ProjectionAnchor, message: &[F]) -> Result<Prepared, OboroError> {
        if message.len() != self.count() {
            return Err(invalid("incorrect grouped auxiliary count"));
        }
        let encoded: Vec<_> = message.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.transcript
            .absorb_bytes(b"grouped-auxiliaries", &encoded)?;
        let mut aux = message.iter();
        let mut positions = Vec::new();
        let mut terms = [F::ZERO; MAX_GROUPS];
        for (index, (schedule, mut bucket)) in self.buckets.into_iter().enumerate() {
            // Recover each constrained coordinate by subtracting the
            // higher powers in that group from its reported sum.
            for j in free(schedule) {
                bucket.terms[j] = *aux.next().expect("derived auxiliary count");
            }
            for range in schedule.ranges() {
                let mut correction = F::ZERO;
                for &u in bucket.terms[range.start + 1..range.end].iter().rev() {
                    correction = (correction + u).scale_m31(M31::from_i64(128));
                }
                bucket.terms[range.start] -= correction;
            }
            let mu = if index == 0 {
                F::ONE
            } else {
                self.transcript
                    .squeeze_ext(ChallengePhase::Sumcheck, b"schedule")?
            };
            for (dst, u) in terms.iter_mut().zip(bucket.terms) {
                *dst += mu * u;
            }
            positions.extend(
                bucket
                    .positions
                    .into_iter()
                    .map(|(lambda, x, g)| (lambda * mu, x, g)),
            );
        }
        let z = self
            .transcript
            .squeeze_ext(ChallengePhase::Sumcheck, b"joint-digit-point")?;
        let p = powers(z, MAX_GROUPS);
        let mut rows = F::outer_product(&p[..a.weight_grid.len()], &self.hi);
        rows.resize(rows.len().next_power_of_two(), F::ZERO);
        let mut input = vec![[0i64; 16]; a.k];
        joint::fold_activations_tiled(&mut input, &positions, &p)?;
        let mut input: Vec<_> = input
            .into_iter()
            .map(|v| F::from_m31_limbs(v.map(M31::from_i64)))
            .collect();
        input.resize(a.k.next_power_of_two(), F::ZERO);
        Ok(Prepared {
            transcript: self.transcript,
            rows,
            columns: F::outer_product(&self.lo, &input),
            value: F::dot(&p, &terms),
        })
    }

    // Project the registered matrix only once. Build the activation
    // planes for one schedule at a time (at most 8 * 16384 accumulators).
    #[cfg(feature = "proving")]
    fn message(
        &self,
        a: &Bf16ProjectionAnchor,
        packed: &[i8],
        backend: &dyn GpuKernelBackend,
    ) -> Result<Vec<F>, OboroError> {
        let d = a.weight_grid.len();
        let count = self.count();
        let mut message = Vec::with_capacity(count);
        if count == 0 {
            return Ok(message);
        }
        let weights = project_planes(&self.lo, &self.hi, d, a.k, packed, backend)?;
        for (&s, bucket) in &self.buckets {
            if s.mask().count_ones() as usize == s.width() {
                continue;
            }
            let dx = s.width() + 1 - d;
            let mut planes = vec![[0i64; 16]; a.k * dx];
            for &(lambda, x, g) in &bucket.positions {
                let limbs = lambda.to_m31_limbs().map(|v| i64::from(v.value()));
                for (k, &word) in x.iter().enumerate() {
                    for (j, digit) in g.nonzero_digits(word)? {
                        // Each accumulation has at most 5120 terms
                        // of magnitude below 2^38.
                        for (dst, v) in planes[j * a.k + k].iter_mut().zip(limbs) {
                            *dst += v * i64::from(digit);
                        }
                    }
                }
            }
            let inputs: Vec<_> = planes
                .into_iter()
                .map(|v| F::from_m31_limbs(v.map(M31::from_i64)))
                .collect();
            for j in free(s) {
                let mut sum = F::ZERO;
                for (i, w) in weights
                    .iter()
                    .enumerate()
                    .take(j + 1)
                    .skip((j + 1).saturating_sub(dx))
                {
                    let off = (j - i) * a.k;
                    sum += F::dot(w, &inputs[off..off + a.k]);
                }
                message.push(sum);
            }
        }
        Ok(message)
    }
}
