//! One authenticated compact opening per source. Slices use a plane
//! sumcheck. Grouped diagonals send the free coordinates instead.
//! A batch is an ordered slice of replies, each an ordered slice of cohorts.
use super::*;

mod grouped;
mod indexed;
#[cfg(feature = "proving")]
pub use grouped::RetainedDiagonals;
pub(crate) use indexed::IndexedReader;
#[cfg(feature = "proving")]
pub use indexed::{IndexedActivationCache, RetainedIndexed};

const OPENING: [u8; 4] = *b"OBXO";
const EXT_BYTES: usize = 64;
const MAX_GROUPS: usize = 2 * MAX_PLANES - 1;

/// Caller-authorized context and inputs for one public cohort.
/// Request digests must cover the reply and group position.
pub struct Cohort<'a> {
    pub context: PublicProjectionContext,
    pub activations: &'a [Vec<u16>],
    pub frame: &'a [u8],
}

impl<'a> Cohort<'a> {
    /// Preserve the authenticated group counts, including shorter replies.
    pub fn split_replies(
        cohorts: &'a [Self],
        groups: &[usize],
    ) -> Result<Vec<&'a [Self]>, OboroError> {
        if !(1..=MAX_SESSION_REPLIES).contains(&groups.len()) {
            return Err(invalid("wrong indexed reply count"));
        }
        let mut remaining = cohorts;
        let mut replies = Vec::with_capacity(groups.len());
        for &n in groups {
            if !(1..=MAX_REPLY_COHORTS).contains(&n) {
                return Err(invalid("wrong indexed group count"));
            }
            let (reply, rest) = remaining
                .split_at_checked(n)
                .ok_or_else(|| invalid("missing indexed reply groups"))?;
            replies.push(reply);
            remaining = rest;
        }
        if !remaining.is_empty() {
            return Err(invalid("extra indexed reply groups"));
        }
        Ok(replies)
    }
}

/// BF16 outputs in reply, cohort, position, row order.
pub type TileOutputs = Vec<Vec<Vec<Vec<u16>>>>;

type CohortDigests = ([u8; 64], [u8; 64]);

enum Protocol<'h> {
    Slices,
    Grouped,
    Indexed(Option<&'h [CohortDigests]>),
}

struct BoundCohort<'a> {
    cohort: &'a Cohort<'a>,
    digest: [u8; 64],
    positions: Vec<F>,
}

// Each frame keeps its own SHA-512 padding and length. Only the
// compression of shared full blocks runs in parallel.
fn frame_digests<T>(items: &[T], frame: impl Fn(&T) -> &[u8]) -> Vec<[u8; 64]> {
    let mut out = Vec::with_capacity(items.len());
    let mut groups = items.chunks_exact(4);
    for group in &mut groups {
        out.extend(oboro_core::sha512::sha512_four_with::<
            crate::PublicWordCompressor,
        >(std::array::from_fn(|i| frame(&group[i]))));
    }
    out.extend(groups.remainder().iter().map(|c| sha512(frame(c))));
    out
}

#[test]
fn frame_digests_keep_lengths_padding_and_short_tails() {
    let inputs = [
        111, 112, 127, 128, 239, 240, 255, 256, 257, 511, 4096, 4097, 16, 0, 1,
    ]
    .map(|n| (0..n).map(|i| (n + i) as u8).collect::<Vec<_>>());
    for n in 0..=inputs.len() {
        let frames = &inputs[..n];
        assert_eq!(
            frame_digests(frames, Vec::as_slice),
            frames.iter().map(|f| sha512(f)).collect::<Vec<_>>()
        );
    }
}

fn cohort_workers(count: usize) -> usize {
    if cfg!(feature = "parallel-reply") && count > 1 {
        std::thread::available_parallelism().map_or(1, |n| n.get().min(4))
    } else {
        1
    }
}

struct PartialFold {
    value: F,
    accumulators: Vec<[i64; 16]>,
    rows: Vec<Vec<Vec<u16>>>,
}

struct Fold {
    transcript: Transcript512,
    lo: Vec<F>,
    hi: Vec<F>,
    inputs: Vec<Vec<F>>,
    value: F,
}

fn opening_limits(limits: &WireLimits) -> Result<WireLimits, OboroError> {
    // Reserve one separate single-round sumcheck before admitting
    // any recursive blocks. Each nested block has its own round cap.
    if limits.max_sumcheck_rounds == 0 || limits.max_sumcheck_blocks == 0 {
        return Err(invalid("plane sumcheck exceeds limits"));
    }
    Ok(WireLimits {
        max_sumcheck_blocks: limits.max_sumcheck_blocks - 1,
        ..*limits
    })
}

// At most 5 × 32 × 32 × 15 products per component, each strictly
// below 2^46 in magnitude. Reduction at the end is exact in i64.
const _: () =
    assert!((MAX_SESSION_REPLIES * MAX_REPLY_COHORTS * MAX_POSITIONS * MAX_GROUPS) < 1 << 17);

fn accumulate(inputs: &mut [[i64; 16]], factors: &[i16], weight: F) {
    debug_assert_eq!(inputs.len(), factors.len());
    let limbs = weight.to_m31_limbs().map(|x| i64::from(x.value()));
    for (dst, &digit) in inputs.iter_mut().zip(factors) {
        if digit != 0 {
            for (s, &limb) in dst.iter_mut().zip(&limbs) {
                *s += limb * i64::from(digit);
            }
        }
    }
}

fn row_challenges(
    a: &Bf16ProjectionAnchor,
    transcript: &mut Transcript512,
) -> Result<(Vec<F>, Vec<F>), OboroError> {
    // Every public frame and input is bound before the first squeeze.
    let lo = equality(transcript, a.low_output_bits, b"low-output-coordinate")?;
    let hi = equality(
        transcript,
        a.row_bits()? - a.low_output_bits,
        b"high-output-coordinate",
    )?;
    Ok((lo, hi))
}

fn draw_positions(
    transcript: &mut Transcript512,
    bound: &mut [BoundCohort<'_>],
) -> Result<(), OboroError> {
    // Only global position zero has coefficient one. Keep the
    // linear transcript on this thread, including across replies.
    let mut first = true;
    for item in bound {
        for _ in item.cohort.activations {
            item.positions.push(if first {
                first = false;
                F::ONE
            } else {
                transcript.squeeze_ext(ChallengePhase::Sumcheck, b"position")?
            });
        }
    }
    Ok(())
}

impl RegisteredTile<'_> {
    fn check_location(&self, ctx: &PublicProjectionContext) -> Result<(), OboroError> {
        if (ctx.registry_sha512, ctx.source_slot, ctx.output_row_offset) != self.location() {
            return Err(invalid("wrong slice projection context"));
        }
        Ok(())
    }

    fn absorb<'a>(
        &self,
        protocol: Protocol<'_>,
        replies: &[&'a [Cohort<'a>]],
        limits: &WireLimits,
    ) -> Result<(Transcript512, Vec<BoundCohort<'a>>), OboroError> {
        if !(1..=MAX_SESSION_REPLIES.min(usize::from(limits.max_batch_size)))
            .contains(&replies.len())
            || replies
                .iter()
                .any(|r| !(1..=MAX_REPLY_COHORTS).contains(&r.len()))
        {
            return Err(invalid("invalid sliced reply or cohort count"));
        }
        let (mut tr, magic, ready) = match protocol {
            Protocol::Slices => (
                Transcript512::new(b"OBORO-public-bf16-slices-v1"),
                CLAIMS,
                None,
            ),
            Protocol::Grouped => (
                Transcript512::new(b"OBORO-public-bf16-grouped-diagonals-v1"),
                grouped::CLAIMS,
                None,
            ),
            Protocol::Indexed(prepared) => (
                Transcript512::new(b"OBORO-public-bf16-indexed-diagonals-v1"),
                indexed::CLAIMS,
                prepared,
            ),
        };
        if ready.is_some_and(|d| d.len() != replies.iter().map(|r| r.len()).sum::<usize>()) {
            return Err(invalid("wrong indexed digest count"));
        }
        let batch = if replies.len() > 1 {
            RegimeFlags::B_SYNC
        } else {
            0
        };
        let flags = RegimeFlags::from_bits_checked(batch)
            .ok_or_else(|| invalid("invalid slice batch flags"))?;
        tr.absorb_wire_header(
            &ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode(),
        )?;
        tr.absorb_bytes(
            b"public-arithmetic",
            &[ArithmeticProfile::NativeBf16Ziv as u8],
        )?;
        tr.absorb_phase1_root(b"registered-digit-codeword", &self.anchor.root)?;
        tr.absorb_digest(b"norm-catalog", &self.pin)?;
        tr.absorb_u64(b"session-replies", replies.len() as u64)?;
        let mut bound = Vec::new();
        for reply in replies {
            tr.absorb_u64(b"reply-cohorts", reply.len() as u64)?;
            // The workers never see the transcript. Absorb the results
            // in reply and cohort order before drawing any challenge.
            let computed;
            let digests = if let Some(saved) = ready {
                &saved[bound.len()..bound.len() + reply.len()]
            } else {
                let parts = joint::ordered_chunks(reply, cohort_workers(reply.len()), |chunk| {
                    let mut contexts = Vec::with_capacity(chunk.len());
                    for c in chunk {
                        let ctx = &c.context;
                        self.check_location(ctx)?;
                        check_cohort(c.activations, self.anchor.k, limits)?;
                        open_frame(c.frame, magic, VERSION, cap(limits))?;
                        let grids = c
                            .activations
                            .iter()
                            .map(|row| Bf16DigitGrid::from_words(row))
                            .collect::<Result<Vec<_>, _>>()?;
                        if grids.iter().any(|g| g.len() > MAX_PLANES) {
                            return Err(invalid("unsupported activation width"));
                        }
                        let context = self.anchor.joint_context(ctx, c.activations, &grids);
                        contexts.push(context);
                    }
                    Ok(contexts.into_iter().zip(frame_digests(chunk, |c| c.frame)))
                })?;
                computed = parts.into_iter().flatten().collect::<Vec<_>>();
                &computed
            };
            for (c, &(context, hash)) in reply.iter().zip(digests) {
                tr.absorb_digest(b"joint-context", &context)?;
                tr.absorb_digest(b"joint-claims", &hash)?;
                bound.push(BoundCohort {
                    cohort: c,
                    digest: hash,
                    positions: Vec::with_capacity(c.activations.len()),
                });
            }
        }
        Ok((tr, bound))
    }

    fn fold_cohorts(
        &self,
        chunk: &[BoundCohort<'_>],
        alpha: &[[u32; 16]],
        z: F,
        limits: &WireLimits,
    ) -> Result<PartialFold, OboroError> {
        let a = self.anchor;
        let mut value = F::ZERO;
        let mut accumulators = vec![[0i64; 16]; a.k * a.weight_grid.len()];
        let mut rows = Vec::with_capacity(chunk.len());
        let digests = frame_digests(chunk, |b| b.cohort.frame);
        for (item, digest) in chunk.iter().zip(digests) {
            let c = item.cohort;
            if item.digest != digest {
                return Err(invalid("sliced claims changed after absorption"));
            }
            let mut cohort = Vec::with_capacity(c.activations.len());
            self.decode(c.activations, c.frame, limits, |plan, sums, words| {
                let mut scalar = item.positions[cohort.len()];
                let groups = plan.groups().len();
                if !(1..=MAX_GROUPS).contains(&groups) {
                    return Err(invalid("slice group count exceeds the signed fold budget"));
                }
                let (v, _) = joint::fold_rows_with_max(alpha, sums, groups);
                for (group, sum) in plan.groups().zip(v) {
                    value += scalar * sum;
                    accumulate(&mut accumulators, group, scalar);
                    scalar *= z;
                }
                cohort.push(words);
                Ok(())
            })?;
            rows.push(cohort);
        }
        Ok(PartialFold {
            value,
            accumulators,
            rows,
        })
    }

    fn fold(
        &self,
        replies: &[&[Cohort<'_>]],
        limits: &WireLimits,
    ) -> Result<(Fold, TileOutputs), OboroError> {
        let (mut transcript, mut bound) = self.absorb(Protocol::Slices, replies, limits)?;
        let a = self.anchor;
        let (lo, hi) = row_challenges(a, &mut transcript)?;
        let z: F = transcript.squeeze_ext(ChallengePhase::Sumcheck, b"group")?;
        let alpha: Vec<_> = F::outer_product(&hi, &lo)
            .into_iter()
            .take(a.rows)
            .map(|w| w.to_m31_limbs().map(M31::value))
            .collect();
        draw_positions(&mut transcript, &mut bound)?;

        // Each worker needs at most 8 * 16384 * 128 B of accumulators.
        let workers = cohort_workers(bound.len());
        let mut parts = joint::ordered_chunks(&bound, workers, |chunk| {
            self.fold_cohorts(chunk, &alpha, z, limits)
        })?
        .into_iter();
        let PartialFold {
            mut value,
            mut accumulators,
            mut rows,
        } = parts.next().expect("nonempty session");
        for part in parts {
            value += part.value;
            // Each position occurs once, so the global i64 bound
            // also applies to every partial sum of disjoint chunks.
            for (dst, src) in accumulators.iter_mut().zip(part.accumulators) {
                for (limb, term) in dst.iter_mut().zip(src) {
                    *limb += term;
                }
            }
            rows.extend(part.rows);
        }
        let mut rows = rows.into_iter();
        let outputs = replies
            .iter()
            .map(|reply| rows.by_ref().take(reply.len()).collect())
            .collect();
        let inputs = accumulators
            .chunks_exact(a.k)
            .map(|row| {
                row.iter()
                    .map(|x| F::from_m31_limbs(x.map(M31::from_i64)))
                    .collect()
            })
            .collect();
        Ok((
            Fold {
                transcript,
                lo,
                hi,
                inputs,
                value,
            },
            outputs,
        ))
    }
}

// Divide only by differences of distinct small nodes. In particular
// r can itself be any one of the nodes, including zero.
fn basis(n: usize, r: F) -> Vec<F> {
    (0..n)
        .map(|i| {
            let mut num = F::ONE;
            let mut den = M31::ONE;
            for j in 0..n {
                if i != j {
                    num *= r - F::from_i64(j as i64);
                    den *= M31::from_i64(i as i64 - j as i64);
                }
            }
            num.scale_m31(den.inv().expect("distinct nodes in 0..15"))
        })
        .collect()
}

fn interpolate(planes: &[Vec<F>], coefficients: &[F]) -> Vec<F> {
    debug_assert_eq!(planes.len(), coefficients.len());
    let mut out = vec![F::ZERO; planes[0].len()];
    for (plane, &c) in planes.iter().zip(coefficients) {
        if c == F::ZERO {
            continue;
        }
        // At integer nodes all Lagrange coefficients are in M31.
        // At the transcript point the first limb alone is insufficient.
        let s = c.to_m31_limbs()[0];
        if c == F::from_m31(s) {
            for (dst, &v) in out.iter_mut().zip(plane) {
                *dst += v.scale_m31(s);
            }
        } else {
            F::add_scaled_slice(&mut out, plane, c);
        }
    }
    out
}

#[cfg(feature = "proving")]
fn project_planes(
    lo: &[F],
    hi: &[F],
    d: usize,
    k: usize,
    packed: &[i8],
    backend: &dyn GpuKernelBackend,
) -> Result<Vec<Vec<F>>, OboroError> {
    let stride = k.next_power_of_two();
    let cols = lo.len() * stride;
    let size = hi.len() * cols;
    if packed.len() != d.next_power_of_two() * size {
        return Err(invalid("incorrect packed slice source length"));
    }
    // Physical order within a plane is (high, low, k). Combining
    // both row coordinates before the GEMV returns only one padded
    // k-vector. The recursive opening still uses (plane, high)
    // rows and (low, k) columns after binding the auxiliary message.
    const _: () = assert!(MAX_ROWS.is_power_of_two() && MAX_ROWS <= oboro_cuda::MAX_SAFE_INT32_K);
    oboro_core::check_integer_span(MAX_ROWS as i128 * 128 * 255)
        .map_err(|_| invalid("slice weight limb exceeds the integer span"))?;
    let alpha = F::outer_product(hi, lo);
    let mut weights = Vec::with_capacity(d);
    for plane in packed.chunks_exact(size).take(d) {
        let mut row = checked_weight_gemv(backend, &alpha, plane, stride)?;
        row.truncate(k);
        weights.push(row);
    }
    Ok(weights)
}

impl Fold {
    fn reduce(mut self, message: &[F]) -> Result<Prepared, OboroError> {
        let d = self.inputs.len();
        if message.len() != 2 * d - 1
            || message[..d].iter().fold(F::ZERO, |s, &y| s + y) != self.value
        {
            return Err(invalid("wrong plane sumcheck extent or sum"));
        }
        let bytes: Vec<_> = message.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.transcript.absorb_bytes(b"plane-sumcheck", &bytes)?;
        let r = self
            .transcript
            .squeeze_ext(ChallengePhase::Sumcheck, b"plane-point")?;
        let coefficients = basis(d, r);
        let mut rows = F::outer_product(&coefficients, &self.hi);
        rows.resize(rows.len().next_power_of_two(), F::ZERO);
        let mut input = interpolate(&self.inputs, &coefficients);
        input.resize(input.len().next_power_of_two(), F::ZERO);
        let columns = F::outer_product(&self.lo, &input);
        let value = F::dot(&basis(message.len(), r), message);
        Ok(Prepared {
            transcript: self.transcript,
            rows,
            columns,
            value,
        })
    }

    #[cfg(feature = "proving")]
    fn message(&self, packed: &[i8], backend: &dyn GpuKernelBackend) -> Result<Vec<F>, OboroError> {
        let d = self.inputs.len();
        let k = self.inputs[0].len();
        let weights = project_planes(&self.lo, &self.hi, d, k, packed, backend)?;
        let mut message: Vec<_> = weights
            .iter()
            .zip(&self.inputs)
            .map(|(a, b)| F::dot(a, b))
            .collect();
        for j in d..2 * d - 1 {
            let l = basis(d, F::from_i64(j as i64));
            message.push(F::dot(
                &interpolate(&weights, &l),
                &interpolate(&self.inputs, &l),
            ));
        }
        Ok(message)
    }
}

impl RegisteredTile<'_> {
    /// Verify a public source tile for one or more lockstep replies.
    /// No words are released until the plane sumcheck and compact
    /// recursive opening both verify. The caller must enforce the
    /// surrounding causal graph and the application security budget.
    pub fn verify_opening(
        &self,
        replies: &[&[Cohort<'_>]],
        opening: &[u8],
        limits: &WireLimits,
    ) -> Result<TileOutputs, OboroError> {
        let cap = cap(limits);
        let limits = opening_limits(limits)?;
        let mut cur = open_frame(opening, OPENING, VERSION, cap)?;
        let count = 2 * self.anchor.weight_grid.len() - 1;
        let encoded = cur.read_exact(count * EXT_BYTES)?;
        let body = cur.remaining_bytes();
        let (wire, restored) = wire::compact_budgets(&limits, cap, opening, body);
        let layout = self.anchor.validate_portable_compact(&wire)?;
        let mut message = Vec::with_capacity(count);
        for chunk in encoded.chunks_exact(EXT_BYTES) {
            message.push(
                F::from_le_bytes(chunk.try_into().expect("Ext16 byte length"))
                    .ok_or_else(|| invalid("noncanonical plane evaluation"))?,
            );
        }
        let (fold, outputs) = self.fold(replies, &limits)?;
        let Prepared {
            mut transcript,
            rows,
            columns,
            value,
        } = fold.reduce(&message)?;
        self.anchor
            .claim(&rows, &columns, value)
            .verify_encoded_compact(&mut transcript, body, Some(layout), &restored)?;
        Ok(outputs)
    }
}

#[cfg(feature = "proving")]
/// Source for a registered projection. Both modes use the same anchored
/// matrix, padding, Merkle root and compact opening.
pub enum TileSource<'a> {
    /// Read selected columns from the original codeword.
    Materialized(&'a oboro_prover::native_projection::Bf16DigitSource),
    /// Re-encode to recover the queried columns after the root barrier.
    Streamed(&'a Bf16ResidentSource),
}

#[cfg(feature = "proving")]
impl RegisteredTile<'_> {
    /// Issue one OBXO opening with the registered packed matrix and
    /// fresh independent successor salts. The caller supplies the same
    /// public cohort frames that the receiver will consume.
    pub fn prove_opening(
        &self,
        replies: &[&[Cohort<'_>]],
        backend: &dyn GpuKernelBackend,
        source: &oboro_prover::native_projection::Bf16DigitSource,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        self.open_source(
            replies,
            backend,
            TileSource::Materialized(source),
            successor_salts,
            limits,
        )
    }

    /// As `prove_opening`, with a second encoding after the query indices are fixed.
    pub fn prove_streamed_opening(
        &self,
        replies: &[&[Cohort<'_>]],
        backend: &dyn GpuKernelBackend,
        source: &Bf16ResidentSource,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        self.open_source(
            replies,
            backend,
            TileSource::Streamed(source),
            successor_salts,
            limits,
        )
    }

    fn open_source(
        &self,
        replies: &[&[Cohort<'_>]],
        backend: &dyn GpuKernelBackend,
        source: TileSource<'_>,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
    ) -> Result<Vec<u8>, OboroError> {
        let limits = opening_limits(limits)?;
        let count = 2 * self.anchor.weight_grid.len() - 1;
        source.open(
            self.anchor,
            backend,
            successor_salts,
            &limits,
            (OPENING, count),
            |packed| {
                let (state, _) = self.fold(replies, &limits)?;
                let message = state.message(packed, backend)?;
                Ok((state.reduce(&message)?, message))
            },
        )
    }
}

#[cfg(feature = "proving")]
impl TileSource<'_> {
    fn open(
        self,
        a: &Bf16ProjectionAnchor,
        backend: &dyn GpuKernelBackend,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
        (magic, count): ([u8; 4], usize),
        prepare: impl FnOnce(&[i8]) -> Result<(Prepared, Vec<F>), OboroError>,
    ) -> Result<Vec<u8>, OboroError> {
        let cap = cap(limits);
        let mut out = wire::begin_frame(magic, VERSION, count * EXT_BYTES, cap)?;
        let nested = WireLimits {
            max_obp_bytes: cap - HEADER_BYTES - count * EXT_BYTES,
            ..*limits
        };
        let layout = a.validate_portable_compact(&nested)?;
        let (packed, tree) = match self {
            TileSource::Materialized(s) => (&s.packed, &s.tree),
            TileSource::Streamed(s) => (&s.packed, &s.tree),
        };
        if tree.root() != a.root {
            return Err(invalid("wrong registered slice source"));
        }
        let (prepared, message) = prepare(packed)?;
        if message.len() != count {
            return Err(invalid("incorrect auxiliary message extent"));
        }
        let terminal = (magic == indexed::OPENING).then_some(prepared.value);
        let proof = match self {
            TileSource::Materialized(s) => prepared.open(
                a,
                terminal,
                backend,
                packed,
                tree,
                &s.columns,
                successor_salts,
            ),
            TileSource::Streamed(s) => {
                let full = tree.active_rows() as usize;
                let live = if terminal.is_some() && full <= oboro_cuda::MAX_SAFE_INT32_K {
                    layout.logical_digits * layout.high_stride
                } else {
                    full
                };
                prepared.open_selected(
                    a,
                    terminal,
                    backend,
                    tree,
                    SelectedWeights::Streamed(s.checked_rows(live)?),
                    successor_salts,
                )
            }
        }?;
        let encoded = profile::start();
        for v in message {
            out.extend(v.to_le_bytes());
        }
        out.extend(proof.encode_compact(
            &a.levels,
            &a.source_ids,
            SourceKind::M31,
            Some(layout),
            &nested,
        )?);
        check_size(out.len(), cap)?;
        profile::add(profile::ENCODE_PROOF, encoded);
        let size = (out.len() - HEADER_BYTES) as u64;
        out[8..16].copy_from_slice(&size.to_le_bytes());
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_hits_every_node() {
        for n in 1..=15 {
            for i in 0..n {
                let mut expected = vec![F::ZERO; n];
                expected[i] = F::ONE;
                assert_eq!(basis(n, F::from_i64(i as i64)), expected);
            }
        }
    }

    /// An extension challenge can share the first limb of any integer
    /// coefficient. Exercise all high limbs, zero, negative scalars and
    /// incomplete vector blocks against the full field operation.
    #[test]
    fn interpolation_preserves_all_extension_limbs() {
        for k in [1, 7, 8, 15, 16, 33] {
            let planes = (0..4)
                .map(|p| {
                    (0..k)
                        .map(|i| {
                            F::from_m31_limbs(std::array::from_fn(|j| {
                                M31::from_i64((i * 3 + p * 37 + j * 101) as i64 - 703)
                            }))
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            for limb in 1..16 {
                let mut high = [M31::ZERO; 16];
                high[limb] = M31::from_i64(-1);
                let u = F::from_m31_limbs(high);
                let coeffs = [F::ZERO, F::from_i64(-84_084), u, u + F::ONE];
                let got = interpolate(&planes, &coeffs);
                for (i, &v) in got.iter().enumerate() {
                    let expected = planes
                        .iter()
                        .zip(coeffs)
                        .fold(F::ZERO, |s, (p, c)| s + p[i] * c);
                    assert_eq!(v, expected);
                }
            }
        }
    }

    #[test]
    fn longest_signed_fold_matches_a_field_product() {
        let n = MAX_SESSION_REPLIES * MAX_REPLY_COHORTS * MAX_POSITIONS * MAX_GROUPS;
        let scalar = F::from_m31_limbs([M31::from_i64(-1); 16]);
        let factors = [i16::MIN, -1, 0, 1, i16::MAX];
        let mut v = [[0i64; 16]; 5];
        for _ in 0..n {
            accumulate(&mut v, &factors, scalar);
        }
        for (&terms, &digit) in v.iter().zip(&factors) {
            let expected = scalar * F::from_i64(i64::from(digit)) * F::from_i64(n as i64);
            assert_eq!(F::from_m31_limbs(terms.map(M31::from_i64)), expected);
        }
    }
}

#[cfg(all(test, feature = "proving"))]
mod plane_checks;
