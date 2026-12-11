//! OBPR v2 for one registered source tile and all positions of an ordered request.
//! A reply longer than one cohort keeps one OBPC claims frame per cohort and opens
//! the tile once, in an OBPO frame, for every position of every cohort.
#[cfg(feature = "proving")]
use super::wire::begin_frame;
use super::wire::{check_size, invalid, open_frame, HEADER_BYTES, RECEIPT, TAG_BYTES};
use super::*;
use oboro_pcs::{interlevel::composed_recursive_error, udr::require_policy3_security};

const MAX_POSITIONS: usize = 32;
/// 32 cohorts hold the 1,023 evaluated positions of a 512 + 512 reply.
pub const MAX_REPLY_COHORTS: usize = 32;
/// Replies that one lockstep (`Regime B-Sync`) opening of a tile may cover.
pub const MAX_SESSION_REPLIES: usize = 5;
const MAX_SESSION_COHORTS: usize = MAX_SESSION_REPLIES * MAX_REPLY_COHORTS;
const CLAIMS: [u8; 4] = *b"OBPC";
/// Canonical packed OBPC claims frame version (hybrid 256-row block codec).
pub(crate) const CLAIMS_PACKED_VERSION: u8 = 3;
const OPENING: [u8; 4] = *b"OBPO";
/// Compact OBPO single-reply version (`B == 1`). `v1`/`v2` are retired; `v3` is reserved by RFC-0015.
const OPENING_COMPACT_SINGLE_VERSION: u8 = 4;
const MAX_FRAME: usize = 32 << 20;
const MAX_INPUT_DIGITS: u32 = 38;

struct Layout {
    grids: Vec<Bf16DigitGrid>,
    prefix: usize,
}

/// The sum over rows of `weights[row] * sums[row][s]` for each of the `width`
/// diagonals `s`. Exact for every `i32` sum.
fn fold_rows(weights: &[[u32; 16]], sums: &[i32], width: usize) -> Vec<F> {
    let mut out = vec![F::ZERO; width];
    let largest = sums.iter().map(|n| n.unsigned_abs()).max().unwrap_or(0);
    if largest == 0 {
        return out;
    }
    // Each signed product is at most (p - 1) * largest in magnitude.
    // The chunk bound protects every partial sum, including runs of i32::MIN.
    let product_bound = u64::from(oboro_core::M31_PRIME - 1) * u64::from(largest);
    let chunk = ((i64::MAX as u64 / product_bound).min(weights.len() as u64)) as usize;
    let mut accumulators = vec![[0i64; 16]; width];
    for (rows, weights) in sums.chunks(width * chunk).zip(weights.chunks(chunk)) {
        for (row, weight) in rows.chunks_exact(width).zip(weights) {
            for (acc, &n) in accumulators.iter_mut().zip(row) {
                for (limb, &w) in acc.iter_mut().zip(weight) {
                    // A canonical M31 limb is below 2^31, so the signed view is the
                    // same value and the product lowers to one signed 32x32 multiply.
                    *limb += i64::from(w as i32) * i64::from(n);
                }
            }
        }
        for (sum, acc) in out.iter_mut().zip(&mut accumulators) {
            *sum += F::from_m31_limbs(acc.map(M31::from_i64));
            *acc = [0; 16];
        }
    }
    out
}

/// Each coordinate receives at most two signed radix-128 digits per position:
/// the word's low digit times its plane's power and its high digit times the
/// next. `powers` holds one row per plane and a final row of zeros, which a
/// word in the last plane meets with its zero high digit.
fn add_activation(
    input: &mut [[i64; 16]],
    words: &[u16],
    grid: Bf16DigitGrid,
    powers: &[[i32; 16]],
) -> Result<(), OboroError> {
    const _: () = assert!(
        MAX_SESSION_COHORTS as i128
            * MAX_POSITIONS as i128
            * 2
            * 127
            * (oboro_core::M31_PRIME - 1) as i128
            <= i64::MAX as i128
    );
    assert_eq!(
        powers.len(),
        grid.len() + 1,
        "one row per plane and a zero row"
    );
    for (dst, &word) in input.iter_mut().zip(words) {
        let (plane, low, high) = grid.digit_pair(word)?;
        let (low, high) = (i64::from(low), i64::from(high));
        let (first, second) = (&powers[plane], &powers[plane + 1]);
        for ((limb, &a), &b) in dst.iter_mut().zip(first).zip(second) {
            *limb += i64::from(a) * low + i64::from(b) * high;
        }
    }
    Ok(())
}

/// Split public arithmetic into bounded, contiguous chunks; return results in the input order.
fn ordered_chunks<T: Sync, R: Send>(
    items: &[T],
    workers: usize,
    evaluate: impl Fn(&[T]) -> Result<R, OboroError> + Sync,
) -> Result<Vec<R>, OboroError> {
    if workers == 1 || items.len() <= 1 {
        return Ok(vec![evaluate(items)?]);
    }
    let mut chunks = items.chunks(items.len().div_ceil(workers));
    let first = chunks.next().expect("nonempty input");
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in chunks {
            handles.push(std::thread::Builder::new().spawn_scoped(scope, || evaluate(chunk))?);
        }
        let mut out = vec![evaluate(first)?];
        for handle in handles {
            out.push(
                handle
                    .join()
                    .unwrap_or_else(|e| std::panic::resume_unwind(e))?,
            );
        }
        Ok(out)
    })
}

/// One ordered cohort of a reply-wide statement: its own request context, the
/// clear activations and the diagonals claimed for this tile. Only the diagonals
/// travel. The verifier derives each served word as the single rounding of its
/// own diagonals and returns them.
pub struct ReplyClaims<'a> {
    pub context: PublicProjectionContext,
    pub activations: &'a [Vec<u16>],
    pub diagonals: &'a [Vec<i32>],
}

/// A cohort's claims frame part-way through `read_position`.
pub struct ClaimsReader<'a> {
    cur: oboro_core::WireCursor<'a>,
    packed: bool,
    length: usize,
    /// Bytes of the raw (v1) frame of the positions read so far.
    raw: usize,
    positions: usize,
    /// Reusable per-position diagonal buffer to avoid heap churn across positions.
    scratch: Vec<i32>,
}

/// A cohort with its context digest and digit grids fixed.
struct Bound<'a> {
    binding: [u8; 64],
    /// Bytes of the raw OBPR prefix: header, context digest and claims.
    prefix: usize,
    grids: Vec<Bf16DigitGrid>,
    activations: &'a [Vec<u16>],
    /// Empty for a prover whose claims frames were issued before the opening.
    diagonals: &'a [Vec<i32>],
}

impl Bound<'_> {
    #[cfg(feature = "proving")]
    fn write_claims(&self, frame: &mut Vec<u8>) {
        frame.extend(self.binding);
        for n in self.diagonals.iter().flatten() {
            frame.extend(n.to_le_bytes());
        }
    }

    fn write_frame_into(
        &self,
        frame: &mut Vec<u8>,
        rows: usize,
        cap: usize,
    ) -> Result<(), OboroError> {
        write_claims_frame(frame, self.diagonals, rows, self.prefix - TAG_BYTES, cap)
    }
}

/// Write a cohort's canonical OBPC frame into `frame`: its packed diagonals (v3)
/// when strictly shorter than the raw frame of `raw` bytes (v1), else raw v1.
/// Each cohort has exactly one such frame. It carries no context: the transcript
/// absorbs the context digest beside the frame's digest, so a frame exists as soon
/// as the cohort's activations do.
fn write_claims_frame(
    frame: &mut Vec<u8>,
    diagonals: &[Vec<i32>],
    rows: usize,
    raw: usize,
    cap: usize,
) -> Result<(), OboroError> {
    let raw_payload = raw
        .checked_sub(HEADER_BYTES)
        .ok_or_else(|| invalid("projection frame size overflow"))?;
    check_size(raw, cap)?;
    frame.clear();
    frame.reserve(raw / 2);
    frame.extend_from_slice(&CLAIMS);
    frame.extend_from_slice(&[CLAIMS_PACKED_VERSION, 0, 0, 0]);
    frame.extend_from_slice(&0u64.to_le_bytes());
    let packed = diagonals
        .iter()
        .all(|sums| packed::write(frame, sums, sums.len() / rows, raw));
    if packed {
        let payload = (frame.len() - HEADER_BYTES) as u64;
        frame[8..16].copy_from_slice(&payload.to_le_bytes());
        return Ok(());
    }
    frame.clear();
    frame.reserve(raw);
    frame.extend_from_slice(&CLAIMS);
    frame.extend_from_slice(&[1, 0, 0, 0]);
    frame.extend_from_slice(&(raw_payload as u64).to_le_bytes());
    for n in diagonals.iter().flatten() {
        frame.extend_from_slice(&n.to_le_bytes());
    }
    Ok(())
}

/// SHA-512 of a claims frame as a tree of one fixed shape: four runs of its bytes
/// (the last takes the remainder) are hashed side by side, then their digests
/// with the length. Two frames with one digest give a SHA-512 collision.
pub(crate) fn raw_claims_frame_digest(frame: &[u8]) -> [u8; 64] {
    frame_digest(frame)
}

fn frame_digest(frame: &[u8]) -> [u8; 64] {
    let quarter = frame.len() / 4;
    let (a, rest) = frame.split_at(quarter);
    let (b, rest) = rest.split_at(quarter);
    let (c, d) = rest.split_at(quarter);
    let mut h = Sha512::new();
    h.update(b"OBORO-OBPC-frame-v4");
    h.update(&(frame.len() as u64).to_le_bytes());
    for part in oboro_core::sha512::sha512_four_with::<crate::PublicWordCompressor>([a, b, c, d]) {
        h.update(&part);
    }
    h.finalize()
}

impl Bf16ProjectionAnchor {
    /// Conservative interactive error for one tile including all recursive
    /// levels and the joint contraction. Reserve the full finite activation grid.
    pub fn joint_interactive_error(&self, positions: usize) -> Result<f64, OboroError> {
        if !(1..=MAX_POSITIONS).contains(&positions) {
            return Err(invalid("invalid joint projection position count"));
        }
        self.positions_error(positions)
    }

    /// The same bound for one opening shared by every cohort of a reply or of a
    /// session of replies. Each position has its own coefficient, so the degree
    /// does not grow with the count.
    pub fn reply_interactive_error(&self, positions: usize) -> Result<f64, OboroError> {
        if !(1..=MAX_SESSION_COHORTS * MAX_POSITIONS).contains(&positions) {
            return Err(invalid("invalid reply projection position count"));
        }
        self.positions_error(positions)
    }

    fn positions_error(&self, positions: usize) -> Result<f64, OboroError> {
        let degree = self.row_bits()? + self.weight_grid.len() as u32 - 1
            + (MAX_INPUT_DIGITS - 1)
            + u32::from(positions > 1);
        Ok(composed_recursive_error::<F>(&self.levels, degree)?)
    }

    fn joint_layout(
        &self,
        activations: &[Vec<u16>],
        limits: &WireLimits,
    ) -> Result<Layout, OboroError> {
        self.validate_portable(limits)?;
        let error = self.joint_interactive_error(activations.len())?;
        require_policy3_security(error).map_err(VerifyError::from)?;
        if activations.len() > usize::from(limits.max_batch_size)
            || self
                .source_ids
                .windows(2)
                .any(|s| s[0].checked_add(1) != Some(s[1]))
        {
            return Err(invalid(
                "invalid joint projection source IDs or cohort limit",
            ));
        }
        let mut grids = Vec::with_capacity(activations.len());
        let mut prefix = HEADER_BYTES + TAG_BYTES;
        for x in activations {
            if x.len() != self.k {
                return Err(invalid("joint activation width differs from source"));
            }
            let grid = Bf16DigitGrid::from_words(x)?;
            let stride = 4 * (self.weight_grid.len() + grid.len() - 1);
            prefix = self
                .rows
                .checked_mul(stride)
                .and_then(|n| prefix.checked_add(n))
                .ok_or_else(|| invalid("joint projection prefix overflow"))?;
            grids.push(grid);
        }
        check_size(prefix, limits.max_obp_bytes.min(MAX_FRAME))?;
        Ok(Layout { grids, prefix })
    }

    /// Bytes occupied by the v2 header, context and diagonals.
    pub fn joint_receipt_prefix_bytes(
        &self,
        activations: &[Vec<u16>],
    ) -> Result<usize, OboroError> {
        Ok(self
            .joint_layout(activations, &WireLimits::default())?
            .prefix)
    }

    fn joint_context(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        grids: &[Bf16DigitGrid],
    ) -> [u8; 64] {
        let mut h = Sha512::new();
        h.update(b"OBORO-OBPR2-context");
        h.update(&context.registry_sha512);
        h.update(&0u64.to_le_bytes()); // Immutable registration epoch.
        h.update(&context.request_sha512);
        h.update(&context.source_slot.to_le_bytes());
        h.update(&context.output_row_offset.to_le_bytes());
        h.update(&oboro_core::sha512(&self.canonical_payload()));
        h.update(&(activations.len() as u32).to_le_bytes());
        for (p, (input, grid)) in row_digests(activations, u16::to_le_bytes)
            .iter()
            .zip(grids)
            .enumerate()
        {
            h.update(&(p as u32).to_le_bytes());
            h.update(&grid.exponent().to_le_bytes());
            h.update(&[grid.len() as u8]);
            h.update(input);
        }
        h.finalize()
    }

    /// Encode the cohort's canonical frame into a reusable scratch buffer.
    /// An opening absorbs the digest of these bytes.
    fn cohort_frame_into(
        &self,
        c: &Bound,
        cap: usize,
        frame: &mut Vec<u8>,
    ) -> Result<(), OboroError> {
        let dw = self.weight_grid.len();
        if c.diagonals.len() != c.activations.len()
            || c.diagonals
                .iter()
                .zip(&c.grids)
                .any(|(sums, g)| sums.len() != self.rows * (dw + g.len() - 1))
        {
            return Err(invalid("joint claims omit or add a position or diagonal"));
        }
        let started = profile::start();
        let res = c.write_frame_into(frame, self.rows, cap);
        profile::add(profile::CLAIMS_ENCODE, started);
        res
    }

    /// Enforce exact M31 integer-faithfulness bounds on every reported diagonal
    /// even when the caller already derived served words in an earlier pass.
    fn check_diagonal_bounds(&self, cohorts: &[Bound]) -> Result<(), OboroError> {
        let bound = 2 * self.k as i32 * 127 * 127;
        oboro_core::check_integer_span(2 * i128::from(bound))
            .map_err(|_| oboro_ir::native_fp::NativeFpError::Bound)?;
        let dw = self.weight_grid.len();
        for c in cohorts {
            if c.diagonals.len() != c.activations.len() {
                return Err(invalid("joint claims omit or add a position"));
            }
            for (sums, &grid) in c.diagonals.iter().zip(&c.grids) {
                let width = dw + grid.len() - 1;
                if sums.len() != self.rows * width {
                    return Err(invalid("joint claims omit or add a position or diagonal"));
                }
                if sums.iter().any(|n| !(-bound..=bound).contains(n)) {
                    return Err(oboro_ir::native_fp::NativeFpError::Bound.into());
                }
            }
        }
        Ok(())
    }

    /// The prover's check that every served word is the single rounding of its
    /// diagonals. The verifier derives the words instead (`served_words`).
    #[cfg(feature = "proving")]
    fn check_served(&self, c: &Bound, outputs: &[Vec<u16>]) -> Result<(), OboroError> {
        if outputs.len() != c.activations.len() || c.diagonals.len() != c.activations.len() {
            return Err(invalid("joint claims omit or add a position"));
        }
        let started = profile::start();
        for ((&grid, y), sums) in c.grids.iter().zip(outputs).zip(c.diagonals) {
            Bf16ProjectionContractions::verify_diagonal_outputs(
                self.weight_grid,
                grid,
                self.k,
                self.rows,
                sums,
                y,
            )?;
        }
        profile::add(profile::ROUNDING_CHECK, started);
        Ok(())
    }

    /// The served words of one cohort: each row's single rounding of its
    /// diagonals, under the same bounds the prover's check applies.
    fn served_words(&self, c: &Bound) -> Result<Vec<Vec<u16>>, OboroError> {
        let started = profile::start();
        let words = c
            .grids
            .iter()
            .zip(c.diagonals)
            .map(|(&grid, sums)| {
                Bf16ProjectionContractions::diagonal_outputs(
                    self.weight_grid,
                    grid,
                    self.k,
                    self.rows,
                    sums,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        profile::add(profile::ROUNDING_CHECK, started);
        Ok(words)
    }

    /// Every cohort's canonical frame digest, in order. When `precomputed` carries
    /// `Some(digest)` for a cohort whose verified canonical OBPC v3 bytes were
    /// already hashed, that digest is reused directly without re-encoding.
    fn claims_digests(
        &self,
        cohorts: &[Bound],
        workers: usize,
        cap: usize,
        precomputed: Option<&[Option<[u8; 64]>]>,
    ) -> Result<Vec<[u8; 64]>, OboroError> {
        if let Some(digests) = precomputed {
            if digests.len() != cohorts.len() {
                return Err(invalid("precomputed claims digest count mismatch"));
            }
        }
        let items: Vec<(&Bound, Option<[u8; 64]>)> = cohorts
            .iter()
            .enumerate()
            .map(|(i, c)| (c, precomputed.and_then(|d| d[i])))
            .collect();
        let chunks = ordered_chunks(&items, workers, |chunk| {
            let mut frame = Vec::new();
            chunk
                .iter()
                .map(|&(c, pre)| {
                    if let Some(digest) = pre {
                        #[cfg(debug_assertions)]
                        {
                            self.cohort_frame_into(c, cap, &mut frame)?;
                            debug_assert_eq!(
                                frame_digest(&frame),
                                digest,
                                "verified OBPC v3 frame digest diverged from canonical re-encoding"
                            );
                        }
                        return Ok(digest);
                    }
                    self.cohort_frame_into(c, cap, &mut frame)?;
                    let started = profile::start();
                    let digest = frame_digest(&frame);
                    profile::add(profile::CLAIMS_HASH, started);
                    Ok(digest)
                })
                .collect::<Result<Vec<_>, OboroError>>()
        })?;
        Ok(chunks.into_iter().flatten().collect())
    }

    /// Absorb every cohort's context and the digest of its claims frame, in order,
    /// before any challenge. `fold_claims` computes the claimed value from the
    /// diagonals, as the verifier must; a prover opens the weights and takes the
    /// value from that side instead (`Prepared::open_selected`). A reply-wide statement (`replies > 0`) has its own
    /// domain and also binds the cohort count. One opening for several replies is a
    /// lockstep batch: its header selects `Regime B-Sync` and it binds how many
    /// replies it covers.
    fn prepare_joint(
        &self,
        cohorts: &[Bound],
        claims: &[[u8; 64]],
        replies: usize,
        workers: usize,
        fold_claims: bool,
    ) -> Result<Prepared, OboroError> {
        if claims.len() != cohorts.len() {
            return Err(invalid("joint claims omit or add a cohort"));
        }
        let mut tr = Transcript512::new(if replies > 0 {
            b"OBORO-public-bf16-reply-diagonal-ext16-v2"
        } else {
            b"OBORO-public-bf16-joint-diagonal-ext16-v2"
        });
        let batch = if replies > 1 { RegimeFlags::B_SYNC } else { 0 };
        let flags = RegimeFlags::from_bits_checked(batch).expect("public digit projection");
        tr.absorb_wire_header(
            &ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode(),
        )?;
        tr.absorb_phase1_root(b"registered-digit-codeword", &self.root)?;
        if replies > 0 {
            tr.absorb_u64(b"reply-cohorts", cohorts.len() as u64)?;
        }
        if replies > 1 {
            tr.absorb_u64(b"session-replies", replies as u64)?;
        }
        for (c, digest) in cohorts.iter().zip(claims) {
            tr.absorb_digest(b"joint-context", &c.binding)?;
            tr.absorb_digest(b"joint-claims", digest)?;
        }
        let lo = equality(&mut tr, self.low_output_bits, b"low-output-coordinate")?;
        let hi = equality(
            &mut tr,
            self.row_bits()? - self.low_output_bits,
            b"high-output-coordinate",
        )?;
        let z: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"joint-digit-point")?;
        let dw = self.weight_grid.len();
        let dx_max = cohorts
            .iter()
            .flat_map(|c| &c.grids)
            .map(|g| g.len())
            .max()
            .ok_or_else(|| invalid("empty joint statement"))?;
        let z_powers = powers(z, dw + dx_max - 1);
        let mut rows: Vec<_> = z_powers[..dw]
            .iter()
            .flat_map(|&w| hi.iter().map(move |&h| w * h))
            .collect();
        rows.resize(dw.next_power_of_two() * hi.len(), F::ZERO);
        let row_weights: Vec<[u32; 16]> = (0..self.rows)
            .map(|o| (lo[o % lo.len()] * hi[o / lo.len()]).to_m31_limbs())
            .map(|limbs| limbs.map(M31::value))
            .collect();
        if fold_claims
            && cohorts.iter().any(|c| {
                c.diagonals.len() != c.activations.len()
                    || c.diagonals
                        .iter()
                        .zip(&c.grids)
                        .any(|(sums, g)| sums.len() != self.rows * (dw + g.len() - 1))
            })
        {
            return Err(invalid("joint claims omit or add a position or diagonal"));
        }
        // A prover that issued its frames earlier holds no diagonals and folds none.
        let positions = cohorts.iter().flat_map(|c| {
            c.activations
                .iter()
                .zip(&c.grids)
                .enumerate()
                .map(|(p, x)| (x, c.diagonals.get(p).map_or(&[][..], Vec::as_slice)))
        });
        let mut weighted = Vec::new();
        for (p, ((x, &grid), sums)) in positions.enumerate() {
            let lambda: F = if p == 0 {
                F::ONE
            } else {
                tr.squeeze_ext(ChallengePhase::Sumcheck, b"position-coefficient")?
            };
            weighted.push((lambda, x.as_slice(), grid, sums));
        }
        let partials = ordered_chunks(&weighted, workers, |chunk| {
            let mut input = vec![[0i64; 16]; self.k];
            let mut value = F::ZERO;
            for &(lambda, x, grid, sums) in chunk {
                let scaled: Vec<_> = z_powers[..grid.len()]
                    .iter()
                    .map(|&power| (lambda * power).to_m31_limbs().map(|w| w.value() as i32))
                    .chain([[0; 16]])
                    .collect();
                let started = profile::start();
                add_activation(&mut input, x, grid, &scaled)?;
                profile::add(profile::ACTIVATION_FOLD, started);
                if !fold_claims {
                    continue;
                }
                let started = profile::start();
                let by_diagonal = fold_rows(&row_weights, sums, dw + grid.len() - 1);
                profile::add(profile::ROW_FOLD, started);
                let at_position = by_diagonal
                    .iter()
                    .zip(&z_powers)
                    .fold(F::ZERO, |s, (&sum, &power)| s + sum * power);
                value += lambda * at_position;
            }
            Ok((input, value))
        })?;
        let mut partials = partials.into_iter();
        let (mut input, mut value) = partials.next().expect("nonempty joint statement");
        // The global add_activation bound also covers the sum of disjoint worker chunks.
        for (partial, term) in partials {
            value += term;
            for (dst, src) in input.iter_mut().zip(partial) {
                for (limb, addend) in dst.iter_mut().zip(src) {
                    *limb += addend;
                }
            }
        }
        let mut input: Vec<_> = input
            .into_iter()
            .map(|limbs| F::from_m31_limbs(limbs.map(M31::from_i64)))
            .collect();
        input.resize(self.k.next_power_of_two(), F::ZERO);
        let columns = lo
            .iter()
            .flat_map(|&l| input.iter().map(move |&v| l * v))
            .collect();
        Ok(Prepared {
            transcript: tr,
            rows,
            columns,
            value,
        })
    }

    /// Bind a cohort's context digest to the caller's context and activations.
    fn bind<'a>(
        &self,
        context: &PublicProjectionContext,
        layout: Layout,
        activations: &'a [Vec<u16>],
        diagonals: &'a [Vec<i32>],
    ) -> Bound<'a> {
        Bound {
            binding: self.joint_context(context, activations, &layout.grids),
            prefix: layout.prefix,
            grids: layout.grids,
            activations,
            diagonals,
        }
    }

    /// Read the context digest and the diagonals that start an OBPR v2 receipt.
    fn read_claims(
        &self,
        cur: &mut oboro_core::WireCursor<'_>,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        layout: &Layout,
    ) -> Result<Vec<Vec<i32>>, OboroError> {
        if cur.read_digest512()? != self.joint_context(context, activations, &layout.grids) {
            return Err(invalid("joint projection binding mismatch"));
        }
        self.read_diagonals(cur, layout, false)
    }

    /// Read every position's diagonals, raw or packed, under the public layout.
    fn read_diagonals(
        &self,
        cur: &mut oboro_core::WireCursor<'_>,
        layout: &Layout,
        packed: bool,
    ) -> Result<Vec<Vec<i32>>, OboroError> {
        let mut diagonals = Vec::with_capacity(layout.grids.len());
        for grid in &layout.grids {
            let width = self.weight_grid.len() + grid.len() - 1;
            diagonals.push(if packed {
                packed::read(cur, self.rows, width)?
            } else {
                cur.read_exact(self.rows * width * 4)?
                    .chunks_exact(4)
                    .map(|w| i32::from_le_bytes(w.try_into().expect("four bytes")))
                    .collect()
            });
        }
        Ok(diagonals)
    }

    /// Verify the ordered outputs of one OBPR v2 tile. The caller authenticates
    /// the request/registry pins and derives each position's true graph activation.
    pub fn verify_joint_receipt(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        bytes: &[u8],
        limits: &WireLimits,
    ) -> Result<Vec<Vec<u16>>, OboroError> {
        let mut cur = open_frame(bytes, RECEIPT, 2, limits.max_obp_bytes.min(MAX_FRAME))?;
        let layout = self.joint_layout(activations, limits)?;
        let nested = WireLimits {
            max_obp_bytes: bytes
                .len()
                .checked_sub(layout.prefix)
                .ok_or_else(|| invalid("truncated joint projection claims"))?,
            ..*limits
        };
        // Prove the entire public prefix and mandatory recursive messages fit
        // before allocating rows/diagonals from the untrusted frame.
        self.validate_portable(&nested)?;
        let diagonals = self.read_claims(&mut cur, context, activations, &layout)?;
        let body = cur.read_exact(nested.max_obp_bytes)?;
        let cohort = [self.bind(context, layout, activations, &diagonals)];
        let outputs = self.served_words(&cohort[0])?;
        let cap = limits.max_obp_bytes.min(MAX_FRAME);
        let claims = self.claims_digests(&cohort, 1, cap, None)?;
        let Prepared {
            mut transcript,
            rows,
            columns,
            value,
        } = self.prepare_joint(&cohort, &claims, 0, 1, true)?;
        self.claim(&rows, &columns, value)
            .verify_encoded(&mut transcript, body, &nested)?;
        Ok(outputs)
    }

    /// Start reading one cohort's OBPC claims a position at a time, each under its
    /// own input: a verifier that derives the inputs learns each one only from the
    /// served words of the positions and slots before it.
    pub fn claims_reader<'a>(
        &self,
        bytes: &'a [u8],
        limits: &WireLimits,
    ) -> Result<ClaimsReader<'a>, OboroError> {
        self.validate_portable(limits)?;
        if self
            .source_ids
            .windows(2)
            .any(|s| s[0].checked_add(1) != Some(s[1]))
        {
            return Err(invalid(
                "invalid joint projection source IDs or cohort limit",
            ));
        }
        let version = if bytes.get(4) == Some(&CLAIMS_PACKED_VERSION) {
            CLAIMS_PACKED_VERSION
        } else {
            1
        };
        Ok(ClaimsReader {
            cur: open_frame(bytes, CLAIMS, version, limits.max_obp_bytes.min(MAX_FRAME))?,
            packed: version == CLAIMS_PACKED_VERSION,
            length: bytes.len(),
            raw: HEADER_BYTES,
            positions: 0,
            scratch: Vec::new(),
        })
    }

    /// The served words of the reader's next position: each row's single rounding
    /// of its diagonals. Nothing is authenticated until the tile's opening accepts
    /// the cohort over the same inputs.
    pub fn read_position(
        &self,
        reader: &mut ClaimsReader,
        input: &[u16],
        limits: &WireLimits,
    ) -> Result<Vec<u16>, OboroError> {
        let max_positions = MAX_POSITIONS.min(usize::from(limits.max_batch_size));
        if input.len() != self.k || reader.positions >= max_positions {
            return Err(invalid("joint input width or position count differs"));
        }
        let grid = Bf16DigitGrid::from_words(input)?;
        let width = self.weight_grid.len() + grid.len() - 1;
        // The bound joint_layout puts on the whole frame, before this allocation.
        reader.raw = self
            .rows
            .checked_mul(4 * width)
            .and_then(|n| reader.raw.checked_add(n))
            .ok_or_else(|| invalid("joint projection prefix overflow"))?;
        let with_tag = reader
            .raw
            .checked_add(TAG_BYTES)
            .ok_or_else(|| invalid("joint projection prefix overflow"))?;
        check_size(with_tag, limits.max_obp_bytes.min(MAX_FRAME))?;
        if reader.packed {
            packed::read_into(&mut reader.cur, self.rows, width, &mut reader.scratch)?;
        } else {
            let raw_bytes = reader.cur.read_exact(self.rows * width * 4)?;
            reader.scratch.clear();
            reader.scratch.reserve(self.rows * width);
            reader.scratch.extend(
                raw_bytes
                    .chunks_exact(4)
                    .map(|w| i32::from_le_bytes(w.try_into().expect("four bytes"))),
            );
        }
        reader.positions += 1;
        let started = profile::start();
        let words = Bf16ProjectionContractions::diagonal_outputs(
            self.weight_grid,
            grid,
            self.k,
            self.rows,
            &reader.scratch,
        )?;
        profile::add(profile::ROUNDING_CHECK, started);
        Ok(words)
    }

    /// Require the frame to hold exactly the positions read, under the extent
    /// rule of `read_cohort_claims`.
    pub fn finish_claims(&self, reader: ClaimsReader) -> Result<(), OboroError> {
        if reader.positions == 0 {
            return Err(invalid("empty OBPC claims frame"));
        }
        if reader.cur.remaining() != 0 {
            return Err(invalid("trailing OBPC diagonal bytes"));
        }
        if (!reader.packed && reader.length != reader.raw)
            || (reader.packed && reader.length >= reader.raw)
        {
            return Err(invalid("wrong joint claims extent"));
        }
        Ok(())
    }

    /// Parse one cohort's OBPC claims for this tile. The frame names no context:
    /// the opening absorbs the caller's context digest beside the frame's, so
    /// nothing returned here is authenticated until `verify_session_opening`
    /// accepts every cohort together.
    pub fn read_cohort_claims(
        &self,
        activations: &[Vec<u16>],
        bytes: &[u8],
        limits: &WireLimits,
    ) -> Result<Vec<Vec<i32>>, OboroError> {
        let version = if bytes.get(4) == Some(&CLAIMS_PACKED_VERSION) {
            CLAIMS_PACKED_VERSION
        } else {
            1
        };
        let mut cur = open_frame(bytes, CLAIMS, version, limits.max_obp_bytes.min(MAX_FRAME))?;
        let layout = self.joint_layout(activations, limits)?;
        let raw = layout.prefix - TAG_BYTES;
        if (version == 1 && bytes.len() != raw)
            || (version == CLAIMS_PACKED_VERSION && bytes.len() >= raw)
        {
            return Err(invalid("wrong joint claims extent"));
        }
        let diagonals = self.read_diagonals(&mut cur, &layout, version == CLAIMS_PACKED_VERSION)?;
        if cur.remaining() != 0 {
            return Err(invalid("trailing OBPC diagonal bytes"));
        }
        Ok(diagonals)
    }

    fn bind_reply<'a>(
        &self,
        cohorts: impl ExactSizeIterator<
            Item = (&'a PublicProjectionContext, &'a [Vec<u16>], &'a [Vec<i32>]),
        >,
        replies: usize,
        limits: &WireLimits,
    ) -> Result<Vec<Bound<'a>>, OboroError> {
        if !(1..=MAX_SESSION_REPLIES).contains(&replies)
            || !(replies..=replies * MAX_REPLY_COHORTS).contains(&cohorts.len())
        {
            return Err(invalid("invalid reply or cohort count"));
        }
        let cohorts: Vec<_> = cohorts.collect();
        let positions = cohorts.iter().map(|c| c.1.len()).sum();
        require_policy3_security(self.reply_interactive_error(positions)?)
            .map_err(VerifyError::from)?;
        cohorts
            .into_iter()
            .map(|(context, activations, diagonals)| {
                let layout = self.joint_layout(activations, limits)?;
                Ok(self.bind(context, layout, activations, diagonals))
            })
            .collect()
    }

    /// Verify one OBPO v4 compact opening of this tile for every position of every
    /// cohort. All contexts and claims are absorbed before the first challenge.
    /// Returns each cohort's served words, by position.
    #[allow(clippy::type_complexity)]
    pub fn verify_reply_opening(
        &self,
        cohorts: &[ReplyClaims],
        opening: &[u8],
        limits: &WireLimits,
    ) -> Result<Vec<Vec<Vec<u16>>>, OboroError> {
        self.verify_session_opening(cohorts, 1, opening, limits)
    }

    /// Verify one compact opening of this tile for the cohorts of `replies` replies, in
    /// reply order. One reply takes OBPO v4. Several take OBPO v5, a lockstep
    /// batch: every reply's claims are absorbed before the first challenge.
    /// Legacy OBPO v1/v2 and RFC-0015 reserved OBPO v3 are rejected fail-closed.
    /// Returns each cohort's served words, by position: the single rounding of
    /// each row's diagonals.
    #[allow(clippy::type_complexity)]
    pub fn verify_session_opening(
        &self,
        cohorts: &[ReplyClaims],
        replies: usize,
        opening: &[u8],
        limits: &WireLimits,
    ) -> Result<Vec<Vec<Vec<u16>>>, OboroError> {
        let workers = if cfg!(feature = "parallel-reply") && cohorts.len() > 1 {
            std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
        } else {
            1
        };
        self.verify_reply_opening_with_workers(
            cohorts, replies, opening, limits, workers, true, None,
        )
    }

    /// The same check with `workers` threads. Without `served`, it returns no
    /// words: for a caller that derived them from the same claims and inputs.
    /// `precomputed_claims` carries verified canonical OBPC v3 digests for cohorts
    /// whose wire bytes already passed strict canonical decoding.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub(crate) fn verify_reply_opening_with_workers(
        &self,
        cohorts: &[ReplyClaims],
        replies: usize,
        opening: &[u8],
        limits: &WireLimits,
        workers: usize,
        served: bool,
        precomputed_claims: Option<&[Option<[u8; 64]>]>,
    ) -> Result<Vec<Vec<Vec<u16>>>, OboroError> {
        let bound = self.bind_reply(
            cohorts
                .iter()
                .map(|c| (&c.context, c.activations, c.diagonals)),
            replies,
            limits,
        )?;
        let version = OPENING_COMPACT_SINGLE_VERSION + u8::from(replies > 1);
        let cap = limits.max_obp_bytes.min(MAX_FRAME);
        let mut cur = open_frame(opening, OPENING, version, cap)?;
        let nested = WireLimits {
            max_obp_bytes: cur.remaining(),
            ..*limits
        };
        let l0_layout = self.validate_portable_compact(&nested)?;
        let body = cur.read_exact(nested.max_obp_bytes)?;
        let claims = self.claims_digests(&bound, workers, cap, precomputed_claims)?;
        let Prepared {
            mut transcript,
            rows,
            columns,
            value,
        } = self.prepare_joint(&bound, &claims, replies, workers, true)?;
        self.claim(&rows, &columns, value).verify_encoded_compact(
            &mut transcript,
            body,
            Some(l0_layout),
            &nested,
        )?;
        if !served {
            self.check_diagonal_bounds(&bound)?;
            return Ok(Vec::new());
        }
        bound.iter().map(|c| self.served_words(c)).collect()
    }

    /// Issue a public joint receipt using one authenticated base and independent
    /// fresh salts for each successor leaf. The hook starts the encoding timer.
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_joint_receipt(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        outputs: &[Vec<u16>],
        diagonals: &[Vec<i32>],
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
        start_encoding: impl FnOnce(),
    ) -> Result<Vec<u8>, OboroError> {
        let layout = self.joint_layout(activations, limits)?;
        let cap = limits.max_obp_bytes.min(MAX_FRAME);
        let nested = WireLimits {
            max_obp_bytes: cap - layout.prefix,
            ..*limits
        };
        self.validate_portable(&nested)?;
        let cohort = [self.bind(context, layout, activations, diagonals)];
        self.check_served(&cohort[0], outputs)?;
        let claims = self.claims_digests(&cohort, 1, cap, None)?;
        let proof = self.prepare_joint(&cohort, &claims, 0, 1, false)?.open(
            self,
            backend,
            packed_weights,
            tree,
            columns,
            successor_salts,
        )?;
        start_encoding();
        let body = proof.encode(&self.levels, &self.source_ids, SourceKind::M31, &nested)?;
        let mut frame = begin_frame(
            RECEIPT,
            2,
            cohort[0].prefix - HEADER_BYTES + body.len(),
            cap,
        )?;
        cohort[0].write_claims(&mut frame);
        frame.extend(body);
        Ok(frame)
    }

    /// Issue one claims frame per cohort, in order, and the single opening of this
    /// tile that covers them all. A session of one reply.
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn prove_reply_opening(
        &self,
        cohorts: &[ReplyClaims],
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        tree: &SaltedMerkleTree512,
        source: &dyn SourceColumns,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
        start_encoding: impl FnOnce(),
    ) -> Result<(Vec<Vec<u8>>, Vec<u8>), OboroError> {
        self.prove_session_opening(
            cohorts,
            1,
            backend,
            packed_weights,
            tree,
            source,
            successor_salts,
            limits,
            start_encoding,
        )
    }

    /// Issue one claims frame per cohort, in order, and the single opening of this
    /// tile that covers them all: the cohorts of `replies` replies, in reply order.
    /// The opening absorbs the digest of each frame as it is returned here.
    /// `source` supplies the opened columns once the transcript has fixed them. The
    /// hook starts the timer of the opening's own encoding.
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn prove_session_opening(
        &self,
        cohorts: &[ReplyClaims],
        replies: usize,
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        tree: &SaltedMerkleTree512,
        source: &dyn SourceColumns,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
        start_encoding: impl FnOnce(),
    ) -> Result<(Vec<Vec<u8>>, Vec<u8>), OboroError> {
        let (frames, claims): (Vec<_>, Vec<_>) = cohorts
            .iter()
            .map(|c| self.claims_frame(c.activations, c.diagonals, limits))
            .collect::<Result<Vec<_>, _>>()?
            .into_iter()
            .unzip();
        let inputs: Vec<_> = cohorts.iter().map(|c| (c.context, c.activations)).collect();
        let opening = self.prove_session_opening_from(
            &inputs,
            &claims,
            replies,
            backend,
            packed_weights,
            tree,
            source,
            successor_salts,
            limits,
            start_encoding,
        )?;
        Ok((frames, opening))
    }

    /// One cohort's claims frame for this tile and the digest an opening absorbs
    /// for it. The frame is a function of the activations and diagonals only, so
    /// an issuer may publish it before the reply that holds the cohort ends.
    #[cfg(feature = "proving")]
    pub fn claims_frame(
        &self,
        activations: &[Vec<u16>],
        diagonals: &[Vec<i32>],
        limits: &WireLimits,
    ) -> Result<(Vec<u8>, [u8; 64]), OboroError> {
        let mut frame = Vec::new();
        let digest = self.claims_frame_into(activations, diagonals, limits, &mut frame)?;
        Ok((frame, digest))
    }

    /// Write one cohort's canonical claims frame into a reusable `frame` buffer
    /// and return the digest an opening absorbs for it.
    #[cfg(feature = "proving")]
    pub fn claims_frame_into(
        &self,
        activations: &[Vec<u16>],
        diagonals: &[Vec<i32>],
        limits: &WireLimits,
        frame: &mut Vec<u8>,
    ) -> Result<[u8; 64], OboroError> {
        let layout = self.joint_layout(activations, limits)?;
        let dw = self.weight_grid.len();
        if diagonals.len() != activations.len()
            || diagonals
                .iter()
                .zip(&layout.grids)
                .any(|(sums, g)| sums.len() != self.rows * (dw + g.len() - 1))
        {
            return Err(invalid("joint claims omit or add a position or diagonal"));
        }
        let cap = limits.max_obp_bytes.min(MAX_FRAME);
        let started = profile::start();
        write_claims_frame(frame, diagonals, self.rows, layout.prefix - TAG_BYTES, cap)?;
        profile::add(profile::CLAIMS_ENCODE, started);
        let started = profile::start();
        let digest = frame_digest(frame);
        profile::add(profile::CLAIMS_HASH, started);
        Ok(digest)
    }

    /// The single opening of this tile for cohorts whose claims frames exist:
    /// each cohort's context and activations, in order, and the digest
    /// `claims_frame` returned for its frame. The opening is the one
    /// `prove_session_opening` issues for the same claims.
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_session_opening_from(
        &self,
        cohorts: &[(PublicProjectionContext, &[Vec<u16>])],
        claims: &[[u8; 64]],
        replies: usize,
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        tree: &SaltedMerkleTree512,
        source: &dyn SourceColumns,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
        start_encoding: impl FnOnce(),
    ) -> Result<Vec<u8>, OboroError> {
        let bound = self.bind_reply(
            cohorts.iter().map(|(context, x)| (context, *x, &[][..])),
            replies,
            limits,
        )?;
        let cap = limits.max_obp_bytes.min(MAX_FRAME);
        let nested = WireLimits {
            max_obp_bytes: cap - HEADER_BYTES,
            ..*limits
        };
        let l0_layout = self.validate_portable_compact(&nested)?;
        let proof = self
            .prepare_joint(&bound, claims, replies, 1, false)?
            .open_selected(self, backend, packed_weights, tree, source, successor_salts)?;
        start_encoding();
        let mut opening = begin_frame(
            OPENING,
            OPENING_COMPACT_SINGLE_VERSION + u8::from(replies > 1),
            0,
            cap,
        )?;
        proof.encode_compact_into(
            &self.levels,
            &self.source_ids,
            SourceKind::M31,
            Some(l0_layout),
            &nested,
            &mut opening,
        )?;
        let payload = (opening.len() - HEADER_BYTES) as u64;
        opening[8..16].copy_from_slice(&payload.to_le_bytes());
        Ok(opening)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_results_keep_order_and_propagate_late_errors() {
        let items: Vec<_> = (0..31).collect();
        for workers in [1, 2, 5, 8] {
            let parts = ordered_chunks(&items, workers, |chunk| Ok(chunk.to_vec())).unwrap();
            assert_eq!(parts.concat(), items);
            assert!(ordered_chunks(&items, workers, |chunk| {
                if chunk.contains(&30) {
                    return Err(invalid("invalid final position"));
                }
                Ok(())
            })
            .is_err());
        }
    }

    #[test]
    fn row_fold_matches_field_arithmetic_at_extreme_limbs_and_sums() {
        let top = oboro_core::M31_PRIME - 1;
        let weights: Vec<[u32; 16]> = (0..37u32)
            .map(|r| std::array::from_fn(|j| [top, 0, 1, top - r][(r as usize + j) % 4]))
            .collect();
        let width = 3;
        let sums: Vec<i32> = (0..37 * width)
            .map(|i| [i32::MIN, i32::MAX, -1, 0, 7][i % 5])
            .collect();
        let got = fold_rows(&weights, &sums, width);
        for (s, &value) in got.iter().enumerate() {
            let expected = weights.iter().enumerate().fold(F::ZERO, |acc, (r, w)| {
                let w = F::from_m31_limbs(w.map(M31::new));
                acc + w.scale_m31(M31::from_i64(i64::from(sums[r * width + s])))
            });
            assert_eq!(value, expected);
        }
    }

    #[test]
    fn public_activation_accumulation_matches_direct_signed_scaling() {
        let words: Vec<_> = (0..=u16::MAX).filter(|w| w & 0x7f80 != 0x7f80).collect();
        let grid = Bf16DigitGrid::from_words(&words).unwrap();
        let powers: Vec<_> = (0..grid.len())
            .map(|i| {
                F::from_m31_limbs(std::array::from_fn(|j| {
                    M31::new(oboro_core::M31_PRIME - 1 - (17 * i + j) as u32)
                }))
            })
            .collect();
        let mut got = vec![[0i64; 16]; words.len()];
        let scaled: Vec<_> = powers
            .iter()
            .map(|p| p.to_m31_limbs().map(|w| w.value() as i32))
            .chain([[0; 16]])
            .collect();
        let mut digits = vec![0; grid.len()];
        add_activation(&mut got, &words, grid, &scaled).unwrap();
        for (sum, word) in got.into_iter().zip(words) {
            grid.digits(word, &mut digits).unwrap();
            let expected = digits.iter().zip(&powers).fold(F::ZERO, |s, (&d, &p)| {
                s + p.scale_m31(M31::from_i64(i64::from(d)))
            });
            assert_eq!(F::from_m31_limbs(sum.map(M31::from_i64)), expected);
        }
    }

    #[test]
    fn signed_activation_powers_accumulate_the_full_reply() {
        let words = [0x3fff, 0xbfff, 0, 0x8000, 1, 0x7f7f];
        let grid = Bf16DigitGrid::from_words(&words).unwrap();
        let limb = oboro_core::M31_PRIME - 1;
        let mut powers = vec![[limb as i32; 16]; grid.len()];
        powers.push([0; 16]);
        let mut got = [[0i64; 16]; 6];
        let count = MAX_SESSION_COHORTS * MAX_POSITIONS;
        for _ in 0..count {
            add_activation(&mut got, &words, grid, &powers).unwrap();
        }
        let mut digits = vec![0; grid.len()];
        for (result, word) in got.iter().zip(words) {
            grid.digits(word, &mut digits).unwrap();
            let digit_sum: i128 = digits.iter().map(|&d| i128::from(d)).sum();
            let exact = count as i128 * i128::from(limb) * digit_sum;
            assert_eq!(i128::from(result[0]), exact);
            assert!(result.iter().all(|&x| x == result[0]));
        }
    }

    #[test]
    fn deferred_row_fold_equals_the_eager_field_sum_at_both_extremes() {
        // More rows than one reduction interval, every limb at p - 1 or p - 2,
        // and sums at both ends of i32 beside small values of each sign.
        let rows = (1 << 15) + 3;
        let weights: Vec<F> = (0..rows)
            .map(|r| F::from_m31_limbs([M31::new(oboro_core::M31_PRIME - 1 - (r as u32 & 1)); 16]))
            .collect();
        let sums: Vec<i32> = (0..3 * rows)
            .map(|i| [i32::MIN, i32::MAX, -1, 65_536, -65_537, 0][(i + i / 7) % 6])
            .collect();
        let mut eager = [F::ZERO; 3];
        for (row, &weight) in sums.chunks_exact(3).zip(&weights) {
            for (sum, &n) in eager.iter_mut().zip(row) {
                *sum += weight.scale_m31(M31::from_i64(i64::from(n)));
            }
        }
        let limbs: Vec<_> = weights
            .iter()
            .map(|w| w.to_m31_limbs().map(M31::value))
            .collect();
        assert_eq!(fold_rows(&limbs, &sums, 3), eager);
        // A column of maximum limbs reaches the signed accumulator bound after
        // exactly two extreme coefficients. Mixed signs can cancel only later.
        let w = [oboro_core::M31_PRIME - 1; 16];
        for values in [
            [i32::MIN; 3],
            [i32::MAX; 3],
            [i32::MIN, i32::MIN, i32::MAX],
            [0; 3],
        ] {
            let exact = values
                .iter()
                .map(|&v| i128::from(v) * i128::from(w[0]))
                .sum::<i128>()
                .rem_euclid(i128::from(oboro_core::M31_PRIME));
            assert_eq!(
                fold_rows(&[w; 3], &values, 1),
                [F::from_m31_limbs([M31::new(exact as u32); 16])]
            );
        }
        let all_min = vec![i32::MIN; rows];
        let constant = fold_rows(&limbs, &all_min, 1)[0];
        let total = weights.iter().fold(F::ZERO, |s, &w| s + w);
        assert_eq!(
            constant,
            total.scale_m31(M31::from_i64(i64::from(i32::MIN)))
        );
    }

    #[test]
    fn verify_reply_opening_without_served_rejects_m31_aliased_diagonal() {
        use oboro_core::{sha512, M31_PRIME};
        use oboro_pcs::{CircleFftPlan, SaltedMerkleTree512};

        let w = [0x3f80u16, 0xc000, 0x4040, 0x4080];
        let w_i8 = [1i8, -2, 3, 4];
        let x = [0x3f80u16, 0x3f80, 0, 0x3f80];
        let row = w_i8.map(|v| M31::from_i64(i64::from(v)));
        let mut encoded = vec![M31::ZERO; 8];
        CircleFftPlan::new(3)
            .unwrap()
            .forward_eval_m31(&row, &mut encoded)
            .unwrap();
        let columns: Vec<_> = encoded.into_iter().map(|word| vec![word]).collect();
        let tree = SaltedMerkleTree512::build(19, &columns, vec![[19; 64]; 8]).unwrap();
        let anchor = Bf16ProjectionAnchor {
            root: tree.root(),
            raw_sha512: sha512(&w.map(u16::to_le_bytes).concat()),
            weight_grid: Bf16DigitGrid::from_words(&w).unwrap(),
            rows: 1,
            k: 4,
            low_output_bits: 0,
            levels: vec![
                LigeritoLevelSpec {
                    level: 0,
                    log_rows: 0,
                    log_cols: 2,
                    blowup_bits: 1,
                    cap_depth: 2,
                    q_queries: 1800,
                },
                LigeritoLevelSpec {
                    level: 1,
                    log_rows: 1,
                    log_cols: 1,
                    blowup_bits: 1,
                    cap_depth: 2,
                    q_queries: 1800,
                },
            ],
            source_ids: vec![19, 20],
        };
        let context = PublicProjectionContext {
            registry_sha512: [5; 64],
            request_sha512: [7; 64],
            source_slot: 0,
            output_row_offset: 0,
        };
        let limits = WireLimits::default();
        let activations = [x.to_vec()];
        // Honest dot is 3; shift by -M31_PRIME so it collides in M31 while violating |C| <= B.
        let aliased = [vec![3 - M31_PRIME as i32]];
        let cohort = [ReplyClaims {
            context,
            activations: &activations,
            diagonals: &aliased,
        }];
        let bound = anchor
            .bind_reply(
                cohort
                    .iter()
                    .map(|c| (&c.context, c.activations, c.diagonals)),
                1,
                &limits,
            )
            .unwrap();
        let cap = limits.max_obp_bytes.min(MAX_FRAME);
        let claims = anchor.claims_digests(&bound, 1, cap, None).unwrap();
        let Prepared {
            mut transcript,
            rows,
            columns: col_weights,
            value,
        } = anchor.prepare_joint(&bound, &claims, 1, 1, true).unwrap();
        let folded = w_i8.map(|v| F::from_i64(i64::from(v)));
        let proof = anchor
            .claim(&rows, &col_weights, value)
            .open(
                &mut transcript,
                &folded,
                &tree,
                &columns,
                vec![vec![[20; 64]; 4]],
            )
            .unwrap();
        let l0_layout = anchor.compact_l0_layout().unwrap();
        let body = proof
            .encode_compact(
                &anchor.levels,
                &anchor.source_ids,
                SourceKind::M31,
                Some(l0_layout),
                &limits,
            )
            .unwrap();
        let mut opening = b"OBPO\x04\0\0\0".to_vec();
        opening.extend((body.len() as u64).to_le_bytes());
        opening.extend(body);

        // Even with served = false, the verifier must reject the out-of-range M31 alias.
        let err = anchor
            .verify_reply_opening_with_workers(&cohort, 1, &opening, &limits, 1, false, None)
            .unwrap_err();
        assert!(matches!(
            err,
            OboroError::NativeFp(oboro_ir::native_fp::NativeFpError::Bound)
        ));
    }
}
