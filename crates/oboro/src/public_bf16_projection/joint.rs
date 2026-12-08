//! OBPR v2 for one registered source tile and all positions of an ordered request.
//! A reply longer than one cohort keeps one OBPC claims frame per cohort and opens
//! the tile once, in an OBPO frame, for every position of every cohort.
use super::wire::{begin_frame, check_size, invalid, open_frame, HEADER_BYTES, RECEIPT, TAG_BYTES};
use super::*;
use oboro_pcs::{interlevel::composed_recursive_error, udr::require_policy3_security};

const MAX_POSITIONS: usize = 32;
/// 32 cohorts hold the 1,023 evaluated positions of a 512 + 512 reply.
pub const MAX_REPLY_COHORTS: usize = 32;
/// Replies that one lockstep (`Regime B-Sync`) opening of a tile may cover.
pub const MAX_SESSION_REPLIES: usize = 5;
const MAX_SESSION_COHORTS: usize = MAX_SESSION_REPLIES * MAX_REPLY_COHORTS;
const CLAIMS: [u8; 4] = *b"OBPC";
const OPENING: [u8; 4] = *b"OBPO";
const MAX_FRAME: usize = 32 << 20;
const MAX_INPUT_DIGITS: u32 = 38;

/// Locations of the served BF16 rows in a structurally checked OBPC frame.
/// The causal replay checks these words against the digest from the opening pass.
pub struct ReplyWordLayout {
    prefix: [u8; HEADER_BYTES + TAG_BYTES],
    extent: usize,
    row_bytes: usize,
    offsets: Vec<usize>,
}

impl ReplyWordLayout {
    pub(crate) fn served_bytes(&self) -> usize {
        self.row_bytes * self.offsets.len()
    }

    /// Read only the served bytes from a file or from one bounded archive member.
    pub fn read_from(
        &self,
        mut source: impl std::io::Read + std::io::Seek,
        start: u64,
        extent: u64,
        output: &mut [u8],
    ) -> Result<(), OboroError> {
        use std::io::SeekFrom;
        if extent != self.extent as u64
            || start.checked_add(extent).is_none()
            || output.len() != self.served_bytes()
        {
            return Err(invalid("OBPC replay extent changed"));
        }
        source.seek(SeekFrom::Start(start))?;
        let mut prefix = [0; HEADER_BYTES + TAG_BYTES];
        source.read_exact(&mut prefix)?;
        if self.prefix != prefix {
            return Err(invalid("OBPC replay header or binding changed"));
        }
        for (&offset, row) in self
            .offsets
            .iter()
            .zip(output.chunks_exact_mut(self.row_bytes))
        {
            source.seek(SeekFrom::Start(start + offset as u64))?;
            source.read_exact(row)?;
        }
        Ok(())
    }
}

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
/// clear activations, and the served words and diagonals claimed for this tile.
pub struct ReplyCohort<'a> {
    pub context: PublicProjectionContext,
    pub activations: &'a [Vec<u16>],
    pub outputs: &'a [Vec<u16>],
    pub diagonals: &'a [Vec<i32>],
}

/// A cohort with its context digest and digit grids fixed.
struct Bound<'a> {
    binding: [u8; 64],
    /// Bytes of the raw frame: header, context digest and claims.
    prefix: usize,
    grids: Vec<Bf16DigitGrid>,
    activations: &'a [Vec<u16>],
    outputs: &'a [Vec<u16>],
    diagonals: &'a [Vec<i32>],
}

impl Bound<'_> {
    fn write_claims(&self, frame: &mut Vec<u8>) {
        frame.extend(self.binding);
        for (y, sums) in self.outputs.iter().zip(self.diagonals) {
            for w in y {
                frame.extend(w.to_le_bytes());
            }
            for n in sums {
                frame.extend(n.to_le_bytes());
            }
        }
    }

    /// The cohort's OBPC frame: packed diagonals (v2) when that is shorter than
    /// the raw frame (v1). Each cohort has exactly one such frame.
    fn frame(&self, rows: usize, cap: usize) -> Result<Vec<u8>, OboroError> {
        let mut frame = begin_frame(CLAIMS, 2, 0, cap)?;
        frame.reserve(self.prefix / 2);
        frame.extend(self.binding);
        let packed = self.outputs.iter().zip(self.diagonals).all(|(y, sums)| {
            for w in y {
                frame.extend(w.to_le_bytes());
            }
            packed::write(&mut frame, sums, sums.len() / rows, self.prefix)
        });
        if packed {
            let payload = (frame.len() - HEADER_BYTES) as u64;
            frame[8..16].copy_from_slice(&payload.to_le_bytes());
            return Ok(frame);
        }
        let mut frame = begin_frame(CLAIMS, 1, self.prefix - HEADER_BYTES, cap)?;
        self.write_claims(&mut frame);
        Ok(frame)
    }
}

/// SHA-512 of a claims frame as a tree of one fixed shape: four runs of its bytes
/// (the last takes the remainder) are hashed side by side, then their digests
/// with the length. Two frames with one digest give a SHA-512 collision.
fn frame_digest(frame: &[u8]) -> [u8; 64] {
    let quarter = frame.len() / 4;
    let (a, rest) = frame.split_at(quarter);
    let (b, rest) = rest.split_at(quarter);
    let (c, d) = rest.split_at(quarter);
    let mut h = Sha512::new();
    h.update(b"OBORO-OBPC-frame-v1");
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
            let stride = 2 + 4 * (self.weight_grid.len() + grid.len() - 1);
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

    /// Bytes occupied by the v2 header, context, serving words and diagonals.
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

    /// Check that every served word is the single rounding of its diagonals, then
    /// encode the cohort's frame. An opening absorbs the digest of these bytes.
    fn cohort_frame(&self, c: &Bound, cap: usize) -> Result<Vec<u8>, OboroError> {
        if c.outputs.len() != c.activations.len() || c.diagonals.len() != c.activations.len() {
            return Err(invalid("joint claims omit or add a position"));
        }
        let started = std::time::Instant::now();
        for ((&grid, y), sums) in c.grids.iter().zip(c.outputs).zip(c.diagonals) {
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
        let started = std::time::Instant::now();
        let frame = c.frame(self.rows, cap);
        profile::add(profile::CLAIMS_ENCODE, started);
        frame
    }

    /// Every cohort's frame digest, in order, and the frames themselves when
    /// `keep` asks for them. Workers only see immutable claims.
    #[allow(clippy::type_complexity)]
    fn claims_frames(
        &self,
        cohorts: &[Bound],
        workers: usize,
        cap: usize,
        keep: bool,
    ) -> Result<(Vec<[u8; 64]>, Vec<Vec<u8>>), OboroError> {
        let chunks = ordered_chunks(cohorts, workers, |chunk| {
            chunk
                .iter()
                .map(|c| {
                    let frame = self.cohort_frame(c, cap)?;
                    let started = std::time::Instant::now();
                    let digest = frame_digest(&frame);
                    profile::add(profile::CLAIMS_HASH, started);
                    Ok((digest, if keep { frame } else { Vec::new() }))
                })
                .collect::<Result<Vec<_>, OboroError>>()
        })?;
        Ok(chunks.into_iter().flatten().unzip())
    }

    /// Absorb every cohort's context and the digest of its claims frame, in order,
    /// before any challenge. A reply-wide statement (`replies > 0`) has its own
    /// domain and also binds the cohort count. One opening for several replies is a
    /// lockstep batch: its header selects `Regime B-Sync` and it binds how many
    /// replies it covers.
    fn prepare_joint(
        &self,
        cohorts: &[Bound],
        claims: &[[u8; 64]],
        replies: usize,
        workers: usize,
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
        let positions = cohorts
            .iter()
            .flat_map(|c| c.activations.iter().zip(&c.grids).zip(c.diagonals));
        let mut weighted = Vec::new();
        for (p, ((x, &grid), sums)) in positions.enumerate() {
            let lambda: F = if p == 0 {
                F::ONE
            } else {
                tr.squeeze_ext(ChallengePhase::Sumcheck, b"position-coefficient")?
            };
            weighted.push((lambda, x.as_slice(), grid, sums.as_slice()));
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
                let started = std::time::Instant::now();
                add_activation(&mut input, x, grid, &scaled)?;
                profile::add(profile::ACTIVATION_FOLD, started);
                let started = std::time::Instant::now();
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
        outputs: &'a [Vec<u16>],
        diagonals: &'a [Vec<i32>],
    ) -> Bound<'a> {
        Bound {
            binding: self.joint_context(context, activations, &layout.grids),
            prefix: layout.prefix,
            grids: layout.grids,
            activations,
            outputs,
            diagonals,
        }
    }

    /// Read the context digest, served words and diagonals that start a joint frame.
    #[allow(clippy::type_complexity)]
    fn read_claims(
        &self,
        cur: &mut oboro_core::WireCursor<'_>,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        layout: &Layout,
        packed: bool,
        frame_bytes: usize,
    ) -> Result<(Vec<Vec<u16>>, Vec<Vec<i32>>, Vec<usize>), OboroError> {
        if cur.read_digest512()? != self.joint_context(context, activations, &layout.grids) {
            return Err(invalid("joint projection binding mismatch"));
        }
        let mut outputs = Vec::with_capacity(activations.len());
        let mut diagonals = Vec::with_capacity(activations.len());
        let mut offsets = Vec::with_capacity(activations.len());
        for grid in &layout.grids {
            offsets.push(frame_bytes - cur.remaining());
            let words = cur.read_exact(self.rows * 2)?;
            outputs.push(
                words
                    .chunks_exact(2)
                    .map(|w| u16::from_le_bytes([w[0], w[1]]))
                    .collect(),
            );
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
        Ok((outputs, diagonals, offsets))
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
        let (outputs, diagonals, _) =
            self.read_claims(&mut cur, context, activations, &layout, false, bytes.len())?;
        let body = cur.read_exact(nested.max_obp_bytes)?;
        let cohort = [self.bind(context, layout, activations, &outputs, &diagonals)];
        let cap = limits.max_obp_bytes.min(MAX_FRAME);
        let (claims, _) = self.claims_frames(&cohort, 1, cap, false)?;
        let Prepared {
            mut transcript,
            rows,
            columns,
            value,
        } = self.prepare_joint(&cohort, &claims, 0, 1)?;
        self.claim(&rows, &columns, value)
            .verify_encoded(&mut transcript, body, &nested)?;
        Ok(outputs)
    }

    /// Parse one cohort's OBPC claims for this tile. Nothing returned here is
    /// authenticated until `verify_reply_opening` accepts every cohort together.
    #[allow(clippy::type_complexity)]
    pub fn read_cohort_claims(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        bytes: &[u8],
        limits: &WireLimits,
    ) -> Result<(Vec<Vec<u16>>, Vec<Vec<i32>>), OboroError> {
        let (outputs, diagonals, _) =
            self.read_cohort_with_layout(context, activations, bytes, limits)?;
        Ok((outputs, diagonals))
    }

    #[allow(clippy::type_complexity)]
    pub(crate) fn read_cohort_with_layout(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        bytes: &[u8],
        limits: &WireLimits,
    ) -> Result<(Vec<Vec<u16>>, Vec<Vec<i32>>, ReplyWordLayout), OboroError> {
        let version = if bytes.get(4) == Some(&2) { 2 } else { 1 };
        let mut cur = open_frame(bytes, CLAIMS, version, limits.max_obp_bytes.min(MAX_FRAME))?;
        let layout = self.joint_layout(activations, limits)?;
        if (version == 1 && bytes.len() != layout.prefix)
            || (version == 2 && bytes.len() >= layout.prefix)
        {
            return Err(invalid("wrong joint claims extent"));
        }
        let (outputs, diagonals, offsets) = self.read_claims(
            &mut cur,
            context,
            activations,
            &layout,
            version == 2,
            bytes.len(),
        )?;
        if cur.remaining() != 0 {
            return Err(invalid("trailing OBPC diagonal bytes"));
        }
        Ok((
            outputs,
            diagonals,
            ReplyWordLayout {
                prefix: bytes[..HEADER_BYTES + TAG_BYTES]
                    .try_into()
                    .expect("checked binding"),
                extent: bytes.len(),
                row_bytes: self.rows * 2,
                offsets,
            },
        ))
    }

    fn bind_reply<'a>(
        &self,
        cohorts: &'a [ReplyCohort<'a>],
        replies: usize,
        limits: &WireLimits,
    ) -> Result<Vec<Bound<'a>>, OboroError> {
        if !(1..=MAX_SESSION_REPLIES).contains(&replies)
            || !(replies..=replies * MAX_REPLY_COHORTS).contains(&cohorts.len())
        {
            return Err(invalid("invalid reply or cohort count"));
        }
        let positions = cohorts.iter().map(|c| c.activations.len()).sum();
        require_policy3_security(self.reply_interactive_error(positions)?)
            .map_err(VerifyError::from)?;
        cohorts
            .iter()
            .map(|c| {
                let layout = self.joint_layout(c.activations, limits)?;
                Ok(self.bind(&c.context, layout, c.activations, c.outputs, c.diagonals))
            })
            .collect()
    }

    /// Verify one OBPO v1 opening of this tile for every position of every
    /// cohort. All contexts and claims are absorbed before the first challenge.
    pub fn verify_reply_opening(
        &self,
        cohorts: &[ReplyCohort],
        opening: &[u8],
        limits: &WireLimits,
    ) -> Result<(), OboroError> {
        self.verify_session_opening(cohorts, 1, opening, limits)
    }

    /// Verify one opening of this tile for the cohorts of `replies` replies, in
    /// reply order. One reply takes OBPO v1. Several take OBPO v2, a lockstep
    /// batch: every reply's claims are absorbed before the first challenge.
    pub fn verify_session_opening(
        &self,
        cohorts: &[ReplyCohort],
        replies: usize,
        opening: &[u8],
        limits: &WireLimits,
    ) -> Result<(), OboroError> {
        let workers = if cfg!(feature = "parallel-reply") && cohorts.len() > 1 {
            std::thread::available_parallelism().map_or(1, |n| n.get().min(8))
        } else {
            1
        };
        self.verify_reply_opening_with_workers(cohorts, replies, opening, limits, workers)
    }

    pub(crate) fn verify_reply_opening_with_workers(
        &self,
        cohorts: &[ReplyCohort],
        replies: usize,
        opening: &[u8],
        limits: &WireLimits,
        workers: usize,
    ) -> Result<(), OboroError> {
        let bound = self.bind_reply(cohorts, replies, limits)?;
        let version = 1 + u8::from(replies > 1);
        let cap = limits.max_obp_bytes.min(MAX_FRAME);
        let mut cur = open_frame(opening, OPENING, version, cap)?;
        let nested = WireLimits {
            max_obp_bytes: cur.remaining(),
            ..*limits
        };
        self.validate_portable(&nested)?;
        let body = cur.read_exact(nested.max_obp_bytes)?;
        let (claims, _) = self.claims_frames(&bound, workers, cap, false)?;
        let Prepared {
            mut transcript,
            rows,
            columns,
            value,
        } = self.prepare_joint(&bound, &claims, replies, workers)?;
        Ok(self
            .claim(&rows, &columns, value)
            .verify_encoded(&mut transcript, body, &nested)?)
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
        let cohort = [self.bind(context, layout, activations, outputs, diagonals)];
        let (claims, _) = self.claims_frames(&cohort, 1, cap, false)?;
        let proof = self.prepare_joint(&cohort, &claims, 0, 1)?.open(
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
        cohorts: &[ReplyCohort],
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
        cohorts: &[ReplyCohort],
        replies: usize,
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        tree: &SaltedMerkleTree512,
        source: &dyn SourceColumns,
        successor_salts: Vec<Vec<[u8; 64]>>,
        limits: &WireLimits,
        start_encoding: impl FnOnce(),
    ) -> Result<(Vec<Vec<u8>>, Vec<u8>), OboroError> {
        let bound = self.bind_reply(cohorts, replies, limits)?;
        let cap = limits.max_obp_bytes.min(MAX_FRAME);
        let nested = WireLimits {
            max_obp_bytes: cap - HEADER_BYTES,
            ..*limits
        };
        self.validate_portable(&nested)?;
        let (claims, frames) = self.claims_frames(&bound, 1, cap, true)?;
        let proof = self
            .prepare_joint(&bound, &claims, replies, 1)?
            .open_selected(self, backend, packed_weights, tree, source, successor_salts)?;
        start_encoding();
        let body = proof.encode(&self.levels, &self.source_ids, SourceKind::M31, &nested)?;
        let mut opening = begin_frame(OPENING, 1 + u8::from(replies > 1), body.len(), cap)?;
        opening.extend(body);
        Ok((frames, opening))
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
    fn replay_reads_served_words_at_authenticated_offsets_in_an_archive() {
        let mut frame = vec![17; HEADER_BYTES + TAG_BYTES];
        frame.extend([1, 2, 3, 4]);
        frame.extend([0xaa; 16]); // Four diagonal coefficients in the first position.
        frame.extend([5, 6, 7, 8]);
        frame.extend([0xbb; 24]);
        let view = ReplyWordLayout {
            prefix: frame[..80].try_into().unwrap(),
            extent: frame.len(),
            row_bytes: 4,
            offsets: vec![80, 100],
        };
        let extent = frame.len() as u64;
        let start = 13;
        let mut archive = vec![0x42; start as usize];
        archive.extend(&frame);
        archive.extend([9; 32]);
        let read = |archive: &[u8], extent, out: &mut [u8]| {
            view.read_from(std::io::Cursor::new(archive), start, extent, out)
        };
        let mut out = [0; 8];
        read(&archive, extent, &mut out).unwrap();
        assert_eq!(out, [1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(read(&archive, extent + 1, &mut out).is_err());
        assert!(read(&archive, extent, &mut out[..7]).is_err());
        assert!(read(&archive[..start as usize + 100], extent, &mut out).is_err());
        archive[start as usize + HEADER_BYTES] ^= 1;
        assert!(read(&archive, extent, &mut out).is_err());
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
}
