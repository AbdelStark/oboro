//! Public proof of one BF16 projection with a registered radix-128 digit matrix.
//! The internal PCS transcript runs over Ext16. The verifier checks single rounding
//! from public integer contractions. This component has its own transcript domain.
//!
//! Registration must authenticate the complete conversion from the identified raw
//! checkpoint to a correctly encoded, zero-padded digit matrix. In particular,
//! the digit weights 1,z,z²,… are correlated; the initial commitment is known to
//! be a codeword by registration. Recursive successor folds use fresh challenges.
//!
//! Portable public receipts use the caller's registry and request context. The
//! verifier admits an entire receipt under `WireLimits::max_obp_bytes` (32 MiB
//! by default). It builds at most 2²⁰ initial Ext16 column weights, or 64 MiB.
//! A registered m=18 source uses 16 MiB for that table.

use crate::OboroError;
use oboro_core::{
    ArithmeticProfile, ChallengePhase, Ext16M31 as F, ObroHeader, RegimeFlags, Sha512,
    Transcript512, TranscriptError, WireLimits, M31,
};
#[cfg(feature = "proving")]
use oboro_cuda::GpuKernelBackend;
use oboro_ir::native_fp::{Bf16DigitGrid, Bf16ProjectionContractions, MAX_NATIVE_DOT_LEN};
use oboro_pcs::interlevel::{
    require_composed_recursive_budget, PublicRecursiveClaim, PublicRecursiveProof, SourceKind,
};
#[cfg(feature = "proving")]
use oboro_pcs::SaltedMerkleTree512;
use oboro_pcs::{wire::VerifyError, LigeritoLevelSpec};
#[cfg(feature = "proving")]
use oboro_prover::{
    encode_circle_extension_rows, native_projection::Bf16ResidentSource, StreamedCircleRows,
};

pub mod batched_obpo;
mod joint;
pub mod obrs_packed;
pub mod obry_packed;
mod packed;
pub use oboro_pcs::public_profile as profile;
pub mod slices;
pub mod stage_b;
pub mod stage_b_batch;
pub mod stage_b_chain;
pub mod stage_b_swiglu;
pub mod stage_b_unary;
pub mod succinct;
mod wire;
pub use batched_obpo::{
    batched_obpo_interactive_error, decode_obpb_v1, optimal_batched_weight_tail,
    policy3_weight_anchor_levels, policy3_weight_l0_level, verify_batched_obpo,
    BatchedObpoTileVerifier, BatchedObpoVerifiedSummary, OBPB_MAGIC, OBPB_VERSION,
};
#[cfg(feature = "proving")]
pub use batched_obpo::{prove_batched_obpo, BatchedObpoTileProver};
pub(crate) use joint::{raw_claims_frame_digest, SharedCohortActivations, CLAIMS_PACKED_VERSION};
pub use joint::{ClaimsReader, ReplyClaims, MAX_REPLY_COHORTS, MAX_SESSION_REPLIES};
pub use obrs_packed::{
    decode_mu_sparse_compact, encode_mu_sparse_compact, encode_mu_sparse_compact_into,
    optimal_witness_pcs_schedule, read_ext16_packed31, read_mu_sparse_compact,
    write_ext16_packed31, CompactCubicRound, CompactFractionLayerProof, CompactQuadRound,
    CompactRangeLookupGkrProof, EXT16_PACKED_BYTES, MAX_MU_COUNT, MAX_MU_TABLE_LEN,
};
pub use obry_packed::{
    decode_obry_v2, decode_obry_v2_into, encode_obry_v2, encode_obry_v2_into, obry_v2_frame_digest,
    OBRY_PACKED_VERSION,
};
pub use wire::PublicProjectionContext;

/// Supplied independently by the verifier's checkpoint registry. Source rows
/// are indexed by (weight digit, high output bits) and columns by (low output
/// bits, input coordinate), with the last index contiguous. Each dimension is
/// zero-padded to the next power of two. Level zero consists of M31 cells.
#[derive(Clone, Debug)]
pub struct Bf16ProjectionAnchor {
    pub root: [u8; 64],
    pub raw_sha512: [u8; 64],
    pub weight_grid: Bf16DigitGrid,
    pub rows: usize,
    pub k: usize,
    pub low_output_bits: u32,
    pub levels: Vec<LigeritoLevelSpec>,
    pub source_ids: Vec<u32>,
}

/// One clear activation, its independently specified serving output and the
/// prover's signed public integer contractions in (output, weight digit,
/// activation digit) order. Every output participates in the reduction.
pub struct PublicBf16Projection<'a> {
    pub anchor: &'a Bf16ProjectionAnchor,
    pub activation: &'a [u16],
    pub output_bits: &'a [u16],
    pub pair_sums: &'a [i32],
}

struct Prepared {
    transcript: Transcript512,
    rows: Vec<F>,
    columns: Vec<F>,
    value: F,
}

impl Bf16ProjectionAnchor {
    fn claim<'a>(
        &'a self,
        rows: &'a [F],
        columns: &'a [F],
        value: F,
    ) -> PublicRecursiveClaim<'a, F> {
        PublicRecursiveClaim {
            levels: &self.levels,
            source_ids: &self.source_ids,
            source_kind: SourceKind::M31,
            root: self.root,
            row_weights: rows,
            running_weights: columns,
            value,
        }
    }

    fn row_bits(&self) -> Result<u32, OboroError> {
        let invalid = || VerifyError::InvalidPolicy {
            reason: "projection dimensions disagree with registered digit matrix",
        };
        let row_bits = self
            .rows
            .checked_next_power_of_two()
            .ok_or_else(invalid)?
            .ilog2();
        if self.rows == 0
            || !(1..=MAX_NATIVE_DOT_LEN).contains(&self.k)
            || self.low_output_bits > row_bits
            || !(2..=9).contains(&self.levels.len())
            || self.source_ids.len() != self.levels.len()
        {
            return Err(invalid().into());
        }
        let first = &self.levels[0];
        let row_log =
            self.weight_grid.len().next_power_of_two().ilog2() + row_bits - self.low_output_bits;
        let col_log = self.k.next_power_of_two().ilog2() + self.low_output_bits;
        if first.log_rows != row_log
            || first.log_cols != col_log
            || !1usize
                .checked_shl(row_log)
                .is_some_and(|n| n <= WireLimits::default().max_active_rows as usize)
        {
            return Err(invalid().into());
        }
        Ok(row_bits)
    }
}

fn digest<const N: usize>(words: impl Iterator<Item = [u8; N]>) -> [u8; 64] {
    let mut hash = Sha512::new();
    // Hash whole blocks: one call per word costs more than the compression.
    let mut block = [0u8; 4096];
    let mut used = 0;
    for word in words {
        if used + N > block.len() {
            hash.update_with::<crate::PublicWordCompressor>(&block[..used]);
            used = 0;
        }
        block[used..used + N].copy_from_slice(&word);
        used += N;
    }
    hash.update_with::<crate::PublicWordCompressor>(&block[..used]);
    hash.finalize()
}

/// Per-position word digests. The caller retains the original absorption order.
fn row_digests<T: Copy, const N: usize>(
    rows: &[Vec<T>],
    encode: fn(T) -> [u8; N],
) -> Vec<[u8; 64]> {
    let scalar = |row: &Vec<T>| digest(row.iter().copied().map(encode));
    #[cfg(feature = "simd-sha512")]
    if matches!(
        crate::PublicWordCompressor::backend(),
        oboro_sha512_simd::Sha512Backend::Avx2
    ) {
        let mut results = Vec::with_capacity(rows.len());
        let mut groups = rows.chunks_exact(4);
        for group in &mut groups {
            let messages: [Vec<u8>; 4] = core::array::from_fn(|i| {
                // The checked cohort extent bounds these four public row copies.
                let mut bytes = Vec::with_capacity(group[i].len() * N);
                for &word in &group[i] {
                    bytes.extend_from_slice(&encode(word));
                }
                bytes
            });
            results.extend(oboro_core::sha512::sha512_four_with::<
                crate::PublicWordCompressor,
            >(messages.each_ref().map(Vec::as_slice)));
        }
        results.extend(groups.remainder().iter().map(scalar));
        return results;
    }
    rows.iter().map(scalar).collect()
}

fn equality(tr: &mut Transcript512, bits: u32, label: &[u8]) -> Result<Vec<F>, TranscriptError> {
    let mut table = vec![F::ONE];
    for _ in 0..bits {
        let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, label)?;
        let len = table.len();
        table.resize(2 * len, F::ZERO);
        let (lo, hi) = table.split_at_mut(len);
        for (a, b) in lo.iter_mut().zip(hi) {
            *b = *a * r;
            *a -= *b;
        }
    }
    Ok(table)
}

fn powers(base: F, count: usize) -> Vec<F> {
    std::iter::successors(Some(F::ONE), |&previous| Some(previous * base))
        .take(count)
        .collect()
}

impl PublicBf16Projection<'_> {
    fn bind_statement(
        &self,
        input_grid: Bf16DigitGrid,
        binding: Option<&[u8; 64]>,
    ) -> Result<Transcript512, TranscriptError> {
        let a = self.anchor;
        let domain: &[u8] = if binding.is_some() {
            b"OBORO-public-bf16-digit-projection-ext16-v2"
        } else {
            b"OBORO-public-bf16-digit-projection-ext16-v1"
        };
        let mut tr = Transcript512::new(domain);
        let flags = RegimeFlags::from_bits_checked(0).expect("public digit projection");
        let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0);
        tr.absorb_wire_header(&header.encode())?;
        if let Some(binding) = binding {
            tr.absorb_digest(b"registered-projection-request", binding)?;
        }
        tr.absorb_phase1_root(b"registered-digit-codeword", &a.root)?;
        tr.absorb_digest(b"raw-bf16-checkpoint-tensor", &a.raw_sha512)?;
        tr.absorb_u64(b"outputs", a.rows as u64)?;
        tr.absorb_u64(b"input-width", a.k as u64)?;
        tr.absorb_u64(b"low-output-bits", u64::from(a.low_output_bits))?;
        for grid in [a.weight_grid, input_grid] {
            tr.absorb_bytes(b"grid-binary-exponent", &grid.exponent().to_le_bytes())?;
            tr.absorb_u64(b"grid-radix-128-digits", grid.len() as u64)?;
        }
        tr.absorb_u64(b"pcs-level-count", a.levels.len() as u64)?;
        for (l, id) in a.levels.iter().zip(&a.source_ids) {
            tr.absorb_bytes(b"source-id", &id.to_le_bytes())?;
            tr.absorb_bytes(b"level", &[l.level])?;
            tr.absorb_u64(b"log-rows", u64::from(l.log_rows))?;
            tr.absorb_u64(b"log-cols", u64::from(l.log_cols))?;
            tr.absorb_u64(b"blowup-bits", u64::from(l.blowup_bits))?;
            tr.absorb_u64(b"queries", l.q_queries as u64)?;
            tr.absorb_u64(b"cap-depth", u64::from(l.cap_depth))?;
        }
        tr.absorb_digest(
            b"activation-bf16-le16",
            &digest(self.activation.iter().map(|v| v.to_le_bytes())),
        )?;
        tr.absorb_digest(
            b"output-bf16-le16",
            &digest(self.output_bits.iter().map(|v| v.to_le_bytes())),
        )?;
        tr.absorb_digest(
            b"digit-pair-sums-le32",
            &digest(self.pair_sums.iter().map(|v| v.to_le_bytes())),
        )?;
        Ok(tr)
    }

    fn prepare(&self, binding: Option<&[u8; 64]>) -> Result<Prepared, OboroError> {
        let a = self.anchor;
        let row_bits = a.row_bits()?;
        if self.activation.len() != a.k || self.output_bits.len() != a.rows {
            return Err(VerifyError::InvalidPolicy {
                reason: "public activation or output shape mismatch",
            }
            .into());
        }
        let input_grid = Bf16DigitGrid::from_words(self.activation)?;
        let dw = a.weight_grid.len();
        let dx = input_grid.len();
        Bf16ProjectionContractions::verify_outputs(
            a.weight_grid,
            input_grid,
            a.k,
            a.rows,
            self.pair_sums,
            self.output_bits,
        )?;
        // The residual is multilinear in the output bits and has degrees
        // dw-1 and dx-1 in the two independent digit-compression variables.
        let degree = row_bits + (dw - 1) as u32 + (dx - 1) as u32;
        require_composed_recursive_budget::<F>(&a.levels, degree)?;

        let mut tr = self.bind_statement(input_grid, binding)?;
        let lo = equality(&mut tr, a.low_output_bits, b"low-output-coordinate")?;
        let hi = equality(
            &mut tr,
            row_bits - a.low_output_bits,
            b"high-output-coordinate",
        )?;
        let z = powers(
            tr.squeeze_ext(ChallengePhase::Sumcheck, b"weight-digit-point")?,
            dw,
        );
        let t = powers(
            tr.squeeze_ext(ChallengePhase::Sumcheck, b"activation-digit-point")?,
            dx,
        );

        let mut rows: Vec<F> = z
            .iter()
            .flat_map(|&p| hi.iter().map(move |&h| p * h))
            .collect();
        rows.resize(dw.next_power_of_two() * hi.len(), F::ZERO);

        let mut digits = vec![0i8; dx];
        let mut input = vec![F::ZERO; a.k.next_power_of_two()];
        for (out, &word) in input.iter_mut().zip(self.activation) {
            input_grid.digits(word, &mut digits)?;
            for (&digit, &p) in digits.iter().zip(&t) {
                *out += p.scale_m31(M31::from_i64(i64::from(digit)));
            }
        }
        let columns = lo
            .iter()
            .flat_map(|&l| input.iter().map(move |&v| l * v))
            .collect();

        let pair_weights: Vec<F> = z
            .iter()
            .flat_map(|&w| t.iter().map(move |&x| w * x))
            .collect();
        let mut value = F::ZERO;
        for (out, pairs) in self.pair_sums.chunks_exact(dw * dx).enumerate() {
            let at_digits = pairs
                .iter()
                .zip(&pair_weights)
                .fold(F::ZERO, |s, (&n, &p)| {
                    s + p.scale_m31(M31::from_i64(i64::from(n)))
                });
            value += at_digits * lo[out % lo.len()] * hi[out / lo.len()];
        }
        Ok(Prepared {
            transcript: tr,
            rows,
            columns,
            value,
        })
    }

    /// Prove with the registered source's packed signed digit coefficients and
    /// its authenticated encoded columns. The backend folds level zero by GEMV
    /// and encodes each successor by Circle FFT.
    #[cfg(feature = "proving")]
    pub fn prove(
        &self,
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<Vec<[u8; 64]>>,
    ) -> Result<PublicRecursiveProof<F>, OboroError> {
        self.open_bound(
            None,
            backend,
            packed_weights,
            tree,
            columns,
            successor_salts,
        )
    }

    #[cfg(feature = "proving")]
    fn open_bound(
        &self,
        binding: Option<&[u8; 64]>,
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<Vec<[u8; 64]>>,
    ) -> Result<PublicRecursiveProof<F>, OboroError> {
        self.prepare(binding)?.open(
            self.anchor,
            None,
            backend,
            packed_weights,
            tree,
            columns,
            successor_salts,
        )
    }

    /// Check every rounded result and authenticate the complete compressed
    /// matrix contraction against the caller's independent source anchor.
    pub fn verify(&self, proof: &PublicRecursiveProof<F>) -> Result<(), OboroError> {
        let Prepared {
            mut transcript,
            rows,
            columns,
            value,
        } = self.prepare(None)?;
        Ok(self
            .anchor
            .claim(&rows, &columns, value)
            .verify(&mut transcript, proof)?)
    }
}

/// The registered source columns an opening reads once its indices are fixed.
#[cfg(feature = "proving")]
pub trait SourceColumns {
    /// The columns at the given codeword indices, in the given order.
    fn select(&self, indices: &[usize]) -> Result<Vec<Vec<M31>>, OboroError>;
}

/// A whole column table.
#[cfg(feature = "proving")]
impl SourceColumns for &[Vec<M31>] {
    fn select(&self, indices: &[usize]) -> Result<Vec<Vec<M31>>, OboroError> {
        let column = |&i: &usize| {
            self.get(i).cloned().ok_or(VerifyError::InvalidPolicy {
                reason: "opened index lies outside the source column table",
            })
        };
        Ok(indices.iter().map(column).collect::<Result<_, _>>()?)
    }
}

/// A source whose codeword stays with the backend, which re-encodes to read it.
#[cfg(feature = "proving")]
impl SourceColumns for (&Bf16ResidentSource, &dyn GpuKernelBackend) {
    fn select(&self, indices: &[usize]) -> Result<Vec<Vec<M31>>, OboroError> {
        Ok(self.0.columns(self.1, indices)?)
    }
}

#[cfg(feature = "proving")]
fn checked_weight_gemv(
    backend: &dyn GpuKernelBackend,
    rows: &[F],
    packed: &[i8],
    width: usize,
) -> Result<Vec<F>, oboro_cuda::CudaError> {
    let folded = backend.tensor_core_split_gemv_ext16(rows, packed, width)?;
    if folded.len() != width {
        return Err(oboro_cuda::CudaError::InvalidKernelShape {
            reason: "weight GEMV output width disagrees with tile",
        });
    }
    Ok(folded)
}

/// Open a public projection using the backend's Circle encoding route.
/// Only large nonterminal successors can use the two-pass device path.
#[cfg(feature = "proving")]
fn open_with_backend(
    claim: &PublicRecursiveClaim<'_, F>,
    transcript: &mut Transcript512,
    folded: &[F],
    tree: &SaltedMerkleTree512,
    select: impl FnMut(&[usize]) -> Result<Vec<Vec<M31>>, OboroError>,
    successor_salts: Vec<Vec<[u8; 64]>>,
    backend: &dyn GpuKernelBackend,
) -> Result<PublicRecursiveProof<F>, OboroError> {
    claim.open_selected_with_sources(
        transcript,
        folded,
        tree,
        select,
        successor_salts,
        |log, width, row| Ok(encode_circle_extension_rows(backend, log, width, row)?),
        |level, row| match StreamedCircleRows::prepare(backend, level, row)? {
            Some(source) => Ok(Some(Box::new(source))),
            None => Ok(None),
        },
    )
}

#[cfg(feature = "proving")]
enum SelectedWeights<'a> {
    Full(&'a [i8], &'a dyn SourceColumns),
    Streamed(oboro_prover::native_projection::Bf16SourceRows<'a>),
}

#[cfg(feature = "proving")]
impl Prepared {
    #[allow(clippy::too_many_arguments)]
    fn open(
        self,
        anchor: &Bf16ProjectionAnchor,
        indexed_terminal: Option<F>,
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        tree: &SaltedMerkleTree512,
        columns: &[Vec<M31>],
        successor_salts: Vec<Vec<[u8; 64]>>,
    ) -> Result<PublicRecursiveProof<F>, OboroError> {
        if columns.len() != 1usize << tree.depth() {
            return Err(VerifyError::InvalidPolicy {
                reason: "incorrect source column count",
            }
            .into());
        }
        self.open_selected(
            anchor,
            indexed_terminal,
            backend,
            tree,
            SelectedWeights::Full(packed_weights, &columns),
            successor_salts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn open_selected(
        self,
        anchor: &Bf16ProjectionAnchor,
        indexed_terminal: Option<F>,
        backend: &dyn GpuKernelBackend,
        tree: &SaltedMerkleTree512,
        source: SelectedWeights<'_>,
        successor_salts: Vec<Vec<[u8; 64]>>,
    ) -> Result<PublicRecursiveProof<F>, OboroError> {
        let Prepared {
            mut transcript,
            rows,
            columns: weights,
            value: _,
        } = self;
        let (height, digits) = match &source {
            SelectedWeights::Full(packed, _) => (rows.len(), *packed),
            SelectedWeights::Streamed(view) => view.digits(),
        };
        if rows.len() != tree.active_rows() as usize
            || height > rows.len()
            || height.checked_mul(weights.len()) != Some(digits.len())
        {
            return Err(VerifyError::InvalidPolicy {
                reason: "incorrect packed digit matrix size",
            }
            .into());
        }
        let started = profile::start();
        let folded = checked_weight_gemv(backend, &rows[..height], digits, weights.len())?;
        profile::add(profile::WEIGHT_GEMV, started);
        // The first recursive round checks the indexed terminal against the folded source.
        let value = if let Some(terminal) = indexed_terminal {
            terminal
        } else if !cfg!(miri) && folded.len() >= 16_384 {
            let workers = std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16)
                .min(folded.len() / 8_192)
                .max(1);
            if workers <= 1 {
                F::dot(&folded, &weights)
            } else {
                let chunk = folded.len().div_ceil(workers);
                let partials: Vec<F> = std::thread::scope(|scope| {
                    let handles: Vec<_> = folded
                        .chunks(chunk)
                        .zip(weights.chunks(chunk))
                        .map(|(fc, wc)| scope.spawn(move || F::dot(fc, wc)))
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                        .collect()
                });
                partials.into_iter().fold(F::ZERO, |sum, p| sum + p)
            }
        } else {
            F::dot(&folded, &weights)
        };
        let started = profile::start();
        let proof = open_with_backend(
            &anchor.claim(&rows, &weights, value),
            &mut transcript,
            &folded,
            tree,
            |indices| match &source {
                SelectedWeights::Full(_, selected) => selected.select(indices),
                SelectedWeights::Streamed(view) => Ok(view.columns(backend, indices)?),
            },
            successor_salts,
            backend,
        );
        profile::add(profile::LIGERITO, started);
        proof
    }
}

#[cfg(test)]
mod tests;
