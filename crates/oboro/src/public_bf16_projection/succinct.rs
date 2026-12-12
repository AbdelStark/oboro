//! End-to-end Stage A succinct BF16 single-rounding proofs (`OBRY` v2 + `OBRS` v2 + `OBPO` v3,
//! RFC-0015), replacing `OBPC` v2 per-output diagonal frames with canonical bitplane-packed
//! served outputs, compact Circle-Ligerito witness commitments, unified rounding sumcheck, and
//! `Q49-1r` binary fraction-tree GKR range proofs.

#[cfg(feature = "proving")]
use super::obrs_packed::{encode_mu_sparse_compact_into, write_ext16_packed31, write_gkr_packed31};
use super::obrs_packed::{
    optimal_witness_pcs_schedule, read_ext16_packed31, read_gkr_packed31, read_mu_sparse_compact,
    EXT16_PACKED_BYTES,
};
#[cfg(feature = "proving")]
use super::obry_packed::encode_obry_v2;
use super::obry_packed::{decode_obry_v2, obry_v2_frame_digest};
#[cfg(feature = "proving")]
use super::wire::check_size;
use super::wire::{begin_frame, invalid, open_frame, HEADER_BYTES};
use super::*;
use oboro_core::{transcript::round_error_up, ExtensionField, Sha512, WireCursor, WireLimits};
#[cfg(feature = "proving")]
use oboro_ir::native_fp::carry_collapse::{
    build_carry_collapse_witness_borrowed, prove_succinct_bf16_rounding, CarryCollapseWitness,
};
use oboro_ir::native_fp::carry_collapse::{
    build_eq_table_lsb, powers, verify_succinct_bf16_rounding, CarryRegime, FractionLayerProof,
    FractionPair, PublicServedOutputOracle, RangeLookupGkrProof, RoundingOutputOracle,
    SuccinctRoundingProof, MAX_CARRY_DEPTH, MAX_LOOKUP_PARTITION_SIZE, RANGE14_TABLE_LEN,
    RANGE16_TABLE_LEN,
};
use oboro_pcs::interlevel::{
    composed_recursive_error, validate_recursive_geometry, validate_recursive_geometry_compact,
};
use oboro_pcs::udr::require_policy3_security;
#[cfg(feature = "proving")]
use oboro_pcs::CircleFftPlan;
use oboro_pcs::CompactL0Layout;

const OBRY_MAGIC: [u8; 4] = *b"OBRY";
const OBRS_MAGIC: [u8; 4] = *b"OBRS";
const OBPO_MAGIC: [u8; 4] = *b"OBPO";
const MAX_FRAME_BYTES: usize = 32 << 20;
// Wide23 stores both limbs of every carry in addition to the residuals, top and aux.
const MAX_WITNESS_COLS: usize = 2 * (MAX_CARRY_DEPTH - 1) + (MAX_CARRY_DEPTH - 1) / 2 + 2;
const MAX_SPARSITY_ENTRIES: usize = RANGE16_TABLE_LEN;
const MAX_SUCCINCT_POSITIONS: usize = MAX_SESSION_REPLIES * MAX_REPLY_COHORTS * 32;

/// Complete Stage A succinct receipt bundle for one registered weight tile over `P` positions:
/// - `obry`: raw served BF16 outputs `Y[p, 0..R]` (`2 * P * R` bytes; zero diagonals),
/// - `obrs`: succinct carry-collapse proof + Circle-Ligerito witness opening,
/// - `obpo`: registered weight-tile recursive opening (`OBPO` v3) bound to `V_W`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuccinctProjectionReceipt {
    pub obry: Vec<u8>,
    pub obrs: Vec<u8>,
    pub obpo: Vec<u8>,
}

/// Encodes `OBRY` v1: 16-byte header + raw little-endian finite BF16 served outputs.
pub fn encode_obry_v1(
    served_outputs: &[Vec<u16>],
    rows: usize,
    cap: usize,
) -> Result<Vec<u8>, OboroError> {
    if served_outputs.is_empty() || rows == 0 {
        return Err(invalid("empty OBRY v1 output statement"));
    }
    let payload_bytes = served_outputs
        .len()
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| invalid("OBRY v1 payload size overflow"))?;
    let mut frame = begin_frame(OBRY_MAGIC, 1, payload_bytes, cap)?;
    for row in served_outputs {
        if row.len() != rows {
            return Err(invalid("OBRY v1 position row width differs from tile rows"));
        }
        for &w in row {
            if w & 0x7F80 == 0x7F80 {
                return Err(invalid("non-finite BF16 word rejected in OBRY v1"));
            }
            frame.extend_from_slice(&w.to_le_bytes());
        }
    }
    Ok(frame)
}

/// Decodes and validates an `OBRY` v1 served-output frame fail-closed.
pub fn decode_obry_v1(
    bytes: &[u8],
    positions: usize,
    rows: usize,
    cap: usize,
) -> Result<Vec<Vec<u16>>, OboroError> {
    if positions == 0 || rows == 0 {
        return Err(invalid("invalid OBRY v1 dimensions"));
    }
    let mut cur = open_frame(bytes, OBRY_MAGIC, 1, cap)?;
    let expected = positions
        .checked_mul(rows)
        .and_then(|n| n.checked_mul(2))
        .ok_or_else(|| invalid("OBRY v1 payload size overflow"))?;
    if cur.remaining() != expected {
        return Err(invalid(
            "OBRY v1 payload length differs from statement dimensions",
        ));
    }
    let mut out = Vec::with_capacity(positions);
    for _ in 0..positions {
        let slice = cur.read_exact(rows * 2)?;
        let mut row = Vec::with_capacity(rows);
        for chunk in slice.chunks_exact(2) {
            let word = u16::from_le_bytes([chunk[0], chunk[1]]);
            if word & 0x7F80 == 0x7F80 {
                return Err(invalid("non-finite BF16 word rejected in OBRY v1"));
            }
            row.push(word);
        }
        out.push(row);
    }
    cur.ensure_empty(None)?;
    Ok(out)
}

/// 4-run parallel SHA-512 tree digest of a canonical `OBRY` v1 frame (`OBORO-OBRY-frame-v1`).
///
/// Pin this digest in Pass 1 (causal graph replay) and pass it into Pass 2
/// (`verify_succinct_projection`) to block dual-pass TOCTOU frame swaps.
pub fn obry_frame_digest(frame: &[u8]) -> [u8; 64] {
    let quarter = frame.len() / 4;
    let (a, rest) = frame.split_at(quarter);
    let (b, rest) = rest.split_at(quarter);
    let (c, d) = rest.split_at(quarter);
    let mut h = Sha512::new();
    h.update(b"OBORO-OBRY-frame-v1");
    h.update(&(frame.len() as u64).to_le_bytes());
    for part in oboro_core::sha512::sha512_four_with::<crate::PublicWordCompressor>([a, b, c, d]) {
        h.update(&part);
    }
    h.finalize()
}

/// Combined Policy 3 interactive soundness error covering BOTH the registered weight tile opening
/// and the succinct rounding witness opening, enforcing `<= 2^{-360}` fail-closed.
pub fn succinct_projection_interactive_error(
    anchor: &Bf16ProjectionAnchor,
    positions: usize,
    wit_levels: &[LigeritoLevelSpec],
) -> Result<f64, OboroError> {
    if !(1..=MAX_SUCCINCT_POSITIONS).contains(&positions) {
        return Err(invalid("invalid succinct projection position count"));
    }
    let row_bits = anchor.row_bits()?;
    let pos_bits = positions.next_power_of_two().ilog2();
    // Weight carry-collapse identity degree: log2(P*) + log2(R*) + (M_max - 1).
    let weight_deg = pos_bits + row_bits + (MAX_CARRY_DEPTH as u32 - 1);
    let err_weight = composed_recursive_error::<F>(&anchor.levels, weight_deg)?;

    // Conservative witness algebraic degree: unified sumcheck + multi-point fold +
    // both binary fraction-tree GKR tables (depth <= 27 -> <= 1,161 rounds/tree) +
    // table poles, column RLC and both partition denominators (<= 2^27 each).
    let n = pos_bits + row_bits;
    let wit_deg = 5 * n
        + (MAX_CARRY_DEPTH as u32)
        + 4
        + 2 * n
        + 4
        + 65_535
        + 16_383
        + 2 * 1_161
        + MAX_WITNESS_COLS as u32
        + 2 * MAX_LOOKUP_PARTITION_SIZE as u32;
    let err_wit = composed_recursive_error::<F>(wit_levels, wit_deg)?;
    let total = round_error_up(err_weight + err_wit);
    require_policy3_security(total).map_err(VerifyError::from)?;
    Ok(total)
}

pub(super) fn joint_context_digest(
    anchor: &Bf16ProjectionAnchor,
    context: &PublicProjectionContext,
    activations: &[Vec<u16>],
    grids: &[Bf16DigitGrid],
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-OBPR2-context");
    h.update(&context.registry_sha512);
    h.update(&0u64.to_le_bytes());
    h.update(&context.request_sha512);
    h.update(&context.source_slot.to_le_bytes());
    h.update(&context.output_row_offset.to_le_bytes());
    h.update(&oboro_core::sha512(&anchor.canonical_payload()));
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

fn init_succinct_transcript(
    anchor: &Bf16ProjectionAnchor,
    hc: &[u8; 64],
    hy: &[u8; 64],
    positions: usize,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-succinct-bf16-rounding-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_phase1_root(b"registered-digit-codeword", &anchor.root)?;
    tr.absorb_u64(b"succinct-positions", positions as u64)?;
    tr.absorb_digest(b"joint-context", hc)?;
    tr.absorb_digest(b"served-outputs", hy)?;
    Ok(tr)
}

#[allow(clippy::too_many_arguments)]
fn init_obpo3_transcript(
    anchor: &Bf16ProjectionAnchor,
    hc: &[u8; 64],
    hy: &[u8; 64],
    wit_root: &[u8; 64],
    mu_stack_root: &[u8; 64],
    r_idx: &[F],
    z: F,
    v_w: F,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-obpo3-weight-opening-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_phase1_root(b"registered-digit-codeword", &anchor.root)?;
    tr.absorb_digest(b"joint-context", hc)?;
    tr.absorb_digest(b"served-outputs", hy)?;
    tr.absorb_digest(b"rounding-witness-root", wit_root)?;
    tr.absorb_digest(b"rounding-mu-stack-root", mu_stack_root)?;
    let mut bytes = Vec::with_capacity((r_idx.len() + 2) * F::WIRE_BYTES);
    for &c in r_idx {
        c.write_le_bytes(&mut bytes);
    }
    z.write_le_bytes(&mut bytes);
    v_w.write_le_bytes(&mut bytes);
    tr.absorb_bytes(b"obpo3-weight-statement", &bytes)?;
    Ok(tr)
}

/// Builds the weight opening's `(rows, cols)` vectors from multilinear `(r_idx, z)`.
///
/// Uses L1-tiled `fold_activations_tiled` (256-entry exponent LUT + pre-widened `[i64; 16]`
/// accumulation, zero `Ext16*Ext16` muls per activation word) and 8-wide SoA `Ext16M31::outer_product_into`.
pub(super) fn build_weight_opening_vectors(
    anchor: &Bf16ProjectionAnchor,
    activations: &[impl AsRef<[u16]>],
    grids: &[Bf16DigitGrid],
    r_idx: &[F],
    z: F,
) -> Result<(Vec<F>, Vec<F>), OboroError> {
    const MAX_I64_FOLD_POSITIONS: usize = 1_000_000;
    const _: () = assert!(
        MAX_I64_FOLD_POSITIONS as i128 * 2 * 127 * (oboro_core::M31_PRIME - 1) as i128
            <= i64::MAX as i128
    );
    let row_bits = anchor.row_bits()? as usize;
    let lo_bits = anchor.low_output_bits as usize;
    let pos_bits = activations.len().next_power_of_two().ilog2() as usize;
    if r_idx.len() != row_bits + pos_bits {
        return Err(invalid(
            "r_idx length disagrees with tile row and position bits",
        ));
    }
    let lo = build_eq_table_lsb(&r_idx[..lo_bits]);
    let hi = build_eq_table_lsb(&r_idx[lo_bits..row_bits]);
    let pos_eq = build_eq_table_lsb(&r_idx[row_bits..]);

    let dw = anchor.weight_grid.len();
    let dx_max = grids.iter().map(|g| g.len()).max().unwrap_or(1);
    let z_pows = powers(z, dw + dx_max);
    let mut rows = vec![F::ZERO; dw.next_power_of_two() * hi.len()];
    F::outer_product_into(&z_pows[..dw], &hi, &mut rows[..dw * hi.len()]);

    let k = anchor.k;
    let k_pow2 = k.next_power_of_two();
    let mut input = vec![F::ZERO; k_pow2];
    let pos_items: Vec<(F, &[u16], Bf16DigitGrid)> = pos_eq
        .iter()
        .zip(activations)
        .zip(grids)
        .map(|((&peq, x), &grid)| (peq, x.as_ref(), grid))
        .collect();
    if pos_items.len() <= MAX_I64_FOLD_POSITIONS {
        let workers = if cfg!(miri) || pos_items.len() < 16 {
            1
        } else {
            std::thread::available_parallelism()
                .map_or(1, |n| n.get())
                .min(16)
                .min(pos_items.len() / 8)
                .max(1)
        };
        let acc: Vec<[i64; 16]> = if workers <= 1 {
            let mut local = vec![[0i64; 16]; k];
            super::joint::fold_activations_tiled(&mut local, &pos_items, &z_pows)?;
            local
        } else {
            let chunk = pos_items.len().div_ceil(workers);
            let z_ref = &z_pows;
            let parts: Vec<Vec<[i64; 16]>> = std::thread::scope(|scope| {
                let handles: Vec<_> = pos_items
                    .chunks(chunk)
                    .map(|slice| {
                        scope.spawn(move || -> Result<Vec<[i64; 16]>, OboroError> {
                            let mut local = vec![[0i64; 16]; k];
                            super::joint::fold_activations_tiled(&mut local, slice, z_ref)?;
                            Ok(local)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                    .collect::<Result<Vec<_>, _>>()
            })?;
            let mut iter = parts.into_iter();
            let mut merged = iter.next().unwrap_or_else(|| vec![[0i64; 16]; k]);
            for part in iter {
                for (dst, src) in merged.iter_mut().zip(part) {
                    for j in 0..16 {
                        dst[j] += src[j];
                    }
                }
            }
            merged
        };
        for (dst, limbs) in input[..k].iter_mut().zip(acc) {
            *dst = F::from_m31_limbs(limbs.map(M31::from_i64));
        }
    } else {
        for chunk in pos_items.chunks(MAX_I64_FOLD_POSITIONS) {
            let mut local = vec![[0i64; 16]; k];
            super::joint::fold_activations_tiled(&mut local, chunk, &z_pows)?;
            for (dst, limbs) in input[..k].iter_mut().zip(local) {
                *dst += F::from_m31_limbs(limbs.map(M31::from_i64));
            }
        }
    }

    let mut cols = vec![F::ZERO; lo.len() * k_pow2];
    let op_workers = if cfg!(miri) || lo.len() < 4 || cols.len() < 8_192 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16)
            .min(lo.len() / 2)
            .max(1)
    };
    if op_workers <= 1 {
        F::outer_product_into(&lo, &input, &mut cols);
    } else {
        let rows_per = lo.len().div_ceil(op_workers);
        let input_ref = &input;
        std::thread::scope(|scope| {
            for (lo_c, out_c) in lo.chunks(rows_per).zip(cols.chunks_mut(rows_per * k_pow2)) {
                scope.spawn(move || F::outer_product_into(lo_c, input_ref, out_c));
            }
        });
    }
    Ok((rows, cols))
}

/// Builds a default Policy-3 (`<= 2^-360`) Circle-Ligerito witness PCS schedule for
/// `(num_cols, padded_rows)` with rate `1/4` (`blowup_bits = 2`, `q_queries = 900`,
/// balanced `L0` target `log_rows <= 7`, `cap_depth <= 6`, terminal `log_cols <= 6`).
/// Builds a deterministic, minimum-expected-byte witness Circle-Ligerito PCS schedule
/// satisfying unconditional Policy 3 (`D/3`, `<= 2^-372` per tile so all 336 Llama 3.1 8B tiles
/// union to `<= 2^-363.6 << 2^-360`, bounded at `max_l0_log_cols = 20`, `max_hi_blowup_bits = 2`).
pub fn default_witness_pcs_schedule(
    num_cols: usize,
    padded_rows: usize,
    base_source_id: u32,
) -> (Vec<LigeritoLevelSpec>, Vec<u32>) {
    if let Ok(opt) = optimal_witness_pcs_schedule(
        num_cols.max(1),
        padded_rows.max(1),
        base_source_id,
        20,
        2,
        372,
    ) {
        return opt;
    }
    let n = padded_rows.max(1).next_power_of_two().ilog2();
    let col_bits = num_cols.max(1).next_power_of_two().ilog2();
    let extra_hi = 7u32.saturating_sub(col_bits).min(n.saturating_sub(6));
    let low_bits = n.saturating_sub(extra_hi).clamp(3, 20);
    let high_bits = n.saturating_sub(low_bits);
    let mut levels = vec![LigeritoLevelSpec {
        level: 0,
        log_rows: col_bits + high_bits,
        log_cols: low_bits,
        blowup_bits: 2,
        cap_depth: 6.min(low_bits + 1),
        q_queries: 900,
    }];
    let mut cur_cols = low_bits;
    let mut lvl = 1u8;
    while cur_cols > 6 || lvl == 1 {
        let next_rows = if cur_cols <= 6 {
            cur_cols - 2
        } else {
            (cur_cols - 6).min(3)
        };
        let next_cols = cur_cols - next_rows;
        levels.push(LigeritoLevelSpec {
            level: lvl,
            log_rows: next_rows,
            log_cols: next_cols,
            blowup_bits: 2,
            cap_depth: 6.min(next_cols + 1),
            q_queries: 900,
        });
        cur_cols = next_cols;
        lvl += 1;
        if cur_cols <= 6 {
            break;
        }
    }
    let source_ids = (0..levels.len())
        .map(|i| base_source_id.wrapping_add(i as u32))
        .collect();
    (levels, source_ids)
}

/// Public, non-blinded L0 row occupancy for a Stage A carry-collapse witness matrix
/// (`num_cols` logical witness columns, each spanning `h_len = 2^{high_bits}` physical rows).
pub fn witness_compact_l0_layout(
    num_cols: usize,
    padded_rows: usize,
    wit_levels: &[LigeritoLevelSpec],
) -> Result<CompactL0Layout, OboroError> {
    let first = wit_levels
        .first()
        .ok_or_else(|| invalid("missing witness PCS levels"))?;
    let n = padded_rows.max(1).next_power_of_two().ilog2() as usize;
    let low_bits = first.log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    let h_len = 1usize << high_bits;
    let active_rows = 1u32
        .checked_shl(first.log_rows)
        .ok_or_else(|| invalid("witness PCS log_rows overflow"))?;
    let layout = CompactL0Layout {
        logical_digits: num_cols,
        high_stride: h_len,
        occupied_high: h_len,
    };
    layout.validate(active_rows)?;
    Ok(layout)
}

/// Validates witness PCS geometry against `(num_cols, padded_rows)` and returns
/// `(row_weights, col_weights)` for `PublicRecursiveClaim<F>`.
pub(super) fn witness_pcs_weights(
    num_cols: usize,
    padded_rows: usize,
    r_pcs: &[F],
    eta_col: F,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    limits: &WireLimits,
) -> Result<(Vec<F>, Vec<F>), OboroError> {
    validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;
    let n = padded_rows.ilog2() as usize;
    if r_pcs.len() != n {
        return Err(invalid("r_pcs dimension mismatch"));
    }
    let low_bits = wit_levels[0].log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    let col_bits = num_cols.next_power_of_two().ilog2() as usize;
    if wit_levels[0].log_rows as usize != col_bits + high_bits {
        return Err(invalid(
            "witness PCS log_rows disagrees with witness column/row geometry",
        ));
    }
    let eq_lo = build_eq_table_lsb(&r_pcs[..n.min(low_bits)]);
    let mut col_weights = vec![F::ZERO; 1usize << low_bits];
    col_weights[..eq_lo.len()].copy_from_slice(&eq_lo);

    let eq_hi = if high_bits == 0 {
        vec![F::ONE]
    } else {
        build_eq_table_lsb(&r_pcs[low_bits..])
    };
    let col_pows = powers(eta_col, num_cols);
    let h_len = eq_hi.len();
    let mut row_weights = vec![F::ZERO; (1usize << col_bits) * h_len];
    for (c, &cp) in col_pows.iter().enumerate() {
        for (h, &eh) in eq_hi.iter().enumerate() {
            row_weights[c * h_len + h] = cp * eh;
        }
    }
    Ok((row_weights, col_weights))
}

/// Encoded witness matrix coefficients, salted Merkle commitment, and codeword columns.
#[cfg(feature = "proving")]
pub struct WitnessCommitment {
    pub coeff_rows: Vec<Vec<M31>>,
    pub tree: SaltedMerkleTree512,
    pub encoded_columns: Vec<Vec<M31>>,
}

/// Shared parallel `M31` witness matrix commitment:
/// 1. Packs logical columns into physical `coeff_rows`.
/// 2. Runs parallel `forward_eval_m31_batch8` into a flat row-major codeword buffer.
/// 3. Runs L1-tiled parallel 8×64 transpose into flat column-major leaves and commits with
///    `SaltedMerkleTree512::build_from_leaves` (`hash_salted_leaves_flat` + `hash_merkle_layer`).
/// 4. Materializes `encoded_columns` in parallel chunks from the flat column buffer.
#[cfg(feature = "proving")]
pub(super) fn commit_m31_columns_matrix(
    cols: &[&[M31]],
    padded_rows: usize,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_id: u32,
    base_salts: Vec<[u8; 64]>,
) -> Result<WitnessCommitment, OboroError> {
    let num_cols = cols.len();
    let n = padded_rows.ilog2() as usize;
    let low_bits = wit_levels[0].log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    let col_bits = num_cols.next_power_of_two().ilog2() as usize;
    if wit_levels[0].log_rows as usize != col_bits + high_bits {
        return Err(invalid(
            "witness PCS log_rows disagrees with witness geometry",
        ));
    }
    let h_len = 1usize << high_bits;
    let phys_rows = (1usize << col_bits) * h_len;
    let phys_cols = 1usize << low_bits;
    let mut coeff_rows = vec![vec![M31::ZERO; phys_cols]; phys_rows];
    for (c, col) in cols.iter().enumerate() {
        for h in 0..h_len {
            let dst = &mut coeff_rows[c * h_len + h];
            let base = h << low_bits;
            let take = padded_rows.saturating_sub(base).min(phys_cols);
            dst[..take].copy_from_slice(&col[base..base + take]);
        }
    }
    let depth = wit_levels[0].log_cols + wit_levels[0].blowup_bits;
    let fft = CircleFftPlan::cached(depth).map_err(VerifyError::from)?;
    let domain = fft.domain_size();
    let active_rows = num_cols * h_len;

    let workers = if cfg!(miri) || domain < 256 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |w| w.get())
            .min(16)
    };

    // 1. Parallel batch-8 Circle FFT encoding into flat row-major `row_evals[active_rows * domain]`.
    let mut row_evals = vec![M31::ZERO; active_rows * domain];
    let encode_row_chunk = |start_row: usize, dst_rows: &mut [M31]| -> Result<(), VerifyError> {
        let count = dst_rows.len() / domain;
        let mut r = 0usize;
        if count >= 8 {
            let mut batch = vec![M31::ZERO; 8 * domain];
            while r + 8 <= count {
                batch.fill(M31::ZERO);
                for lane in 0..8 {
                    let src = &coeff_rows[start_row + r + lane];
                    batch[lane * domain..lane * domain + src.len()].copy_from_slice(src);
                }
                fft.forward_eval_m31_batch8(&mut batch)?;
                dst_rows[r * domain..(r + 8) * domain].copy_from_slice(&batch);
                r += 8;
            }
        }
        while r < count {
            fft.forward_eval_m31(
                &coeff_rows[start_row + r],
                &mut dst_rows[r * domain..(r + 1) * domain],
            )?;
            r += 1;
        }
        Ok(())
    };

    let fft_workers = workers.min(active_rows.div_ceil(8).max(1));
    if fft_workers <= 1 {
        encode_row_chunk(0, &mut row_evals)?;
    } else {
        let rows_per = active_rows.div_ceil(fft_workers).div_ceil(8) * 8;
        let coeff_ref = &coeff_rows;
        let fft_ref = &fft;
        std::thread::scope(|scope| {
            let handles: Vec<_> = row_evals
                .chunks_mut(rows_per * domain)
                .enumerate()
                .map(|(ci, dst_rows)| {
                    let start_row = ci * rows_per;
                    scope.spawn(move || -> Result<(), VerifyError> {
                        let count = dst_rows.len() / domain;
                        let mut r = 0usize;
                        if count >= 8 {
                            let mut batch = vec![M31::ZERO; 8 * domain];
                            while r + 8 <= count {
                                batch.fill(M31::ZERO);
                                for lane in 0..8 {
                                    let src = &coeff_ref[start_row + r + lane];
                                    batch[lane * domain..lane * domain + src.len()]
                                        .copy_from_slice(src);
                                }
                                fft_ref.forward_eval_m31_batch8(&mut batch)?;
                                dst_rows[r * domain..(r + 8) * domain].copy_from_slice(&batch);
                                r += 8;
                            }
                        }
                        while r < count {
                            fft_ref.forward_eval_m31(
                                &coeff_ref[start_row + r],
                                &mut dst_rows[r * domain..(r + 1) * domain],
                            )?;
                            r += 1;
                        }
                        Ok(())
                    })
                })
                .collect();
            for h in handles {
                h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))?;
            }
            Ok::<(), VerifyError>(())
        })
        .map_err(OboroError::from)?;
    }

    // 2. L1-tiled parallel transpose into flat column-major `flat_cols[domain * phys_rows]`.
    let mut flat_cols = vec![M31::ZERO; domain * phys_rows];
    let transpose_cols = |col_start: usize, dst_flat: &mut [M31]| {
        let col_count = dst_flat.len() / phys_rows;
        let mut r0 = 0usize;
        while r0 < active_rows {
            let r_end = (r0 + 8).min(active_rows);
            let mut c0 = 0usize;
            while c0 < col_count {
                let c_end = (c0 + 64).min(col_count);
                for r in r0..r_end {
                    let src_row = &row_evals[r * domain + col_start..];
                    for c in c0..c_end {
                        dst_flat[c * phys_rows + r] = src_row[c];
                    }
                }
                c0 = c_end;
            }
            r0 = r_end;
        }
    };
    let tr_workers = workers.min((domain / 256).max(1));
    if tr_workers <= 1 {
        transpose_cols(0, &mut flat_cols);
    } else {
        let cols_per = domain.div_ceil(tr_workers);
        std::thread::scope(|scope| {
            for (ci, dst_flat) in flat_cols.chunks_mut(cols_per * phys_rows).enumerate() {
                let col_start = ci * cols_per;
                scope.spawn(move || transpose_cols(col_start, dst_flat));
            }
        });
    }
    drop(row_evals);

    // 3. Flat 4-way AVX2 multi-threaded Merkle tree commitment (zero Vec<Vec> pointer chasing).
    let tree = SaltedMerkleTree512::build_from_leaves(
        wit_source_id,
        domain,
        phys_rows,
        base_salts,
        |id, rows, salts, leaves| {
            oboro_pcs::merkle_q44::hash_salted_leaves_flat(id, rows, 0, &flat_cols, salts, leaves);
            Ok::<(), oboro_pcs::MerkleError>(())
        },
        |prev, next| {
            oboro_pcs::merkle_q44::hash_merkle_layer(prev, next);
            Ok::<(), oboro_pcs::MerkleError>(())
        },
    )
    .map_err(VerifyError::from)?;

    // 4. Materialize `encoded_columns` in parallel chunks from contiguous `flat_cols`.
    let encoded_columns: Vec<Vec<M31>> = if tr_workers <= 1 {
        flat_cols
            .chunks_exact(phys_rows)
            .map(|c| c.to_vec())
            .collect()
    } else {
        let cols_per = domain.div_ceil(tr_workers);
        let chunks: Vec<Vec<Vec<M31>>> = std::thread::scope(|scope| {
            let handles: Vec<_> = flat_cols
                .chunks(cols_per * phys_rows)
                .map(|flat_chunk| {
                    scope.spawn(move || {
                        flat_chunk
                            .chunks_exact(phys_rows)
                            .map(|c| c.to_vec())
                            .collect::<Vec<Vec<M31>>>()
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e)))
                .collect()
        });
        let mut out = Vec::with_capacity(domain);
        for part in chunks {
            out.extend(part);
        }
        out
    };

    Ok(WitnessCommitment {
        coeff_rows,
        tree,
        encoded_columns,
    })
}

/// Folds `coeff_rows` against `row_weights` in parallel across column tiles using wrap-free
/// 4-product `u64` Mersenne accumulation (`4 * (p-1)^2 < 2^64`).
#[cfg(feature = "proving")]
pub(super) fn fold_witness_coeff_rows(
    coeff_rows: &[Vec<M31>],
    row_weights: &[F],
    phys_cols: usize,
) -> Vec<F> {
    let active: Vec<(&[M31], [u32; 16])> = coeff_rows
        .iter()
        .zip(row_weights)
        .filter(|(_, &rw)| rw != F::ZERO)
        .map(|(row, &rw)| (row.as_slice(), rw.to_m31_limbs().map(M31::value)))
        .collect();
    if active.is_empty() || phys_cols == 0 {
        return vec![F::ZERO; phys_cols];
    }
    let fold_range = |c0: usize, dst: &mut [F]| {
        let mask = u64::from(oboro_core::M31_PRIME);
        for (off, out) in dst.iter_mut().enumerate() {
            let c = c0 + off;
            let mut total = [0u64; 16];
            let mut rows_iter = active.chunks_exact(4);
            for grp in &mut rows_iter {
                let mut local = [0u64; 16];
                for &(row, w) in grp {
                    let v = u64::from(row[c].value());
                    if v != 0 {
                        for k in 0..16 {
                            local[k] += v * u64::from(w[k]);
                        }
                    }
                }
                for k in 0..16 {
                    let s = local[k];
                    total[k] += (s & mask) + ((s >> 31) & mask) + (s >> 62);
                }
            }
            let rem = rows_iter.remainder();
            if !rem.is_empty() {
                let mut local = [0u64; 16];
                for &(row, w) in rem {
                    let v = u64::from(row[c].value());
                    if v != 0 {
                        for k in 0..16 {
                            local[k] += v * u64::from(w[k]);
                        }
                    }
                }
                for k in 0..16 {
                    let s = local[k];
                    total[k] += (s & mask) + ((s >> 31) & mask) + (s >> 62);
                }
            }
            *out = F::from_m31_limbs(total.map(M31::from_u64));
        }
    };
    let mut wit_folded = vec![F::ZERO; phys_cols];
    let workers = if cfg!(miri) || phys_cols < 2_048 {
        1
    } else {
        std::thread::available_parallelism()
            .map_or(1, |n| n.get())
            .min(16)
            .min((phys_cols / 1_024).max(1))
    };
    if workers <= 1 {
        fold_range(0, &mut wit_folded);
    } else {
        let chunk = phys_cols.div_ceil(workers);
        std::thread::scope(|scope| {
            for (ci, dst) in wit_folded.chunks_mut(chunk).enumerate() {
                let c0 = ci * chunk;
                scope.spawn(move || fold_range(c0, dst));
            }
        });
    }
    wit_folded
}

/// Packs committed witness columns into an `M31` matrix, Circle-FFT encodes it, and commits
/// with `SaltedMerkleTree512` using caller-supplied fresh 64-byte leaf salts.
#[cfg(feature = "proving")]
pub fn commit_witness_matrix(
    witness: &CarryCollapseWitness,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_id: u32,
    base_salts: Vec<[u8; 64]>,
) -> Result<WitnessCommitment, OboroError> {
    commit_m31_columns_matrix(
        &witness.committed_columns(),
        witness.padded_rows,
        wit_levels,
        wit_source_id,
        base_salts,
    )
}

#[cfg(feature = "proving")]
pub(super) fn write_f(out: &mut Vec<u8>, v: F) {
    v.write_le_bytes(out);
}

pub(super) fn read_f(cur: &mut WireCursor<'_>) -> Result<F, OboroError> {
    let bytes = cur.read_exact(F::WIRE_BYTES)?;
    F::read_le_bytes(bytes).ok_or_else(|| invalid("noncanonical Ext16M31 scalar in OBRS"))
}

#[cfg(feature = "proving")]
pub(super) fn write_gkr(out: &mut Vec<u8>, proof: &RangeLookupGkrProof) {
    write_f(out, proof.root.num);
    write_f(out, proof.root.den);
    out.extend_from_slice(&(proof.layers.len() as u32).to_le_bytes());
    for layer in &proof.layers {
        out.extend_from_slice(&(layer.rounds.len() as u32).to_le_bytes());
        for round in &layer.rounds {
            for &v in round {
                write_f(out, v);
            }
        }
        write_f(out, layer.children[0].num);
        write_f(out, layer.children[0].den);
        write_f(out, layer.children[1].num);
        write_f(out, layer.children[1].den);
    }
}

pub(super) fn read_gkr(cur: &mut WireCursor<'_>) -> Result<RangeLookupGkrProof, OboroError> {
    let root = FractionPair {
        num: read_f(cur)?,
        den: read_f(cur)?,
    };
    let layer_count = cur.read_u32()? as usize;
    if layer_count > 30 {
        return Err(invalid("OBRS GKR layer depth exceeds 30"));
    }
    let mut layers = Vec::with_capacity(layer_count);
    for _ in 0..layer_count {
        let round_count = cur.read_u32()? as usize;
        if round_count > 30 || cur.remaining() < round_count.saturating_mul(4 * F::WIRE_BYTES) {
            return Err(invalid(
                "OBRS GKR round count exceeds 30 or remaining bytes",
            ));
        }
        let mut rounds = Vec::with_capacity(round_count);
        for _ in 0..round_count {
            rounds.push([read_f(cur)?, read_f(cur)?, read_f(cur)?, read_f(cur)?]);
        }
        let c0 = FractionPair {
            num: read_f(cur)?,
            den: read_f(cur)?,
        };
        let c1 = FractionPair {
            num: read_f(cur)?,
            den: read_f(cur)?,
        };
        layers.push(FractionLayerProof {
            rounds,
            children: [c0, c1],
        });
    }
    Ok(RangeLookupGkrProof { root, layers })
}

/// Encodes `OBRS` v1 fail-closed wire envelope containing the succinct rounding proof, `V_W`,
/// and the compact 31-bit Circle-Ligerito witness PCS body (`CompactL0Layout`, public Stage A).
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn encode_obrs_v1(
    proof: &SuccinctRoundingProof,
    v_w: F,
    flags: RegimeFlags,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    wit_l0_layout: CompactL0Layout,
    wit_pcs: &PublicRecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut payload = vec![
        proof.regime as u8,
        proof.carry_depth as u8,
        proof.u_limbs as u8,
        flags.bits(),
    ];
    payload.extend_from_slice(&(proof.live_rows as u32).to_le_bytes());
    payload.extend_from_slice(&(proof.k_width as u32).to_le_bytes());
    payload.extend_from_slice(&proof.wit_root);
    payload.extend_from_slice(&proof.mu_stack_root);
    write_f(&mut payload, v_w);

    payload.extend_from_slice(&(proof.mu_16_sparse.len() as u32).to_le_bytes());
    for &(val, count) in &proof.mu_16_sparse {
        payload.extend_from_slice(&val.to_le_bytes());
        payload.extend_from_slice(&count.to_le_bytes());
    }
    payload.extend_from_slice(&(proof.mu_14_sparse.len() as u32).to_le_bytes());
    for &(val, count) in &proof.mu_14_sparse {
        payload.extend_from_slice(&val.to_le_bytes());
        payload.extend_from_slice(&count.to_le_bytes());
    }

    payload.extend_from_slice(&(proof.unified_rounds.len() as u32).to_le_bytes());
    for round in &proof.unified_rounds {
        for &v in round {
            write_f(&mut payload, v);
        }
    }
    payload.extend_from_slice(&(proof.col_evals_at_s.len() as u32).to_le_bytes());
    for &v in &proof.col_evals_at_s {
        write_f(&mut payload, v);
    }
    write_gkr(&mut payload, &proof.range16_gkr);
    payload.extend_from_slice(&(proof.col_evals_at_lut16.len() as u32).to_le_bytes());
    for &v in &proof.col_evals_at_lut16 {
        write_f(&mut payload, v);
    }
    match &proof.range14_gkr {
        Some(gkr14) => {
            payload.push(1);
            write_gkr(&mut payload, gkr14);
        }
        None => payload.push(0),
    }
    payload.extend_from_slice(&(proof.col_evals_at_lut14.len() as u32).to_le_bytes());
    for &v in &proof.col_evals_at_lut14 {
        write_f(&mut payload, v);
    }
    payload.extend_from_slice(&(proof.fold_rounds.len() as u32).to_le_bytes());
    for round in &proof.fold_rounds {
        for &v in round {
            write_f(&mut payload, v);
        }
    }

    check_size(HEADER_BYTES + payload.len() + 4, cap)?;
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len() - 4,
        ..*limits
    };
    let len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let body_start = payload.len();
    wit_pcs.encode_compact_into(
        wit_levels,
        wit_source_ids,
        SourceKind::M31,
        Some(wit_l0_layout),
        &nested,
        &mut payload,
    )?;
    let pcs_len = payload.len() - body_start;
    payload[len_at..len_at + 4].copy_from_slice(&(pcs_len as u32).to_le_bytes());

    let mut frame = begin_frame(OBRS_MAGIC, 1, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes an `OBRS` v1 frame fail-closed into `(flags, v_w, SuccinctRoundingProof, pcs_body_slice)`.
pub fn decode_obrs_v1<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<(RegimeFlags, F, SuccinctRoundingProof, &'a [u8]), OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRS_MAGIC, 1, cap)?;
    let regime = CarryRegime::from_u8(cur.read_u8()?)
        .ok_or_else(|| invalid("unknown OBRS carry regime byte"))?;
    let carry_depth = usize::from(cur.read_u8()?);
    let u_limbs = usize::from(cur.read_u8()?);
    let raw_flags = cur.read_u8()?;
    let flags = RegimeFlags::from_bits_checked(raw_flags)
        .ok_or(oboro_core::WireError::InvalidRegimeFlags { flags: raw_flags })?;
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let live_rows = cur.read_u32()? as usize;
    let k_width = cur.read_u32()? as usize;
    regime.lookup_lengths(live_rows, carry_depth, u_limbs)?;
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k_width) {
        return Err(invalid("OBRS k_width outside 1..=16384"));
    }
    let wit_root = cur.read_digest512()?;
    let mu_stack_root = cur.read_digest512()?;
    let v_w = read_f(&mut cur)?;

    let read_sparse =
        |cur: &mut WireCursor<'_>, max_entries: usize| -> Result<Vec<(u16, u32)>, OboroError> {
            let len = cur.read_u32()? as usize;
            if len > max_entries || cur.remaining() < len.saturating_mul(6) {
                return Err(invalid(
                    "OBRS sparse multiplicity count exceeds limit or remaining bytes",
                ));
            }
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                let val = u16::from_le_bytes(cur.read_exact(2)?.try_into().expect("two bytes"));
                let cnt = cur.read_u32()?;
                out.push((val, cnt));
            }
            Ok(out)
        };
    let mu_16_sparse = read_sparse(&mut cur, MAX_SPARSITY_ENTRIES)?;
    let mu_14_sparse = read_sparse(&mut cur, RANGE14_TABLE_LEN)?;

    let unified_len = cur.read_u32()? as usize;
    if unified_len > 30 {
        return Err(invalid("OBRS unified sumcheck depth exceeds 30"));
    }
    let mut unified_rounds = Vec::with_capacity(unified_len);
    for _ in 0..unified_len {
        unified_rounds.push([
            read_f(&mut cur)?,
            read_f(&mut cur)?,
            read_f(&mut cur)?,
            read_f(&mut cur)?,
        ]);
    }
    let read_vec_f = |cur: &mut WireCursor<'_>, max_len: usize| -> Result<Vec<F>, OboroError> {
        let len = cur.read_u32()? as usize;
        if len > max_len || cur.remaining() < len.saturating_mul(F::WIRE_BYTES) {
            return Err(invalid(
                "OBRS scalar vector exceeds bound or remaining bytes",
            ));
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(read_f(cur)?);
        }
        Ok(out)
    };
    let max_cols = MAX_WITNESS_COLS;
    let col_evals_at_s = read_vec_f(&mut cur, max_cols)?;
    let range16_gkr = read_gkr(&mut cur)?;
    let col_evals_at_lut16 = read_vec_f(&mut cur, max_cols)?;
    let has_r14 = cur.read_u8()?;
    let range14_gkr = match has_r14 {
        0 => None,
        1 => Some(read_gkr(&mut cur)?),
        _ => return Err(invalid("invalid OBRS range14 presence tag")),
    };
    let col_evals_at_lut14 = read_vec_f(&mut cur, max_cols)?;

    let fold_len = cur.read_u32()? as usize;
    if fold_len > 30 {
        return Err(invalid("OBRS fold sumcheck depth exceeds 30"));
    }
    let mut fold_rounds = Vec::with_capacity(fold_len);
    for _ in 0..fold_len {
        fold_rounds.push([read_f(&mut cur)?, read_f(&mut cur)?, read_f(&mut cur)?]);
    }

    let pcs_len = cur.read_u32()? as usize;
    if pcs_len == 0 || pcs_len != cur.remaining() {
        return Err(invalid(
            "OBRS witness PCS body length mismatch or trailing bytes",
        ));
    }
    let pcs_body = cur.read_exact(pcs_len)?;
    cur.ensure_empty(None)?;

    Ok((
        flags,
        v_w,
        SuccinctRoundingProof {
            live_rows,
            k_width,
            regime,
            carry_depth,
            u_limbs,
            wit_root,
            mu_stack_root,
            mu_16_sparse,
            mu_14_sparse,
            unified_rounds,
            col_evals_at_s,
            range16_gkr,
            col_evals_at_lut16,
            range14_gkr,
            col_evals_at_lut14,
            fold_rounds,
        },
        pcs_body,
    ))
}

/// Encodes `OBRS` v2 canonical compact wire envelope:
/// - Bijective compact lookup multiplicities (`mu_16`, `mu_14`, `-79%` to `-85%`),
/// - Canonical 31-bit packed `Ext16M31` (`62 B/scalar`) and compact `u8` depth/GKR framing,
/// - Compact 31-bit Circle-Ligerito witness PCS opening (`CompactL0Layout`, public Stage A).
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn encode_obrs_v2(
    proof: &SuccinctRoundingProof,
    v_w: F,
    flags: RegimeFlags,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    wit_l0_layout: CompactL0Layout,
    wit_pcs: &PublicRecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let max_cols = MAX_WITNESS_COLS;
    if proof.unified_rounds.len() > 30
        || proof.fold_rounds.len() > 30
        || proof.col_evals_at_s.len() > max_cols
        || proof.col_evals_at_lut16.len() > max_cols
        || proof.col_evals_at_lut14.len() > max_cols
    {
        return Err(invalid("OBRS v2 algebraic vector count exceeds wire bound"));
    }
    let mut payload = vec![
        proof.regime as u8,
        proof.carry_depth as u8,
        proof.u_limbs as u8,
        flags.bits(),
    ];
    payload.extend_from_slice(&(proof.live_rows as u32).to_le_bytes());
    payload.extend_from_slice(&(proof.k_width as u32).to_le_bytes());
    payload.extend_from_slice(&proof.wit_root);
    payload.extend_from_slice(&proof.mu_stack_root);
    write_ext16_packed31(v_w, &mut payload);

    let max_tot = MAX_LOOKUP_PARTITION_SIZE as u64;
    encode_mu_sparse_compact_into(
        &proof.mu_16_sparse,
        RANGE16_TABLE_LEN,
        max_tot,
        cap,
        &mut payload,
    )?;
    encode_mu_sparse_compact_into(
        &proof.mu_14_sparse,
        RANGE14_TABLE_LEN,
        max_tot,
        cap,
        &mut payload,
    )?;

    payload.push(proof.unified_rounds.len() as u8);
    for round in &proof.unified_rounds {
        for &v in round {
            write_ext16_packed31(v, &mut payload);
        }
    }
    for vec_f in [&proof.col_evals_at_s, &proof.col_evals_at_lut16] {
        payload.push(vec_f.len() as u8);
        for &v in vec_f {
            write_ext16_packed31(v, &mut payload);
        }
    }
    write_gkr_packed31(&proof.range16_gkr, &mut payload)?;
    match &proof.range14_gkr {
        Some(gkr14) => {
            payload.push(1);
            write_gkr_packed31(gkr14, &mut payload)?;
        }
        None => payload.push(0),
    }
    payload.push(proof.col_evals_at_lut14.len() as u8);
    for &v in &proof.col_evals_at_lut14 {
        write_ext16_packed31(v, &mut payload);
    }
    payload.push(proof.fold_rounds.len() as u8);
    for round in &proof.fold_rounds {
        for &v in round {
            write_ext16_packed31(v, &mut payload);
        }
    }

    check_size(HEADER_BYTES + payload.len() + 4, cap)?;
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len() - 4,
        ..*limits
    };
    let len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let body_start = payload.len();
    wit_pcs.encode_compact_into(
        wit_levels,
        wit_source_ids,
        SourceKind::M31,
        Some(wit_l0_layout),
        &nested,
        &mut payload,
    )?;
    let pcs_len = payload.len() - body_start;
    payload[len_at..len_at + 4].copy_from_slice(&(pcs_len as u32).to_le_bytes());

    let mut frame = begin_frame(OBRS_MAGIC, 2, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes a canonical `OBRS` v2 frame fail-closed into `(flags, v_w, SuccinctRoundingProof, pcs_body)`.
pub fn decode_obrs_v2<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<(RegimeFlags, F, SuccinctRoundingProof, &'a [u8]), OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRS_MAGIC, 2, cap)?;
    let regime = CarryRegime::from_u8(cur.read_u8()?)
        .ok_or_else(|| invalid("unknown OBRS v2 carry regime byte"))?;
    let carry_depth = usize::from(cur.read_u8()?);
    let u_limbs = usize::from(cur.read_u8()?);
    let raw_flags = cur.read_u8()?;
    let flags = RegimeFlags::from_bits_checked(raw_flags)
        .ok_or(oboro_core::WireError::InvalidRegimeFlags { flags: raw_flags })?;
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let live_rows = cur.read_u32()? as usize;
    let k_width = cur.read_u32()? as usize;
    regime.lookup_lengths(live_rows, carry_depth, u_limbs)?;
    if !(1..=MAX_NATIVE_DOT_LEN).contains(&k_width) {
        return Err(invalid("OBRS v2 k_width outside 1..=16384"));
    }
    let wit_root = cur.read_digest512()?;
    let mu_stack_root = cur.read_digest512()?;
    let v_w = read_ext16_packed31(&mut cur)?;

    let max_tot = MAX_LOOKUP_PARTITION_SIZE as u64;
    let mu_16_sparse = read_mu_sparse_compact(&mut cur, RANGE16_TABLE_LEN, max_tot)?;
    let mu_14_sparse = read_mu_sparse_compact(&mut cur, RANGE14_TABLE_LEN, max_tot)?;

    let unified_len = usize::from(cur.read_u8()?);
    if unified_len > 30 || cur.remaining() < unified_len.saturating_mul(4 * EXT16_PACKED_BYTES) {
        return Err(invalid(
            "OBRS v2 unified sumcheck depth exceeds 30 or remaining bytes",
        ));
    }
    let mut unified_rounds = Vec::with_capacity(unified_len);
    for _ in 0..unified_len {
        unified_rounds.push([
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
        ]);
    }
    let read_vec_f31 = |cur: &mut WireCursor<'_>, max_len: usize| -> Result<Vec<F>, OboroError> {
        let len = usize::from(cur.read_u8()?);
        if len > max_len || cur.remaining() < len.saturating_mul(EXT16_PACKED_BYTES) {
            return Err(invalid(
                "OBRS v2 scalar vector exceeds bound or remaining bytes",
            ));
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(read_ext16_packed31(cur)?);
        }
        Ok(out)
    };
    let max_cols = MAX_WITNESS_COLS;
    let col_evals_at_s = read_vec_f31(&mut cur, max_cols)?;
    let col_evals_at_lut16 = read_vec_f31(&mut cur, max_cols)?;
    let range16_gkr = read_gkr_packed31(&mut cur)?;
    let has_r14 = cur.read_u8()?;
    let range14_gkr = match has_r14 {
        0 => None,
        1 => Some(read_gkr_packed31(&mut cur)?),
        _ => return Err(invalid("invalid OBRS v2 range14 presence tag")),
    };
    let col_evals_at_lut14 = read_vec_f31(&mut cur, max_cols)?;

    let fold_len = usize::from(cur.read_u8()?);
    if fold_len > 30 || cur.remaining() < fold_len.saturating_mul(3 * EXT16_PACKED_BYTES) {
        return Err(invalid(
            "OBRS v2 fold sumcheck depth exceeds 30 or remaining bytes",
        ));
    }
    let mut fold_rounds = Vec::with_capacity(fold_len);
    for _ in 0..fold_len {
        fold_rounds.push([
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
            read_ext16_packed31(&mut cur)?,
        ]);
    }

    let pcs_len = cur.read_u32()? as usize;
    if pcs_len == 0 || pcs_len != cur.remaining() {
        return Err(invalid(
            "OBRS v2 witness PCS body length mismatch or trailing bytes",
        ));
    }
    let pcs_body = cur.read_exact(pcs_len)?;
    cur.ensure_empty(None)?;

    Ok((
        flags,
        v_w,
        SuccinctRoundingProof {
            live_rows,
            k_width,
            regime,
            carry_depth,
            u_limbs,
            wit_root,
            mu_stack_root,
            mu_16_sparse,
            mu_14_sparse,
            unified_rounds,
            col_evals_at_s,
            range16_gkr,
            col_evals_at_lut16,
            range14_gkr,
            col_evals_at_lut14,
            fold_rounds,
        },
        pcs_body,
    ))
}

/// Expands `(P, R)` served BF16 rows into contiguous `P * R*` rows (padding `o in R..R*` with
/// canonical zero `+0`, matching zero-padded rows in the registered weight matrix `A`).
fn expand_served_for_tile(
    served_outputs: &[Vec<u16>],
    rows: usize,
    grids: &[Bf16DigitGrid],
    weight_grid: Bf16DigitGrid,
) -> (Vec<u16>, Vec<i32>, Vec<usize>) {
    let r_pow2 = rows.next_power_of_two();
    let total = served_outputs.len() * r_pow2;
    let mut flat_words = Vec::with_capacity(total);
    let mut e0s = Vec::with_capacity(total);
    let mut s_ps = Vec::with_capacity(total);
    for (row, &grid) in served_outputs.iter().zip(grids) {
        let e0 = weight_grid.exponent() + grid.exponent();
        let s_p = weight_grid.len() + grid.len() - 1;
        flat_words.extend_from_slice(row);
        flat_words.resize(flat_words.len() + (r_pow2 - rows), 0x0000);
        e0s.resize(e0s.len() + r_pow2, e0);
        s_ps.resize(s_ps.len() + r_pow2, s_p);
    }
    (flat_words, e0s, s_ps)
}

/// One cohort slice of a multi-cohort Stage A session tile statement (up to 32 positions).
pub struct SuccinctSessionCohort<'a> {
    pub context: PublicProjectionContext,
    pub activations: &'a [Vec<u16>],
    pub served_outputs: &'a [Vec<u16>],
    pub diagonals: &'a [Vec<i32>],
}

/// One cohort slice supplied to the Stage A session verifier (Pass 2, zero diagonals).
pub struct SuccinctVerifyCohort<'a> {
    pub context: PublicProjectionContext,
    pub activations: &'a [Vec<u16>],
    pub obry: &'a [u8],
    pub pinned_obry_digest: [u8; 64],
}

/// Multi-cohort Stage A tile receipt: one canonical `OBRY` v2 frame per cohort + ONE shared `OBRS` v2
/// rounding proof + ONE shared compact `OBPO` v3 registered weight opening covering all cohorts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SuccinctSessionTileReceipt {
    pub obry_frames: Vec<Vec<u8>>,
    pub obrs: Vec<u8>,
    pub obpo: Vec<u8>,
}

type SessionContextEntry<'a> = (PublicProjectionContext, &'a [Vec<u16>], &'a [Bf16DigitGrid]);

/// Domain-separated session context digest across `replies` and ordered cohorts.
fn session_context_digest(
    anchor: &Bf16ProjectionAnchor,
    replies: usize,
    contexts_and_inputs: &[SessionContextEntry<'_>],
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-OBRS-session-context-v1");
    h.update(&(replies as u32).to_le_bytes());
    h.update(&(contexts_and_inputs.len() as u32).to_le_bytes());
    h.update(&oboro_core::sha512(&anchor.canonical_payload()));
    for (g, (ctx, acts, grids)) in contexts_and_inputs.iter().enumerate() {
        h.update(&(g as u32).to_le_bytes());
        h.update(&ctx.registry_sha512);
        h.update(&ctx.request_sha512);
        h.update(&ctx.source_slot.to_le_bytes());
        h.update(&ctx.output_row_offset.to_le_bytes());
        h.update(&(acts.len() as u32).to_le_bytes());
        for (p, (digest, grid)) in row_digests(acts, u16::to_le_bytes)
            .iter()
            .zip(*grids)
            .enumerate()
        {
            h.update(&(p as u32).to_le_bytes());
            h.update(&grid.exponent().to_le_bytes());
            h.update(&[grid.len() as u8]);
            h.update(digest);
        }
    }
    h.finalize()
}

/// Domain-separated session output digest across ordered per-cohort `OBRY` v2 digests.
pub fn session_obry_digest(cohort_digests: &[[u8; 64]]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-OBRS-session-outputs-v1");
    h.update(&(cohort_digests.len() as u32).to_le_bytes());
    for (g, d) in cohort_digests.iter().enumerate() {
        h.update(&(g as u32).to_le_bytes());
        h.update(d);
    }
    h.finalize()
}

fn session_flags(replies: usize) -> RegimeFlags {
    let bits = if replies > 1 { RegimeFlags::B_SYNC } else { 0 };
    RegimeFlags::from_bits_checked(bits).expect("public Stage A")
}

fn check_cohorts(
    replies: usize,
    mut sizes: impl ExactSizeIterator<Item = usize>,
    limits: &WireLimits,
) -> Result<(), OboroError> {
    let max = 32.min(usize::from(limits.max_batch_size));
    if !(1..=MAX_SESSION_REPLIES).contains(&replies)
        || !(replies..=replies * MAX_REPLY_COHORTS).contains(&sizes.len())
        || sizes.any(|n| !(1..=max).contains(&n))
    {
        return Err(invalid(
            "invalid succinct session reply, cohort or position count",
        ));
    }
    Ok(())
}

#[cfg(feature = "proving")]
pub(super) fn build_witness_rows<'a>(
    stride: usize,
    k: usize,
    grids: &[(i32, usize)],
    rows: impl ExactSizeIterator<Item = (usize, &'a [u16], &'a [i32])>,
    force_wide23: bool,
) -> Result<(CarryCollapseWitness, Vec<u16>), OboroError> {
    use oboro_ir::native_fp::carry_collapse::MAX_DIAGONALS;
    let live = stride
        .checked_mul(grids.len())
        .ok_or_else(|| invalid("witness shape overflow"))?;
    if live > MAX_LOOKUP_PARTITION_SIZE / 4 || grids.len() != rows.len() {
        return Err(invalid("invalid witness partition dimensions"));
    }
    let mut diagonals = Vec::with_capacity(live);
    let mut words = Vec::with_capacity(live);
    let mut exponents = Vec::with_capacity(live);
    let zero = [0i32; MAX_DIAGONALS];
    for ((n, y, values), &(e0, width)) in rows.zip(grids) {
        if n > stride
            || !(1..=MAX_DIAGONALS).contains(&width)
            || values.len() != n * width
            || y.len() != n
        {
            return Err(invalid("diagonal or served row extent differs from tile"));
        }
        let end = words.len() + stride;
        words.extend_from_slice(y);
        words.resize(end, 0);
        exponents.resize(end, e0);
        diagonals.extend(values.chunks_exact(width));
        diagonals.resize(end, &zero[..width]);
    }
    let witness =
        build_carry_collapse_witness_borrowed(&diagonals, &exponents, k, &words, force_wide23)?;
    Ok((witness, words))
}

#[cfg(feature = "proving")]
pub(super) fn tile_witness(
    anchor: &Bf16ProjectionAnchor,
    grids: &[(i32, usize)],
    served: &[impl AsRef<[u16]>],
    sums: &[impl AsRef<[i32]>],
    force_wide23: bool,
) -> Result<(CarryCollapseWitness, Vec<u16>), OboroError> {
    if served.len() != sums.len() {
        return Err(invalid("diagonal and served position counts differ"));
    }
    let rows = served
        .iter()
        .zip(sums)
        .map(|(y, d)| (anchor.rows, y.as_ref(), d.as_ref()));
    build_witness_rows(
        anchor.rows.next_power_of_two(),
        anchor.k,
        grids,
        rows,
        force_wide23,
    )
}

impl Bf16ProjectionAnchor {
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments)]
    fn prove_succinct_inner(
        &self,
        hc: [u8; 64],
        hy: [u8; 64],
        replies: usize,
        activations: &[impl AsRef<[u16]>],
        grids: &[Bf16DigitGrid],
        served_outputs: &[impl AsRef<[u16]>],
        diagonals_per_position: &[impl AsRef<[i32]>],
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        weight_tree: &SaltedMerkleTree512,
        weight_source: &dyn SourceColumns,
        weight_successor_salts: Vec<Vec<[u8; 64]>>,
        wit_levels: &[LigeritoLevelSpec],
        wit_source_ids: &[u32],
        wit_base_salts: Vec<[u8; 64]>,
        wit_successor_salts: Vec<Vec<[u8; 64]>>,
        force_wide23: bool,
        limits: &WireLimits,
    ) -> Result<(Vec<u8>, Vec<u8>), OboroError> {
        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        let nested = WireLimits {
            max_obp_bytes: cap
                .checked_sub(HEADER_BYTES)
                .ok_or_else(|| invalid("frame limit below header"))?,
            ..*limits
        };
        let w_l0_layout = self.validate_portable_compact(&nested)?;

        let shape: Vec<_> = grids
            .iter()
            .map(|g| {
                (
                    self.weight_grid.exponent() + g.exponent(),
                    self.weight_grid.len() + g.len() - 1,
                )
            })
            .collect();
        let (witness, _) = tile_witness(
            self,
            &shape,
            served_outputs,
            diagonals_per_position,
            force_wide23,
        )?;
        let oracle = PublicServedOutputOracle::from_cells(
            witness.live_rows,
            witness.u_limbs,
            witness.carry_depth,
            witness.cells.clone(),
        )?;
        let wit_l0_layout = witness_compact_l0_layout(
            witness.committed_column_count(),
            witness.padded_rows,
            wit_levels,
        )?;
        validate_recursive_geometry_compact::<F>(
            wit_levels,
            wit_source_ids,
            SourceKind::M31,
            Some(wit_l0_layout),
            limits,
        )?;

        let wit_commit =
            commit_witness_matrix(&witness, wit_levels, wit_source_ids[0], wit_base_salts)?;
        let wit_root = wit_commit.tree.root();

        let flags = session_flags(replies);
        let mut tr = init_succinct_transcript(self, &hc, &hy, activations.len(), flags)?;

        let mut weight_opening_data: Option<(Vec<F>, Vec<F>, Vec<F>)> = None;
        let (v_w, rounding_proof, open_claim) =
            prove_succinct_bf16_rounding(&mut tr, &witness, &oracle, wit_root, |r_idx, z| {
                let (w_rows, w_cols) =
                    build_weight_opening_vectors(self, activations, grids, r_idx, z).map_err(
                        |_| oboro_ir::IrError::InvalidCqis {
                            reason: "failed to construct weight opening vectors",
                        },
                    )?;
                let folded = backend
                    .tensor_core_split_gemv_ext16(&w_rows, packed_weights, w_cols.len())
                    .map_err(|_| oboro_ir::IrError::InvalidCqis {
                        reason: "weight split GEMV failed",
                    })?;
                let v_w = F::dot(&folded, &w_cols);
                weight_opening_data = Some((w_rows, w_cols, folded));
                Ok(v_w)
            })?;

        let (wit_row_weights, wit_col_weights) = witness_pcs_weights(
            witness.committed_column_count(),
            witness.padded_rows,
            &open_claim.r_pcs,
            open_claim.eta_col,
            wit_levels,
            wit_source_ids,
            limits,
        )?;
        let phys_cols = 1usize << wit_levels[0].log_cols;
        let wit_folded =
            fold_witness_coeff_rows(&wit_commit.coeff_rows, &wit_row_weights, phys_cols);
        let wit_claim = PublicRecursiveClaim {
            levels: wit_levels,
            source_ids: wit_source_ids,
            source_kind: SourceKind::M31,
            root: wit_root,
            row_weights: &wit_row_weights,
            running_weights: &wit_col_weights,
            value: open_claim.value,
        };
        let wit_pcs_proof = wit_claim.open(
            &mut tr,
            &wit_folded,
            &wit_commit.tree,
            &wit_commit.encoded_columns,
            wit_successor_salts,
        )?;
        let obrs = encode_obrs_v2(
            &rounding_proof,
            v_w,
            flags,
            wit_levels,
            wit_source_ids,
            wit_l0_layout,
            &wit_pcs_proof,
            limits,
        )?;

        let (w_rows, w_cols, w_folded) = weight_opening_data.expect("compute_v_w ran");
        let mut obpo_tr = init_obpo3_transcript(
            self,
            &hc,
            &hy,
            &wit_root,
            &rounding_proof.mu_stack_root,
            &open_claim.r_idx,
            open_claim.z,
            v_w,
            flags,
        )?;
        let w_pcs_proof = self
            .claim(&w_rows, &w_cols, v_w)
            .open_selected_with_encoder(
                &mut obpo_tr,
                &w_folded,
                weight_tree,
                |indices| weight_source.select(indices),
                weight_successor_salts,
                |log, width, row| Ok(encode_circle_extension_rows(backend, log, width, row)?),
            )?;
        let mut obpo = begin_frame(OBPO_MAGIC, 3, 0, cap)?;
        w_pcs_proof.encode_compact_into(
            &self.levels,
            &self.source_ids,
            SourceKind::M31,
            Some(w_l0_layout),
            &nested,
            &mut obpo,
        )?;
        let obpo_payload = (obpo.len() - HEADER_BYTES) as u64;
        obpo[8..16].copy_from_slice(&obpo_payload.to_le_bytes());

        Ok((obrs, obpo))
    }

    #[allow(clippy::too_many_arguments)]
    fn verify_succinct_inner(
        &self,
        hc: [u8; 64],
        hy: [u8; 64],
        replies: usize,
        activations: &[impl AsRef<[u16]>],
        grids: &[Bf16DigitGrid],
        served_outputs: &[Vec<u16>],
        obrs: &[u8],
        obpo: &[u8],
        wit_levels: &[LigeritoLevelSpec],
        wit_source_ids: &[u32],
        limits: &WireLimits,
    ) -> Result<(), OboroError> {
        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        let w_l0_layout = self.validate_portable_compact(limits)?;
        let (flags, v_w, rounding_proof, wit_pcs_body) = decode_obrs_v2(obrs, limits)?;
        if flags != session_flags(replies) {
            return Err(invalid("OBRS flags disagree with the public reply batch"));
        }
        let r_pow2 = self.rows.next_power_of_two();
        let expected_live = activations
            .len()
            .checked_mul(r_pow2)
            .ok_or_else(|| invalid("rounding dimensions overflow"))?;
        if rounding_proof.live_rows != expected_live || rounding_proof.k_width != self.k {
            return Err(invalid(
                "OBRS live_rows or k_width disagrees with tile statement",
            ));
        }

        let (flat_words, e0s, s_ps) =
            expand_served_for_tile(served_outputs, self.rows, grids, self.weight_grid);
        let oracle = PublicServedOutputOracle::from_served_words(
            &flat_words,
            &e0s,
            self.k,
            &s_ps,
            rounding_proof.u_limbs,
            rounding_proof.carry_depth,
        )?;

        let mut tr = init_succinct_transcript(self, &hc, &hy, activations.len(), flags)?;
        let open_claim = verify_succinct_bf16_rounding(&mut tr, &rounding_proof, &oracle, v_w)?;

        let num_carries = rounding_proof.carry_depth - 1;
        let num_cols = rounding_proof.u_limbs
            + 2
            + match rounding_proof.regime {
                CarryRegime::Narrow16 => num_carries,
                CarryRegime::Wide23 => 2 * num_carries,
            };
        let wit_l0_layout = witness_compact_l0_layout(num_cols, oracle.padded_rows(), wit_levels)?;
        validate_recursive_geometry_compact::<F>(
            wit_levels,
            wit_source_ids,
            SourceKind::M31,
            Some(wit_l0_layout),
            limits,
        )?;
        let (wit_row_weights, wit_col_weights) = witness_pcs_weights(
            num_cols,
            oracle.padded_rows(),
            &open_claim.r_pcs,
            open_claim.eta_col,
            wit_levels,
            wit_source_ids,
            limits,
        )?;
        let wit_claim = PublicRecursiveClaim {
            levels: wit_levels,
            source_ids: wit_source_ids,
            source_kind: SourceKind::M31,
            root: rounding_proof.wit_root,
            row_weights: &wit_row_weights,
            running_weights: &wit_col_weights,
            value: open_claim.value,
        };
        let wit_nested = WireLimits {
            max_obp_bytes: cap
                .checked_sub(HEADER_BYTES)
                .ok_or_else(|| invalid("frame limit below header"))?,
            ..*limits
        };
        let verify_obpo = || -> Result<(), OboroError> {
            let mut obpo_cur = open_frame(obpo, OBPO_MAGIC, 3, cap)?;
            let obpo_body = obpo_cur.read_exact(obpo_cur.remaining())?;
            if obpo_body.is_empty() {
                return Err(invalid("empty OBPO v3 weight opening body"));
            }
            let (w_rows, w_cols) = build_weight_opening_vectors(
                self,
                activations,
                grids,
                &open_claim.r_idx,
                open_claim.z,
            )?;
            let mut obpo_tr = init_obpo3_transcript(
                self,
                &hc,
                &hy,
                &rounding_proof.wit_root,
                &rounding_proof.mu_stack_root,
                &open_claim.r_idx,
                open_claim.z,
                v_w,
                flags,
            )?;
            self.claim(&w_rows, &w_cols, v_w).verify_encoded_compact(
                &mut obpo_tr,
                obpo_body,
                Some(w_l0_layout),
                &wit_nested,
            )?;
            Ok(())
        };
        if cfg!(miri) {
            wit_claim.verify_encoded_compact(
                &mut tr,
                wit_pcs_body,
                Some(wit_l0_layout),
                &wit_nested,
            )?;
            verify_obpo()?;
        } else {
            let (wit_res, obpo_res) = std::thread::scope(|scope| {
                let h = scope.spawn(move || {
                    wit_claim.verify_encoded_compact(
                        &mut tr,
                        wit_pcs_body,
                        Some(wit_l0_layout),
                        &wit_nested,
                    )
                });
                let obpo_r = verify_obpo();
                let wit_r = h.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                (wit_r, obpo_r)
            });
            wit_res?;
            obpo_res?;
        }
        Ok(())
    }

    /// Issues ONE Stage A succinct rounding proof (`OBRS` v2) and ONE compact weight opening
    /// (`OBPO` v3) covering ALL cohorts of one registered tile across `replies` session replies,
    /// paired with one canonical `OBRY` v2 served-output frame per cohort (zero diagonals on disk).
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_session_succinct_tile(
        &self,
        cohorts: &[SuccinctSessionCohort<'_>],
        replies: usize,
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        weight_tree: &SaltedMerkleTree512,
        weight_source: &dyn SourceColumns,
        weight_successor_salts: Vec<Vec<[u8; 64]>>,
        wit_levels: &[LigeritoLevelSpec],
        wit_source_ids: &[u32],
        wit_base_salts: Vec<[u8; 64]>,
        wit_successor_salts: Vec<Vec<[u8; 64]>>,
        force_wide23: bool,
        limits: &WireLimits,
    ) -> Result<SuccinctSessionTileReceipt, OboroError> {
        self.validate_portable(limits)?;
        check_cohorts(replies, cohorts.iter().map(|c| c.activations.len()), limits)?;
        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        let mut all_activations: Vec<&[u16]> = Vec::new();
        let mut all_grids = Vec::new();
        let mut all_served: Vec<&[u16]> = Vec::new();
        let mut all_diags: Vec<&[i32]> = Vec::new();
        let mut per_cohort_grids: Vec<Vec<Bf16DigitGrid>> = Vec::with_capacity(cohorts.len());
        let mut obry_frames = Vec::with_capacity(cohorts.len());
        let mut obry_digests = Vec::with_capacity(cohorts.len());

        for cohort in cohorts {
            if cohort.activations.len() != cohort.served_outputs.len()
                || cohort.activations.len() != cohort.diagonals.len()
            {
                return Err(invalid("succinct session cohort length mismatch"));
            }
            let mut c_grids = Vec::with_capacity(cohort.activations.len());
            for x in cohort.activations {
                if x.len() != self.k {
                    return Err(invalid(
                        "succinct session activation width differs from tile",
                    ));
                }
                c_grids.push(Bf16DigitGrid::from_words(x)?);
            }
            let obry = encode_obry_v2(cohort.served_outputs, self.rows, cap)?;
            obry_digests.push(obry_v2_frame_digest(&obry));
            obry_frames.push(obry);
            all_activations.extend(cohort.activations.iter().map(Vec::as_slice));
            all_served.extend(cohort.served_outputs.iter().map(Vec::as_slice));
            all_diags.extend(cohort.diagonals.iter().map(Vec::as_slice));
            all_grids.extend(c_grids.iter().copied());
            per_cohort_grids.push(c_grids);
        }

        succinct_projection_interactive_error(self, all_activations.len(), wit_levels)?;
        validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

        let ctx_slices: Vec<_> = cohorts
            .iter()
            .zip(&per_cohort_grids)
            .map(|(c, g)| (c.context, c.activations, g.as_slice()))
            .collect();
        let hc = session_context_digest(self, replies, &ctx_slices);
        let hy = session_obry_digest(&obry_digests);

        let (obrs, obpo) = self.prove_succinct_inner(
            hc,
            hy,
            replies,
            &all_activations,
            &all_grids,
            &all_served,
            &all_diags,
            backend,
            packed_weights,
            weight_tree,
            weight_source,
            weight_successor_salts,
            wit_levels,
            wit_source_ids,
            wit_base_salts,
            wit_successor_salts,
            force_wide23,
            limits,
        )?;
        Ok(SuccinctSessionTileReceipt {
            obry_frames,
            obrs,
            obpo,
        })
    }

    /// Verifies ONE shared `(OBRS v2, OBPO v3)` opening covering ALL cohorts of this tile
    /// across `replies` session replies, enforcing every cohort's Pass-1 pinned `OBRY` digest.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_session_succinct_tile(
        &self,
        cohorts: &[SuccinctVerifyCohort<'_>],
        replies: usize,
        obrs: &[u8],
        obpo: &[u8],
        wit_levels: &[LigeritoLevelSpec],
        wit_source_ids: &[u32],
        limits: &WireLimits,
    ) -> Result<(), OboroError> {
        self.validate_portable(limits)?;
        check_cohorts(replies, cohorts.iter().map(|c| c.activations.len()), limits)?;
        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        let mut all_activations: Vec<&[u16]> = Vec::new();
        let mut all_grids = Vec::new();
        let mut all_served = Vec::new();
        let mut per_cohort_grids: Vec<Vec<Bf16DigitGrid>> = Vec::with_capacity(cohorts.len());
        let mut obry_digests = Vec::with_capacity(cohorts.len());

        for cohort in cohorts {
            let actual_digest = obry_v2_frame_digest(cohort.obry);
            if actual_digest != cohort.pinned_obry_digest {
                return Err(invalid(
                    "OBRY v2 frame changed between Pass-1 replay and Pass-2 opening",
                ));
            }
            obry_digests.push(actual_digest);
            let served = decode_obry_v2(cohort.obry, cohort.activations.len(), self.rows, cap)?;
            let mut c_grids = Vec::with_capacity(cohort.activations.len());
            for x in cohort.activations {
                if x.len() != self.k {
                    return Err(invalid(
                        "succinct session activation width differs from tile",
                    ));
                }
                c_grids.push(Bf16DigitGrid::from_words(x)?);
            }
            all_activations.extend(cohort.activations.iter().map(Vec::as_slice));
            all_served.extend(served);
            all_grids.extend(c_grids.iter().copied());
            per_cohort_grids.push(c_grids);
        }

        succinct_projection_interactive_error(self, all_activations.len(), wit_levels)?;
        validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

        let ctx_slices: Vec<_> = cohorts
            .iter()
            .zip(&per_cohort_grids)
            .map(|(c, g)| (c.context, c.activations, g.as_slice()))
            .collect();
        let hc = session_context_digest(self, replies, &ctx_slices);
        let hy = session_obry_digest(&obry_digests);

        self.verify_succinct_inner(
            hc,
            hy,
            replies,
            &all_activations,
            &all_grids,
            &all_served,
            obrs,
            obpo,
            wit_levels,
            wit_source_ids,
            limits,
        )
    }

    /// Issues a complete Stage A succinct BF16 projection receipt (`OBRY` v2 + `OBRS` v2 +
    /// `OBPO` v3) for `activations` against this registered weight tile. Zero diagonals are
    /// written to the receipt.
    #[cfg(feature = "proving")]
    #[allow(clippy::too_many_arguments)]
    pub fn prove_succinct_projection(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        served_outputs: &[Vec<u16>],
        diagonals_per_position: &[Vec<i32>],
        backend: &dyn GpuKernelBackend,
        packed_weights: &[i8],
        weight_tree: &SaltedMerkleTree512,
        weight_source: &dyn SourceColumns,
        weight_successor_salts: Vec<Vec<[u8; 64]>>,
        wit_levels: &[LigeritoLevelSpec],
        wit_source_ids: &[u32],
        wit_base_salts: Vec<[u8; 64]>,
        wit_successor_salts: Vec<Vec<[u8; 64]>>,
        force_wide23: bool,
        limits: &WireLimits,
    ) -> Result<SuccinctProjectionReceipt, OboroError> {
        self.validate_portable(limits)?;
        if activations.is_empty()
            || activations.len() != served_outputs.len()
            || activations.len() != diagonals_per_position.len()
        {
            return Err(invalid("succinct projection position count mismatch"));
        }
        succinct_projection_interactive_error(self, activations.len(), wit_levels)?;
        validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

        let mut grids = Vec::with_capacity(activations.len());
        for x in activations {
            if x.len() != self.k {
                return Err(invalid(
                    "succinct projection activation width differs from source",
                ));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }

        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        let obry = encode_obry_v2(served_outputs, self.rows, cap)?;
        let hy = obry_v2_frame_digest(&obry);
        let hc = joint_context_digest(self, context, activations, &grids);

        let (obrs, obpo) = self.prove_succinct_inner(
            hc,
            hy,
            1,
            activations,
            &grids,
            served_outputs,
            diagonals_per_position,
            backend,
            packed_weights,
            weight_tree,
            weight_source,
            weight_successor_salts,
            wit_levels,
            wit_source_ids,
            wit_base_salts,
            wit_successor_salts,
            force_wide23,
            limits,
        )?;
        Ok(SuccinctProjectionReceipt { obry, obrs, obpo })
    }

    /// Verifies a Stage A succinct BF16 projection receipt (`OBRY` v2 + `OBRS` v2 + `OBPO` v3)
    /// without weights and without diagonals, returning the authenticated served BF16 outputs.
    ///
    /// Pass `pinned_obry_digest = Some(&pass1_hy)` when replaying in two passes to block
    /// Pass-1/Pass-2 `OBRY` TOCTOU frame swaps fail-closed.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_succinct_projection(
        &self,
        context: &PublicProjectionContext,
        activations: &[Vec<u16>],
        receipt: &SuccinctProjectionReceipt,
        pinned_obry_digest: Option<&[u8; 64]>,
        wit_levels: &[LigeritoLevelSpec],
        wit_source_ids: &[u32],
        limits: &WireLimits,
    ) -> Result<Vec<Vec<u16>>, OboroError> {
        self.validate_portable(limits)?;
        if activations.is_empty() {
            return Err(invalid("empty succinct projection activations"));
        }
        succinct_projection_interactive_error(self, activations.len(), wit_levels)?;
        validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;

        let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
        let hy = obry_v2_frame_digest(&receipt.obry);
        if let Some(expected) = pinned_obry_digest {
            if &hy != expected {
                return Err(invalid("OBRY v2 digest differs from Pass-1 pinned digest"));
            }
        }
        let served_outputs = decode_obry_v2(&receipt.obry, activations.len(), self.rows, cap)?;

        let mut grids = Vec::with_capacity(activations.len());
        for x in activations {
            if x.len() != self.k {
                return Err(invalid(
                    "succinct projection activation width differs from source",
                ));
            }
            grids.push(Bf16DigitGrid::from_words(x)?);
        }
        let hc = joint_context_digest(self, context, activations, &grids);

        self.verify_succinct_inner(
            hc,
            hy,
            1,
            activations,
            &grids,
            &served_outputs,
            &receipt.obrs,
            &receipt.obpo,
            wit_levels,
            wit_source_ids,
            limits,
        )?;
        Ok(served_outputs)
    }
}

#[cfg(all(test, feature = "proving"))]
mod tests {
    use super::*;
    use oboro_core::sha512;
    use oboro_cuda::CpuReferenceGpuBackend;
    use oboro_ir::native_fp::bf16_dot;

    struct TestTile {
        anchor: Bf16ProjectionAnchor,
        packed_weights: Vec<i8>,
        tree: SaltedMerkleTree512,
        columns: Vec<Vec<M31>>,
        weight_words: Vec<u16>,
    }

    fn build_registered_tile(
        rows: usize,
        k: usize,
        low_output_bits: u32,
        weight_words: Vec<u16>,
    ) -> TestTile {
        assert_eq!(weight_words.len(), rows * k);
        let weight_grid = Bf16DigitGrid::from_words(&weight_words).unwrap();
        let dw = weight_grid.len();
        let row_bits = rows.next_power_of_two().ilog2();
        let k_pow2 = k.next_power_of_two();
        let hi_len = 1usize << (row_bits - low_output_bits);
        let lo_len = 1usize << low_output_bits;
        let phys_rows = dw.next_power_of_two() * hi_len;
        let phys_cols = lo_len * k_pow2;
        let log_rows = phys_rows.ilog2();
        let log_cols = phys_cols.ilog2();

        let mut packed_weights = vec![0i8; phys_rows * phys_cols];
        let mut digits = vec![0i8; dw];
        for o in 0..rows {
            let o_lo = o & (lo_len - 1);
            let o_hi = o >> low_output_bits;
            for j in 0..k {
                weight_grid
                    .digits(weight_words[o * k + j], &mut digits)
                    .unwrap();
                for (w_idx, &d) in digits.iter().enumerate() {
                    let mat_row = w_idx * hi_len + o_hi;
                    let mat_col = o_lo * k_pow2 + j;
                    packed_weights[mat_row * phys_cols + mat_col] = d;
                }
            }
        }

        let blowup = 2u32;
        let fft = CircleFftPlan::new(log_cols + blowup).unwrap();
        let domain = fft.domain_size();
        let mut columns = vec![vec![M31::ZERO; phys_rows]; domain];
        let mut evals = vec![M31::ZERO; domain];
        for r in 0..phys_rows {
            let row_m31: Vec<M31> = packed_weights[r * phys_cols..(r + 1) * phys_cols]
                .iter()
                .map(|&v| M31::from_i64(i64::from(v)))
                .collect();
            fft.forward_eval_m31(&row_m31, &mut evals).unwrap();
            for (col, &ev) in columns.iter_mut().zip(&evals) {
                col[r] = ev;
            }
        }
        let tree = SaltedMerkleTree512::build(101, &columns, vec![[0x33; 64]; domain]).unwrap();

        let mut levels = vec![LigeritoLevelSpec {
            level: 0,
            log_rows,
            log_cols,
            blowup_bits: blowup,
            cap_depth: 2,
            q_queries: 920,
        }];
        let mut cur_cols = log_cols;
        let mut lvl = 1u8;
        while cur_cols > 4 || lvl == 1 {
            let next_rows = if cur_cols <= 4 {
                cur_cols - 2
            } else {
                (cur_cols - 2).min(4)
            };
            let next_cols = cur_cols - next_rows;
            levels.push(LigeritoLevelSpec {
                level: lvl,
                log_rows: next_rows,
                log_cols: next_cols,
                blowup_bits: blowup,
                cap_depth: 2,
                q_queries: 920,
            });
            cur_cols = next_cols;
            lvl += 1;
            if cur_cols <= 4 {
                break;
            }
        }
        let source_ids: Vec<u32> = (0..levels.len()).map(|i| 101 + i as u32).collect();
        let raw_bytes: Vec<u8> = weight_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let anchor = Bf16ProjectionAnchor {
            root: tree.root(),
            raw_sha512: sha512(&raw_bytes),
            weight_grid,
            rows,
            k,
            low_output_bits,
            levels,
            source_ids,
        };
        TestTile {
            anchor,
            packed_weights,
            tree,
            columns,
            weight_words,
        }
    }

    fn compute_served_and_diags(
        tile: &TestTile,
        activations: &[Vec<u16>],
    ) -> (Vec<Vec<u16>>, Vec<Vec<i32>>) {
        let mut served = Vec::with_capacity(activations.len());
        let mut diags = Vec::with_capacity(activations.len());
        let dw = tile.anchor.weight_grid.len();
        for x in activations {
            let x_grid = Bf16DigitGrid::from_words(x).unwrap();
            let dx = x_grid.len();
            let width = dw + dx - 1;
            let mut pos_y = Vec::with_capacity(tile.anchor.rows);
            let mut pos_d = vec![0i32; tile.anchor.rows * width];
            let mut w_dig = vec![0i8; dw];
            let mut x_dig = vec![0i8; dx];
            for o in 0..tile.anchor.rows {
                let w_row = &tile.weight_words[o * tile.anchor.k..(o + 1) * tile.anchor.k];
                pos_y.push(bf16_dot(w_row, x).unwrap().bits);
                for j in 0..tile.anchor.k {
                    tile.anchor
                        .weight_grid
                        .digits(w_row[j], &mut w_dig)
                        .unwrap();
                    x_grid.digits(x[j], &mut x_dig).unwrap();
                    for a in 0..dw {
                        for b in 0..dx {
                            pos_d[o * width + a + b] += i32::from(w_dig[a]) * i32::from(x_dig[b]);
                        }
                    }
                }
            }
            served.push(pos_y);
            diags.push(pos_d);
        }
        (served, diags)
    }

    fn successor_salts(levels: &[LigeritoLevelSpec], tag: u8) -> Vec<Vec<[u8; 64]>> {
        levels[1..]
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let domain = 1usize << (l.log_cols + l.blowup_bits);
                vec![[tag.wrapping_add(i as u8); 64]; domain]
            })
            .collect()
    }

    fn run_roundtrip(
        tile: &TestTile,
        activations: &[Vec<u16>],
        force_wide23: bool,
    ) -> SuccinctProjectionReceipt {
        let (served, diags) = compute_served_and_diags(tile, activations);
        let ctx = PublicProjectionContext {
            registry_sha512: [0x11; 64],
            request_sha512: [0x22; 64],
            source_slot: 7,
            output_row_offset: 0,
        };
        let grids: Vec<Bf16DigitGrid> = activations
            .iter()
            .map(|x| Bf16DigitGrid::from_words(x).unwrap())
            .collect();
        let (flat_words, e0s, _) =
            expand_served_for_tile(&served, tile.anchor.rows, &grids, tile.anchor.weight_grid);
        let r_pow2 = tile.anchor.rows.next_power_of_two();
        let mut flat_diags = Vec::with_capacity(flat_words.len());
        for (pos_d, &g) in diags.iter().zip(&grids) {
            let width = tile.anchor.weight_grid.len() + g.len() - 1;
            for r in pos_d.chunks_exact(width) {
                flat_diags.push(r.to_vec());
            }
            for _ in tile.anchor.rows..r_pow2 {
                flat_diags.push(vec![0i32; width]);
            }
        }
        let preview = build_carry_collapse_witness_borrowed(
            &flat_diags,
            &e0s,
            tile.anchor.k,
            &flat_words,
            force_wide23,
        )
        .unwrap();
        let (wit_levels, wit_source_ids) = default_witness_pcs_schedule(
            preview.committed_column_count(),
            preview.padded_rows,
            500,
        );
        let wit_base_salts =
            vec![[0x77; 64]; 1usize << (wit_levels[0].log_cols + wit_levels[0].blowup_bits)];
        let limits = WireLimits::default();

        let receipt = tile
            .anchor
            .prove_succinct_projection(
                &ctx,
                activations,
                &served,
                &diags,
                &CpuReferenceGpuBackend,
                &tile.packed_weights,
                &tile.tree,
                &tile.columns.as_slice(),
                successor_salts(&tile.anchor.levels, 0x41),
                &wit_levels,
                &wit_source_ids,
                wit_base_salts,
                successor_salts(&wit_levels, 0x81),
                force_wide23,
                &limits,
            )
            .unwrap();

        let pinned_hy = obry_v2_frame_digest(&receipt.obry);
        let verified = tile
            .anchor
            .verify_succinct_projection(
                &ctx,
                activations,
                &receipt,
                Some(&pinned_hy),
                &wit_levels,
                &wit_source_ids,
                &limits,
            )
            .unwrap();
        assert_eq!(verified, served);
        receipt
    }

    #[test]
    fn stage_a_design_tile_roundtrip_narrow16_and_wide23() {
        let w = vec![
            0x3f80, 0x4300, 0x4040, 0x4080, 0xbf80, 0x4000, 0xc300, 0x0000,
        ];
        let tile = build_registered_tile(2, 4, 1, w);
        let activations = vec![
            vec![0x3f80, 0x3f80, 0x0000, 0x3f80],
            vec![0x4300, 0x0000, 0x3f00, 0xbf80],
        ];
        let r_n16 = run_roundtrip(&tile, &activations, false);
        let r_w23 = run_roundtrip(&tile, &activations, true);
        assert!(r_n16.obry.len() <= HEADER_BYTES + 2 * 2 * 2);
        assert!(r_w23.obry.len() <= HEADER_BYTES + 2 * 2 * 2);
    }

    #[test]
    fn stage_a_singleton_row_n_zero_roundtrip() {
        // R = 1, K = 8, P = 1 -> live_rows = 1, padded_rows = 1 (n = 0 variables!).
        let tile = build_registered_tile(
            1,
            8,
            0,
            vec![
                0x3f80, 0xbf80, 0x4000, 0x3f00, 0x0000, 0x3b80, 0x0001, 0xbf00,
            ],
        );
        let activations = vec![vec![
            0xbf80, 0x3f80, 0x3f80, 0x4000, 0x3f80, 0x3f80, 0x0001, 0x3f80,
        ]];
        let r = run_roundtrip(&tile, &activations, false);
        assert_eq!(r.obry.len(), HEADER_BYTES + 2);
        let r_w23 = run_roundtrip(&tile, &activations, true);
        assert_eq!(r_w23.obry.len(), HEADER_BYTES + 2);
    }

    #[test]
    fn stage_a_ragged_non_power_of_two_tile_and_positions() {
        // R = 3 (pads to 4), K = 3 (pads to 4), P = 3 (pads to 4) -> 12 live rows, 16 padded rows.
        // Includes exact midpoint tie, sticky-bit tie break, negative zero, and subnormal.
        let w = vec![
            0x3f80, 0x3b80, 0x0001, // row 0: 1.0, 2^-8, 2^-133
            0xbf80, 0x3f80, 0x8001, // row 1: -1.0, 1.0, -2^-133
            0x3f80, 0xbb00, 0x0000, // row 2: 1.0, -2^-9, 0.0
        ];
        let tile = build_registered_tile(3, 3, 1, w);
        let activations = vec![
            vec![0x3f80, 0x3f80, 0x0000], // exact midpoint 1 + 2^-8, exact 0, exact 1 - 2^-9
            vec![0x3f80, 0x3f80, 0x0001], // sticky 1 + 2^-8 + 2^-266, exact -2^-266 (-0), exact 1 - 2^-9
            vec![0x0000, 0x0000, 0x0001], // exact 0, -2^-266 (-0), 0
        ];
        run_roundtrip(&tile, &activations, false);
        run_roundtrip(&tile, &activations, true);
    }

    #[test]
    fn stage_a_medium_tile_roundtrip_and_byte_budget() {
        // 32 rows x 64 inputs x 8 positions = 256 BF16 outputs across multi-digit spans.
        let mut w = Vec::with_capacity(32 * 64);
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_bf16 = || -> u16 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let sign = ((state >> 63) as u16) << 15;
            let exp = (118 + ((state >> 56) % 20)) as u16;
            let mant = ((state >> 48) & 0x7f) as u16;
            sign | (exp << 7) | mant
        };
        for _ in 0..32 * 64 {
            w.push(next_bf16());
        }
        let tile = build_registered_tile(32, 64, 2, w);
        let activations: Vec<Vec<u16>> = (0..8)
            .map(|_| (0..64).map(|_| next_bf16()).collect())
            .collect();
        let receipt = run_roundtrip(&tile, &activations, false);
        assert_eq!(u16::from_le_bytes([receipt.obry[4], receipt.obry[5]]), 2);
        assert!(
            receipt.obry.len() < HEADER_BYTES + 8 * 32 * 2,
            "OBRY v2 ({}) should strictly beat raw OBRY v1 ({})",
            receipt.obry.len(),
            HEADER_BYTES + 8 * 32 * 2
        );
        assert_eq!(u16::from_le_bytes([receipt.obrs[4], receipt.obrs[5]]), 2);
        assert!(!receipt.obpo.is_empty());
    }

    #[test]
    fn parallel_weight_opening_vectors_and_witness_fold_match_schoolbook() {
        // P = 32, R = 16 (lo_bits = 3 -> lo.len() = 8), K = 16 -> exercises parallel
        // fold_activations_tiled, parallel 8-wide SoA outer_product_into, and parallel
        // 4-product u64 fold_witness_coeff_rows.
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_bf16 = || -> u16 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if (state & 0x1f) == 0 {
                return if (state >> 63) != 0 { 0x8000 } else { 0x0000 };
            }
            let sign = ((state >> 63) as u16) << 15;
            let exp = (116 + ((state >> 56) % 24)) as u16;
            let mant = ((state >> 48) & 0x7f) as u16;
            sign | (exp << 7) | mant
        };
        let rows = 16usize;
        let k = 16usize;
        let positions = 32usize;
        let w: Vec<u16> = (0..rows * k).map(|_| next_bf16()).collect();
        let tile = build_registered_tile(rows, k, 3, w);
        let activations: Vec<Vec<u16>> = (0..positions)
            .map(|_| (0..k).map(|_| next_bf16()).collect())
            .collect();
        let grids: Vec<Bf16DigitGrid> = activations
            .iter()
            .map(|x| Bf16DigitGrid::from_words(x).unwrap())
            .collect();
        let make_ext = |seed: u32| -> F {
            F::from_m31_limbs(core::array::from_fn(|j| {
                M31::new(1 + seed.wrapping_mul(97).wrapping_add(j as u32 * 31) % 1_000_000_007)
            }))
        };
        let row_bits = tile.anchor.row_bits().unwrap() as usize;
        let pos_bits = positions.ilog2() as usize;
        let r_idx: Vec<F> = (0..row_bits + pos_bits)
            .map(|i| make_ext(10 + i as u32))
            .collect();
        let z = make_ext(99);

        let (fast_rows, fast_cols) =
            build_weight_opening_vectors(&tile.anchor, &activations, &grids, &r_idx, z).unwrap();

        // Schoolbook reference for build_weight_opening_vectors.
        let lo_bits = tile.anchor.low_output_bits as usize;
        let lo = build_eq_table_lsb(&r_idx[..lo_bits]);
        let hi = build_eq_table_lsb(&r_idx[lo_bits..row_bits]);
        let pos_eq = build_eq_table_lsb(&r_idx[row_bits..]);
        let dw = tile.anchor.weight_grid.len();
        let dx_max = grids.iter().map(|g| g.len()).max().unwrap_or(1);
        let z_pows = powers(z, dw + dx_max);
        let mut ref_rows: Vec<F> = z_pows[..dw]
            .iter()
            .flat_map(|&wv| hi.iter().map(move |&h| wv * h))
            .collect();
        ref_rows.resize(dw.next_power_of_two() * hi.len(), F::ZERO);
        let mut ref_input = vec![F::ZERO; k.next_power_of_two()];
        for ((x, &grid), &peq) in activations.iter().zip(&grids).zip(&pos_eq) {
            let mut digits = vec![0i8; grid.len()];
            for (dst, &word) in ref_input.iter_mut().zip(x.iter()) {
                grid.digits(word, &mut digits).unwrap();
                let mut acc = F::ZERO;
                for (&d, &zp) in digits.iter().zip(&z_pows) {
                    if d != 0 {
                        acc += zp.scale_m31(M31::from_i64(i64::from(d)));
                    }
                }
                *dst += peq * acc;
            }
        }
        let ref_cols: Vec<F> = lo
            .iter()
            .flat_map(|&l| ref_input.iter().map(move |&v| l * v))
            .collect();
        assert_eq!(fast_rows, ref_rows);
        assert_eq!(fast_cols, ref_cols);

        // Verify fold_witness_coeff_rows at phys_cols = 4096 (above parallel threshold) with max M31 limbs.
        let phys_cols = 4096usize;
        let coeff_rows: Vec<Vec<M31>> = (0..11)
            .map(|r| {
                (0..phys_cols)
                    .map(|c| {
                        if (r + c) % 13 == 0 {
                            M31::new(oboro_core::M31_PRIME - 1)
                        } else {
                            M31::new(((r * 131 + c * 17) % 997) as u32)
                        }
                    })
                    .collect()
            })
            .collect();
        let row_weights: Vec<F> = (0..11)
            .map(|r| {
                if r == 3 {
                    F::ZERO
                } else if r == 7 {
                    F::from_m31_limbs([M31::new(oboro_core::M31_PRIME - 1); 16])
                } else {
                    make_ext(200 + r as u32)
                }
            })
            .collect();
        let fast_folded = fold_witness_coeff_rows(&coeff_rows, &row_weights, phys_cols);
        let mut ref_folded = vec![F::ZERO; phys_cols];
        for (row, &rw) in coeff_rows.iter().zip(&row_weights) {
            for (dst, &cell) in ref_folded.iter_mut().zip(row) {
                *dst += rw.scale_m31(cell);
            }
        }
        assert_eq!(fast_folded, ref_folded);
    }
}
