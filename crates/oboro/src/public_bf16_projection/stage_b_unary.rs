//! RFC-0015 Stage B committed BF16 unary operator link (`OBRU` v2: `Exp`, `Sigmoid`, `SiLU`).
//!
//! Authenticates `Y[i] in Encl_op(X[i])` (`|Y[i] - op(X[i])| <= 0.5 ULP(Y[i])`) against
//! Oboro's certified 65,280-entry half-ULP unary enclosure table (`oboro_ir::native_fp::Bf16Unary`)
//! directly between committed `wit_root_in` (`y_col_index_in`) and newly committed 1-column
//! `wit_root_out` (`y_col_index = 0`), with **ZERO hidden-layer `OBRY` frames on disk**!
//!
//! - Uses a single `LogUp` binary fraction-tree GKR proof (packed via `g(1)`-omitted 31-bit
//!   `CompactRangeLookupGkrProof` in `OBRU` v2) over `(x_i + gamma * y_i + gamma^2 * is_live_i)`:
//!   - Live rows (`i < live_rows`, `is_live = 1`) MUST match certified `(x_k, y_k)` pairs checked
//!     fail-closed via `op.check(x_k, y_k)` (encoded with canonical delta-ULEB128 keys & `count-1`).
//!   - Padded rows (`i >= live_rows`, `is_live = 0`) MUST match `(0, 0, 0)`, proving `y_words[i] == 0`
//!     on every padded row even when `op(0) != 0` (`Exp(0) = 1.0`, `Sigmoid(0) = 0.5`)!
//! - Returns a standard [`StageBVerifiedCommitment`] (`wit_root_out`, `y_col_index = 0`, proven
//!   finite `y_words in [0, 65_535]` and `0` on padded rows) that directly feeds
//!   [`super::stage_b_chain::prove_stage_b_chained_layer`] / `verify_stage_b_chained_layer`
//!   for full nonlinear multi-layer neural network chains (`W_0 -> SiLU -> W_1`)!

use super::obrs_packed::{read_ext16_packed31, read_uleb128_canon, CompactRangeLookupGkrProof};
#[cfg(feature = "proving")]
use super::obrs_packed::{write_ext16_packed31, write_uleb128};
use super::stage_b::StageBVerifiedCommitment;
#[cfg(feature = "proving")]
use super::stage_b_chain::StageBCommittedLayerState;
use super::succinct::{read_f, read_gkr, witness_compact_l0_layout};
#[cfg(feature = "proving")]
use super::succinct::{write_f, write_gkr, WitnessCommitment};
#[cfg(feature = "proving")]
use super::wire::{begin_frame, check_size};
use super::wire::{invalid, open_frame, HEADER_BYTES};
use super::*;
use oboro_core::{transcript::round_error_up, ChallengePhase, ExtensionField, WireLimits};
#[cfg(feature = "proving")]
use oboro_ir::native_fp::carry_collapse::FractionLayerProof;
use oboro_ir::native_fp::carry_collapse::{
    build_eq_table_lsb, eval_eq_point, FractionPair, RangeLookupGkrProof, MAX_LOOKUP_PARTITION_SIZE,
};
use oboro_ir::native_fp::{bf16_unary_table_digest, Bf16Unary};
use oboro_pcs::interlevel::{
    composed_recursive_error, validate_recursive_geometry, validate_recursive_geometry_compact,
};
use oboro_pcs::udr::require_policy3_security;
#[cfg(feature = "proving")]
use oboro_pcs::{CircleFftPlan, CompactL0Layout};

const OBRU_MAGIC: [u8; 4] = *b"OBRU";
const MAX_FRAME_BYTES: usize = 32 << 20;

/// Maximum certified `(x_word, y_word)` pairs for any single unary operator
/// (`65,280` finite inputs × at most `3` valid finite encodings incl. `±0`).
pub const MAX_UNARY_ACTIVE_PAIRS: usize = 196_608;

/// Complete Stage B committed unary-link receipt (`OBRU` v2): ZERO hidden `OBRY` bytes on disk!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBUnaryReceipt {
    pub obru: Vec<u8>,
}

/// Decoded `OBRU` v1 frame components (retained for backward-compat wire controls).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedObruV1<'a> {
    pub op: Bf16Unary,
    pub flags: RegimeFlags,
    pub live_rows: usize,
    pub wit_root_out: [u8; 64],
    pub pair_mu_root: [u8; 64],
    pub pair_mu: Vec<(u32, u32)>,
    pub unary_lut_gkr: RangeLookupGkrProof,
    pub x_at_r_lut: F,
    pub y_at_r_lut: F,
    pub in_pcs_body: &'a [u8],
    pub out_pcs_body: &'a [u8],
}

/// Decoded canonical compact `OBRU` v2 frame components.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedObruV2<'a> {
    pub op: Bf16Unary,
    pub flags: RegimeFlags,
    pub live_rows: usize,
    pub wit_root_out: [u8; 64],
    pub pair_mu_root: [u8; 64],
    pub pair_mu: Vec<(u32, u32)>,
    pub unary_lut_gkr: CompactRangeLookupGkrProof,
    pub x_at_r_lut: F,
    pub y_at_r_lut: F,
    pub in_pcs_body: &'a [u8],
    pub out_pcs_body: &'a [u8],
}

fn op_to_u8(op: Bf16Unary) -> u8 {
    match op {
        Bf16Unary::Exp => 1,
        Bf16Unary::Sigmoid => 2,
        Bf16Unary::Silu => 3,
    }
}

fn op_from_u8(tag: u8) -> Option<Bf16Unary> {
    match tag {
        1 => Some(Bf16Unary::Exp),
        2 => Some(Bf16Unary::Sigmoid),
        3 => Some(Bf16Unary::Silu),
        _ => None,
    }
}

/// Combined Policy 3 (`<= 2^-360`) interactive soundness error for a Stage B committed unary link,
/// union-bounding the input column opening (`wit_root_in`), the output column opening
/// (`wit_root_out`), the `LogUp` GKR tree, and the `gamma_u` tuple-collision error over `Ext16M31`.
pub fn stage_b_unary_interactive_error(
    live_rows: usize,
    in_wit_levels: &[LigeritoLevelSpec],
    out_wit_levels: &[LigeritoLevelSpec],
) -> Result<f64, OboroError> {
    if live_rows == 0 || live_rows > MAX_LOOKUP_PARTITION_SIZE {
        return Err(invalid("Stage B unary live_rows out of range"));
    }
    let padded_rows = live_rows.next_power_of_two();
    if padded_rows > MAX_LOOKUP_PARTITION_SIZE {
        return Err(invalid("Stage B unary padded_rows exceeds 2^27 cap"));
    }
    let lut_deg = 1_161u32 + (padded_rows as u32) + (MAX_UNARY_ACTIVE_PAIRS as u32) + 2;
    let err_in = composed_recursive_error::<F>(in_wit_levels, lut_deg)?;
    let err_out = composed_recursive_error::<F>(out_wit_levels, 4)?;
    // Degree-2 tuple compression collision bound across padded_rows x MAX_UNARY_ACTIVE_PAIRS over Ext16M31.
    let f16_card = (f64::from(oboro_core::M31_PRIME)).powi(16);
    let tuple_err =
        round_error_up(2.0 * (padded_rows as f64) * (MAX_UNARY_ACTIVE_PAIRS as f64) / f16_card);
    let total = round_error_up(round_error_up(err_in + err_out) + tuple_err);
    require_policy3_security(total).map_err(VerifyError::from)?;
    Ok(total)
}

/// Exact `O(n)` multilinear prefix sum `sum_{idx < live} eq(r, idx) = MLE(is_live)(r)`.
pub fn eval_prefix_eq1(live: usize, r: &[F]) -> F {
    let n = r.len();
    if live == 0 {
        return F::ZERO;
    }
    if n == 0 || live >= (1usize << n) {
        return F::ONE;
    }
    let mut total = F::ZERO;
    let mut high_prod = F::ONE;
    for k in (0..n).rev() {
        if ((live >> k) & 1) == 1 {
            // Bit k = 0 covers all 2^k lower suffixes, whose eq sum is identically 1!
            total += high_prod * (F::ONE - r[k]);
            high_prod *= r[k];
        } else {
            high_prod *= F::ONE - r[k];
        }
    }
    total
}

fn scalars_bytes<const K: usize>(vals: [F; K]) -> Vec<u8> {
    let mut out = Vec::with_capacity(K * F::WIRE_BYTES);
    for v in vals {
        v.write_le_bytes(&mut out);
    }
    out
}

fn eval_cubic(msg: [F; 4], r: F) -> F {
    let inv2 = F::from_m31(M31::new(2)).inv().expect("2 invertible in M31");
    let inv6 = F::from_m31(M31::new(6)).inv().expect("6 invertible in M31");
    let d1 = msg[1] - msg[0];
    let d2 = msg[2] - msg[1];
    let d3 = msg[3] - msg[2];
    let dd1 = d2 - d1;
    let dd2 = d3 - d2;
    let ddd = dd2 - dd1;
    let a3 = ddd * inv6;
    let a2 = dd1 * inv2 - F::from_m31(M31::new(3)) * a3;
    let a1 = d1 - a2 - a3;
    msg[0] + r * (a1 + r * (a2 + r * a3))
}

fn join_pair(a: FractionPair, b: FractionPair) -> FractionPair {
    FractionPair {
        num: a.num * b.den + b.num * a.den,
        den: a.den * b.den,
    }
}

fn mix_pair(a: FractionPair, b: FractionPair, branch: F) -> FractionPair {
    FractionPair {
        num: a.num + (b.num - a.num) * branch,
        den: a.den + (b.den - a.den) * branch,
    }
}

fn combine_pair(p: FractionPair, eta: F) -> F {
    p.num + eta * p.den
}

#[cfg(feature = "proving")]
fn fold_ext_lsb(v: &mut Vec<F>, r: F) {
    let half = v.len() / 2;
    for j in 0..half {
        let a = v[2 * j];
        let b = v[2 * j + 1];
        v[j] = a + (b - a) * r;
    }
    v.truncate(half);
}

#[cfg(feature = "proving")]
fn interp023(a: F, b: F) -> [F; 3] {
    let d = b - a;
    let v2 = b + d;
    let v3 = v2 + d;
    [a, v2, v3]
}

#[cfg(feature = "proving")]
fn prove_unit_fraction_tree(
    tr: &mut Transcript512,
    label: &[u8],
    denoms: &[F],
) -> Result<(RangeLookupGkrProof, Vec<F>), OboroError> {
    let len = denoms.len();
    if len == 0 || !len.is_power_of_two() {
        return Err(invalid("unary fraction tree length must be a power of two"));
    }
    let depth = len.ilog2() as usize;
    let leaves: Vec<FractionPair> = denoms
        .iter()
        .map(|&den| FractionPair { num: F::ONE, den })
        .collect();
    if depth == 0 {
        let root = leaves[0];
        tr.absorb_bytes(label, &scalars_bytes([root.num, root.den]))?;
        return Ok((
            RangeLookupGkrProof {
                root,
                layers: Vec::new(),
            },
            Vec::new(),
        ));
    }

    let mut levels: Vec<Vec<FractionPair>> = Vec::with_capacity(depth + 1);
    levels.push(leaves);
    while levels.last().expect("nonempty").len() > 1 {
        let prev = levels.last().expect("nonempty");
        let next: Vec<FractionPair> = prev
            .chunks_exact(2)
            .map(|pair| join_pair(pair[0], pair[1]))
            .collect();
        levels.push(next);
    }
    levels.reverse();
    let root = levels[0][0];
    tr.absorb_bytes(label, &scalars_bytes([root.num, root.den]))?;

    let mut point_lsb: Vec<F> = Vec::with_capacity(depth);
    let mut layers = Vec::with_capacity(depth);
    let mut parent = root;

    for d in 0..depth {
        let children_level = &levels[d + 1];
        let (rounds, end_children, next_point) = if d == 0 {
            let pair = [children_level[0], children_level[1]];
            if join_pair(pair[0], pair[1]) != parent {
                return Err(invalid("unary fraction tree root join mismatch"));
            }
            (Vec::new(), pair, Vec::new())
        } else {
            tr.absorb_bytes(
                b"unary-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"unary-gkr-eta")?;
            let mut eq_tbl = build_eq_table_lsb(&point_lsb);
            let mut claim = combine_pair(parent, eta);
            let mut layer_rounds = Vec::with_capacity(d);
            let mut next_pt = Vec::with_capacity(d);
            let mut state: Vec<[F; 4]> = children_level
                .chunks_exact(2)
                .map(|c| [c[0].num, c[0].den, c[1].den, c[1].num + eta * c[1].den])
                .collect();
            for _ in 0..d {
                let mut m023 = [F::ZERO; 3];
                for (eq_pair, cp) in eq_tbl.chunks_exact(2).zip(state.chunks_exact(2)) {
                    let eq_v = interp023(eq_pair[0], eq_pair[1]);
                    let ln = interp023(cp[0][0], cp[1][0]);
                    let ld = interp023(cp[0][1], cp[1][1]);
                    let rd = interp023(cp[0][2], cp[1][2]);
                    let rc = interp023(cp[0][3], cp[1][3]);
                    for t in 0..3 {
                        m023[t] += eq_v[t] * (ln[t] * rd[t] + ld[t] * rc[t]);
                    }
                }
                let msg = [m023[0], claim - m023[0], m023[1], m023[2]];
                tr.absorb_bytes(b"unary-gkr-cubic", &scalars_bytes(msg))?;
                let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"unary-gkr-coord")?;
                claim = eval_cubic(msg, r);
                layer_rounds.push(msg);
                next_pt.push(r);
                fold_ext_lsb(&mut eq_tbl, r);
                let half = state.len() / 2;
                for j in 0..half {
                    let a = state[2 * j];
                    let b = state[2 * j + 1];
                    state[j] = [
                        a[0] + (b[0] - a[0]) * r,
                        a[1] + (b[1] - a[1]) * r,
                        a[2] + (b[2] - a[2]) * r,
                        a[3] + (b[3] - a[3]) * r,
                    ];
                }
                state.truncate(half);
            }
            let s = state[0];
            let end_pair = [
                FractionPair {
                    num: s[0],
                    den: s[1],
                },
                FractionPair {
                    num: s[3] - eta * s[2],
                    den: s[2],
                },
            ];
            if eq_tbl[0] * combine_pair(join_pair(end_pair[0], end_pair[1]), eta) != claim {
                return Err(invalid("unary fraction GKR terminal gate mismatch"));
            }
            (layer_rounds, end_pair, next_pt)
        };

        tr.absorb_bytes(
            b"unary-gkr-children",
            &scalars_bytes([
                end_children[0].num,
                end_children[0].den,
                end_children[1].num,
                end_children[1].den,
            ]),
        )?;
        let branch: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"unary-gkr-branch")?;
        let mut next_full = Vec::with_capacity(d + 1);
        next_full.push(branch);
        next_full.extend_from_slice(&next_point);
        point_lsb = next_full;
        parent = mix_pair(end_children[0], end_children[1], branch);
        layers.push(FractionLayerProof {
            rounds,
            children: end_children,
        });
    }

    Ok((RangeLookupGkrProof { root, layers }, point_lsb))
}

fn verify_unit_fraction_tree_compact(
    tr: &mut Transcript512,
    label: &[u8],
    len: usize,
    expected_sum: F,
    proof: &CompactRangeLookupGkrProof,
) -> Result<(Vec<F>, FractionPair), OboroError> {
    if len == 0 || !len.is_power_of_two() {
        return Err(invalid("unary fraction tree length must be a power of two"));
    }
    let depth = len.ilog2() as usize;
    if proof.layers.len() != depth {
        return Err(invalid("unary fraction tree depth mismatch"));
    }
    if proof.root.den == F::ZERO {
        return Err(invalid("unary fraction tree root denominator vanished"));
    }
    if proof.root.num != expected_sum * proof.root.den {
        return Err(invalid(
            "unary fraction tree root disagrees with unary table sum",
        ));
    }
    tr.absorb_bytes(label, &scalars_bytes([proof.root.num, proof.root.den]))?;
    if depth == 0 {
        return Ok((Vec::new(), proof.root));
    }

    let mut point_lsb: Vec<F> = Vec::with_capacity(depth);
    let mut parent = proof.root;

    for (d, layer) in proof.layers.iter().enumerate() {
        if layer.rounds.len() != d {
            return Err(invalid("unary fraction GKR round count mismatch"));
        }
        let next_point = if d == 0 {
            if join_pair(layer.children[0], layer.children[1]) != parent {
                return Err(invalid("unary fraction GKR root join failed"));
            }
            Vec::new()
        } else {
            tr.absorb_bytes(
                b"unary-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"unary-gkr-eta")?;
            let mut claim = combine_pair(parent, eta);
            let mut next_pt = Vec::with_capacity(d);
            for &round in &layer.rounds {
                let msg = round.to_full(claim);
                tr.absorb_bytes(b"unary-gkr-cubic", &scalars_bytes(msg))?;
                let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"unary-gkr-coord")?;
                claim = eval_cubic(msg, r);
                next_pt.push(r);
            }
            let eq_val = eval_eq_point(&point_lsb, &next_pt);
            let gate = combine_pair(join_pair(layer.children[0], layer.children[1]), eta);
            if eq_val * gate != claim {
                return Err(invalid("unary fraction GKR terminal gate failed"));
            }
            next_pt
        };

        tr.absorb_bytes(
            b"unary-gkr-children",
            &scalars_bytes([
                layer.children[0].num,
                layer.children[0].den,
                layer.children[1].num,
                layer.children[1].den,
            ]),
        )?;
        let branch: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"unary-gkr-branch")?;
        let mut next_full = Vec::with_capacity(d + 1);
        next_full.push(branch);
        next_full.extend_from_slice(&next_point);
        point_lsb = next_full;
        parent = mix_pair(layer.children[0], layer.children[1], branch);
    }

    Ok((point_lsb, parent))
}

fn hash_unary_pair_mu(op: Bf16Unary, live_rows: usize, pair_mu: &[(u32, u32)]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-stage-b-unary-pair-mu-v1");
    h.update(&bf16_unary_table_digest());
    h.update(&[op_to_u8(op)]);
    h.update(&(live_rows as u64).to_le_bytes());
    h.update(&(pair_mu.len() as u32).to_le_bytes());
    for &(key, count) in pair_mu {
        h.update(&key.to_le_bytes());
        h.update(&count.to_le_bytes());
    }
    h.finalize()
}

fn eval_unary_rhs_sum(
    op: Bf16Unary,
    live_rows: usize,
    padded_rows: usize,
    pair_mu: &[(u32, u32)],
    gamma_u: F,
    alpha_u: F,
) -> Result<F, OboroError> {
    if pair_mu.is_empty() || pair_mu.len() > MAX_UNARY_ACTIVE_PAIRS {
        return Err(invalid("Stage B unary pair_mu count out of range"));
    }
    let g2 = gamma_u * gamma_u;
    let mut prev_key: Option<u32> = None;
    let mut count_sum = 0u64;
    let mut denoms = Vec::with_capacity(pair_mu.len());
    for &(key, count) in pair_mu {
        if prev_key.is_some_and(|pk| key <= pk) {
            return Err(invalid("Stage B unary pair_mu keys not strictly ascending"));
        }
        prev_key = Some(key);
        if count == 0 {
            return Err(invalid("Stage B unary pair_mu contains zero multiplicity"));
        }
        count_sum = count_sum.saturating_add(u64::from(count));
        let x_word = (key >> 16) as u16;
        let y_word = (key & 0xFFFF) as u16;
        op.check(x_word, y_word)?;
        let tuple = F::from_m31(M31::new(u32::from(x_word)))
            + gamma_u.scale_m31(M31::new(u32::from(y_word)))
            + g2;
        denoms.push(alpha_u - tuple);
    }
    if count_sum != live_rows as u64 {
        return Err(invalid(
            "Stage B unary pair_mu multiplicity sum disagrees with live_rows",
        ));
    }

    let mut prefixes = Vec::with_capacity(denoms.len());
    let mut acc = F::ONE;
    for &d in &denoms {
        prefixes.push(acc);
        acc *= d;
    }
    let mut inv_all = acc
        .inv()
        .ok_or_else(|| invalid("Stage B unary lookup challenge hit a certified-pair pole"))?;
    let mut total = F::ZERO;
    for ((&(_, count), &d), &pref) in pair_mu.iter().zip(&denoms).zip(&prefixes).rev() {
        let inv_d = inv_all * pref;
        inv_all *= d;
        total += inv_d.scale_m31(M31::new(count));
    }

    let padded_count = padded_rows - live_rows;
    if padded_count > 0 {
        let inv_alpha = alpha_u
            .inv()
            .ok_or_else(|| invalid("Stage B unary lookup challenge hit padded key 0 pole"))?;
        total += inv_alpha.scale_m31(M31::new(padded_count as u32));
    }
    Ok(total)
}

fn single_column_pcs_weights(
    num_cols: usize,
    col_index: usize,
    padded_rows: usize,
    r_pt: &[F],
    wit_levels: &[LigeritoLevelSpec],
) -> Result<(Vec<F>, Vec<F>), OboroError> {
    if col_index >= num_cols || !padded_rows.is_power_of_two() {
        return Err(invalid("invalid Stage B unary single-column PCS geometry"));
    }
    let n = padded_rows.ilog2() as usize;
    if r_pt.len() != n {
        return Err(invalid(
            "Stage B unary r_lut length disagrees with padded_rows",
        ));
    }
    let low_bits = wit_levels[0].log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    let col_bits = num_cols.next_power_of_two().ilog2() as usize;
    if wit_levels[0].log_rows as usize != col_bits + high_bits {
        return Err(invalid("Stage B unary witness PCS log_rows mismatch"));
    }
    let phys_rows = 1usize << (col_bits + high_bits);
    let phys_cols = 1usize << low_bits;
    let h_len = 1usize << high_bits;
    let low_active = n.min(low_bits);
    let low_eq = build_eq_table_lsb(&r_pt[..low_active]);
    let mut col_weights = vec![F::ZERO; phys_cols];
    col_weights[..low_eq.len()].copy_from_slice(&low_eq);
    let hi_eq = build_eq_table_lsb(&r_pt[low_active..]);
    let mut row_weights = vec![F::ZERO; phys_rows];
    row_weights[col_index * h_len..col_index * h_len + h_len].copy_from_slice(&hi_eq);
    Ok((row_weights, col_weights))
}

#[cfg(feature = "proving")]
fn commit_single_column_matrix(
    col: &[M31],
    wit_levels: &[LigeritoLevelSpec],
    source_id: u32,
    base_salts: Vec<[u8; 64]>,
) -> Result<WitnessCommitment, OboroError> {
    let padded_rows = col.len();
    if padded_rows == 0 || !padded_rows.is_power_of_two() {
        return Err(invalid(
            "Stage B unary output column length must be a power of two",
        ));
    }
    let n = padded_rows.ilog2() as usize;
    let low_bits = wit_levels[0].log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    if wit_levels[0].log_rows as usize != high_bits {
        return Err(invalid("Stage B unary out_wit_levels log_rows mismatch"));
    }
    let h_len = 1usize << high_bits;
    let phys_cols = 1usize << low_bits;
    let mut coeff_rows = vec![vec![M31::ZERO; phys_cols]; h_len];
    for (h, dst) in coeff_rows.iter_mut().enumerate() {
        let base = h << low_bits;
        let take = padded_rows.saturating_sub(base).min(phys_cols);
        dst[..take].copy_from_slice(&col[base..base + take]);
    }
    let depth = wit_levels[0].log_cols + wit_levels[0].blowup_bits;
    let fft = CircleFftPlan::new(depth).map_err(VerifyError::from)?;
    let domain = fft.domain_size();
    let mut encoded_columns: Vec<Vec<M31>> = (0..domain).map(|_| vec![M31::ZERO; h_len]).collect();
    let mut evals = vec![M31::ZERO; domain];
    for (row_idx, row) in coeff_rows.iter().enumerate() {
        fft.forward_eval_m31(row, &mut evals)
            .map_err(VerifyError::from)?;
        for (&v, dst_col) in evals.iter().zip(&mut encoded_columns) {
            dst_col[row_idx] = v;
        }
    }
    let tree = SaltedMerkleTree512::build(source_id, &encoded_columns, base_salts)
        .map_err(VerifyError::from)?;
    Ok(WitnessCommitment {
        coeff_rows,
        tree,
        encoded_columns,
    })
}

fn init_unary_transcript(
    op: Bf16Unary,
    in_commit: &StageBVerifiedCommitment,
    wit_root_out: &[u8; 64],
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-succinct-bf16-stage-b-unary-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_digest(b"bf16-unary-table-digest", &bf16_unary_table_digest())?;
    tr.absorb_u64(b"bf16-unary-op", u64::from(op_to_u8(op)))?;
    tr.absorb_u64(b"bf16-unary-live-rows", in_commit.live_rows as u64)?;
    tr.absorb_u64(b"bf16-unary-in-y-col", in_commit.y_col_index as u64)?;
    tr.absorb_phase1_root(b"unary-in-witness-root", &in_commit.wit_root)?;
    tr.absorb_phase1_root(b"unary-out-witness-root", wit_root_out)?;
    Ok(tr)
}

#[allow(clippy::too_many_arguments)]
fn init_unary_out_opening_transcript(
    op: Bf16Unary,
    in_commit: &StageBVerifiedCommitment,
    wit_root_out: &[u8; 64],
    pair_mu_root: &[u8; 64],
    r_lut: &[F],
    y_at_r_lut: F,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-stage-b-unary-out-opening-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_digest(b"bf16-unary-table-digest", &bf16_unary_table_digest())?;
    tr.absorb_u64(b"bf16-unary-op", u64::from(op_to_u8(op)))?;
    tr.absorb_phase1_root(b"unary-out-witness-root", wit_root_out)?;
    tr.absorb_digest(b"unary-in-witness-root", &in_commit.wit_root)?;
    tr.absorb_digest(b"unary-pair-mu-root", pair_mu_root)?;
    let mut bytes = Vec::with_capacity((r_lut.len() + 1) * F::WIRE_BYTES);
    for &c in r_lut {
        c.write_le_bytes(&mut bytes);
    }
    y_at_r_lut.write_le_bytes(&mut bytes);
    tr.absorb_bytes(b"unary-out-eval-statement", &bytes)?;
    Ok(tr)
}

/// Encodes `OBRU` v1 fail-closed wire envelope.
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn encode_obru_v1(
    op: Bf16Unary,
    flags: RegimeFlags,
    live_rows: usize,
    wit_root_out: &[u8; 64],
    pair_mu_root: &[u8; 64],
    pair_mu: &[(u32, u32)],
    unary_lut_gkr: &RangeLookupGkrProof,
    x_at_r_lut: F,
    y_at_r_lut: F,
    in_wit_levels: &[LigeritoLevelSpec],
    in_wit_source_ids: &[u32],
    in_wit_l0_layout: CompactL0Layout,
    in_pcs: &PublicRecursiveProof<F>,
    out_wit_levels: &[LigeritoLevelSpec],
    out_wit_source_ids: &[u32],
    out_wit_l0_layout: CompactL0Layout,
    out_pcs: &PublicRecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut payload = vec![op_to_u8(op), flags.bits(), 0, 0];
    payload.extend_from_slice(&(live_rows as u32).to_le_bytes());
    payload.extend_from_slice(wit_root_out);
    payload.extend_from_slice(pair_mu_root);
    payload.extend_from_slice(&(pair_mu.len() as u32).to_le_bytes());
    for &(key, count) in pair_mu {
        payload.extend_from_slice(&key.to_le_bytes());
        payload.extend_from_slice(&count.to_le_bytes());
    }
    write_gkr(&mut payload, unary_lut_gkr);
    write_f(&mut payload, x_at_r_lut);
    write_f(&mut payload, y_at_r_lut);

    check_size(HEADER_BYTES + payload.len() + 8, cap)?;
    let in_len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let in_start = payload.len();
    let in_nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len(),
        ..*limits
    };
    in_pcs.encode_compact_into(
        in_wit_levels,
        in_wit_source_ids,
        SourceKind::M31,
        Some(in_wit_l0_layout),
        &in_nested,
        &mut payload,
    )?;
    let in_pcs_len = payload.len() - in_start;
    payload[in_len_at..in_len_at + 4].copy_from_slice(&(in_pcs_len as u32).to_le_bytes());

    check_size(HEADER_BYTES + payload.len() + 4, cap)?;
    let out_len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let out_start = payload.len();
    let out_nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len(),
        ..*limits
    };
    out_pcs.encode_compact_into(
        out_wit_levels,
        out_wit_source_ids,
        SourceKind::M31,
        Some(out_wit_l0_layout),
        &out_nested,
        &mut payload,
    )?;
    let out_pcs_len = payload.len() - out_start;
    payload[out_len_at..out_len_at + 4].copy_from_slice(&(out_pcs_len as u32).to_le_bytes());

    let mut frame = begin_frame(OBRU_MAGIC, 1, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes an `OBRU` v1 frame fail-closed.
pub fn decode_obru_v1<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<DecodedObruV1<'a>, OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRU_MAGIC, 1, cap)?;
    let op = op_from_u8(cur.read_u8()?).ok_or_else(|| invalid("unknown OBRU unary operator"))?;
    let raw_flags = cur.read_u8()?;
    let flags = RegimeFlags::from_bits_checked(raw_flags)
        .ok_or(oboro_core::WireError::InvalidRegimeFlags { flags: raw_flags })?;
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let pad0 = cur.read_u8()?;
    let pad1 = cur.read_u8()?;
    if pad0 != 0 || pad1 != 0 {
        return Err(invalid("OBRU reserved body padding bytes must be zero"));
    }
    let live_rows = cur.read_u32()? as usize;
    if live_rows == 0 || live_rows > MAX_LOOKUP_PARTITION_SIZE {
        return Err(invalid("OBRU live_rows out of range"));
    }
    let wit_root_out = cur.read_digest512()?;
    let pair_mu_root = cur.read_digest512()?;
    let mu_len = cur.read_u32()? as usize;
    if mu_len == 0 || mu_len > MAX_UNARY_ACTIVE_PAIRS || cur.remaining() < mu_len.saturating_mul(8)
    {
        return Err(invalid(
            "OBRU pair_mu count exceeds limit or remaining bytes",
        ));
    }
    let mut pair_mu = Vec::with_capacity(mu_len);
    for _ in 0..mu_len {
        let key = cur.read_u32()?;
        let cnt = cur.read_u32()?;
        pair_mu.push((key, cnt));
    }
    let unary_lut_gkr = read_gkr(&mut cur)?;
    let x_at_r_lut = read_f(&mut cur)?;
    let y_at_r_lut = read_f(&mut cur)?;

    let in_pcs_len = cur.read_u32()? as usize;
    if in_pcs_len == 0 || in_pcs_len > cur.remaining() {
        return Err(invalid("OBRU input PCS opening length out of bounds"));
    }
    let in_pcs_body = cur.read_exact(in_pcs_len)?;

    let out_pcs_len = cur.read_u32()? as usize;
    if out_pcs_len == 0 || out_pcs_len != cur.remaining() {
        return Err(invalid(
            "OBRU output PCS opening length mismatch or trailing bytes",
        ));
    }
    let out_pcs_body = cur.read_exact(out_pcs_len)?;
    cur.ensure_empty(None)?;

    Ok(DecodedObruV1 {
        op,
        flags,
        live_rows,
        wit_root_out,
        pair_mu_root,
        pair_mu,
        unary_lut_gkr,
        x_at_r_lut,
        y_at_r_lut,
        in_pcs_body,
        out_pcs_body,
    })
}

/// Encodes canonical compact `OBRU` v2 fail-closed wire envelope:
/// - Strictly ascending canonical delta-ULEB128 `pair_mu` keys + canonical ULEB128 `count - 1`
///   (`~4 B` vs `8 B` per active pair, `-50%`),
/// - `g(1)`-omitted 31-bit `CompactRangeLookupGkrProof` (`186 B` vs `256 B` per cubic round,
///   `-27.34%`),
/// - Canonical 31-bit packed `x_at_r_lut` and `y_at_r_lut` (`62 B/scalar`, `M31_PRIME` rejected),
/// - Compact single-column input and output witness PCS openings.
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn encode_obru_v2(
    op: Bf16Unary,
    flags: RegimeFlags,
    live_rows: usize,
    wit_root_out: &[u8; 64],
    pair_mu_root: &[u8; 64],
    pair_mu: &[(u32, u32)],
    unary_lut_gkr: &CompactRangeLookupGkrProof,
    x_at_r_lut: F,
    y_at_r_lut: F,
    in_wit_levels: &[LigeritoLevelSpec],
    in_wit_source_ids: &[u32],
    in_wit_l0_layout: CompactL0Layout,
    in_pcs: &PublicRecursiveProof<F>,
    out_wit_levels: &[LigeritoLevelSpec],
    out_wit_source_ids: &[u32],
    out_wit_l0_layout: CompactL0Layout,
    out_pcs: &PublicRecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    if live_rows == 0
        || live_rows > MAX_LOOKUP_PARTITION_SIZE
        || pair_mu.is_empty()
        || pair_mu.len() > MAX_UNARY_ACTIVE_PAIRS
    {
        return Err(invalid("invalid OBRU v2 live_rows or pair_mu count"));
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut payload = vec![op_to_u8(op), flags.bits(), 0, 0];
    payload.extend_from_slice(&(live_rows as u32).to_le_bytes());
    payload.extend_from_slice(wit_root_out);
    payload.extend_from_slice(pair_mu_root);
    payload.extend_from_slice(&(pair_mu.len() as u32).to_le_bytes());
    let mut prev_key: Option<u32> = None;
    for &(key, count) in pair_mu {
        if count == 0 || count > MAX_LOOKUP_PARTITION_SIZE as u32 {
            return Err(invalid("OBRU v2 pair_mu count out of bounds"));
        }
        let gap = match prev_key {
            None => key,
            Some(prev) => {
                if key <= prev {
                    return Err(invalid("OBRU v2 pair_mu keys must be strictly ascending"));
                }
                key - prev - 1
            }
        };
        prev_key = Some(key);
        write_uleb128(gap, &mut payload);
        write_uleb128(count - 1, &mut payload);
    }
    unary_lut_gkr.write_packed31(&mut payload)?;
    write_ext16_packed31(x_at_r_lut, &mut payload);
    write_ext16_packed31(y_at_r_lut, &mut payload);

    check_size(HEADER_BYTES + payload.len() + 8, cap)?;
    let in_len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let in_start = payload.len();
    let in_nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len(),
        ..*limits
    };
    in_pcs.encode_compact_into(
        in_wit_levels,
        in_wit_source_ids,
        SourceKind::M31,
        Some(in_wit_l0_layout),
        &in_nested,
        &mut payload,
    )?;
    let in_pcs_len = payload.len() - in_start;
    payload[in_len_at..in_len_at + 4].copy_from_slice(&(in_pcs_len as u32).to_le_bytes());

    check_size(HEADER_BYTES + payload.len() + 4, cap)?;
    let out_len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let out_start = payload.len();
    let out_nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len(),
        ..*limits
    };
    out_pcs.encode_compact_into(
        out_wit_levels,
        out_wit_source_ids,
        SourceKind::M31,
        Some(out_wit_l0_layout),
        &out_nested,
        &mut payload,
    )?;
    let out_pcs_len = payload.len() - out_start;
    payload[out_len_at..out_len_at + 4].copy_from_slice(&(out_pcs_len as u32).to_le_bytes());

    let mut frame = begin_frame(OBRU_MAGIC, 2, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes a canonical compact `OBRU` v2 frame fail-closed.
pub fn decode_obru_v2<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<DecodedObruV2<'a>, OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRU_MAGIC, 2, cap)?;
    let op = op_from_u8(cur.read_u8()?).ok_or_else(|| invalid("unknown OBRU v2 unary operator"))?;
    let raw_flags = cur.read_u8()?;
    let flags = RegimeFlags::from_bits_checked(raw_flags)
        .ok_or(oboro_core::WireError::InvalidRegimeFlags { flags: raw_flags })?;
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let pad0 = cur.read_u8()?;
    let pad1 = cur.read_u8()?;
    if pad0 != 0 || pad1 != 0 {
        return Err(invalid("OBRU v2 reserved body padding bytes must be zero"));
    }
    let live_rows = cur.read_u32()? as usize;
    if live_rows == 0 || live_rows > MAX_LOOKUP_PARTITION_SIZE {
        return Err(invalid("OBRU v2 live_rows out of range"));
    }
    let wit_root_out = cur.read_digest512()?;
    let pair_mu_root = cur.read_digest512()?;
    let mu_len = cur.read_u32()? as usize;
    if mu_len == 0 || mu_len > MAX_UNARY_ACTIVE_PAIRS || cur.remaining() < mu_len.saturating_mul(2)
    {
        return Err(invalid(
            "OBRU v2 pair_mu count exceeds limit or remaining bytes",
        ));
    }
    let mut pair_mu = Vec::with_capacity(mu_len);
    let mut prev_key: Option<u32> = None;
    let max_cnt = MAX_LOOKUP_PARTITION_SIZE as u32;
    for _ in 0..mu_len {
        let gap = read_uleb128_canon(&mut cur)?;
        let key = match prev_key {
            None => gap,
            Some(prev) => prev
                .checked_add(1)
                .and_then(|v| v.checked_add(gap))
                .ok_or_else(|| invalid("OBRU v2 pair_mu key overflow"))?,
        };
        prev_key = Some(key);
        let cnt_m1 = read_uleb128_canon(&mut cur)?;
        let cnt = cnt_m1
            .checked_add(1)
            .filter(|&c| c <= max_cnt)
            .ok_or_else(|| invalid("OBRU v2 pair_mu count out of bounds"))?;
        pair_mu.push((key, cnt));
    }
    let unary_lut_gkr = CompactRangeLookupGkrProof::read_packed31(&mut cur)?;
    let x_at_r_lut = read_ext16_packed31(&mut cur)?;
    let y_at_r_lut = read_ext16_packed31(&mut cur)?;

    let in_pcs_len = cur.read_u32()? as usize;
    if in_pcs_len == 0 || in_pcs_len > cur.remaining() {
        return Err(invalid("OBRU v2 input PCS opening length out of bounds"));
    }
    let in_pcs_body = cur.read_exact(in_pcs_len)?;

    let out_pcs_len = cur.read_u32()? as usize;
    if out_pcs_len == 0 || out_pcs_len != cur.remaining() {
        return Err(invalid(
            "OBRU v2 output PCS opening length mismatch or trailing bytes",
        ));
    }
    let out_pcs_body = cur.read_exact(out_pcs_len)?;
    cur.ensure_empty(None)?;

    Ok(DecodedObruV2 {
        op,
        flags,
        live_rows,
        wit_root_out,
        pair_mu_root,
        pair_mu,
        unary_lut_gkr,
        x_at_r_lut,
        y_at_r_lut,
        in_pcs_body,
        out_pcs_body,
    })
}

/// Proves a Stage B committed BF16 unary transition (`op in {Exp, Sigmoid, Silu}`) directly
/// from `in_state`'s committed `y_words` column (`in_state.commitment.wit_root`) to a newly
/// committed 1-column witness `wit_root_out`, returning both the canonical `OBRU` v2 receipt and
/// the new [`StageBCommittedLayerState`] so downstream linear layers (`prove_stage_b_chained_layer`)
/// can consume `wit_root_out` directly with ZERO hidden `OBRY` frames!
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn prove_stage_b_unary_link(
    op: Bf16Unary,
    in_state: &StageBCommittedLayerState,
    out_words_per_pos: &[Vec<u16>],
    in_wit_successor_salts: Vec<Vec<[u8; 64]>>,
    out_wit_levels: &[LigeritoLevelSpec],
    out_wit_source_ids: &[u32],
    out_wit_base_salts: Vec<[u8; 64]>,
    out_wit_successor_salts: Vec<Vec<[u8; 64]>>,
    limits: &WireLimits,
) -> Result<(StageBUnaryReceipt, StageBCommittedLayerState), OboroError> {
    let live_rows = in_state.commitment.live_rows;
    let padded_rows = in_state.commitment.padded_rows;
    if out_words_per_pos.len() != in_state.positions {
        return Err(invalid(
            "Stage B unary output position count disagrees with in_state",
        ));
    }
    stage_b_unary_interactive_error(live_rows, &in_state.wit_levels, out_wit_levels)?;
    validate_recursive_geometry::<F>(
        &in_state.wit_levels,
        &in_state.wit_source_ids,
        SourceKind::M31,
        limits,
    )?;
    validate_recursive_geometry::<F>(out_wit_levels, out_wit_source_ids, SourceKind::M31, limits)?;

    let r_pow2 = in_state.rows.next_power_of_two();
    if live_rows != in_state.positions * r_pow2 {
        return Err(invalid(
            "Stage B unary in_state live_rows disagrees with positions * R*",
        ));
    }

    // Build padded y_words[0..padded_rows] and verify every live (x, y) against op.check!
    // Note: ragged output slots o in [rows..r_pow2) have x == 0x0000; for Exp(0) = 0x3f80 or
    // Sigmoid(0) = 0x3f00, we populate their canonical op(0x0000) output word so op.check passes
    // on all live_rows (and W_{L+1} has zero weights in columns [rows..r_pow2), so their value
    // never affects downstream dot products!).
    let zero_out: u16 = match op {
        Bf16Unary::Exp => 0x3f80,     // 1.0
        Bf16Unary::Sigmoid => 0x3f00, // 0.5
        Bf16Unary::Silu => 0x0000,    // 0.0
    };
    let mut y_words = vec![M31::ZERO; padded_rows];
    let mut mu_map: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    for (p, row_y) in out_words_per_pos.iter().enumerate() {
        if row_y.len() != in_state.rows {
            return Err(invalid(
                "Stage B unary output row width differs from in_state.rows",
            ));
        }
        for o in 0..r_pow2 {
            let idx = p * r_pow2 + o;
            let x_w = in_state.y_words[idx].value() as u16;
            let y_w = row_y.get(o).copied().unwrap_or(zero_out);
            op.check(x_w, y_w)?;
            y_words[idx] = M31::new(u32::from(y_w));
            let key = (u32::from(x_w) << 16) | u32::from(y_w);
            *mu_map.entry(key).or_insert(0) += 1;
        }
    }
    let pair_mu: Vec<(u32, u32)> = mu_map.into_iter().collect();
    let pair_mu_root = hash_unary_pair_mu(op, live_rows, &pair_mu);

    let out_wit_l0_layout = witness_compact_l0_layout(1, padded_rows, out_wit_levels)?;
    validate_recursive_geometry_compact::<F>(
        out_wit_levels,
        out_wit_source_ids,
        SourceKind::M31,
        Some(out_wit_l0_layout),
        limits,
    )?;
    let out_commit = commit_single_column_matrix(
        &y_words,
        out_wit_levels,
        out_wit_source_ids[0],
        out_wit_base_salts,
    )?;
    let wit_root_out = out_commit.tree.root();

    let flags = RegimeFlags::from_bits_checked(0).expect("Stage B unary public flags");
    let mut tr = init_unary_transcript(op, &in_state.commitment, &wit_root_out, flags)?;
    tr.begin_lookup_phase(&pair_mu_root, 0)?;
    let gamma_u: F = tr.squeeze_lookup_challenge(b"unary-gamma")?;
    let alpha_u: F = tr.squeeze_lookup_challenge(b"unary-alpha")?;

    // Check RHS pole-freeness and compute exact denominators for all padded_rows.
    let _rhs_sum = eval_unary_rhs_sum(op, live_rows, padded_rows, &pair_mu, gamma_u, alpha_u)?;
    let g2 = gamma_u * gamma_u;
    let mut denoms = Vec::with_capacity(padded_rows);
    for idx in 0..padded_rows {
        let mut tuple = F::from_m31(in_state.y_words[idx]) + gamma_u.scale_m31(y_words[idx]);
        if idx < live_rows {
            tuple += g2;
        }
        denoms.push(alpha_u - tuple);
    }

    let (unary_lut_gkr, r_lut) = prove_unit_fraction_tree(&mut tr, b"unary-lut-root", &denoms)?;
    let eq_lut = build_eq_table_lsb(&r_lut);
    let mut x_at_r_lut = F::ZERO;
    let mut y_at_r_lut = F::ZERO;
    for ((&x, &y), &e) in in_state.y_words.iter().zip(&y_words).zip(&eq_lut) {
        if x != M31::ZERO {
            x_at_r_lut += e.scale_m31(x);
        }
        if y != M31::ZERO {
            y_at_r_lut += e.scale_m31(y);
        }
    }
    tr.absorb_bytes(
        b"unary-leaf-evals",
        &scalars_bytes([x_at_r_lut, y_at_r_lut]),
    )?;

    // Open column `in_state.commitment.y_col_index` inside `in_state.wit_commit` on `tr`.
    let in_num_cols = in_state.commitment.y_col_index + 1;
    let in_wit_l0_layout =
        witness_compact_l0_layout(in_num_cols, padded_rows, &in_state.wit_levels)?;
    validate_recursive_geometry_compact::<F>(
        &in_state.wit_levels,
        &in_state.wit_source_ids,
        SourceKind::M31,
        Some(in_wit_l0_layout),
        limits,
    )?;
    let (in_row_w, in_col_w) = single_column_pcs_weights(
        in_num_cols,
        in_state.commitment.y_col_index,
        padded_rows,
        &r_lut,
        &in_state.wit_levels,
    )?;
    let in_phys_cols = 1usize << in_state.wit_levels[0].log_cols;
    let mut in_folded = vec![F::ZERO; in_phys_cols];
    for (row, &rw) in in_state.wit_commit.coeff_rows.iter().zip(&in_row_w) {
        if rw == F::ZERO {
            continue;
        }
        for (dst, &cell) in in_folded.iter_mut().zip(row.iter()) {
            if cell != M31::ZERO {
                *dst += rw.scale_m31(cell);
            }
        }
    }
    let in_claim = PublicRecursiveClaim {
        levels: &in_state.wit_levels,
        source_ids: &in_state.wit_source_ids,
        source_kind: SourceKind::M31,
        root: in_state.commitment.wit_root,
        row_weights: &in_row_w,
        running_weights: &in_col_w,
        value: x_at_r_lut,
    };
    let in_pcs = in_claim.open(
        &mut tr,
        &in_folded,
        &in_state.wit_commit.tree,
        &in_state.wit_commit.encoded_columns,
        in_wit_successor_salts,
    )?;

    // Open column 0 inside `out_commit` on domain-separated out-opening transcript.
    let (out_row_w, out_col_w) =
        single_column_pcs_weights(1, 0, padded_rows, &r_lut, out_wit_levels)?;
    let out_phys_cols = 1usize << out_wit_levels[0].log_cols;
    let mut out_folded = vec![F::ZERO; out_phys_cols];
    for (row, &rw) in out_commit.coeff_rows.iter().zip(&out_row_w) {
        if rw == F::ZERO {
            continue;
        }
        for (dst, &cell) in out_folded.iter_mut().zip(row.iter()) {
            if cell != M31::ZERO {
                *dst += rw.scale_m31(cell);
            }
        }
    }
    let mut out_tr = init_unary_out_opening_transcript(
        op,
        &in_state.commitment,
        &wit_root_out,
        &pair_mu_root,
        &r_lut,
        y_at_r_lut,
        flags,
    )?;
    let out_claim = PublicRecursiveClaim {
        levels: out_wit_levels,
        source_ids: out_wit_source_ids,
        source_kind: SourceKind::M31,
        root: wit_root_out,
        row_weights: &out_row_w,
        running_weights: &out_col_w,
        value: y_at_r_lut,
    };
    let out_pcs = out_claim.open(
        &mut out_tr,
        &out_folded,
        &out_commit.tree,
        &out_commit.encoded_columns,
        out_wit_successor_salts,
    )?;

    let compact_unary_gkr = CompactRangeLookupGkrProof::from_full(&unary_lut_gkr)?;
    let obru = encode_obru_v2(
        op,
        flags,
        live_rows,
        &wit_root_out,
        &pair_mu_root,
        &pair_mu,
        &compact_unary_gkr,
        x_at_r_lut,
        y_at_r_lut,
        &in_state.wit_levels,
        &in_state.wit_source_ids,
        in_wit_l0_layout,
        &in_pcs,
        out_wit_levels,
        out_wit_source_ids,
        out_wit_l0_layout,
        &out_pcs,
        limits,
    )?;

    let out_verified = StageBVerifiedCommitment {
        wit_root: wit_root_out,
        pushforward_root: pair_mu_root,
        y_col_index: 0,
        live_rows,
        padded_rows,
    };
    let out_state = StageBCommittedLayerState {
        commitment: out_verified,
        wit_commit: out_commit,
        y_words,
        rows: in_state.rows,
        positions: in_state.positions,
        wit_levels: out_wit_levels.to_vec(),
        wit_source_ids: out_wit_source_ids.to_vec(),
    };
    Ok((StageBUnaryReceipt { obru }, out_state))
}

/// Verifies a Stage B committed BF16 unary transition (`OBRU` v2) directly against `in_commit`
/// WITHOUT reading any hidden activations or outputs (`0 B` `OBRY`), returning the authenticated
/// [`StageBVerifiedCommitment`] (`wit_root_out`, `y_col_index = 0`) ready for the next layer!
#[allow(clippy::too_many_arguments)]
pub fn verify_stage_b_unary_link(
    expected_op: Bf16Unary,
    in_commit: &StageBVerifiedCommitment,
    in_wit_levels: &[LigeritoLevelSpec],
    in_wit_source_ids: &[u32],
    receipt: &StageBUnaryReceipt,
    out_wit_levels: &[LigeritoLevelSpec],
    out_wit_source_ids: &[u32],
    limits: &WireLimits,
) -> Result<StageBVerifiedCommitment, OboroError> {
    let dec = decode_obru_v2(&receipt.obru, limits)?;
    if dec.op != expected_op {
        return Err(invalid("OBRU unary operator disagrees with expected op"));
    }
    if dec.live_rows != in_commit.live_rows
        || in_commit.padded_rows != in_commit.live_rows.next_power_of_two()
    {
        return Err(invalid(
            "OBRU live_rows or padded_rows disagrees with in_commit",
        ));
    }
    let live_rows = in_commit.live_rows;
    let padded_rows = in_commit.padded_rows;

    stage_b_unary_interactive_error(live_rows, in_wit_levels, out_wit_levels)?;
    validate_recursive_geometry::<F>(in_wit_levels, in_wit_source_ids, SourceKind::M31, limits)?;
    validate_recursive_geometry::<F>(out_wit_levels, out_wit_source_ids, SourceKind::M31, limits)?;

    if hash_unary_pair_mu(dec.op, live_rows, &dec.pair_mu) != dec.pair_mu_root {
        return Err(invalid("OBRU pair_mu digest disagrees with pair_mu_root"));
    }

    let mut tr = init_unary_transcript(dec.op, in_commit, &dec.wit_root_out, dec.flags)?;
    tr.begin_lookup_phase(&dec.pair_mu_root, 0)?;
    let gamma_u: F = tr.squeeze_lookup_challenge(b"unary-gamma")?;
    let alpha_u: F = tr.squeeze_lookup_challenge(b"unary-alpha")?;

    let rhs_sum = eval_unary_rhs_sum(
        dec.op,
        live_rows,
        padded_rows,
        &dec.pair_mu,
        gamma_u,
        alpha_u,
    )?;
    let (r_lut, leaf) = verify_unit_fraction_tree_compact(
        &mut tr,
        b"unary-lut-root",
        padded_rows,
        rhs_sum,
        &dec.unary_lut_gkr,
    )?;
    let is_live_mle = eval_prefix_eq1(live_rows, &r_lut);
    let expected_tuple =
        dec.x_at_r_lut + gamma_u * dec.y_at_r_lut + (gamma_u * gamma_u) * is_live_mle;
    if leaf.num != F::ONE || leaf.den != alpha_u - expected_tuple {
        return Err(invalid(
            "Stage B unary GKR leaf differs from committed (x, y, is_live) MLE",
        ));
    }
    tr.absorb_bytes(
        b"unary-leaf-evals",
        &scalars_bytes([dec.x_at_r_lut, dec.y_at_r_lut]),
    )?;

    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES,
        ..*limits
    };

    // Verify compact opening of column `in_commit.y_col_index` inside `in_commit.wit_root`.
    let in_num_cols = in_commit.y_col_index + 1;
    let in_wit_l0_layout = witness_compact_l0_layout(in_num_cols, padded_rows, in_wit_levels)?;
    validate_recursive_geometry_compact::<F>(
        in_wit_levels,
        in_wit_source_ids,
        SourceKind::M31,
        Some(in_wit_l0_layout),
        limits,
    )?;
    let (in_row_w, in_col_w) = single_column_pcs_weights(
        in_num_cols,
        in_commit.y_col_index,
        padded_rows,
        &r_lut,
        in_wit_levels,
    )?;
    let in_claim = PublicRecursiveClaim {
        levels: in_wit_levels,
        source_ids: in_wit_source_ids,
        source_kind: SourceKind::M31,
        root: in_commit.wit_root,
        row_weights: &in_row_w,
        running_weights: &in_col_w,
        value: dec.x_at_r_lut,
    };
    in_claim.verify_encoded_compact(&mut tr, dec.in_pcs_body, Some(in_wit_l0_layout), &nested)?;

    // Verify compact opening of column 0 inside `wit_root_out`.
    let out_wit_l0_layout = witness_compact_l0_layout(1, padded_rows, out_wit_levels)?;
    validate_recursive_geometry_compact::<F>(
        out_wit_levels,
        out_wit_source_ids,
        SourceKind::M31,
        Some(out_wit_l0_layout),
        limits,
    )?;
    let (out_row_w, out_col_w) =
        single_column_pcs_weights(1, 0, padded_rows, &r_lut, out_wit_levels)?;
    let mut out_tr = init_unary_out_opening_transcript(
        dec.op,
        in_commit,
        &dec.wit_root_out,
        &dec.pair_mu_root,
        &r_lut,
        dec.y_at_r_lut,
        dec.flags,
    )?;
    let out_claim = PublicRecursiveClaim {
        levels: out_wit_levels,
        source_ids: out_wit_source_ids,
        source_kind: SourceKind::M31,
        root: dec.wit_root_out,
        row_weights: &out_row_w,
        running_weights: &out_col_w,
        value: dec.y_at_r_lut,
    };
    out_claim.verify_encoded_compact(
        &mut out_tr,
        dec.out_pcs_body,
        Some(out_wit_l0_layout),
        &nested,
    )?;

    Ok(StageBVerifiedCommitment {
        wit_root: dec.wit_root_out,
        pushforward_root: dec.pair_mu_root,
        y_col_index: 0,
        live_rows,
        padded_rows,
    })
}
