//! End-to-end RFC-0015 Stage B multi-layer activation chaining (`OBRL` v2 + compact `OBPO` v3).
//!
//! Authenticates Layer `L+1`'s BF16 projection `Y_{L+1} = R_CR(W_{L+1} * Y_L)` directly
//! against Layer `L`'s already-verified [`StageBVerifiedCommitment`] (`wit_root_L`,
//! `y_col_index_L`) with **ZERO hidden-layer `OBRY` served-output bytes and ZERO `OBPC`
//! diagonal bytes transmitted between layers**:
//!
//! 1. **Layer `L+1` Stage B Carry-Collapse (`OBRB` v2)**: commits `Y_{L+1}` inside
//!    `wit_root_{L+1}` and reduces rounding correctness to the single contraction claim
//!    `V_W = sum_{p, o} eq(r_idx, (p, o)) * sum_s C[p, o, s] z^s`.
//! 2. **Bilinear Contraction Sumcheck (`k_bits` compact `g(1)`-omitted quadratic rounds)**: splits
//!    `V_W = sum_{k < K*} u_W[k] * u_X[k]` at random `r_k in F^{k_bits}` into:
//!    - `eval_u_w = u_W(r_k)` — opened against registered `W_{L+1}` via **ONE** compact
//!      `OBPO` v3 opening that NEVER reads `X_{L+1}`!
//!    - `eval_u_x = u_X(r_k)` — authenticated directly against `wit_root_L`!
//! 3. **Committed Activation Authentication (`act_lut_gkr` + compact `wit_root_L` opening)**:
//!    uses only the public per-position digit-grid descriptors `x_grids[0..P]` (3 bytes/pos),
//!    binds sparse activation pushforwards `(key = (act_gid << 16) | y_word, p_act)` (canonically
//!    delta-ULEB128 + 31-bit packed `Ext16M31` in `OBRL` v2) before squeezing `alpha_act`
//!    (`C4` Zero-PoW, fail-closed pole guard), verifies exact `Bf16DigitGrid` membership and
//!    `eval_u_x = sum p_act * D_g(word, z)` in `O(|active_keys|)`, proves membership via compact
//!    `g(1)`-omitted `act_lut_gkr`, and opens ONLY column `prev_commit.y_col_index` of
//!    `prev_commit.wit_root` at `r_act`!

use super::obrs_packed::{
    read_ext16_packed31, read_uleb128_canon, CompactQuadRound, CompactRangeLookupGkrProof,
    EXT16_PACKED_BYTES,
};
#[cfg(feature = "proving")]
use super::obrs_packed::{write_ext16_packed31, write_uleb128};
#[cfg(feature = "proving")]
use super::stage_b::{commit_stage_b_witness_matrix, encode_obrb_v2, StageBCommittedReceipt};
use super::stage_b::{decode_obrb_v2, StageBVerifiedCommitment};
use super::succinct::{read_f, read_gkr, witness_compact_l0_layout, witness_pcs_weights};
#[cfg(feature = "proving")]
use super::succinct::{write_f, write_gkr, WitnessCommitment};
#[cfg(feature = "proving")]
use super::wire::{begin_frame, check_size};
use super::wire::{invalid, open_frame, HEADER_BYTES};
use super::*;
use oboro_core::{transcript::round_error_up, ChallengePhase, ExtensionField, WireLimits};
#[cfg(feature = "proving")]
use oboro_ir::native_fp::carry_collapse::{
    build_carry_collapse_witness, prove_stage_b_committed_rounding, FractionLayerProof,
    StageBWitness,
};
use oboro_ir::native_fp::carry_collapse::{
    build_eq_table_lsb, eval_eq_point, eval_prefix_eq2, powers, reject_table_pole,
    verify_stage_b_committed_rounding, CarryRegime, FractionPair, RangeLookupGkrProof,
    StageBGridSchedule, MAX_CARRY_DEPTH, MAX_LOOKUP_PARTITION_SIZE, MAX_STAGE_B_UNIQUE_GRIDS,
    RANGE16_TABLE_LEN,
};
use oboro_pcs::interlevel::{
    composed_recursive_error, validate_recursive_geometry, validate_recursive_geometry_compact,
};
use oboro_pcs::udr::require_policy3_security;

const OBRL_MAGIC: [u8; 4] = *b"OBRL";
const OBPO_MAGIC: [u8; 4] = *b"OBPO";
const MAX_FRAME_BYTES: usize = 32 << 20;
const MAX_STAGE_B_POSITIONS: usize = MAX_SESSION_REPLIES * MAX_REPLY_COHORTS * 32;

/// Retained prover-side witness state for a committed Stage B layer (Layer 0 or Layer `L >= 1`)
/// so Layer `L+1` can open column `y_col_index` inside `wit_commit.tree` without re-committing.
#[cfg(feature = "proving")]
pub struct StageBCommittedLayerState {
    pub commitment: StageBVerifiedCommitment,
    pub wit_commit: WitnessCommitment,
    pub y_words: Vec<M31>,
    pub rows: usize,
    pub positions: usize,
    pub wit_levels: Vec<LigeritoLevelSpec>,
    pub wit_source_ids: Vec<u32>,
}

/// Complete chained Stage B receipt for Layer `L+1` (`OBRL` v2 + compact `OBPO` v3):
/// ZERO hidden-layer `OBRY` words and ZERO `OBPC` diagonals on disk!
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageBChainedLayerReceipt {
    /// `OBRL` v2 canonical compact frame containing public per-position `x_grids`, embedded
    /// `OBRB` v2 for Layer `L+1`, `g(1)`-omitted 31-bit bilinear rounds, delta-ULEB128/31-bit
    /// activation pushforwards, compact `g(1)`-omitted `act_lut_gkr`, and compact opening of
    /// column `y_col_index_L` inside `wit_root_L`.
    pub obrl: Vec<u8>,
    /// `OBPO` v3 compact registered weight-tile opening on `W_{L+1}` proving `eval_u_w` WITHOUT
    /// reading any hidden activations `X_{L+1}`.
    pub obpo: Vec<u8>,
}

/// Decoded `OBRL` v1 components (retained for backward-compat wire controls).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedObrlV1<'a> {
    pub x_grids: Vec<Bf16DigitGrid>,
    pub obrb_bytes: &'a [u8],
    pub bilinear_rounds: Vec<[F; 3]>,
    pub eval_u_w: F,
    pub eval_u_x: F,
    pub act_pf_root: [u8; 64],
    pub act_pushforwards: Vec<(u32, F)>,
    pub act_lut_gkr: RangeLookupGkrProof,
    pub y_prev_at_r_act: F,
    pub prev_y_pcs_body: &'a [u8],
}

/// Decoded canonical compact `OBRL` v2 components.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedObrlV2<'a> {
    pub x_grids: Vec<Bf16DigitGrid>,
    pub obrb_bytes: &'a [u8],
    pub bilinear_rounds: Vec<CompactQuadRound>,
    pub eval_u_w: F,
    pub eval_u_x: F,
    pub act_pf_root: [u8; 64],
    pub act_pushforwards: Vec<(u32, F)>,
    pub act_lut_gkr: CompactRangeLookupGkrProof,
    pub y_prev_at_r_act: F,
    pub prev_y_pcs_body: &'a [u8],
}

/// Combined Policy 3 (`<= 2^-360`) interactive soundness error for a chained Stage B layer `L+1`,
/// union-bounding the registered weight opening (`W_{L+1}`), the new Stage B witness opening
/// (`wit_root_{L+1}`), and the committed activation opening against `wit_root_L`.
pub fn stage_b_chain_interactive_error(
    anchor: &Bf16ProjectionAnchor,
    positions: usize,
    wit_levels: &[LigeritoLevelSpec],
    prev_wit_levels: &[LigeritoLevelSpec],
) -> Result<f64, OboroError> {
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&positions) {
        return Err(invalid("invalid Stage B chain position count"));
    }
    let row_bits = anchor.row_bits()?;
    let k_bits = anchor.k.next_power_of_two().ilog2();
    let pos_bits = positions.next_power_of_two().ilog2();

    let weight_deg = k_bits + row_bits + (MAX_CARRY_DEPTH as u32 - 1) + 2 * k_bits;
    let err_weight = composed_recursive_error::<F>(&anchor.levels, weight_deg)?;

    let n = pos_bits + row_bits;
    let wit_deg = 5 * n
        + (MAX_CARRY_DEPTH as u32)
        + 4
        + 2 * n
        + 36
        + 4
        + 4
        + 65_536
        + 16_384
        + 3 * 1_161
        + 3 * (MAX_LOOKUP_PARTITION_SIZE as u32)
        + (MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN) as u32;
    let err_wit = composed_recursive_error::<F>(wit_levels, wit_deg)?;

    let prev_y_deg = 2 * k_bits
        + 1_161
        + (MAX_LOOKUP_PARTITION_SIZE as u32)
        + (MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN) as u32;
    let err_prev = composed_recursive_error::<F>(prev_wit_levels, prev_y_deg)?;

    let total = round_error_up(round_error_up(err_weight + err_wit) + err_prev);
    require_policy3_security(total).map_err(VerifyError::from)?;
    Ok(total)
}

fn scalars_bytes<const K: usize>(vals: [F; K]) -> Vec<u8> {
    let mut out = Vec::with_capacity(K * F::WIRE_BYTES);
    for v in vals {
        v.write_le_bytes(&mut out);
    }
    out
}

fn eval_quad(msg: [F; 3], r: F) -> F {
    let inv2 = F::from_m31(M31::new(2)).inv().expect("2 invertible in M31");
    let c0 = msg[0];
    let d1 = msg[1] - msg[0];
    let d2 = msg[2] - msg[1];
    let a2 = (d2 - d1) * inv2;
    let a1 = d1 - a2;
    c0 + r * (a1 + r * a2)
}

fn eval_cubic(msg: [F; 4], r: F) -> F {
    let inv2 = F::from_m31(M31::new(2)).inv().expect("2 invertible in M31");
    let inv6 = F::from_m31(M31::new(6)).inv().expect("6 invertible in M31");
    let f0 = msg[0];
    let f1 = msg[1];
    let f2 = msg[2];
    let f3 = msg[3];
    let d1 = f1 - f0;
    let d2 = f2 - f1;
    let d3 = f3 - f2;
    let dd1 = d2 - d1;
    let dd2 = d3 - d2;
    let ddd = dd2 - dd1;
    let a3 = ddd * inv6;
    let a2 = dd1 * inv2 - F::from_m31(M31::new(3)) * a3;
    let a1 = d1 - a2 - a3;
    f0 + r * (a1 + r * (a2 + r * a3))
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
fn prove_chain_fraction_tree(
    tr: &mut Transcript512,
    label: &[u8],
    weights: &[F],
    keys: &[M31],
    alpha: F,
) -> Result<(RangeLookupGkrProof, Vec<F>), OboroError> {
    let len = weights.len();
    if len == 0 || len != keys.len() || !len.is_power_of_two() {
        return Err(invalid("chain fraction tree length must be a power of two"));
    }
    let depth = len.ilog2() as usize;
    let leaves: Vec<FractionPair> = weights
        .iter()
        .zip(keys)
        .map(|(&w, &k)| FractionPair {
            num: w,
            den: alpha - F::from_m31(k),
        })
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
                return Err(invalid("chain fraction tree root join mismatch"));
            }
            (Vec::new(), pair, Vec::new())
        } else {
            tr.absorb_bytes(
                b"chain-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"chain-gkr-eta")?;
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
                tr.absorb_bytes(b"chain-gkr-cubic", &scalars_bytes(msg))?;
                let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"chain-gkr-coord")?;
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
                return Err(invalid("chain fraction GKR terminal gate mismatch"));
            }
            (layer_rounds, end_pair, next_pt)
        };

        tr.absorb_bytes(
            b"chain-gkr-children",
            &scalars_bytes([
                end_children[0].num,
                end_children[0].den,
                end_children[1].num,
                end_children[1].den,
            ]),
        )?;
        let branch: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"chain-gkr-branch")?;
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

fn verify_chain_fraction_tree_compact(
    tr: &mut Transcript512,
    label: &[u8],
    len: usize,
    expected_sum: F,
    proof: &CompactRangeLookupGkrProof,
) -> Result<(Vec<F>, FractionPair), OboroError> {
    if len == 0 || !len.is_power_of_two() {
        return Err(invalid("chain fraction tree length must be a power of two"));
    }
    let depth = len.ilog2() as usize;
    if proof.layers.len() != depth {
        return Err(invalid("chain fraction tree depth mismatch"));
    }
    if proof.root.den == F::ZERO {
        return Err(invalid("chain fraction tree root denominator vanished"));
    }
    if proof.root.num != expected_sum * proof.root.den {
        return Err(invalid(
            "chain fraction tree root disagrees with pushforward sum",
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
            return Err(invalid("chain fraction GKR round count mismatch"));
        }
        let next_point = if d == 0 {
            if join_pair(layer.children[0], layer.children[1]) != parent {
                return Err(invalid("chain fraction GKR root join failed"));
            }
            Vec::new()
        } else {
            tr.absorb_bytes(
                b"chain-gkr-parent",
                &scalars_bytes([parent.num, parent.den]),
            )?;
            let eta: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"chain-gkr-eta")?;
            let mut claim = combine_pair(parent, eta);
            let mut next_pt = Vec::with_capacity(d);
            for &round in &layer.rounds {
                let msg = round.to_full(claim);
                tr.absorb_bytes(b"chain-gkr-cubic", &scalars_bytes(msg))?;
                let r: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"chain-gkr-coord")?;
                claim = eval_cubic(msg, r);
                next_pt.push(r);
            }
            let eq_val = eval_eq_point(&point_lsb, &next_pt);
            let gate = combine_pair(join_pair(layer.children[0], layer.children[1]), eta);
            if eq_val * gate != claim {
                return Err(invalid("chain fraction GKR terminal gate failed"));
            }
            next_pt
        };

        tr.absorb_bytes(
            b"chain-gkr-children",
            &scalars_bytes([
                layer.children[0].num,
                layer.children[0].den,
                layer.children[1].num,
                layer.children[1].den,
            ]),
        )?;
        let branch: F = tr.squeeze_ext(ChallengePhase::Sumcheck, b"chain-gkr-branch")?;
        let mut next_full = Vec::with_capacity(d + 1);
        next_full.push(branch);
        next_full.extend_from_slice(&next_point);
        point_lsb = next_full;
        parent = mix_pair(layer.children[0], layer.children[1], branch);
    }

    Ok((point_lsb, parent))
}

fn hash_chain_context(
    anchor: &Bf16ProjectionAnchor,
    context: &PublicProjectionContext,
    prev_commit: &StageBVerifiedCommitment,
    x_grids: &[Bf16DigitGrid],
) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-stage-b-chain-context-v1");
    h.update(&context.registry_sha512);
    h.update(&context.request_sha512);
    h.update(&context.source_slot.to_le_bytes());
    h.update(&context.output_row_offset.to_le_bytes());
    h.update(&oboro_core::sha512(&anchor.canonical_payload()));
    h.update(&prev_commit.wit_root);
    h.update(&prev_commit.pushforward_root);
    h.update(&(prev_commit.y_col_index as u64).to_le_bytes());
    h.update(&(prev_commit.live_rows as u64).to_le_bytes());
    h.update(&(prev_commit.padded_rows as u64).to_le_bytes());
    h.update(&(x_grids.len() as u32).to_le_bytes());
    for g in x_grids {
        h.update(&g.exponent().to_le_bytes());
        h.update(&(g.len() as u32).to_le_bytes());
    }
    h.finalize()
}

fn hash_act_pushforwards(unique_x_grids: &[Bf16DigitGrid], entries: &[(u32, F)]) -> [u8; 64] {
    let mut h = Sha512::new();
    h.update(b"OBORO-stage-b-chain-act-pf-v1");
    h.update(&(unique_x_grids.len() as u32).to_le_bytes());
    for g in unique_x_grids {
        h.update(&g.exponent().to_le_bytes());
        h.update(&(g.len() as u32).to_le_bytes());
    }
    h.update(&(entries.len() as u32).to_le_bytes());
    let mut buf = Vec::with_capacity(F::WIRE_BYTES);
    for &(key, val) in entries {
        h.update(&key.to_le_bytes());
        buf.clear();
        val.write_le_bytes(&mut buf);
        h.update(&buf);
    }
    h.finalize()
}

fn eval_act_pushforward_sum_and_ux(
    alpha: F,
    z: F,
    unique_x_grids: &[Bf16DigitGrid],
    entries: &[(u32, F)],
) -> Result<(F, F), OboroError> {
    if entries.is_empty() {
        return Err(invalid("empty Stage B chain activation pushforward table"));
    }
    let table_len = unique_x_grids.len() * RANGE16_TABLE_LEN;
    reject_table_pole(alpha, table_len)?;

    let max_dx = unique_x_grids.iter().map(|g| g.len()).max().unwrap_or(1);
    let z_pows = powers(z, max_dx);

    let mut prev_key: Option<u32> = None;
    let mut denoms = Vec::with_capacity(entries.len());
    let mut eval_u_x = F::ZERO;
    for &(key, p_val) in entries {
        if prev_key.is_some_and(|pk| key <= pk) {
            return Err(invalid(
                "Stage B chain activation pushforward keys not strictly ascending",
            ));
        }
        prev_key = Some(key);
        let gid = (key >> 16) as usize;
        let word = (key & 0xFFFF) as u16;
        if gid >= unique_x_grids.len() || (word & 0x7F80) == 0x7F80 {
            return Err(invalid(
                "Stage B chain non-finite BF16 or invalid x_grid key",
            ));
        }
        let grid = unique_x_grids[gid];
        let mut poly = F::ZERO;
        for (plane, coeff) in grid.nonzero_digits(word)? {
            poly += z_pows[plane].scale_m31(M31::from_i64(i64::from(coeff)));
        }
        eval_u_x += p_val * poly;
        denoms.push(alpha - F::from_m31(M31::new(key)));
    }

    let mut prefixes = Vec::with_capacity(denoms.len());
    let mut acc = F::ONE;
    for &d in &denoms {
        prefixes.push(acc);
        acc *= d;
    }
    let mut inv_all = acc
        .inv()
        .ok_or_else(|| invalid("Stage B chain activation lookup hit a table pole"))?;
    let mut frac_sum = F::ZERO;
    for ((&(_, p_val), &d), &pref) in entries.iter().zip(&denoms).zip(&prefixes).rev() {
        let inv_d = inv_all * pref;
        inv_all *= d;
        frac_sum += p_val * inv_d;
    }
    Ok((frac_sum, eval_u_x))
}

fn single_column_pcs_weights(
    num_cols: usize,
    y_col_index: usize,
    padded_rows: usize,
    r_act: &[F],
    wit_levels: &[LigeritoLevelSpec],
) -> Result<(Vec<F>, Vec<F>), OboroError> {
    if y_col_index >= num_cols || !padded_rows.is_power_of_two() {
        return Err(invalid("invalid Stage B single-column PCS dimensions"));
    }
    let n = padded_rows.ilog2() as usize;
    if r_act.len() != n {
        return Err(invalid(
            "Stage B r_act length disagrees with prev padded_rows",
        ));
    }
    let low_bits = wit_levels[0].log_cols as usize;
    let high_bits = n.saturating_sub(low_bits);
    let col_bits = num_cols.next_power_of_two().ilog2() as usize;
    if wit_levels[0].log_rows as usize != col_bits + high_bits {
        return Err(invalid("Stage B prev witness PCS log_rows mismatch"));
    }
    let phys_rows = 1usize << (col_bits + high_bits);
    let phys_cols = 1usize << low_bits;
    let h_len = 1usize << high_bits;
    let low_active = n.min(low_bits);
    let low_eq = build_eq_table_lsb(&r_act[..low_active]);
    let mut col_weights = vec![F::ZERO; phys_cols];
    col_weights[..low_eq.len()].copy_from_slice(&low_eq);
    let hi_eq = build_eq_table_lsb(&r_act[low_active..]);
    let mut row_weights = vec![F::ZERO; phys_rows];
    row_weights[y_col_index * h_len..y_col_index * h_len + h_len].copy_from_slice(&hi_eq);
    Ok((row_weights, col_weights))
}

fn build_chained_weight_vectors(
    anchor: &Bf16ProjectionAnchor,
    r_row: &[F],
    r_k: &[F],
    z: F,
) -> Result<(Vec<F>, Vec<F>), OboroError> {
    let row_bits = anchor.row_bits()? as usize;
    let lo_bits = anchor.low_output_bits as usize;
    let k_bits = anchor.k.next_power_of_two().ilog2() as usize;
    if r_row.len() != row_bits || r_k.len() != k_bits {
        return Err(invalid(
            "Stage B chained weight vector coordinate length mismatch",
        ));
    }
    let dw = anchor.weight_grid.len();
    let dw_pow2 = dw.next_power_of_two();
    let hi_len = 1usize << (row_bits - lo_bits);
    let lo_len = 1usize << lo_bits;
    let k_pow2 = 1usize << k_bits;

    let hi_eq = build_eq_table_lsb(&r_row[lo_bits..row_bits]);
    let lo_eq = build_eq_table_lsb(&r_row[..lo_bits]);
    let k_eq = build_eq_table_lsb(r_k);
    let z_pows = powers(z, dw);

    let mut w_rows = vec![F::ZERO; dw_pow2 * hi_len];
    for (w_idx, &zp) in z_pows.iter().enumerate() {
        for (o_hi, &he) in hi_eq.iter().enumerate() {
            w_rows[w_idx * hi_len + o_hi] = zp * he;
        }
    }
    let mut w_cols = vec![F::ZERO; lo_len * k_pow2];
    for (o_lo, &le) in lo_eq.iter().enumerate() {
        for (k, &ke) in k_eq.iter().enumerate() {
            w_cols[o_lo * k_pow2 + k] = le * ke;
        }
    }
    Ok((w_rows, w_cols))
}

fn init_chained_rounding_transcript(
    anchor: &Bf16ProjectionAnchor,
    prev_commit: &StageBVerifiedCommitment,
    hc_chain: &[u8; 64],
    positions: usize,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-succinct-bf16-stage-b-chain-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_phase1_root(b"registered-digit-codeword", &anchor.root)?;
    tr.absorb_phase1_root(b"prev-layer-witness-root", &prev_commit.wit_root)?;
    tr.absorb_u64(b"stage-b-chain-positions", positions as u64)?;
    tr.absorb_digest(b"stage-b-chain-context", hc_chain)?;
    Ok(tr)
}

#[allow(clippy::too_many_arguments)]
fn init_chain_link_transcript(
    anchor: &Bf16ProjectionAnchor,
    prev_commit: &StageBVerifiedCommitment,
    hc_chain: &[u8; 64],
    next_wit_root: &[u8; 64],
    next_mu_stack_root: &[u8; 64],
    next_pf_root: &[u8; 64],
    r_idx: &[F],
    z: F,
    v_w: F,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-stage-b-chain-link-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_phase1_root(b"prev-layer-witness-root", &prev_commit.wit_root)?;
    tr.absorb_phase1_root(b"next-registered-digit-codeword", &anchor.root)?;
    tr.absorb_digest(b"next-witness-root", next_wit_root)?;
    tr.absorb_digest(b"next-mu-stack-root", next_mu_stack_root)?;
    tr.absorb_digest(b"next-pushforward-root", next_pf_root)?;
    tr.absorb_digest(b"stage-b-chain-context", hc_chain)?;
    let mut stmt = Vec::with_capacity((r_idx.len() + 2) * F::WIRE_BYTES);
    for &c in r_idx {
        c.write_le_bytes(&mut stmt);
    }
    z.write_le_bytes(&mut stmt);
    v_w.write_le_bytes(&mut stmt);
    tr.absorb_bytes(b"stage-b-chain-vw-statement", &stmt)?;
    Ok(tr)
}

#[allow(clippy::too_many_arguments)]
fn init_chain_act_transcript(
    anchor: &Bf16ProjectionAnchor,
    prev_commit: &StageBVerifiedCommitment,
    hc_chain: &[u8; 64],
    next_wit_root: &[u8; 64],
    r_idx: &[F],
    r_k: &[F],
    z: F,
    eval_u_x: F,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-stage-b-chain-act-lookup-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_phase1_root(b"prev-layer-witness-root", &prev_commit.wit_root)?;
    tr.absorb_phase1_root(b"next-registered-digit-codeword", &anchor.root)?;
    tr.absorb_digest(b"next-witness-root", next_wit_root)?;
    tr.absorb_digest(b"stage-b-chain-context", hc_chain)?;
    let mut bytes = Vec::with_capacity((r_idx.len() + r_k.len() + 2) * F::WIRE_BYTES);
    for &c in r_idx {
        c.write_le_bytes(&mut bytes);
    }
    for &c in r_k {
        c.write_le_bytes(&mut bytes);
    }
    z.write_le_bytes(&mut bytes);
    eval_u_x.write_le_bytes(&mut bytes);
    tr.absorb_bytes(b"stage-b-chain-act-statement", &bytes)?;
    Ok(tr)
}

#[allow(clippy::too_many_arguments)]
fn init_chain_obpo3_transcript(
    anchor: &Bf16ProjectionAnchor,
    prev_commit: &StageBVerifiedCommitment,
    hc_chain: &[u8; 64],
    next_wit_root: &[u8; 64],
    next_mu_stack_root: &[u8; 64],
    next_pf_root: &[u8; 64],
    r_idx: &[F],
    r_k: &[F],
    z: F,
    v_w: F,
    eval_u_w: F,
    flags: RegimeFlags,
) -> Result<Transcript512, OboroError> {
    if flags.contains(RegimeFlags::ZK_TV0) {
        return Err(VerifyError::ConfidentialProfileUnavailable.into());
    }
    let mut tr = Transcript512::new(b"OBORO-obpo3-stage-b-chain-weight-opening-ext16-v1");
    let header = ObroHeader::new(ArithmeticProfile::ExactCqis16M31Td, flags, 0).encode();
    tr.absorb_wire_header(&header)?;
    tr.absorb_phase1_root(b"registered-digit-codeword", &anchor.root)?;
    tr.absorb_digest(b"prev-layer-witness-root", &prev_commit.wit_root)?;
    tr.absorb_digest(b"stage-b-chain-context", hc_chain)?;
    tr.absorb_digest(b"next-witness-root", next_wit_root)?;
    tr.absorb_digest(b"next-mu-stack-root", next_mu_stack_root)?;
    tr.absorb_digest(b"next-pushforward-root", next_pf_root)?;
    let mut bytes = Vec::with_capacity((r_idx.len() + r_k.len() + 3) * F::WIRE_BYTES);
    for &c in r_idx {
        c.write_le_bytes(&mut bytes);
    }
    for &c in r_k {
        c.write_le_bytes(&mut bytes);
    }
    z.write_le_bytes(&mut bytes);
    v_w.write_le_bytes(&mut bytes);
    eval_u_w.write_le_bytes(&mut bytes);
    tr.absorb_bytes(b"obpo3-stage-b-chain-weight-statement", &bytes)?;
    Ok(tr)
}

/// Encodes `OBRL` v1 fail-closed wire envelope for a chained Stage B layer.
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn encode_obrl_v1(
    x_grids: &[Bf16DigitGrid],
    obrb: &[u8],
    bilinear_rounds: &[[F; 3]],
    eval_u_w: F,
    eval_u_x: F,
    act_pf_root: &[u8; 64],
    act_pushforwards: &[(u32, F)],
    act_lut_gkr: &RangeLookupGkrProof,
    y_prev_at_r_act: F,
    prev_wit_levels: &[LigeritoLevelSpec],
    prev_wit_source_ids: &[u32],
    prev_wit_l0_layout: oboro_pcs::CompactL0Layout,
    prev_y_pcs: &PublicRecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    if x_grids.is_empty() || x_grids.len() > MAX_STAGE_B_POSITIONS || obrb.is_empty() {
        return Err(invalid("invalid OBRL grid count or empty OBRB"));
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut payload = Vec::new();
    payload.extend_from_slice(&(x_grids.len() as u32).to_le_bytes());
    for g in x_grids {
        payload.extend_from_slice(&(g.exponent() as i16).to_le_bytes());
        payload.push(g.len() as u8);
    }
    payload.extend_from_slice(&(obrb.len() as u32).to_le_bytes());
    payload.extend_from_slice(obrb);

    payload.extend_from_slice(&(bilinear_rounds.len() as u32).to_le_bytes());
    for r in bilinear_rounds {
        for &v in r {
            write_f(&mut payload, v);
        }
    }
    write_f(&mut payload, eval_u_w);
    write_f(&mut payload, eval_u_x);
    payload.extend_from_slice(act_pf_root);
    payload.extend_from_slice(&(act_pushforwards.len() as u32).to_le_bytes());
    for &(key, val) in act_pushforwards {
        payload.extend_from_slice(&key.to_le_bytes());
        write_f(&mut payload, val);
    }
    write_gkr(&mut payload, act_lut_gkr);
    write_f(&mut payload, y_prev_at_r_act);

    check_size(HEADER_BYTES + payload.len() + 4, cap)?;
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len() - 4,
        ..*limits
    };
    let len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let body_start = payload.len();
    prev_y_pcs.encode_compact_into(
        prev_wit_levels,
        prev_wit_source_ids,
        SourceKind::M31,
        Some(prev_wit_l0_layout),
        &nested,
        &mut payload,
    )?;
    let pcs_len = payload.len() - body_start;
    payload[len_at..len_at + 4].copy_from_slice(&(pcs_len as u32).to_le_bytes());

    let mut frame = begin_frame(OBRL_MAGIC, 1, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes an `OBRL` v1 frame fail-closed.
pub fn decode_obrl_v1<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<DecodedObrlV1<'a>, OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRL_MAGIC, 1, cap)?;

    let grid_len = cur.read_u32()? as usize;
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&grid_len)
        || cur.remaining() < grid_len.saturating_mul(3)
    {
        return Err(invalid("OBRL x_grid count out of range or truncated"));
    }
    let mut x_grids = Vec::with_capacity(grid_len);
    for _ in 0..grid_len {
        let exp = i16::from_le_bytes(cur.read_exact(2)?.try_into().expect("two bytes"));
        let cnt = usize::from(cur.read_u8()?);
        x_grids.push(Bf16DigitGrid::from_descriptor(i32::from(exp), cnt)?);
    }

    let obrb_len = cur.read_u32()? as usize;
    if obrb_len == 0 || obrb_len > cur.remaining() {
        return Err(invalid("OBRL embedded OBRB length out of bounds"));
    }
    let obrb_bytes = cur.read_exact(obrb_len)?;

    let bil_len = cur.read_u32()? as usize;
    if bil_len > 20 || cur.remaining() < bil_len.saturating_mul(3 * F::WIRE_BYTES) {
        return Err(invalid(
            "OBRL bilinear sumcheck depth exceeds 20 or truncated",
        ));
    }
    let mut bilinear_rounds = Vec::with_capacity(bil_len);
    for _ in 0..bil_len {
        bilinear_rounds.push([read_f(&mut cur)?, read_f(&mut cur)?, read_f(&mut cur)?]);
    }
    let eval_u_w = read_f(&mut cur)?;
    let eval_u_x = read_f(&mut cur)?;
    let act_pf_root = cur.read_digest512()?;

    let pf_len = cur.read_u32()? as usize;
    let entry_bytes = 4 + F::WIRE_BYTES;
    if pf_len == 0
        || pf_len > MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN
        || cur.remaining() < pf_len.saturating_mul(entry_bytes)
    {
        return Err(invalid(
            "OBRL activation pushforward count out of range or truncated",
        ));
    }
    let mut act_pushforwards = Vec::with_capacity(pf_len);
    for _ in 0..pf_len {
        let key = cur.read_u32()?;
        let val = read_f(&mut cur)?;
        act_pushforwards.push((key, val));
    }
    let act_lut_gkr = read_gkr(&mut cur)?;
    let y_prev_at_r_act = read_f(&mut cur)?;

    let pcs_len = cur.read_u32()? as usize;
    if pcs_len == 0 || pcs_len != cur.remaining() {
        return Err(invalid("OBRL prev_y PCS length mismatch or trailing bytes"));
    }
    let prev_y_pcs_body = cur.read_exact(pcs_len)?;
    cur.ensure_empty(None)?;

    Ok(DecodedObrlV1 {
        x_grids,
        obrb_bytes,
        bilinear_rounds,
        eval_u_w,
        eval_u_x,
        act_pf_root,
        act_pushforwards,
        act_lut_gkr,
        y_prev_at_r_act,
        prev_y_pcs_body,
    })
}

/// Encodes canonical compact `OBRL` v2 wire envelope for a chained Stage B layer:
/// - Embedded canonical `OBRB` v2,
/// - `u8` bilinear depth + `g(1)`-omitted 31-bit `CompactQuadRound` (`124 B/round`, `-35.4%`),
/// - Strictly ascending canonical delta-ULEB128 activation pushforward keys (`< 16 * 65_536`)
///   + 31-bit packed `Ext16M31` (`62 B/scalar`),
/// - `g(1)`-omitted 31-bit `CompactRangeLookupGkrProof` (`186 B/cubic round`, `-27.3%`),
/// - 31-bit packed `eval_u_w`, `eval_u_x`, `y_prev_at_r_act` (`62 B/scalar`),
/// - Compact single-column opening of `y_col_index_L` inside `wit_root_L`.
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn encode_obrl_v2(
    x_grids: &[Bf16DigitGrid],
    obrb: &[u8],
    bilinear_rounds: &[CompactQuadRound],
    eval_u_w: F,
    eval_u_x: F,
    act_pf_root: &[u8; 64],
    act_pushforwards: &[(u32, F)],
    act_lut_gkr: &CompactRangeLookupGkrProof,
    y_prev_at_r_act: F,
    prev_wit_levels: &[LigeritoLevelSpec],
    prev_wit_source_ids: &[u32],
    prev_wit_l0_layout: oboro_pcs::CompactL0Layout,
    prev_y_pcs: &PublicRecursiveProof<F>,
    limits: &WireLimits,
) -> Result<Vec<u8>, OboroError> {
    let max_pf_entries = MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN;
    if x_grids.is_empty()
        || x_grids.len() > MAX_STAGE_B_POSITIONS
        || obrb.is_empty()
        || bilinear_rounds.len() > 20
        || act_pushforwards.is_empty()
        || act_pushforwards.len() > max_pf_entries
    {
        return Err(invalid("invalid OBRL v2 header counts or empty OBRB v2"));
    }
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut payload = Vec::new();
    payload.extend_from_slice(&(x_grids.len() as u32).to_le_bytes());
    for g in x_grids {
        payload.extend_from_slice(&(g.exponent() as i16).to_le_bytes());
        payload.push(g.len() as u8);
    }
    payload.extend_from_slice(&(obrb.len() as u32).to_le_bytes());
    payload.extend_from_slice(obrb);

    payload.push(bilinear_rounds.len() as u8);
    for &r in bilinear_rounds {
        r.write_packed31(&mut payload);
    }
    write_ext16_packed31(eval_u_w, &mut payload);
    write_ext16_packed31(eval_u_x, &mut payload);
    payload.extend_from_slice(act_pf_root);

    let max_pf_key = max_pf_entries as u32;
    payload.extend_from_slice(&(act_pushforwards.len() as u32).to_le_bytes());
    let mut prev_key: Option<u32> = None;
    for &(key, val) in act_pushforwards {
        if key >= max_pf_key {
            return Err(invalid("OBRL v2 activation pushforward key out of range"));
        }
        let gap = match prev_key {
            None => key,
            Some(prev) => {
                if key <= prev {
                    return Err(invalid(
                        "OBRL v2 activation pushforward keys must be strictly ascending",
                    ));
                }
                key - prev - 1
            }
        };
        prev_key = Some(key);
        write_uleb128(gap, &mut payload);
        write_ext16_packed31(val, &mut payload);
    }
    act_lut_gkr.write_packed31(&mut payload)?;
    write_ext16_packed31(y_prev_at_r_act, &mut payload);

    check_size(HEADER_BYTES + payload.len() + 4, cap)?;
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES - payload.len() - 4,
        ..*limits
    };
    let len_at = payload.len();
    payload.extend_from_slice(&0u32.to_le_bytes());
    let body_start = payload.len();
    prev_y_pcs.encode_compact_into(
        prev_wit_levels,
        prev_wit_source_ids,
        SourceKind::M31,
        Some(prev_wit_l0_layout),
        &nested,
        &mut payload,
    )?;
    let pcs_len = payload.len() - body_start;
    payload[len_at..len_at + 4].copy_from_slice(&(pcs_len as u32).to_le_bytes());

    let mut frame = begin_frame(OBRL_MAGIC, 2, payload.len(), cap)?;
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Decodes a canonical compact `OBRL` v2 frame fail-closed.
pub fn decode_obrl_v2<'a>(
    bytes: &'a [u8],
    limits: &WireLimits,
) -> Result<DecodedObrlV2<'a>, OboroError> {
    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let mut cur = open_frame(bytes, OBRL_MAGIC, 2, cap)?;

    let grid_len = cur.read_u32()? as usize;
    if !(1..=MAX_STAGE_B_POSITIONS).contains(&grid_len)
        || cur.remaining() < grid_len.saturating_mul(3)
    {
        return Err(invalid("OBRL v2 x_grid count out of range or truncated"));
    }
    let mut x_grids = Vec::with_capacity(grid_len);
    for _ in 0..grid_len {
        let exp = i16::from_le_bytes(cur.read_exact(2)?.try_into().expect("two bytes"));
        let cnt = usize::from(cur.read_u8()?);
        x_grids.push(Bf16DigitGrid::from_descriptor(i32::from(exp), cnt)?);
    }

    let obrb_len = cur.read_u32()? as usize;
    if obrb_len == 0 || obrb_len > cur.remaining() {
        return Err(invalid("OBRL v2 embedded OBRB v2 length out of bounds"));
    }
    let obrb_bytes = cur.read_exact(obrb_len)?;

    let bil_len = usize::from(cur.read_u8()?);
    if bil_len > 20 || cur.remaining() < bil_len.saturating_mul(CompactQuadRound::PACKED_BYTES) {
        return Err(invalid(
            "OBRL v2 bilinear sumcheck depth exceeds 20 or truncated",
        ));
    }
    let mut bilinear_rounds = Vec::with_capacity(bil_len);
    for _ in 0..bil_len {
        bilinear_rounds.push(CompactQuadRound::read_packed31(&mut cur)?);
    }
    let eval_u_w = read_ext16_packed31(&mut cur)?;
    let eval_u_x = read_ext16_packed31(&mut cur)?;
    let act_pf_root = cur.read_digest512()?;

    let pf_len = cur.read_u32()? as usize;
    let max_pf_entries = MAX_STAGE_B_UNIQUE_GRIDS * RANGE16_TABLE_LEN;
    let min_entry_bytes = 1 + EXT16_PACKED_BYTES;
    if pf_len == 0
        || pf_len > max_pf_entries
        || cur.remaining() < pf_len.saturating_mul(min_entry_bytes)
    {
        return Err(invalid(
            "OBRL v2 activation pushforward count out of range or truncated",
        ));
    }
    let max_pf_key = max_pf_entries as u32;
    let mut act_pushforwards = Vec::with_capacity(pf_len);
    let mut prev_key: Option<u32> = None;
    for _ in 0..pf_len {
        let gap = read_uleb128_canon(&mut cur)?;
        let key = match prev_key {
            None => gap,
            Some(prev) => prev
                .checked_add(1)
                .and_then(|v| v.checked_add(gap))
                .ok_or_else(|| invalid("OBRL v2 activation pushforward key overflow"))?,
        };
        if key >= max_pf_key {
            return Err(invalid("OBRL v2 activation pushforward key out of range"));
        }
        prev_key = Some(key);
        let val = read_ext16_packed31(&mut cur)?;
        act_pushforwards.push((key, val));
    }
    let act_lut_gkr = CompactRangeLookupGkrProof::read_packed31(&mut cur)?;
    let y_prev_at_r_act = read_ext16_packed31(&mut cur)?;

    let pcs_len = cur.read_u32()? as usize;
    if pcs_len == 0 || pcs_len != cur.remaining() {
        return Err(invalid(
            "OBRL v2 prev_y PCS length mismatch or trailing bytes",
        ));
    }
    let prev_y_pcs_body = cur.read_exact(pcs_len)?;
    cur.ensure_empty(None)?;

    Ok(DecodedObrlV2 {
        x_grids,
        obrb_bytes,
        bilinear_rounds,
        eval_u_w,
        eval_u_x,
        act_pf_root,
        act_pushforwards,
        act_lut_gkr,
        y_prev_at_r_act,
        prev_y_pcs_body,
    })
}

/// Proves Layer 0 (anchor layer taking public input activations) as a Stage B committed layer
/// and retains the prover-side `StageBCommittedLayerState` needed to chain Layer 1 directly
/// against `wit_root_0` with ZERO hidden `OBRY` bytes.
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn prove_stage_b_anchor_layer(
    anchor: &Bf16ProjectionAnchor,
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
) -> Result<(StageBCommittedReceipt, StageBCommittedLayerState), OboroError> {
    let receipt = anchor.prove_stage_b_committed_projection(
        context,
        activations,
        served_outputs,
        diagonals_per_position,
        backend,
        packed_weights,
        weight_tree,
        weight_source,
        weight_successor_salts,
        wit_levels,
        wit_source_ids,
        wit_base_salts.clone(),
        wit_successor_salts,
        force_wide23,
        limits,
    )?;

    let row_bits = anchor.row_bits()?;
    let r_pow2 = 1usize << row_bits;
    let mut pos_grids = Vec::with_capacity(activations.len());
    let mut flat_words = Vec::with_capacity(activations.len() * r_pow2);
    let mut e0s = Vec::with_capacity(activations.len() * r_pow2);
    let mut flat_diags = Vec::with_capacity(activations.len() * r_pow2);
    for ((x, row_y), pos_d) in activations
        .iter()
        .zip(served_outputs)
        .zip(diagonals_per_position)
    {
        let g = Bf16DigitGrid::from_words(x)?;
        let e0 = anchor.weight_grid.exponent() + g.exponent();
        let width = anchor.weight_grid.len() + g.len() - 1;
        pos_grids.push((e0, width));
        flat_words.extend_from_slice(row_y);
        flat_words.resize(flat_words.len() + (r_pow2 - anchor.rows), 0x0000);
        e0s.resize(e0s.len() + r_pow2, e0);
        for d_row in pos_d.chunks_exact(width) {
            flat_diags.push(d_row.to_vec());
        }
        for _ in anchor.rows..r_pow2 {
            flat_diags.push(vec![0i32; width]);
        }
    }
    let schedule = StageBGridSchedule::from_position_grids(&pos_grids, row_bits)?;
    let inner =
        build_carry_collapse_witness(&flat_diags, &e0s, anchor.k, &flat_words, force_wide23)?;
    let sb_witness = StageBWitness::new(inner, &flat_words, &schedule)?;
    let wit_commit =
        commit_stage_b_witness_matrix(&sb_witness, wit_levels, wit_source_ids[0], wit_base_salts)?;
    // Version-agnostic across OBRB v1 and OBRB v2 (forward-compatible with Wave 6).
    let commitment = anchor.verify_stage_b_committed_projection(
        context,
        activations,
        &receipt,
        wit_levels,
        wit_source_ids,
        limits,
    )?;
    if commitment.wit_root != wit_commit.tree.root() {
        return Err(invalid("Stage B anchor layer wit_root mismatch"));
    }
    let state = StageBCommittedLayerState {
        commitment,
        wit_commit,
        y_words: sb_witness.y_words,
        rows: anchor.rows,
        positions: activations.len(),
        wit_levels: wit_levels.to_vec(),
        wit_source_ids: wit_source_ids.to_vec(),
    };
    Ok((receipt, state))
}

/// Proves chained Stage B Layer `L+1` directly from `prev_state` (Layer `L`'s committed
/// `y_words` inside `wit_root_L`), emitting **ZERO** hidden-layer `OBRY` words and **ZERO**
/// `OBPC` diagonal bytes, and returning both the receipt and Layer `L+1`'s committed state for
/// chaining Layer `L+2`!
#[cfg(feature = "proving")]
#[allow(clippy::too_many_arguments)]
pub fn prove_stage_b_chained_layer(
    anchor: &Bf16ProjectionAnchor,
    context: &PublicProjectionContext,
    prev_state: &StageBCommittedLayerState,
    prev_activations_plain: &[Vec<u16>],
    served_outputs: &[Vec<u16>],
    diagonals_per_position: &[Vec<i32>],
    backend: &dyn GpuKernelBackend,
    packed_weights: &[i8],
    weight_tree: &SaltedMerkleTree512,
    weight_source: &dyn SourceColumns,
    weight_successor_salts: Vec<Vec<[u8; 64]>>,
    prev_wit_successor_salts: Vec<Vec<[u8; 64]>>,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    wit_base_salts: Vec<[u8; 64]>,
    wit_successor_salts: Vec<Vec<[u8; 64]>>,
    force_wide23: bool,
    limits: &WireLimits,
) -> Result<(StageBChainedLayerReceipt, StageBCommittedLayerState), OboroError> {
    anchor.validate_portable(limits)?;
    let positions = prev_state.positions;
    if anchor.k != prev_state.rows
        || prev_activations_plain.len() != positions
        || served_outputs.len() != positions
        || diagonals_per_position.len() != positions
    {
        return Err(invalid(
            "Stage B chain layer dimensions disagree with prev_state",
        ));
    }
    stage_b_chain_interactive_error(anchor, positions, wit_levels, &prev_state.wit_levels)?;
    validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;
    validate_recursive_geometry::<F>(
        &prev_state.wit_levels,
        &prev_state.wit_source_ids,
        SourceKind::M31,
        limits,
    )?;

    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES,
        ..*limits
    };
    let w_l0_layout = anchor.validate_portable_compact(&nested)?;

    let k_bits = anchor.k.next_power_of_two().ilog2();
    let k_pow2 = 1usize << k_bits;
    if prev_state.commitment.live_rows != positions * k_pow2 {
        return Err(invalid(
            "Stage B prev_state live_rows disagrees with positions * K*",
        ));
    }

    // Derive minimal public x_grids[0..P] and verify exact agreement with prev_state.y_words.
    let mut x_grids = Vec::with_capacity(positions);
    let mut pos_grids = Vec::with_capacity(positions);
    for (p, x) in prev_activations_plain.iter().enumerate() {
        if x.len() != anchor.k {
            return Err(invalid(
                "Stage B chain activation width differs from anchor.k",
            ));
        }
        for (k_i, &w) in x.iter().enumerate() {
            if prev_state.y_words[p * k_pow2 + k_i].value() != u32::from(w) {
                return Err(invalid(
                    "Stage B chain plain activation disagrees with prev_state committed y_words",
                ));
            }
        }
        let g = Bf16DigitGrid::from_words(x)?;
        pos_grids.push((
            anchor.weight_grid.exponent() + g.exponent(),
            anchor.weight_grid.len() + g.len() - 1,
        ));
        x_grids.push(g);
    }

    let row_bits = anchor.row_bits()?;
    let r_pow2 = 1usize << row_bits;
    let schedule = StageBGridSchedule::from_position_grids(&pos_grids, row_bits)?;
    let mut flat_words = Vec::with_capacity(positions * r_pow2);
    let mut e0s = Vec::with_capacity(positions * r_pow2);
    let mut flat_diags = Vec::with_capacity(positions * r_pow2);
    for ((row_y, pos_d), &(e0, width)) in served_outputs
        .iter()
        .zip(diagonals_per_position)
        .zip(&pos_grids)
    {
        if row_y.len() != anchor.rows || pos_d.len() != anchor.rows * width {
            return Err(invalid("Stage B chain output or diagonal width mismatch"));
        }
        flat_words.extend_from_slice(row_y);
        flat_words.resize(flat_words.len() + (r_pow2 - anchor.rows), 0x0000);
        e0s.resize(e0s.len() + r_pow2, e0);
        for d_row in pos_d.chunks_exact(width) {
            flat_diags.push(d_row.to_vec());
        }
        for _ in anchor.rows..r_pow2 {
            flat_diags.push(vec![0i32; width]);
        }
    }

    let inner =
        build_carry_collapse_witness(&flat_diags, &e0s, anchor.k, &flat_words, force_wide23)?;
    let sb_witness = StageBWitness::new(inner, &flat_words, &schedule)?;
    let wit_l0_layout = witness_compact_l0_layout(
        sb_witness.committed_column_count(),
        sb_witness.inner.padded_rows,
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
        commit_stage_b_witness_matrix(&sb_witness, wit_levels, wit_source_ids[0], wit_base_salts)?;
    let wit_root = wit_commit.tree.root();

    let flags = RegimeFlags::from_bits_checked(0).expect("Stage B chain public flags");
    let hc_chain = hash_chain_context(anchor, context, &prev_state.commitment, &x_grids);
    let mut tr = init_chained_rounding_transcript(
        anchor,
        &prev_state.commitment,
        &hc_chain,
        positions,
        flags,
    )?;

    let lo_bits = anchor.low_output_bits as usize;
    let lo_len = 1usize << lo_bits;
    let hi_len = 1usize << (row_bits as usize - lo_bits);
    let dw = anchor.weight_grid.len();
    let dw_pow2 = dw.next_power_of_two();

    let mut u_w_vec: Vec<F> = Vec::new();
    let mut u_x_vec: Vec<F> = Vec::new();
    let mut w_rows_cached: Vec<F> = Vec::new();
    let mut w_folded_cached: Vec<F> = Vec::new();

    let (v_w, sb_proof, open_claim) =
        prove_stage_b_committed_rounding(&mut tr, &sb_witness, &schedule, wit_root, |r_idx, z| {
            let r_row = &r_idx[..row_bits as usize];
            let r_pos = &r_idx[row_bits as usize..];
            let hi_eq = build_eq_table_lsb(&r_row[lo_bits..row_bits as usize]);
            let lo_eq = build_eq_table_lsb(&r_row[..lo_bits]);
            let pos_eq = build_eq_table_lsb(r_pos);
            let z_w = powers(z, dw);

            let mut w_rows = vec![F::ZERO; dw_pow2 * hi_len];
            for (w_idx, &zp) in z_w.iter().enumerate() {
                for (o_hi, &he) in hi_eq.iter().enumerate() {
                    w_rows[w_idx * hi_len + o_hi] = zp * he;
                }
            }
            let phys_cols = lo_len * k_pow2;
            let w_folded = backend
                .tensor_core_split_gemv_ext16(&w_rows, packed_weights, phys_cols)
                .map_err(|_| oboro_ir::IrError::InvalidCqis {
                    reason: "Stage B chain weight split GEMV failed",
                })?;
            let mut u_w = vec![F::ZERO; k_pow2];
            for (o_lo, &le) in lo_eq.iter().enumerate() {
                for k in 0..k_pow2 {
                    u_w[k] += le * w_folded[o_lo * k_pow2 + k];
                }
            }

            let max_dx = x_grids.iter().map(|g| g.len()).max().unwrap_or(1);
            let z_x = powers(z, max_dx);
            let mut u_x = vec![F::ZERO; k_pow2];
            for (p, (x_row, &xg)) in prev_activations_plain.iter().zip(&x_grids).enumerate() {
                let pe = pos_eq[p];
                for (k, &word) in x_row.iter().enumerate() {
                    let mut poly = F::ZERO;
                    let digits =
                        xg.nonzero_digits(word)
                            .map_err(|_| oboro_ir::IrError::InvalidCqis {
                                reason: "Stage B chain activation word outside x_grid",
                            })?;
                    for (plane, coeff) in digits {
                        poly += z_x[plane].scale_m31(M31::from_i64(i64::from(coeff)));
                    }
                    u_x[k] += pe * poly;
                }
            }

            let v_w = F::dot(&u_w, &u_x);
            u_w_vec = u_w;
            u_x_vec = u_x;
            w_rows_cached = w_rows;
            w_folded_cached = w_folded;
            Ok(v_w)
        })?;

    // Open Layer L+1 Stage B witness matrix inside OBRB v2.
    let (wit_row_weights, wit_col_weights) = witness_pcs_weights(
        sb_witness.committed_column_count(),
        sb_witness.inner.padded_rows,
        &open_claim.r_pcs,
        open_claim.eta_col,
        wit_levels,
        wit_source_ids,
        limits,
    )?;
    let phys_cols = 1usize << wit_levels[0].log_cols;
    let mut wit_folded = vec![F::ZERO; phys_cols];
    for (row, &rw) in wit_commit.coeff_rows.iter().zip(&wit_row_weights) {
        if rw == F::ZERO {
            continue;
        }
        for (dst, &cell) in wit_folded.iter_mut().zip(row.iter()) {
            if cell != M31::ZERO {
                *dst += rw.scale_m31(cell);
            }
        }
    }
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
    let obrb = encode_obrb_v2(
        &sb_proof,
        v_w,
        flags,
        wit_levels,
        wit_source_ids,
        wit_l0_layout,
        &wit_pcs_proof,
        limits,
    )?;

    // Link proof: bilinear contraction sumcheck (v_w = sum_k u_W[k] * u_X[k]) -> (r_k, eval_u_w, eval_u_x).
    let mut link_tr = init_chain_link_transcript(
        anchor,
        &prev_state.commitment,
        &hc_chain,
        &wit_root,
        &sb_proof.mu_stack_root,
        &open_claim.pushforward_root,
        &open_claim.r_idx,
        open_claim.z,
        v_w,
        flags,
    )?;
    let mut claim = v_w;
    let mut bilinear_rounds = Vec::with_capacity(k_bits as usize);
    let mut r_k = Vec::with_capacity(k_bits as usize);
    let mut uw = u_w_vec;
    let mut ux = u_x_vec;
    for _ in 0..k_bits {
        let half = uw.len() / 2;
        let mut m0 = F::ZERO;
        let mut m2 = F::ZERO;
        for j in 0..half {
            let a0 = uw[2 * j];
            let a1 = uw[2 * j + 1];
            let b0 = ux[2 * j];
            let b1 = ux[2 * j + 1];
            m0 += a0 * b0;
            m2 += (a1 + a1 - a0) * (b1 + b1 - b0);
        }
        let msg = [m0, claim - m0, m2];
        let compact_round = CompactQuadRound::from_full_checked(msg, claim)?;
        link_tr.absorb_bytes(b"chain-bilinear-quad", &scalars_bytes(msg))?;
        let r: F = link_tr.squeeze_ext(ChallengePhase::Sumcheck, b"chain-bilinear-coord")?;
        claim = eval_quad(msg, r);
        bilinear_rounds.push(compact_round);
        r_k.push(r);
        fold_ext_lsb(&mut uw, r);
        fold_ext_lsb(&mut ux, r);
    }
    let eval_u_w = uw[0];
    let eval_u_x = ux[0];
    if eval_u_w * eval_u_x != claim {
        return Err(invalid(
            "Stage B chain bilinear terminal evaluation mismatch",
        ));
    }
    link_tr.absorb_bytes(
        b"chain-bilinear-evals",
        &scalars_bytes([eval_u_w, eval_u_x]),
    )?;

    // Build activation grid schedule and sparse pushforward over prev_state.y_words.
    let x_grid_pairs: Vec<(i32, usize)> = x_grids.iter().map(|g| (g.exponent(), g.len())).collect();
    let act_schedule = StageBGridSchedule::from_position_grids(&x_grid_pairs, k_bits)?;
    let unique_x_grids: Vec<Bf16DigitGrid> = act_schedule
        .unique_grids
        .iter()
        .map(|&(exp, len)| Bf16DigitGrid::from_descriptor(exp, len))
        .collect::<Result<_, _>>()?;
    let act_gids = act_schedule.expand_grid_ids(prev_state.commitment.padded_rows)?;

    let r_pos = &open_claim.r_idx[row_bits as usize..];
    let mut q_act = Vec::with_capacity(k_bits as usize + r_pos.len());
    q_act.extend_from_slice(&r_k);
    q_act.extend_from_slice(r_pos);
    let eq_q_act = build_eq_table_lsb(&q_act);

    let mut pf_map: std::collections::BTreeMap<u32, F> = std::collections::BTreeMap::new();
    let mut keys_m31 = vec![M31::ZERO; prev_state.commitment.padded_rows];
    let mut weights_act = vec![F::ZERO; prev_state.commitment.padded_rows];
    for idx in 0..prev_state.commitment.padded_rows {
        let gid = u32::from(act_gids[idx]);
        let key_m31 = prev_state.y_words[idx] + M31::new(gid << 16);
        keys_m31[idx] = key_m31;
        if idx < prev_state.commitment.live_rows {
            weights_act[idx] = eq_q_act[idx];
            *pf_map.entry(key_m31.value()).or_insert(F::ZERO) += eq_q_act[idx];
        }
    }
    let act_pushforwards: Vec<(u32, F)> = pf_map.into_iter().collect();
    let act_pf_root = hash_act_pushforwards(&unique_x_grids, &act_pushforwards);
    let mut act_tr = init_chain_act_transcript(
        anchor,
        &prev_state.commitment,
        &hc_chain,
        &wit_root,
        &open_claim.r_idx,
        &r_k,
        open_claim.z,
        eval_u_x,
        flags,
    )?;
    act_tr.begin_lookup_phase(&act_pf_root, 0)?;

    let alpha_act: F = act_tr.squeeze_lookup_challenge(b"chain-alpha-act")?;
    let (_, check_ux) = eval_act_pushforward_sum_and_ux(
        alpha_act,
        open_claim.z,
        &unique_x_grids,
        &act_pushforwards,
    )?;
    if check_ux != eval_u_x {
        return Err(invalid(
            "Stage B chain pushforward u_X reconstruction mismatch",
        ));
    }

    let (act_lut_gkr, r_act) = prove_chain_fraction_tree(
        &mut act_tr,
        b"chain-act-lut-root",
        &weights_act,
        &keys_m31,
        alpha_act,
    )?;
    let eq_act = build_eq_table_lsb(&r_act);
    let mut y_prev_at_r_act = F::ZERO;
    for (&w, &e) in prev_state.y_words.iter().zip(&eq_act) {
        if w != M31::ZERO {
            y_prev_at_r_act += e.scale_m31(w);
        }
    }
    act_tr.absorb_bytes(b"chain-y-prev-at-r-act", &scalars_bytes([y_prev_at_r_act]))?;

    // Open ONLY column `prev_state.commitment.y_col_index` inside `prev_state.wit_commit`!
    let prev_num_cols = prev_state.commitment.y_col_index + 1;
    let prev_wit_l0_layout = witness_compact_l0_layout(
        prev_num_cols,
        prev_state.commitment.padded_rows,
        &prev_state.wit_levels,
    )?;
    validate_recursive_geometry_compact::<F>(
        &prev_state.wit_levels,
        &prev_state.wit_source_ids,
        SourceKind::M31,
        Some(prev_wit_l0_layout),
        limits,
    )?;
    let (prev_row_weights, prev_col_weights) = single_column_pcs_weights(
        prev_num_cols,
        prev_state.commitment.y_col_index,
        prev_state.commitment.padded_rows,
        &r_act,
        &prev_state.wit_levels,
    )?;
    let prev_phys_cols = 1usize << prev_state.wit_levels[0].log_cols;
    let mut prev_folded = vec![F::ZERO; prev_phys_cols];
    for (row, &rw) in prev_state
        .wit_commit
        .coeff_rows
        .iter()
        .zip(&prev_row_weights)
    {
        if rw == F::ZERO {
            continue;
        }
        for (dst, &cell) in prev_folded.iter_mut().zip(row.iter()) {
            if cell != M31::ZERO {
                *dst += rw.scale_m31(cell);
            }
        }
    }
    let prev_wit_claim = PublicRecursiveClaim {
        levels: &prev_state.wit_levels,
        source_ids: &prev_state.wit_source_ids,
        source_kind: SourceKind::M31,
        root: prev_state.commitment.wit_root,
        row_weights: &prev_row_weights,
        running_weights: &prev_col_weights,
        value: y_prev_at_r_act,
    };
    let prev_y_pcs_proof = prev_wit_claim.open(
        &mut act_tr,
        &prev_folded,
        &prev_state.wit_commit.tree,
        &prev_state.wit_commit.encoded_columns,
        prev_wit_successor_salts,
    )?;
    let compact_act_lut_gkr = CompactRangeLookupGkrProof::from_full(&act_lut_gkr)?;
    let obrl = encode_obrl_v2(
        &x_grids,
        &obrb,
        &bilinear_rounds,
        eval_u_w,
        eval_u_x,
        &act_pf_root,
        &act_pushforwards,
        &compact_act_lut_gkr,
        y_prev_at_r_act,
        &prev_state.wit_levels,
        &prev_state.wit_source_ids,
        prev_wit_l0_layout,
        &prev_y_pcs_proof,
        limits,
    )?;

    // Open registered W_{L+1} at (r_row, r_k, z) claiming eval_u_w — ZERO hidden X_{L+1} read!
    let r_row = &open_claim.r_idx[..row_bits as usize];
    let (_, w_cols) = build_chained_weight_vectors(anchor, r_row, &r_k, open_claim.z)?;
    let mut obpo_tr = init_chain_obpo3_transcript(
        anchor,
        &prev_state.commitment,
        &hc_chain,
        &wit_root,
        &sb_proof.mu_stack_root,
        &open_claim.pushforward_root,
        &open_claim.r_idx,
        &r_k,
        open_claim.z,
        v_w,
        eval_u_w,
        flags,
    )?;
    let w_pcs_proof = anchor
        .claim(&w_rows_cached, &w_cols, eval_u_w)
        .open_selected_with_encoder(
            &mut obpo_tr,
            &w_folded_cached,
            weight_tree,
            |indices| weight_source.select(indices),
            weight_successor_salts,
            |log, width, row| Ok(encode_circle_extension_rows(backend, log, width, row)?),
        )?;
    let mut obpo = begin_frame(OBPO_MAGIC, 3, 0, cap)?;
    w_pcs_proof.encode_compact_into(
        &anchor.levels,
        &anchor.source_ids,
        SourceKind::M31,
        Some(w_l0_layout),
        &nested,
        &mut obpo,
    )?;
    let obpo_payload = (obpo.len() - HEADER_BYTES) as u64;
    obpo[8..16].copy_from_slice(&obpo_payload.to_le_bytes());

    let next_commitment = StageBVerifiedCommitment {
        wit_root,
        pushforward_root: open_claim.pushforward_root,
        y_col_index: sb_witness.y_col_index(),
        live_rows: sb_witness.inner.live_rows,
        padded_rows: sb_witness.inner.padded_rows,
    };
    let next_state = StageBCommittedLayerState {
        commitment: next_commitment,
        wit_commit,
        y_words: sb_witness.y_words,
        rows: anchor.rows,
        positions,
        wit_levels: wit_levels.to_vec(),
        wit_source_ids: wit_source_ids.to_vec(),
    };
    Ok((StageBChainedLayerReceipt { obrl, obpo }, next_state))
}

/// Verifies a chained Stage B Layer `L+1` receipt (`OBRL` v2 + compact `OBPO` v3) directly
/// against Layer `L`'s [`StageBVerifiedCommitment`] WITHOUT reading weights, diagonals,
/// Layer `L` outputs, OR Layer `L+1` outputs (`0 B` hidden `OBRY`, `0 B` `OBPC`)!
#[allow(clippy::too_many_arguments)]
pub fn verify_stage_b_chained_layer(
    anchor: &Bf16ProjectionAnchor,
    context: &PublicProjectionContext,
    prev_commit: &StageBVerifiedCommitment,
    prev_wit_levels: &[LigeritoLevelSpec],
    prev_wit_source_ids: &[u32],
    receipt: &StageBChainedLayerReceipt,
    wit_levels: &[LigeritoLevelSpec],
    wit_source_ids: &[u32],
    limits: &WireLimits,
) -> Result<StageBVerifiedCommitment, OboroError> {
    anchor.validate_portable(limits)?;
    let decoded = decode_obrl_v2(&receipt.obrl, limits)?;
    let positions = decoded.x_grids.len();
    stage_b_chain_interactive_error(anchor, positions, wit_levels, prev_wit_levels)?;
    validate_recursive_geometry::<F>(wit_levels, wit_source_ids, SourceKind::M31, limits)?;
    validate_recursive_geometry::<F>(
        prev_wit_levels,
        prev_wit_source_ids,
        SourceKind::M31,
        limits,
    )?;

    let cap = limits.max_obp_bytes.min(MAX_FRAME_BYTES);
    let nested = WireLimits {
        max_obp_bytes: cap - HEADER_BYTES,
        ..*limits
    };
    let w_l0_layout = anchor.validate_portable_compact(&nested)?;

    let row_bits = anchor.row_bits()?;
    let k_bits = anchor.k.next_power_of_two().ilog2();
    let k_pow2 = 1usize << k_bits;
    if prev_commit.live_rows != positions * k_pow2
        || prev_commit.padded_rows != prev_commit.live_rows.next_power_of_two()
    {
        return Err(invalid(
            "Stage B chain prev_commit live_rows or padded_rows disagrees with positions * K*",
        ));
    }

    let pos_grids: Vec<(i32, usize)> = decoded
        .x_grids
        .iter()
        .map(|g| {
            (
                anchor.weight_grid.exponent() + g.exponent(),
                anchor.weight_grid.len() + g.len() - 1,
            )
        })
        .collect();
    let schedule = StageBGridSchedule::from_position_grids(&pos_grids, row_bits)?;

    let (flags, v_w, sb_proof, wit_pcs_body) = decode_obrb_v2(decoded.obrb_bytes, limits)?;
    let expected_live = schedule.live_rows()?;
    if sb_proof.live_rows != expected_live || sb_proof.k_width != anchor.k {
        return Err(invalid(
            "OBRL embedded OBRB live_rows or k_width disagrees with chained layer",
        ));
    }

    let hc_chain = hash_chain_context(anchor, context, prev_commit, &decoded.x_grids);
    let mut tr =
        init_chained_rounding_transcript(anchor, prev_commit, &hc_chain, positions, flags)?;
    let open_claim = verify_stage_b_committed_rounding(&mut tr, &sb_proof, &schedule, v_w)?;

    // Verify Layer L+1 compact Stage B witness PCS opening.
    let padded_rows = sb_proof.live_rows.next_power_of_two();
    let num_carries = sb_proof.carry_depth - 1;
    let num_cols = sb_proof.u_limbs
        + 2
        + match sb_proof.regime {
            CarryRegime::Narrow16 => num_carries,
            CarryRegime::Wide23 => 2 * num_carries,
        }
        + 1;
    let wit_l0_layout = witness_compact_l0_layout(num_cols, padded_rows, wit_levels)?;
    validate_recursive_geometry_compact::<F>(
        wit_levels,
        wit_source_ids,
        SourceKind::M31,
        Some(wit_l0_layout),
        limits,
    )?;
    let (wit_row_weights, wit_col_weights) = witness_pcs_weights(
        num_cols,
        padded_rows,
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
        root: sb_proof.wit_root,
        row_weights: &wit_row_weights,
        running_weights: &wit_col_weights,
        value: open_claim.value,
    };
    wit_claim.verify_encoded_compact(&mut tr, wit_pcs_body, Some(wit_l0_layout), &nested)?;

    // Verify bilinear contraction sumcheck: v_w = sum_{k < K*} u_W[k] * u_X[k].
    if decoded.bilinear_rounds.len() != k_bits as usize {
        return Err(invalid(
            "OBRL bilinear sumcheck round count disagrees with k_bits",
        ));
    }
    let mut link_tr = init_chain_link_transcript(
        anchor,
        prev_commit,
        &hc_chain,
        &sb_proof.wit_root,
        &sb_proof.mu_stack_root,
        &open_claim.pushforward_root,
        &open_claim.r_idx,
        open_claim.z,
        v_w,
        flags,
    )?;
    let mut running = v_w;
    let mut r_k = Vec::with_capacity(k_bits as usize);
    for &round in &decoded.bilinear_rounds {
        let msg = round.to_full(running);
        link_tr.absorb_bytes(b"chain-bilinear-quad", &scalars_bytes(msg))?;
        let r: F = link_tr.squeeze_ext(ChallengePhase::Sumcheck, b"chain-bilinear-coord")?;
        running = eval_quad(msg, r);
        r_k.push(r);
    }
    if decoded.eval_u_w * decoded.eval_u_x != running {
        return Err(invalid("Stage B chain bilinear terminal product mismatch"));
    }
    link_tr.absorb_bytes(
        b"chain-bilinear-evals",
        &scalars_bytes([decoded.eval_u_w, decoded.eval_u_x]),
    )?;

    // Verify activation pushforwards & weighted LogUp-Star GKR binding directly to prev_commit.wit_root!
    let x_grid_pairs: Vec<(i32, usize)> = decoded
        .x_grids
        .iter()
        .map(|g| (g.exponent(), g.len()))
        .collect();
    let act_schedule = StageBGridSchedule::from_position_grids(&x_grid_pairs, k_bits)?;
    let unique_x_grids: Vec<Bf16DigitGrid> = act_schedule
        .unique_grids
        .iter()
        .map(|&(exp, len)| Bf16DigitGrid::from_descriptor(exp, len))
        .collect::<Result<_, _>>()?;
    if hash_act_pushforwards(&unique_x_grids, &decoded.act_pushforwards) != decoded.act_pf_root {
        return Err(invalid(
            "OBRL activation pushforward digest disagrees with act_pf_root",
        ));
    }
    let mut act_tr = init_chain_act_transcript(
        anchor,
        prev_commit,
        &hc_chain,
        &sb_proof.wit_root,
        &open_claim.r_idx,
        &r_k,
        open_claim.z,
        decoded.eval_u_x,
        flags,
    )?;
    act_tr.begin_lookup_phase(&decoded.act_pf_root, 0)?;
    let alpha_act: F = act_tr.squeeze_lookup_challenge(b"chain-alpha-act")?;
    let (act_table_sum, expected_u_x) = eval_act_pushforward_sum_and_ux(
        alpha_act,
        open_claim.z,
        &unique_x_grids,
        &decoded.act_pushforwards,
    )?;
    if expected_u_x != decoded.eval_u_x {
        return Err(invalid(
            "Stage B chain reconstructed u_X disagrees with bilinear eval_u_x",
        ));
    }

    let (r_act, leaf_act) = verify_chain_fraction_tree_compact(
        &mut act_tr,
        b"chain-act-lut-root",
        prev_commit.padded_rows,
        act_table_sum,
        &decoded.act_lut_gkr,
    )?;
    let r_pos = &open_claim.r_idx[row_bits as usize..];
    let mut q_act = Vec::with_capacity(k_bits as usize + r_pos.len());
    q_act.extend_from_slice(&r_k);
    q_act.extend_from_slice(r_pos);
    let expected_w_act = eval_prefix_eq2(prev_commit.live_rows, &q_act, &r_act);
    let act_gid_mle = act_schedule.eval_grid_id_mle(&r_act)?;
    let expected_key_mle = decoded.y_prev_at_r_act + act_gid_mle.scale_m31(M31::new(65_536));
    if leaf_act.num != expected_w_act || leaf_act.den != alpha_act - expected_key_mle {
        return Err(invalid(
            "Stage B chain act_lut GKR leaf differs from committed prev y_words MLE",
        ));
    }

    act_tr.absorb_bytes(
        b"chain-y-prev-at-r-act",
        &scalars_bytes([decoded.y_prev_at_r_act]),
    )?;

    // Verify compact opening of column `prev_commit.y_col_index` inside `prev_commit.wit_root`!
    let prev_num_cols = prev_commit.y_col_index + 1;
    let prev_wit_l0_layout =
        witness_compact_l0_layout(prev_num_cols, prev_commit.padded_rows, prev_wit_levels)?;
    validate_recursive_geometry_compact::<F>(
        prev_wit_levels,
        prev_wit_source_ids,
        SourceKind::M31,
        Some(prev_wit_l0_layout),
        limits,
    )?;
    let (prev_row_weights, prev_col_weights) = single_column_pcs_weights(
        prev_num_cols,
        prev_commit.y_col_index,
        prev_commit.padded_rows,
        &r_act,
        prev_wit_levels,
    )?;
    let prev_wit_claim = PublicRecursiveClaim {
        levels: prev_wit_levels,
        source_ids: prev_wit_source_ids,
        source_kind: SourceKind::M31,
        root: prev_commit.wit_root,
        row_weights: &prev_row_weights,
        running_weights: &prev_col_weights,
        value: decoded.y_prev_at_r_act,
    };
    prev_wit_claim.verify_encoded_compact(
        &mut act_tr,
        decoded.prev_y_pcs_body,
        Some(prev_wit_l0_layout),
        &nested,
    )?;

    // Verify registered W_{L+1} opening at (r_row, r_k, z) claiming eval_u_w — ZERO X_{L+1} read!
    let mut obpo_cur = open_frame(&receipt.obpo, OBPO_MAGIC, 3, cap)?;
    let obpo_body = obpo_cur.read_exact(obpo_cur.remaining())?;
    if obpo_body.is_empty() {
        return Err(invalid("empty Stage B chain OBPO v3 weight opening body"));
    }
    let r_row = &open_claim.r_idx[..row_bits as usize];
    let (w_rows, w_cols) = build_chained_weight_vectors(anchor, r_row, &r_k, open_claim.z)?;
    let mut obpo_tr = init_chain_obpo3_transcript(
        anchor,
        prev_commit,
        &hc_chain,
        &sb_proof.wit_root,
        &sb_proof.mu_stack_root,
        &open_claim.pushforward_root,
        &open_claim.r_idx,
        &r_k,
        open_claim.z,
        v_w,
        decoded.eval_u_w,
        flags,
    )?;
    anchor
        .claim(&w_rows, &w_cols, decoded.eval_u_w)
        .verify_encoded_compact(&mut obpo_tr, obpo_body, Some(w_l0_layout), &nested)?;

    Ok(StageBVerifiedCommitment {
        wit_root: open_claim.wit_root,
        pushforward_root: open_claim.pushforward_root,
        y_col_index: open_claim.y_col_index,
        live_rows: sb_proof.live_rows,
        padded_rows,
    })
}
