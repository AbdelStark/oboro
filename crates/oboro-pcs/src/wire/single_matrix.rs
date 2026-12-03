//! Fiat-Shamir messages common to both endpoints of the single-matrix proof.

use super::{PublicMatrixAnchor, MAX_OPENINGS, MAX_U1_LOG_COLS, WITNESS_COMMITTED_ROWS};
use crate::LEAF_SALT_BYTES;
use oboro_core::{
    ArithmeticProfile, Ext12M31, ObroHeader, RegimeFlags, Transcript512, TranscriptError,
};
use oboro_core::{WireLimits, WIRE_HEADER_LEN};

/// The single-matrix relation supports one dense Exact-CQIS 12-M31 contraction with cached or streamed weight openings.
pub fn supports_single_matrix_mode(profile: ArithmeticProfile, flags: RegimeFlags) -> bool {
    profile == ArithmeticProfile::ExactCqis12M31WorldB
        && flags.bits() & !RegimeFlags::M_CACHED == RegimeFlags::ZK_TV0
}

/// Binds the header identity and complete public matrix statement before the witness root.
/// The Q44 body length depends on later transcript draws. Both endpoints absorb zero for
/// this transport length under a distinct domain. Wire decoding still requires an exact length.
pub fn begin_single_matrix_transcript(
    header: &ObroHeader,
    anchor: &PublicMatrixAnchor,
    wit_root: &[u8; 64],
) -> Result<Transcript512, TranscriptError> {
    let mut tr =
        super::proof::begin_sectioned_proof_transcript(header, b"public-single-matrix-v1")?;
    tr.absorb_bytes(b"section0.public_matrix", &anchor.encode())?;
    tr.absorb_phase1_root(b"wit_root", wit_root)?;
    Ok(tr)
}

/// Binds both PSC-blinded digit claims before deriving their combination challenge.
pub fn squeeze_digit_beta(
    tr: &mut Transcript512,
    claims: [Ext12M31; 2],
) -> Result<Ext12M31, TranscriptError> {
    tr.begin_typed_claim_batch::<Ext12M31>(claims.len())?;
    tr.absorb_virtual_claim(b"digit_claim:0", claims[0])?;
    tr.absorb_virtual_claim(b"digit_claim:1", claims[1])?;
    tr.squeeze_batch_rlc_challenge(b"digit_rlc_beta")
}

/// Cap the authenticated subtrees at the RFC-0003 reference depth.
pub const fn single_matrix_cap_depth(depth: u8) -> u8 {
    let cap = crate::merkle_q44::D_CAP_STAR as u8;
    if depth < cap {
        depth
    } else {
        cap
    }
}

/// Maximum sibling digests plus leaf salts for exactly `unique` distinct leaves.
/// If `n[i]` nodes are occupied at depth `i` from the root, they need
/// `2*n[i] - n[i+1]` sibling hashes. Summing telescopes to `2 + sum(n[i])`
/// after adding the `n[depth]` leaf salts. Spreading the leaves maximizes
/// each interior occupancy at `min(2^i, unique)` simultaneously.
fn max_digests_and_salts(depth: u8, unique: u64) -> u64 {
    2 + (1..depth).map(|i| (1u64 << i).min(unique)).sum::<u64>()
}

/// Maximum unpadded public-fixture .obp body size over every transcript draw.
/// Also checks that every possible pair of Q44 segments fits the v1 count limits.
pub fn checked_obp_payload_bound(
    rows_j: usize,
    cols_k: usize,
    log_cols_c: u32,
    blowup_bits: u32,
    epochs_p: usize,
    q_open: usize,
) -> Result<usize, &'static str> {
    let limits = WireLimits::default();
    if !(1..=MAX_OPENINGS).contains(&q_open) {
        return Err("q_open outside supported wire range");
    }
    let tree_depth = u64::from(log_cols_c) + u64::from(blowup_bits);
    if log_cols_c > u32::from(MAX_U1_LOG_COLS) || tree_depth > 30 {
        return Err("coefficient or Circle domain exceeds supported geometry");
    }
    if !rows_j.is_power_of_two() || !cols_k.is_power_of_two() {
        return Err("rows_j and cols_k must be powers of two");
    }
    if cols_k < 3 * cols_k.trailing_zeros() as usize + 4 {
        return Err("cols_k too small for packed Stele-U + PSC + digit-claim mask coefficients");
    }
    if blowup_bits == 0 {
        return Err("single-matrix Circle domain must exceed the coefficient row width");
    }
    if blowup_bits > 2 {
        return Err("unsupported single-matrix Circle blowup");
    }
    if epochs_p == 0 {
        return Err("single-matrix certificate requires at least one online epoch");
    }
    let total_model_rows = epochs_p
        .saturating_add(1)
        .saturating_mul(12)
        .saturating_add(rows_j);
    if total_model_rows > limits.max_active_rows as usize {
        return Err("model column exceeds wire row limit");
    }
    let depth = tree_depth as u8;
    let domain = 1u64 << depth;
    let unique = (q_open as u64).min(domain);
    if unique > limits.max_q44_unique_leaves as u64 {
        return Err("Q44 opening can exceed unique leaf limit");
    }
    // With u leaves, max_siblings = max_digests_and_salts(d,u) - u.
    // It is nondecreasing through N/2 (the last interior level still grows),
    // then decreases as more leaves replace supplied siblings.
    let peak = unique.min(domain / 2);
    if max_digests_and_salts(depth, peak) - peak > limits.max_q44_siblings as u64 {
        return Err("Q44 opening can exceed sibling limit");
    }
    let bitmap_bytes = (1u64 << (depth - single_matrix_cap_depth(depth))).div_ceil(8);
    let digest_bytes = max_digests_and_salts(depth, unique) * LEAF_SALT_BYTES as u64;
    let segment = |rows| {
        10 + bitmap_bytes + 8 + 4 + 4 // geometry, frontier count, sibling and salt counts
            + digest_bytes + 4 * rows * unique
    };

    let log_k = u64::from(cols_k.trailing_zeros());
    let c_len = 1u64 << log_cols_c;
    let anchor = 64 + 8 + 8 + 64;
    let phase1 = 3 * 4 + 64;
    let phase2 = 3 * 4;
    let iop = 2 * (4 + 64) // Stele and PSC root tables
        + 4 + 2 * 48 // digit claims
        + 4 + 6 + log_k * 3 * 48 // block count, ID/degree/round count, round evaluations
        + 4 + 3 * 48 + 48 // final evaluations and delta_ood
        + 12; // empty BDT-GKR tables
    let pcs = 4 + 66 + 4 + 4 * (9 + c_len * 48); // level root and four tagged rows
    let openings = 4 + segment(total_model_rows as u64) + segment(WITNESS_COMMITTED_ROWS as u64);
    let bound = 6 * 8 + anchor + phase1 + phase2 + iop + pcs + openings;
    if WIRE_HEADER_LEN as u64 + bound > limits.max_obp_bytes as u64 {
        return Err("proof exceeds artifact byte limit");
    }
    Ok(bound as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::merkle_q44::Q44QueryPlan;

    #[test]
    fn q44_bound_matches_actual_maxima_over_all_small_tree_query_sets() {
        for depth in 1u8..=3 {
            let n = 1usize << depth;
            let mut max_digests = vec![0; n + 1];
            let mut max_siblings = vec![0; n + 1];
            for subset in 1usize..(1 << n) {
                let queries: Vec<_> = (0..n).filter(|i| subset & (1 << i) != 0).collect();
                let plan = Q44QueryPlan::new(
                    depth.into(),
                    single_matrix_cap_depth(depth).into(),
                    &queries,
                )
                .unwrap();
                let u = queries.len();
                max_digests[u] = max_digests[u].max(plan.sibling_count() + u);
                max_siblings[u] = max_siblings[u].max(plan.sibling_count());
            }
            for u in 1..=n {
                let peak = u.min(n / 2) as u64;
                assert_eq!(
                    max_digests_and_salts(depth, u as u64),
                    max_digests[u] as u64
                );
                assert_eq!(
                    max_digests_and_salts(depth, peak) - peak,
                    *max_siblings[..=u].iter().max().unwrap() as u64
                );
            }
        }
        assert_eq!(single_matrix_cap_depth(23), 11);
    }

    #[test]
    fn all_leaves_use_zero_siblings_and_duplicate_draws_add_no_wire_bytes() {
        // d=7, C=32, log K=4. Four epoch masks plus registration give 68 model rows.
        // Each segment uses its 26-byte fixed fields, one bitmap byte and 128 salts/columns.
        let expected = 848 + 4 * 144 + 192 * 32 + 2 * (26 + 1 + 128 * 64) + 4 * (68 + 50) * 128;
        for q in [128, 871, MAX_OPENINGS] {
            assert_eq!(checked_obp_payload_bound(8, 16, 5, 2, 4, q), Ok(expected));
        }
    }

    #[test]
    fn compact_preflight_enforces_worst_case_count_and_byte_caps_without_allocation() {
        assert_eq!(
            checked_obp_payload_bound(1, 16, 11, 2, 1, 4097),
            Err("Q44 opening can exceed unique leaf limit")
        );
        assert_eq!(
            checked_obp_payload_bound(1, 16, 20, 2, 1, 4096),
            Err("Q44 opening can exceed sibling limit")
        );
        // Neighboring epoch counts straddle the complete 32 MiB artifact limit.
        let bound = |epochs| checked_obp_payload_bound(1, 16, 5, 2, epochs, MAX_OPENINGS);
        assert_eq!(bound(5452), Ok(33_553_350));
        assert_eq!(bound(5453), Err("proof exceeds artifact byte limit"));
    }
}
