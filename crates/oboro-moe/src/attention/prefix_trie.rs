//! Public causal mask for the queries and keys on one prefix-trie branch.

use crate::{irope::MAX_CONTEXT, MoeError};
use oboro_core::ExtensionField;

/// One shared prefix followed by one branch suffix, both in token units.
/// The application supplies the authorized lengths, fanout, and lineage anchors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixTrieClusterHeader {
    pub trie_edge_id: [u8; 32],
    pub t_sys: usize,
    pub t_suf: usize,
    pub fixed_fanout: u16,
    pub kv_sys_root: [u8; 64],
    pub kv_prev_root: [u8; 64],
    pub kv_next_root: [u8; 64],
}

impl PrefixTrieClusterHeader {
    /// Validate public branch geometry. Root authentication belongs to the caller.
    pub fn validate(&self) -> Result<(), MoeError> {
        let total = self
            .t_sys
            .checked_add(self.t_suf)
            .ok_or(MoeError::InvalidKvGeometry)?;
        if self.fixed_fanout == 0 || !(1..=MAX_CONTEXT).contains(&total) {
            return Err(MoeError::InvalidKvGeometry);
        }
        Ok(())
    }
}

/// Multilinear extension of `q < t_suf && k <= t_sys + q` in O(log N) field
/// operations. Query row zero is the first suffix token. Key zero is the first
/// token of the concatenated branch. A valid query can see all prefix keys
/// and its own suffix up to and including that query. All padding contributes zero.
///
/// Each point lists bits least significant first. Its length defines a public
/// padded axis with up to 2^20 entries, sufficient for the corresponding real
/// rows. A one-entry axis uses zero coordinates. The caller fixes both widths
/// as part of the public schedule. This scalar describes one logical branch
/// and can reveal the split between its prefix and suffix. The caller establishes
/// root authentication and sibling order separately.
pub fn eval_prefix_trie_causal_mask_mle<F: ExtensionField>(
    header: &PrefixTrieClusterHeader,
    r_q: &[F],
    r_k: &[F],
) -> Result<F, MoeError> {
    header.validate()?;
    let max_bits = MAX_CONTEXT.ilog2() as usize;
    if r_q.len() > max_bits
        || r_k.len() > max_bits
        || (1usize << r_q.len()) < header.t_suf
        || (1usize << r_k.len()) < header.t_sys + header.t_suf
    {
        return Err(MoeError::InvalidKvGeometry);
    }
    if header.t_suf == 0 {
        return Ok(F::ZERO);
    }

    // Sum the multilinear basis masses of Boolean (q,k) pairs. For each
    // processed low-bit prefix, retain (borrow, carry) from the subtractions
    // (t_suf - 1) - q and t_sys + q - k. A new pair of bits determines both
    // next states. This tests the joint predicate while using each bit once.
    let max_query = header.t_suf - 1;
    let mut mass = [[F::ZERO; 3]; 2];
    mass[0][1] = F::ONE; // no borrow, signed carry zero (stored shifted by one)
    for bit in 0..r_q.len().max(r_k.len()) {
        let r = r_q.get(bit).copied().unwrap_or(F::ZERO);
        let s = r_k.get(bit).copied().unwrap_or(F::ZERO);
        let max_bit = (max_query >> bit) & 1;
        let prefix_bit = ((header.t_sys >> bit) & 1) as i32;
        let mut next = [[F::ZERO; 3]; 2];
        for (q, q_mass) in [F::ONE - r, r].into_iter().enumerate() {
            for (k, k_mass) in [F::ONE - s, s].into_iter().enumerate() {
                let weight = q_mass * k_mass;
                let digit = prefix_bit + q as i32 - k as i32;
                for (borrow, carries) in mass.iter().enumerate() {
                    let next_borrow = usize::from(q + borrow > max_bit);
                    for (index, &value) in carries.iter().enumerate() {
                        let carry = index as i32 - 1;
                        let next_carry = (digit + carry).div_euclid(2);
                        next[next_borrow][(next_carry + 1) as usize] += weight * value;
                    }
                }
            }
        }
        mass = next;
    }
    // Both integer differences must be nonnegative after the most significant bit.
    Ok(mass[0][1] + mass[0][2])
}

#[cfg(test)]
mod tests;
