//! Slack-packed fresh mask rows for a dyadic PCS table (RFC-0003 §4.1).

use core::ops::Range;
use oboro_core::ExtensionField;

/// Row interval and top-rank parameter for a table that can hold its mask rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlackPackedFresh {
    pub mask_range: Range<usize>,
    pub k_top: u32,
}

/// Append the caller's required mask rows after the data, within the existing
/// `2^log_height` rows. Returns `None` if either size is unrepresentable or
/// the rows do not fit. `k_top = ceil(log2 D) + 1` for extension degree `D`.
pub fn slack_packed_fresh<F: ExtensionField>(
    log_height: u32,
    data_rows: usize,
    mask_rows: usize,
) -> Option<SlackPackedFresh> {
    let capacity = 1usize.checked_shl(log_height)?;
    let end = data_rows.checked_add(mask_rows)?;
    (end <= capacity).then(|| SlackPackedFresh {
        mask_range: data_rows..end,
        k_top: F::DEGREE.next_power_of_two().ilog2() + 1,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use oboro_core::{Ext12M31, Ext16M31};

    #[test]
    fn both_extension_degrees_fit_at_the_same_top_rank() {
        let expected = SlackPackedFresh {
            mask_range: 20..32,
            k_top: 5,
        };
        assert_eq!(slack_packed_fresh::<Ext12M31>(5, 20, 12), Some(expected));
        let degree_16 = slack_packed_fresh::<Ext16M31>(5, 14, 16).unwrap();
        assert_eq!(degree_16.k_top, 5);
        assert_eq!(degree_16.mask_range, 14..30);
    }

    #[test]
    fn insufficient_or_unrepresentable_capacity_never_wraps() {
        assert!(slack_packed_fresh::<Ext12M31>(5, 32, 1).is_none());
        assert!(slack_packed_fresh::<Ext12M31>(5, 21, 12).is_none());
        assert!(slack_packed_fresh::<Ext16M31>(5, 33, 0).is_none());
        assert!(slack_packed_fresh::<Ext16M31>(usize::BITS, 16, 16).is_none());
        assert!(slack_packed_fresh::<Ext12M31>(5, usize::MAX, 1).is_none());
    }
}
