//! Circle Odd-Tail Parity Law validator (`Cycle+21`).
//!
//! On Circle domains `x^2 + y^2 == 1`, every basis function `v_h(x)` (`h >= 2`) is even in `x`.
//! Conjugate mirror pairs `(x, y), (-x, y)` cause every EVEN randomizer tail `r_rand` to drop rank
//! to `r_rand - 1` (`TV = 1` zero-knowledge failure), whereas every ODD `r_rand` achieves full rank
//! with `0` column-alignment waste (`step = 1` vs FlashProve's `2^ceil_log2(r)`).

use core::fmt;
use oboro_core::{ErrorCode, OboroErrorCode};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TailError {
    ZeroRandomizerTail,
    EvenCircleTailRankCollapse {
        r_rand: usize,
    },
    /// The exact query count exceeds `usize::MAX`.
    QueryBudgetOverflow,
    /// The capacity `2^log_cols` is unrepresentable on this target.
    ColumnCapacityOverflow {
        log_cols: u32,
    },
    ColumnCapacityExceeded {
        l_msg: usize,
        r_rand: usize,
        capacity: usize,
    },
}

impl fmt::Display for TailError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroRandomizerTail => {
                write!(f, "r_rand == 0 leaks unmasked linear combinations (TV = 1)")
            }
            Self::EvenCircleTailRankCollapse { r_rand } => write!(
                f,
                "even Circle randomizer tail r_rand={r_rand} collapses to rank {} on conjugate pairs (x, y), (-x, y)",
                r_rand.saturating_sub(1)
            ),
            Self::QueryBudgetOverflow => f.write_str("Circle randomizer query budget exceeds usize::MAX"),
            Self::ColumnCapacityOverflow { log_cols } => write!(
                f,
                "Circle row capacity 2^{log_cols} exceeds usize::MAX"
            ),
            Self::ColumnCapacityExceeded {
                l_msg,
                r_rand,
                capacity,
            } => write!(
                f,
                "l_msg ({l_msg}) + r_rand ({r_rand}) exceeds Circle row capacity {capacity}"
            ),
        }
    }
}

impl std::error::Error for TailError {}

impl OboroErrorCode for TailError {
    fn code(&self) -> ErrorCode {
        match self {
            Self::ZeroRandomizerTail | Self::EvenCircleTailRankCollapse { .. } => {
                ErrorCode::PCS_004
            }
            Self::QueryBudgetOverflow
            | Self::ColumnCapacityOverflow { .. }
            | Self::ColumnCapacityExceeded { .. } => ErrorCode::PCS_002,
        }
    }
}

/// Returns the smallest positive odd tail covering `q_cert + epochs_p * q_open`,
/// saturating to `usize::MAX` when the query count exceeds it.
/// Use [`checked_odd_r_rand`] when the tail must cover the exact query budget.
#[inline]
pub const fn compute_odd_r_rand(q_cert: usize, epochs_p: usize, q_open: usize) -> usize {
    match checked_odd_r_rand(q_cert, epochs_p, q_open) {
        Ok(tail) => tail,
        Err(_) => usize::MAX,
    }
}

/// Returns the smallest positive odd tail covering `q_cert + epochs_p * q_open`.
/// An exact budget of `usize::MAX` is valid. Larger budgets return
/// [`TailError::QueryBudgetOverflow`].
#[inline]
pub const fn checked_odd_r_rand(
    q_cert: usize,
    epochs_p: usize,
    q_open: usize,
) -> Result<usize, TailError> {
    let Some(online) = epochs_p.checked_mul(q_open) else {
        return Err(TailError::QueryBudgetOverflow);
    };
    match q_cert.checked_add(online) {
        Some(count) => Ok(count | 1),
        None => Err(TailError::QueryBudgetOverflow),
    }
}

/// Validates `r_rand` parity and row capacity (`l_msg + r_rand <= 2^log_cols`), returning total
/// active coefficient columns `l_msg + r_rand` (`0` power-of-two step padding waste).
pub fn validate_circle_randomizer_tail(
    l_msg: usize,
    r_rand: usize,
    log_cols: u32,
) -> Result<usize, TailError> {
    if r_rand == 0 {
        return Err(TailError::ZeroRandomizerTail);
    }
    if (r_rand & 1) == 0 {
        return Err(TailError::EvenCircleTailRankCollapse { r_rand });
    }
    let capacity = 1usize
        .checked_shl(log_cols)
        .ok_or(TailError::ColumnCapacityOverflow { log_cols })?;
    match l_msg.checked_add(r_rand) {
        Some(total) if total <= capacity => Ok(total),
        _ => Err(TailError::ColumnCapacityExceeded {
            l_msg,
            r_rand,
            capacity,
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_even_r_rand_and_avoids_flashprove_step_waste() {
        for even in [2usize, 4, 6, 128, 616] {
            assert_eq!(
                validate_circle_randomizer_tail(1500, even, 11),
                Err(TailError::EvenCircleTailRankCollapse { r_rand: even })
            );
        }
        // At (l_msg=1500, r_rand=129), Oboro uses 1629 <= 2048 columns (vs FlashProve step=256 -> 1665).
        assert_eq!(validate_circle_randomizer_tail(1500, 129, 11), Ok(1629));

        let odd = compute_odd_r_rand(0, 1, 616);
        assert_eq!(odd, 617);
        assert_eq!(
            validate_circle_randomizer_tail(200_000, odd, 18),
            Ok(200_617)
        );
    }

    #[test]
    fn budgets_round_to_the_smallest_odd_tail_through_usize_max() {
        for (q_cert, epochs, q_open, tail) in [
            (0, 0, usize::MAX, 1),
            (2, usize::MAX, 0, 3),
            (3, 5, 2, 13),
            (4, 5, 2, 15),
            (0, 1, usize::MAX - 2, usize::MAX - 2),
            (0, 2, usize::MAX / 2, usize::MAX),
            (1, 2, usize::MAX / 2, usize::MAX),
            (usize::MAX, 0, 1, usize::MAX),
        ] {
            assert_eq!(checked_odd_r_rand(q_cert, epochs, q_open), Ok(tail));
            assert_eq!(compute_odd_r_rand(q_cert, epochs, q_open), tail);
        }
    }

    #[test]
    fn unrepresentable_product_and_sum_have_an_explicit_checked_error() {
        for (q_cert, epochs, q_open) in [(0, 2, usize::MAX / 2 + 1), (usize::MAX, 1, 1)] {
            assert_eq!(
                checked_odd_r_rand(q_cert, epochs, q_open),
                Err(TailError::QueryBudgetOverflow)
            );
            assert_eq!(compute_odd_r_rand(q_cert, epochs, q_open), usize::MAX);
        }
    }

    #[test]
    fn row_capacity_checks_exact_fit_excess_and_overflow() {
        let log_cols = usize::BITS - 1;
        let capacity = usize::MAX / 2 + 1;
        assert_eq!(validate_circle_randomizer_tail(0, 1, 0), Ok(1));
        assert_eq!(
            validate_circle_randomizer_tail(capacity - 1, 1, log_cols),
            Ok(capacity)
        );
        for l_msg in [capacity, usize::MAX] {
            assert_eq!(
                validate_circle_randomizer_tail(l_msg, 1, log_cols),
                Err(TailError::ColumnCapacityExceeded {
                    l_msg,
                    r_rand: 1,
                    capacity,
                })
            );
        }
        for log_cols in [usize::BITS, usize::BITS + 1, u32::MAX] {
            assert_eq!(
                validate_circle_randomizer_tail(0, 1, log_cols),
                Err(TailError::ColumnCapacityOverflow { log_cols })
            );
        }
    }
}
