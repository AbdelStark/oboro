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
                "even Circle randomizer tail r_rand={r_rand} collapses to rank {} on conjugate pairs (x, +-y)",
                r_rand - 1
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
            Self::ColumnCapacityExceeded { .. } => ErrorCode::PCS_002,
        }
    }
}

/// Computes the minimal always-odd randomizer tail covering `q_cert + P * q_open` queries:
/// `r_rand = base + ((base + 1) mod 2)`.
#[inline]
pub const fn compute_odd_r_rand(q_cert: usize, epochs_p: usize, q_open: usize) -> usize {
    let base = q_cert.saturating_add(epochs_p.saturating_mul(q_open));
    base + ((base + 1) & 1)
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
    let capacity = 1usize << log_cols;
    let total = l_msg.saturating_add(r_rand);
    if total > capacity {
        return Err(TailError::ColumnCapacityExceeded {
            l_msg,
            r_rand,
            capacity,
        });
    }
    Ok(total)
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
}
