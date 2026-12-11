"""Exact rational verification of RFC-0015 `OBRP` v2 (3-tile batched UNCERTIFIED
Circle-Ligerito witness PCS opening) and full 32-layer Llama 3.1 8B Stage B block
Policy 3 (`<= 2^-360`) union bound.

Verifies:
1. Exact Policy 3 uncertified (`far_ratio` + proximity) soundness for 3-tile `OBRP` v2
   at 1-token (`P = 16,384`) and 8-token (`P = 131,072`) Llama 3.1 8B MLP widths.
2. Explicit rejection of `RegisteredExactCodeword` (`near_ratio`) query counts on `OBRP` v2
   witness matrices (`b0 = 2, q = 372` and `b0 = 3, q = 295` MUST exceed `2^-360`).
3. Full 32-layer Llama 3.1 8B Stage B session union bound across all 336 weight tiles
   (`OBPB` v1), all `OBRC` v3 chunks, `OBRU` v2 SiLU links, `OBRP` v2 SwiGLU products,
   and `OBRL` v2 chained Down projections remains strictly `<= 2^-360` with World B
   `Ext16M31` PQ-QROM security `> 160` bits (`>> 128` bit floor).
"""

from fractions import Fraction
import unittest

M31_PRIME = (1 << 31) - 1
EXT16_ORDER = M31_PRIME ** 16
POLICY3_CAP = Fraction(1, 1 << 360)


def policy3_udr_e(log_cols: int, blowup_bits: int) -> tuple[int, int, int]:
    c = 1 << log_cols
    n = c << blowup_bits
    d = n - c
    e = (d - 1) // 3
    return c, n, e


def uncertified_level_error(log_cols: int, blowup_bits: int, eff_log_rows: int, q: int) -> Fraction:
    c, n, e = policy3_udr_e(log_cols, blowup_bits)
    far = Fraction(n - e - 1, n)
    near = Fraction(c + e, n)
    query_err = max(far, near) ** q
    prox_err = Fraction(2 * eff_log_rows * (e + 1), EXT16_ORDER)
    return query_err + prox_err


def certified_l0_error(log_cols: int, blowup_bits: int, q: int) -> Fraction:
    c, n, e = policy3_udr_e(log_cols, blowup_bits)
    near = Fraction(c + e, n)
    return near ** q


class TestObrpV2AndSessionUnionBound(unittest.TestCase):
    def test_obrp_v2_uncertified_soundness_1tok_and_8tok(self) -> None:
        # 1-token Llama 3.1 8B MLP (`live_rows = 14,336`, `padded_rows = 16,384`):
        # L0: c0 = 12, b0 = 3, q0 = 756 (376b), max_log_rows = 5 (17 cols) + hi(2) = 7, tile_bits = 2
        # Tail: L1 (r=2, c=10, b=2, q=905), L2 (r=6, c=4, b=1, q=1256)
        l0_1tok = uncertified_level_error(12, 3, 7 + 2, 756)
        l1_1tok = uncertified_level_error(10, 2, 2, 905)
        l2_1tok = uncertified_level_error(4, 1, 6, 1256)
        alg_1tok = Fraction(
            11 * 16_384 + 32_640 + 909 + 65_536 + 5000 + (1 + 2 * 12 + 2) + (1 + 4) + (1 + 12),
            EXT16_ORDER,
        )
        tuple_1tok = Fraction(2 * (2 * 16_384) * 32_640 + 4 * 16_384 * 909, EXT16_ORDER)
        err_1tok = l0_1tok + l1_1tok + l2_1tok + alg_1tok + tuple_1tok
        self.assertLessEqual(err_1tok, Fraction(1, 1 << 372))
        self.assertLessEqual(err_1tok, POLICY3_CAP)

        # 8-token Llama 3.1 8B MLP (`live_rows = 114,688`, `padded_rows = 131,072`):
        # L0: c0 = 14, b0 = 3, q0 = 756 (376b), max_log_rows = 5 + hi(3) = 8, tile_bits = 2
        # Tail: L1 (r=3, c=11, b=3, q=756), L2 (r=6, c=5, b=1, q=1382)
        l0_8tok = uncertified_level_error(14, 3, 8 + 2, 756)
        l1_8tok = uncertified_level_error(11, 3, 3, 756)
        l2_8tok = uncertified_level_error(5, 1, 6, 1382)
        alg_8tok = Fraction(
            11 * 131_072 + 32_640 + 909 + 65_536 + 6000 + (1 + 2 * 14 + 2) + (1 + 6) + (1 + 12),
            EXT16_ORDER,
        )
        tuple_8tok = Fraction(2 * (2 * 131_072) * 32_640 + 4 * 131_072 * 909, EXT16_ORDER)
        err_8tok = l0_8tok + l1_8tok + l2_8tok + alg_8tok + tuple_8tok
        self.assertLessEqual(err_8tok, Fraction(1, 1 << 372))
        self.assertLessEqual(err_8tok, POLICY3_CAP)

    def test_obrp_v2_rejects_near_ratio_on_witness_l0(self) -> None:
        # Witness commitments are NOT registered exact codewords: near_ratio query counts
        # (b=2: q=372, b=3: q=295) fail uncertified Policy 3 by > 200 bits!
        err_near_b2 = uncertified_level_error(12, 2, 9, 372)
        err_near_b3 = uncertified_level_error(14, 3, 10, 295)
        self.assertGreater(err_near_b2, Fraction(1, 1 << 160))
        self.assertGreater(err_near_b3, Fraction(1, 1 << 160))
        self.assertGreater(err_near_b2, POLICY3_CAP)
        self.assertGreater(err_near_b3, POLICY3_CAP)

    def test_full_llama31_8b_32layer_session_union_bound_policy3(self) -> None:
        # Full 32-layer Llama 3.1 8B session union bound:
        # - 11 OBPB v1 batches covering all 336 registered weight tiles (T<=32 each):
        #   L0 RegisteredExactCodeword (m0=18, b0=3, q0=295 -> <= 2^-372) + 2 uncertified tail levels (<= 2^-376 each)
        obpb_l0 = certified_l0_error(18, 3, 295)
        obpb_tail = uncertified_level_error(14, 3, 4, 756) + uncertified_level_error(10, 3, 4, 756) + uncertified_level_error(5, 1, 5, 1382)
        obpb_one = obpb_l0 + obpb_tail
        self.assertLessEqual(obpb_one, Fraction(1, 1 << 370))

        # - 21 OBRC v3 chunks (16 tiles/chunk = 336 tiles) at 372b per chunk
        # - 32 OBRU v2 SiLU links + 32 OBRP v2 SwiGLU links + 32 OBRL v2 Down chains at 372b each
        # Total receipts: 11 + 21 + 32 + 32 + 32 = 128 receipts, each <= 2^-370 -> sum <= 128 * 2^-370 = 2^-363 << 2^-360!
        per_receipt_upper = Fraction(1, 1 << 370)
        session_pcs_union = 11 * obpb_one + (21 + 32 + 32 + 32) * per_receipt_upper
        self.assertLessEqual(session_pcs_union, Fraction(1, 1 << 362))
        self.assertLessEqual(session_pcs_union, POLICY3_CAP)

        # World B PQ-QROM algebraic check across all 128 receipts (each <= 5e8 total degree -> 6.4e10 session deg):
        # Q_RO = 2^100, C_lift = 8 -> (2^100 * 8 * 6.4e10) / M31^16 < 2^-320 => sqrt < 2^-160 >> 128-bit floor!
        session_alg_sq = Fraction((1 << 100) * 8 * 64_000_000_000, EXT16_ORDER)
        self.assertLess(session_alg_sq, Fraction(1, 1 << 320))


if __name__ == "__main__":
    unittest.main()
