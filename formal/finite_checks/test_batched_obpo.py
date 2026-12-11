"""Exact rational Policy 3 UDR and GR-4 World B checks for cross-tile BatchedObpo (OBPB v1)."""

from fractions import Fraction
import math
import unittest

M31_PRIME = (1 << 31) - 1
EXT16_ORDER = M31_PRIME ** 16
EXT12_ORDER = M31_PRIME ** 12


def policy3_udr_queries(c_log, blowup_bits, target_bits, registered_l0=False):
    c = 1 << c_log
    n = 1 << (c_log + blowup_bits)
    d = n - c
    e = (d - 1) // 3
    far = Fraction(n - e - 1, n)
    near = Fraction(c + e, n)
    ratio = near if registered_l0 else max(far, near)
    q = max(1, math.ceil(-target_bits / math.log2(float(ratio))))
    while ratio ** q > Fraction(1, 1 << target_bits):
        q += 1
    while q > 1 and ratio ** (q - 1) <= Fraction(1, 1 << target_bits):
        q -= 1
    return q, ratio, e


def batched_obpo_exact_error(
    num_tiles,
    m_0,
    b_0,
    q_0,
    max_l0_log_rows,
    tail_levels,
    registered_l0,
    additional_degree=0,
    field_order=EXT16_ORDER,
):
    c_0 = 1 << m_0
    n_0 = 1 << (m_0 + b_0)
    d_0 = n_0 - c_0
    e_0 = (d_0 - 1) // 3
    tile_bits = (num_tiles - 1).bit_length() if num_tiles > 1 else 0
    if registered_l0:
        l0_err = Fraction(c_0 + e_0, n_0) ** q_0
    else:
        ratio = max(Fraction(n_0 - e_0 - 1, n_0), Fraction(c_0 + e_0, n_0))
        l0_err = (ratio ** q_0) + Fraction(2 * (max_l0_log_rows + tile_bits) * (e_0 + 1), field_order)

    total = l0_err
    alg_deg = additional_degree
    if num_tiles > 1:
        # Independent alpha_t (1) + m_0 deg-2 rounds (2*m_0) + multilinear eq(r_tile, t) (tile_bits).
        alg_deg += 1 + 2 * m_0 + tile_bits
    for (r, c, b, q) in tail_levels:
        nc = 1 << c
        nn = 1 << (c + b)
        dd = nn - nc
        ee = (dd - 1) // 3
        ratio = max(Fraction(nn - ee - 1, nn), Fraction(nc + ee, nn))
        total += (ratio ** q) + Fraction(2 * r * (ee + 1), field_order)
        alg_deg += 1 + 2 * r
    total += Fraction(alg_deg, field_order)
    return total


class BatchedObpoSoundnessTests(unittest.TestCase):
    def test_exact_policy3_m18_query_counts(self):
        # 360-bit single-level counts match RFC-0003 / udr.rs:
        self.assertEqual(policy3_udr_queries(18, 1, 360, True)[0], 616)
        self.assertEqual(policy3_udr_queries(18, 2, 360, True)[0], 360)
        self.assertEqual(policy3_udr_queries(18, 3, 360, True)[0], 286)
        self.assertEqual(policy3_udr_queries(18, 1, 360, False)[0], 1369)
        self.assertEqual(policy3_udr_queries(18, 2, 360, False)[0], 868)
        self.assertEqual(policy3_udr_queries(18, 3, 360, False)[0], 724)
        # 372-bit union-safe counts (336 * 2^-372 < 2^-363.6 << 2^-360):
        self.assertEqual(policy3_udr_queries(18, 1, 372, True)[0], 636)
        self.assertEqual(policy3_udr_queries(18, 2, 372, True)[0], 372)
        self.assertEqual(policy3_udr_queries(18, 3, 372, True)[0], 295)
        self.assertEqual(policy3_udr_queries(18, 2, 372, False)[0], 897)
        self.assertEqual(policy3_udr_queries(18, 3, 372, False)[0], 748)

    def test_llama31_8b_336_tile_union_clears_360_bit_policy3_floor(self):
        # DP-optimal uncertified tail for m_0 = 18, max_b = 3, 368b target (level_target = 372b):
        tail = [
            (3, 15, 3, policy3_udr_queries(15, 3, 372, False)[0]),
            (3, 12, 3, policy3_udr_queries(12, 3, 372, False)[0]),
            (2, 10, 2, policy3_udr_queries(10, 2, 372, False)[0]),
            (6, 4, 1, policy3_udr_queries(4, 1, 372, False)[0]),
        ]
        # 1. Single global batch across all 336 tiles (b_0 = 2 q_0 = 372 and b_0 = 3 q_0 = 295):
        for b_0, q_0 in ((1, 636), (2, 372), (3, 295)):
            err_1 = batched_obpo_exact_error(
                336, 18, b_0, q_0, 10, tail, registered_l0=True, additional_degree=336 * 104
            )
            self.assertLessEqual(err_1, Fraction(1, 1 << 368))
            # 2. 33 per-layer batches (32 layers x 10 tiles + 1 head x 16 tiles) union bound:
            err_layer = batched_obpo_exact_error(
                10, 18, b_0, q_0, 10, tail, registered_l0=True, additional_degree=10 * 104
            )
            err_head = batched_obpo_exact_error(
                16, 18, b_0, q_0, 10, tail, registered_l0=True, additional_degree=16 * 104
            )
            err_33 = 32 * err_layer + err_head
            self.assertLessEqual(err_33, Fraction(1, 1 << 360))
            # 3. Weakening L1 to near_ratio (372) MUST exceed 2^-360!
            weak_tail = [(3, 15, 2, 372)] + tail[1:]
            err_weak = batched_obpo_exact_error(
                10, 18, b_0, q_0, 10, weak_tail, registered_l0=True, additional_degree=10 * 104
            )
            self.assertGreater(err_weak, Fraction(1, 1 << 360))

    def test_world_b_pq_qrom_numerator_headroom(self):
        # Even replacing 336 separate 4-level openings (336 * 27 = 9,072) with 33 per-layer
        # BatchedObpo openings adds only 33 * (1 + 36 + 4 + 32) = 2,409 < 9,072!
        # So total World B numerator stays strictly BELOW RFC-0015's 295,661 <= 520,191!
        batched_33_num = 32 * (1 + 2 * 18 + 4 + 32) + (1 + 2 * 18 + 4 + 32)
        self.assertLess(batched_33_num, 336 * 27)
        self.assertLess(295_661 - 336 * 27 + batched_33_num, 520_191)


if __name__ == "__main__":
    unittest.main()
