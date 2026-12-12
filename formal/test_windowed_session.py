"""Independent integer and rational checks for RFC-0017 through RFC-0019 (public slot 1)."""

from fractions import Fraction
import gzip
import hashlib
import json
from itertools import combinations_with_replacement, product
from math import prod
from pathlib import Path
import unittest

from finite_checks.test_batched_obpo import policy3_udr_queries
from finite_checks.test_obrp_v2 import (
    EXT16_ORDER, M31_PRIME, POLICY3_CAP, uncertified_level_error,
)

DATA = Path(__file__).resolve().parents[1] / "docs/measurements"


class WindowedSessionTests(unittest.TestCase):
    def test_registered_tiles_and_frozen_grid_bounds(self):
        corpus = json.loads((DATA / "llama31-8b-public-512-generation-15.json").read_bytes())
        with gzip.open(DATA / corpus["public_inputs"]["grid"]["file"]) as grids:
            for ref in corpus["requests"][:5]:
                raw = grids.read(1023 * 225)
                self.assertEqual(ref["slot"], 1)
                self.assertEqual(hashlib.sha512(raw).hexdigest(), ref["widths_sha512"])
                self.assertTrue(1 <= min(raw) <= max(raw) <= 7)
        inventory = json.loads((DATA / "llama31-8b-joint-resource-bounds.json").read_bytes())["inventory"]
        positions, tiles, windows, outputs = 5115, 0, 0, 0
        for rows, k, digits, _, count in inventory["templates"]:
            stride = 1 << (rows - 1).bit_length()
            j = (positions * stride + (1 << 21) - 1) >> 21
            quotient, extra = divmod(positions, j)
            sizes = [quotient + (i < extra) for i in range(j)]
            self.assertEqual(sum(sizes), positions)
            self.assertTrue(1 <= j <= 20)
            self.assertEqual({(stride * n - 1).bit_length() for n in sizes}, {21})
            # Largest grid from seven activation digits, including zero clamping.
            depth = digits + 7 - 1 + 4
            bound = 2 * k * 127 * (128 ** (depth - 4) - 1)
            self.assertLess(2 * bound, 128 ** depth)
            self.assertLess(2 * (bound.bit_length() // 14), depth)
            self.assertLessEqual(depth, 17)
            q16, q14 = depth + 1, (depth - 1) // 2 + 2 * (depth - 1)
            for cols in (q16, q14):
                self.assertLessEqual(1 << (21 + (cols - 1).bit_length()), 1 << 27)
            self.assertLessEqual(j * (2 + 2 * 26) + 7, 4096)
            tiles += count
            windows += count * j
            outputs += positions * count * rows
        self.assertEqual((tiles, windows, outputs), (336, 4032, 7695578880))

    def test_two_uncertified_openings_and_gr4(self):
        # Bound every possible witness DP level using the strict D/3 radius.
        worst = Fraction()
        for c in range(2, 21):
            for b in (1, 2):
                q, ratio, e = policy3_udr_queries(c, b, 376)
                self.assertLess(3 * e, (1 << (c + b)) - (1 << c))
                self.assertGreater(ratio ** (q - 1), Fraction(1, 1 << 376))
                worst = max(worst, uncertified_level_error(c, b, 30, q))
        witness = 8 * worst + Fraction(7 * 61, EXT16_ORDER)
        # RFC-0019 retains the enrolled L0 and derives fresh successors.
        levels = [(18, 1, 10, 1500), (15, 2, 3, 906), (12, 2, 3, 906),
                  (10, 2, 2, 906), (2, 1, 8, 906)]
        weight = Fraction()
        for i, (c, b, r, q) in enumerate(levels):
            minimum, ratio, e = policy3_udr_queries(c, b, 376)
            self.assertLess(3 * e, (1 << (c + b)) - (1 << c))
            self.assertGreaterEqual(q, minimum)
            self.assertLessEqual(ratio ** q, Fraction(1, 1 << 376))
            if i:
                self.assertEqual(c + r, levels[i - 1][0])
                weight += Fraction(2 * r + 1, EXT16_ORDER)
            weight += uncertified_level_error(c, b, r, q)
        self.assertGreater(uncertified_level_error(18, 1, 10, 636), POLICY3_CAP)

        # Charge both trees, the extra degrees and both final RLCs.
        tree = (1 << 27) + 2 * 65536 + 3 * sum(range(27)) + 27
        product_tree = (1 << 27) + 65536 + 2 * sum(range(27)) + 27
        self.assertLess(product_tree, tree)
        self.assertEqual(2 * product_tree + (1 << 14) + 2 * 127, 268584624)
        self.assertLess(2 * tree + (1 << 14) + 2 * 127, 1 << 30)
        self.assertLess(Fraction(1 << 30, EXT16_ORDER), Fraction(1, 1 << 465))
        eps = 336 * (weight + witness + Fraction(128, 1 << 465))
        self.assertLess(eps, Fraction(1, 1 << 364))
        self.assertLess(1 << 30, M31_PRIME ** 4)
        lift = 8 * (1 << 20) * ((1 << 101) + 1) ** 2

        def lifted(units):
            return lift * (Fraction(units, M31_PRIME ** 12) + POLICY3_CAP)

        self.assertLess(lifted(336 * 128), Fraction(1, 1 << 131))
        self.assertLessEqual(lifted(520191), Fraction(1, 1 << 128))
        self.assertGreater(lifted(520192), Fraction(1, 1 << 128))

    def test_retained_column_contraction_and_postclaim_mixture(self):
        # Two windows with different column counts, two strips per column.
        p, eta, gamma, high = 31, 5, 9, 4
        windows = [[[1, 2, 3, 5], [8, 13, 21, 3]], [[5, 6, 7, 8]]]
        for low in range(2):
            direct = sum(gamma**j * eta**k * w * col[low + 2 * h]
                         for j, cols in enumerate(windows) for k, col in enumerate(cols)
                         for h, w in enumerate((1 - high, high)))
            batched = [[sum(col[i] * eta**k for k, col in enumerate(cols)) for i in range(4)]
                       for cols in windows]
            retained = sum(gamma**j * ((1 - high) * row[low] + high * row[2 + low])
                           for j, row in enumerate(batched))
            self.assertEqual(direct % p, retained % p)
        # Exhaust the sum-preserving shifts of three claims. A fixed
        # nonzero shift cancels at 1 and at most one other draw.
        for a in range(p):
            for b in range(p):
                if a or b:
                    roots = [x for x in range(p) if (a + x * b - x*x * (a+b)) % p == 0]
                    self.assertIn(1, roots)
                    self.assertLessEqual(len(roots), 2)

    def test_quadratic_descent_and_false_claims(self):
        p = 7
        field = range(p)
        for l0, l1, r0, r1 in product(field, repeat=4):
            h0, h1 = l0*r0, l1*r1
            d, e = h1-h0, (l1-l0)*(r1-r0)
            for a in field:
                claim = h0 + a*d
                for r in field:
                    direct = (l0+r*(l1-l0)) * (r0+r*(r1-r0))
                    self.assertEqual((claim + (r-a)*d + r*(r-1)*e - direct) % p, 0)
        for a, delta, d, e in product(field, repeat=4):
            if delta:
                zeros = sum((delta + (r-a)*d + r*(r-1)*e) % p == 0 for r in field)
                self.assertLessEqual(zeros, 2)
        for l, r in product(field, repeat=2):
            if l or r:
                self.assertLessEqual(sum((l+b*(r-l)) % p == 0 for b in field), 1)

    def test_distinct_query_multisets(self):
        p = 7
        for table in combinations_with_replacement(range(3), 4):
            for queries in combinations_with_replacement(range(p), 4):
                if table != queries:
                    collisions = sum(prod(x-a for a in table) % p == prod(x-a for a in queries) % p
                                     for x in range(p))
                    self.assertLessEqual(collisions, 3)
