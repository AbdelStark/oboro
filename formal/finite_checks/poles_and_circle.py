"""Finite instances of the Q49 pole margin and Q16 Circle evaluation ranks.

The counts refer to fixed polynomials and square evaluation matrices over the
specified prime fields. They provide no RBR, multi-epoch or transcript claim.
See docs/spec/03-pq-qrom-security-accounting.md §2.2 and
    docs/spec/02-field-pcs-and-zk-core.md §5.1.
"""

import json
from collections import Counter
from itertools import combinations, product
from math import comb


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def pole_counts(p):
    """Count zeros for every fixed pair of cleared residual polynomials.

    For T={0,1} and reads 2,1, multiply both residuals by X(X-1)(X-2).
    The first numerator ranges over all polynomials of degree at most two with
    N(2)=2. Indeed, the free multiplicities multiply (X-2)(X-1) and (X-2)X,
    whose quotients by (X-2) span the affine polynomials. The second numerator
    ranges over (X-2) times an affine polynomial: its two terms before clearing
    have poles at 0 and 1. Enumerating coefficients in these polynomial spaces
    thus covers exactly p^4 fixed choices. All challenge pairs omit these three
    poles before clearing, and gamma ranges over the entire field.
    """
    alphas = range(3, p)
    affine = list(product(range(p), repeat=2))
    # C(X)=(X-2)(aX+b). The two numerator spaces are 2+C and C respectively.
    values = [tuple((x - 2) * (a * x + b) % p for x in alphas) for a, b in affine]
    maximum = 0
    for left, right in product(values, repeat=2):
        zero_pairs = 0
        for l_value, r_value in zip(left, right):
            # If the coefficient of gamma is nonzero there is exactly one root.
            if r_value:
                zero_pairs += 1
            elif (2 + l_value) % p == 0:
                zero_pairs += p
        maximum = max(maximum, zero_pairs)

    # N is nonzero at 2, hence has at most two roots in the pole-free domain.
    # Each such alpha costs at most p zeros, each other alpha costs at most one.
    roots = min(2, len(alphas))
    degree_bound = roots * p + len(alphas) - roots
    pairs = len(alphas) * p
    expected = {5: (10, 10, 10), 7: (14, 28, 16), 11: (22, 88, 28)}
    require((maximum, pairs, degree_bound) == expected[p], f"Q49 count over F_{p}")
    return {"prime": p, "fixed_polynomial_pairs": len(values) ** 2,
            "pole_free_challenge_pairs": pairs, "maximum_zero_pairs": maximum,
            "degree_bound": degree_bound, "pole_free_alpha_count": len(alphas)}


def double(point):
    x, y = point
    return (x * x - y * y) % 31, (2 * x * y) % 31


def circle_rows():
    """Evaluate b_0,...,b_15 on the odd coset of the order-32 norm-one group."""
    rows = []
    for x, y in product(range(31), repeat=2):
        if (x * x + y * y) % 31 != 1:
            continue
        z2 = double((x, y))
        z4 = double(z2)
        if double(double(z4)) != (30, 0):  # z^16 = -1
            continue
        # Bit j of the basis index selects factor j from y, x, Re(z²), Re(z⁴).
        row = [1]
        for factor in (y, x, z2[0], z4[0]):
            row += [factor * value % 31 for value in row]
        require(row[8] != 0, "aligned high factor vanished on Q16")
        rows.append(row)
    require(len(rows) == 16, "Q16 must contain exactly 16 points")
    return rows


def rank(rows):
    """Row echelon rank over F_31, including matrices with missing pivots."""
    matrix = [list(row) for row in rows]
    pivots = 0
    for col in range(len(matrix[0])):
        pivot = next((i for i in range(pivots, len(matrix)) if matrix[i][col]), None)
        if pivot is None:
            continue
        matrix[pivots], matrix[pivot] = matrix[pivot], matrix[pivots]
        pivot_row = matrix[pivots]
        inverse = pow(pivot_row[col], -1, 31)
        for row in matrix[pivots + 1:]:
            factor = row[col] * inverse % 31
            if factor:
                for j in range(col, len(row)):
                    row[j] = (row[j] - factor * pivot_row[j]) % 31
        pivots += 1
    return pivots


def subset_counts(rows, start, width):
    columns = [row[start:start + width] for row in rows]
    count = deficient = 0
    minimum = width
    for subset in combinations(columns, width):
        result = rank(subset)
        count += 1
        deficient += result < width
        minimum = min(minimum, result)
    expected = {1: (0, 1), 2: (8, 1), 3: (0, 3), 4: (116, 3), 5: (0, 5), 6: (504, 5), 7: (0, 7)}
    require(count == comb(16, width) and (deficient, minimum) == expected[width],
            f"Circle start={start}, width={width}")
    return {"start": start, "width": width, "tested_subsets": count,
            "deficient_subsets": deficient, "minimum_rank": minimum}


def prefix_openings(rows):
    """Count complete two-column observations of rows with three uniform masks."""
    points = [rows[1], rows[7]]
    masks = 3
    lengths = [6, 9]
    # Direct evaluations of the positive messages in slots [3, 3+L), with zero masks.
    unmasked_pairs = {6: (1, 27), 9: (19, 27)}
    for length in lengths:
        message = tuple(range(1, length + 1))
        padding = (0,) * (len(rows[0]) - masks - length)
        for sign in (1, -1):
            data = tuple(sign * a % 31 for a in message)
            observations = Counter()
            for tape in product(range(31), repeat=masks):
                coefficients = tape + data + padding
                pair = tuple(sum(a*b for a, b in zip(row, coefficients)) % 31 for row in points)
                if tape == (0, 0, 0):
                    require(pair == tuple(sign * v % 31 for v in unmasked_pairs[length]),
                            f"nonaligned message placement for length {length}")
                observations[pair] += 1
            require(len(observations) == 31**2 and set(observations.values()) == {31},
                    f"three-mask prefix distribution for message length {length}")
    return {"prime": 31, "mask_width": masks, "opened_points_xy": [[row[2], row[1]] for row in points],
            "message_lengths": lengths, "messages_per_length": 2, "mask_tapes_per_message": 31**3,
            "distinct_observations_per_message": 31**2, "tapes_per_observation": 31}


def run():
    rows = circle_rows()
    # Four message coefficients, rounded up to a multiple of the next power of
    # two >= width. On Q16 this selects basis slot 4 or 8, depending on width.
    aligned = [subset_counts(rows, 4 if width <= 4 else 8, width) for width in range(2, 8)]
    # The D4 check uses the same points with two different coefficient layouts.
    prefix = {width: subset_counts(rows, 0, width) for width in (1, 3, 5, 7)}
    # Any smaller subset of distinct rows extends to a tested full-rank square submatrix.
    require(sum(s["tested_subsets"] for s in prefix.values()) == 16_384, "prefix subset count")
    low_high = [prefix[3], prefix[5], *(subset_counts(rows, 8, width) for width in (3, 5))]
    require(sum(s["tested_subsets"] for s in aligned) == 26_316, "Q16 subset count")
    require(sum(s["tested_subsets"] for s in low_high) == 9_856, "D4 layout/subset count")
    return {"q49_fixed_residuals": [pole_counts(p) for p in (5, 7, 11)],
            "circle_q16_f31": {"aligned_message_tail": aligned, "low_and_high_odd": low_high,
                               "odd_prefix_subsets": list(prefix.values()),
                               "prefix_opening_distribution": prefix_openings(rows)}}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
