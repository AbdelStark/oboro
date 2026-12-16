"""Finite Circle codes and exact sampling thresholds for spec 02 §§1.2 and 3.2."""
from collections import Counter
from fractions import Fraction
from itertools import product
import json


def circle_code(p, generator, length, width):
    """Enumerate the coefficient code up to nonzero scalar multiples."""
    x, y = generator
    # The odd powers of the element of order 2N form the evaluation coset.
    xx, yy = (x*x - y*y) % p, (2*x*y) % p
    points = []
    for _ in range(length):
        points.append((x, y))
        x, y = (x*xx - y*yy) % p, (x*yy + y*xx) % p
    assert (x, y) == generator and len(set(points)) == length
    rows = []
    for x, y in points:
        assert (x*x + y*y) % p == 1
        t = y * pow(1 + x, -1, p) % p
        assert ((1 - t*t) * pow(1 + t*t, -1, p) % p,
                2*t * pow(1 + t*t, -1, p) % p) == (x, y)
        # Basis for C=2 and C=4 in low-bit order.
        rows.append((1, y, x, x*y % p)[:width])
    weights = Counter()
    for pivot in range(width):
        for suffix in product(range(p), repeat=width-pivot-1):
            weights[sum((row[pivot] + sum(a*b for a, b in zip(row[pivot+1:], suffix))) % p != 0
                        for row in rows)] += 1
    assert sum(weights.values()) * (p - 1) == p**width - 1
    assert min(weights) == length - width
    return {"field": p, "length": length, "width": width, "distance": min(weights),
            "minimum_weight_words": weights[min(weights)] * (p - 1)}


def minimum_queries(passing, total, bits):
    """Least q with (passing/total)^q <= 2^-bits, using integer arithmetic."""
    def sufficient(q):
        return pow(passing, q) << bits <= pow(total, q)
    high = 1
    while not sufficient(high):
        high *= 2
    low = high // 2
    while high - low > 1:
        middle = (high + low) // 2
        if sufficient(middle):
            high = middle
        else:
            low = middle
    assert sufficient(high) and not sufficient(high - 1)
    return high


def public_index_blocks():
    """Check two limits of treating each public index block as a round."""
    length, width, draws = 1 << 19, 1 << 18, 1500
    radius = (length - width - 1) // 3
    # Compare with an explicit mismatch set {0, ..., radius} in the sampling game.
    avoid = Fraction(length - radius - 1, length)
    full, tail = divmod(draws, 8)
    assert (radius, full, tail) == (87381, 187, 4)
    assert Fraction(1, 2**395) < avoid**draws < Fraction(1, 2**394)
    assert Fraction(23, 100) < avoid**8 < Fraction(24, 100) < avoid**tail
    # Four decoded blocks already exceed the preceding chain's entire range.
    histories = length**(4 * 8)
    assert histories == 2**608 > 2**512
    return {"draws": draws, "full_blocks": full, "tail_indices": tail,
            "avoid_numerator": length - radius - 1, "domain": length,
            "four_block_history_bits": histories.bit_length() - 1, "chain_bits": 512}


def run():
    codes = [circle_code(7, (5, 5), 4, 2),
             circle_code(31, (21, 26), 16, 2),
             circle_code(31, (21, 26), 16, 4)]
    schedules = []
    for width, length, expected in (
        (3 << 21, 1 << 23, (2868, 1369, 1398102)),
        (1 << 18, 1 << 19, (1369, 616, 174764)),
        (1 << 18, 1 << 20, (868, 360, 524288)),
    ):
        distance = length - width
        radius = (distance - 1) // 3
        far = minimum_queries(length - radius - 1, length, 360)
        near = minimum_queries(width + radius, length, 360)
        numerator = 2 * (radius + 1)
        assert (far, near, numerator) == expected
        assert numerator << 360 > ((1 << 31) - 1)**12
        schedules.append({"width": width, "length": length, "radius": radius,
                          "far_queries": far, "conditional_near_queries": near,
                          "one_row_variable_proximity_numerator": numerator})
    # The separate 328-bit rate-1/2 comparison quotes a rate-1/4 far recursion.
    far = minimum_queries((1 << 23) - (((1 << 22) - 1) // 3) - 1, 1 << 23, 328)
    near = minimum_queries((1 << 22) + (((1 << 22) - 1) // 3), 1 << 23, 328)
    recursive_far = minimum_queries(3, 4, 328)
    assert (far, near, recursive_far) == (1247, 561, 791)
    return {"small_codes": codes, "level_zero_sampling": schedules,
            "public_level_zero_blocks": public_index_blocks(),
            "rate_half_328_bit_comparison": {"far": far, "near": near,
                                            "rate_quarter_far": recursive_far}}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
