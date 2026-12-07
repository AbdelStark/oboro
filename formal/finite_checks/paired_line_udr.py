"""Exhaustive paired affine-line UDR checks, independent of the Rust verifier."""

from collections import Counter
from fractions import Fraction
from itertools import product
from math import log2
import json


def near_matches(word, code, radius):
    """Bit mask of coordinates matching the unique nearby codeword, if any."""
    found = 0
    for candidate in code:
        mask = sum((x == y) << i for i, (x, y) in enumerate(zip(word, candidate)))
        if bin(mask).count("1") >= len(word) - radius:
            assert found == 0
            found = mask
    return found


def exhaustive(p, length, dimension):
    """Enumerate both roots, grouping exactly identical observed agreement masks."""
    code = [tuple((a + b*x) % p for x in range(length))
            for a in range(p) for b in (range(p) if dimension == 2 else [0])]
    distance = min(sum(x != 0 for x in word) for word in code if any(word))
    radius = (distance - 1) // 3
    # Subtract from each original word its unique codeword matching the first
    # k values. Translation preserves all relevant masks, at every slope.
    normalized = [(0,) * dimension + t for t in product(range(p), repeat=length-dimension)]
    masks = {word: near_matches(word, code, radius) for word in normalized}
    minimum = length - radius
    signatures = Counter()
    for a, b in product(normalized, repeat=2):
        affine = [tuple((u + g*v) % p for u, v in zip(a, b)) for g in range(1, p)]
        signatures[(masks[a] & masks[b], *(masks[w] for w in affine))] += 1
    max_good = 0
    far = 0
    worst_count = 0
    for (left, multiplicity), (right, other) in product(signatures.items(), repeat=2):
        # C x C uses a common set of column indices. At a given slope the
        # nearest scalar words are unique, so intersection is exactly the
        # complete vector-symbol agreement set when this set is large enough.
        joint_area, *areas = (a & b for a, b in zip(left, right))
        if bin(joint_area).count("1") >= minimum:
            continue
        good = sum(bin(x).count("1") >= minimum for x in areas)
        assert good <= radius + 1
        count = multiplicity * other
        far += count
        if good > max_good:
            max_good, worst_count = good, 0
        if good == max_good:
            worst_count += count
    tested = len(normalized)**4
    assert sum(signatures.values())**2 == tested
    assert far > 0 and worst_count > 0 and max_good == radius + 1
    return {"field": p, "length": length, "dimension": dimension,
            "distance_in_paired_columns": distance, "radius": radius,
            "normalized_paired_inputs": tested, "far_paired_inputs": far,
            "scalar_signatures": len(signatures), "worst_close_nonzero_slopes": max_good,
            "far_inputs_attaining_worst": worst_count}


def boundary_failures():
    # The length-three repetition code has distance 3. At e = D/3, these
    # three distinct source pairs are jointly far, but three slopes are near.
    a, b = [0, 1, 3], [0, 1, 2]
    values = lambda g: [(x + g*y) % 5 for x, y in zip(a, b)]
    assert len(set(zip(a, b))) == 3
    slopes = [g for g in range(1, 5) if max(Counter(values(g)).values()) >= 2]
    assert slopes == [1, 3, 4]
    # If raw roots follow gamma, choose a = -gamma*b: the mixed word is
    # exactly zero for any gamma although b is far from the repetition code.
    b = [0, 1, 2, 3]
    for g in range(1, 5):
        a = [-g*y % 5 for y in b]
        assert len(set(zip(a, b))) == 4 and values(g) == [0] * 4
    # An uncommitted response can choose a fresh affine polynomial after the
    # index is known, agreeing with the raw zero word at exactly that index.
    for j in range(5):
        proposed = [(x-j) % 5 for x in range(5)]
        assert proposed[j] == 0 and proposed.count(0) == 1
    return {"at_D_over_3_close_nonzero_slopes": slopes, "adaptive_raw_rows_accept": True,
            "adaptive_mixed_word_accepts_all_single_queries": True}


def circle_case():
    c, n, q = 2048, 8192, 900
    p = (1 << 31) - 1
    size = p**12
    radius = (n - c - 1) // 3
    # Independently construct a tight real-domain word. The last of the c
    # tensor coefficients evaluates to Im(z^(c/2))/(c/2); subtract its value
    # at the first coset element. Pair this word with the zero word.
    def multiply(left, right):
        x, y = left
        u, v = right
        return (x*u - y*v) % p, (x*v + y*u) % p

    def power(base, exponent):
        result = (1, 0)
        while exponent:
            if exponent & 1:
                result = multiply(result, base)
            base = multiply(base, base)
            exponent >>= 1
        return result

    start = power((1717986917, 1288490189), (1 << 31) // (2*n))
    step = multiply(start, start)
    points = []
    z = start
    for _ in range(n):
        points.append(z)
        z = multiply(z, step)
    assert z == start and len(set(points)) == n
    # Compute the actual last basis product (y*x*Re(z²)*...); compare it to
    # the independent power-map expression at every one of the 8192 columns.
    def last_basis(point):
        z = point
        product = point[1]
        for _ in range(c.bit_length() - 2):
            product = product * z[0] % p
            z = multiply(z, z)
        return product

    values = [last_basis(point) for point in points]
    assert all(v*(c//2) % p == power(z, c//2)[1] for v, z in zip(values, points))
    actual_weight = sum(v != values[0] for v in values)
    assert actual_weight == n - c

    def error(draws):
        far = Fraction(radius + 1, size-1) + Fraction(n-radius-1, n)**draws
        near = Fraction(1, size-1) + Fraction(c+radius, n)**draws
        return max(far, near)

    target = Fraction(1, 1 << 360)
    assert error(q) < target
    low, high = 0, q
    while high - low > 1:
        mid = (low + high) // 2
        if error(mid) <= target:
            high = mid
        else:
            low = mid
    assert error(high) <= target < error(high-1)
    return {"coefficient_width": c, "columns": n, "attained_paired_distance": actual_weight,
            "radius": radius, "field_degree": 12, "query_draws": q,
            "minimum_queries_at_360_bits": high, "conditional_interactive_bits": -log2(float(error(q)))}


def run():
    return {"codes": [exhaustive(5, 4, 1), exhaustive(5, 5, 2)],
            "negative_controls": boundary_failures(), "one_data_row_circle": circle_case()}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("finite checks require Python assertions")
    print(json.dumps(run(), sort_keys=True, indent=2))
