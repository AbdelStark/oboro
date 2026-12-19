"""Exact F7 degree-two agreement enumeration for the length-five repetition code."""
from fractions import Fraction
from itertools import combinations, product


def good_slopes(raw, radius):
    return sum(
        max(values.count(v) for v in set(values)) >= len(raw) - radius
        for g in range(1, 7)
        for values in [[(a + g * b + g * g * c) % 7 for a, b, c in raw]]
    )


def interpolation_weights(slopes, point):
    weights = []
    for i, g in enumerate(slopes):
        num, den = 1, 1
        for j, h in enumerate(slopes):
            if j != i:
                num = num * (point - h) % 7
                den = den * (g - h) % 7
        weights.append(num * pow(den, -1, 7) % 7)
    return weights


def exhaust(length):
    # Every input with at least three good slopes has a unique nearby
    # constant at each of those slopes. Subtract their degree-two interpolation.
    # This preserves all agreements. At each of the three slopes the five-column
    # vector then has weight <=1. All such vectors are enumerated explicitly.
    small = [(0,) * length]
    small += [tuple(v if i == q else 0 for i in range(length))
              for q in range(length) for v in range(1, 7)]
    max_good, tested = 2, 0
    for slopes in combinations(range(1, 7), 3):
        others = [g for g in range(1, 7) if g not in slopes]
        interpolation = [interpolation_weights(slopes, g) for g in others]
        # Tabulate each possible symbol's values at the three remaining slopes.
        table = {x: tuple(sum(a*b for a, b in zip(x, l)) % 7 for l in interpolation)
                 for x in product(range(7), repeat=3)}
        for tup in product(small, repeat=3):
            cols = list(zip(*tup))
            tested += 1
            if max(cols.count(v) for v in set(cols)) >= length - 1:
                continue  # Some original coefficient tuple is jointly within one.
            extra = zip(*(table[col] for col in cols))
            good = 3 + sum(max(row.count(v) for v in set(row)) >= length - 1 for row in extra)
            max_good = max(max_good, good)
    return max_good, tested


def policy_cutoff(n, c, d, ext):
    e = (n - c - 1) // (d + 2)
    algebraic = Fraction(d * (e + 1), (2**31 - 1)**ext - 1)
    target = Fraction(1, 2**360)
    if algebraic >= target:
        return None
    ratio = Fraction(n - e - 1, n)
    lo, hi = 0, 1
    while algebraic + ratio**hi > target:
        lo, hi = hi, 2 * hi
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if algebraic + ratio**mid <= target:
            hi = mid
        else:
            lo = mid
    assert algebraic + ratio**(hi - 1) > target >= algebraic + ratio**hi
    return hi


if __name__ == "__main__":
    for ext in (12, 16):
        for n, c, d in ((4096, 2048, 2), (16384, 4096, 8)):
            q = policy_cutoff(n, c, d, ext)
            print(f"N={n} C={c} d={d} ext={ext} first q for 360 bits={q}", flush=True)

    # Nonzero columns (g-1)(g-2), (g-3)(g-4) attain four good slopes.
    witness = [(0, 0, 0)] * 3 + [(2, 4, 1), (5, 0, 1)]
    assert good_slopes(witness, 1) == 4
    for n in (5, 4):
        maximum, cases = exhaust(n)
        print(f"F7 degree=2 repetition length={n} radius=1 normalized cases={cases} max_good={maximum}")
        if n == 5:
            assert maximum == 4
        else:
            assert maximum == 4  # No larger count in this particular finite code.
    # At equality (d+2)e=D the interpolation conclusion itself can fail.
    # Each of the three base-slope words is nearest the zero repetition word.
    # At slope 4 the interpolated word is zero but the nearest word is one.
    w = interpolation_weights([1, 2, 3], 4)
    vals = [[pow(w[i], -1, 7) if i == j else 0 for j in range(4)] for i in range(3)]
    assert [sum(w[i] * vals[i][j] for i in range(3)) % 7 for j in range(4)] == [1, 1, 1, 0]
