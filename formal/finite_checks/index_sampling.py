"""Numerics for the uniform-seed lemma in formal/index-sampling.md."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import comb
import json


def toy_chain():
    """Enumerate both random maps. The seed distribution given the maps can be biased."""
    states = range(4)
    tables = list(product(states, repeat=4))
    allowed = {0, 2}
    counts = Counter()
    for last in tables:
        # Only the second table determines which first outputs survive.
        b = sum(last[y] in allowed for y in allowed)
        counts[b] += 1
        histogram = Counter(sum(first[y] in allowed and last[first[y]] in allowed
                                for y in states) for first in tables)
        for x in range(5):
            assert histogram[x] == comb(4, x) * b**x * (4 - b)**(4 - x)
    assert counts == {0: 64, 1: 128, 2: 64}
    # Repeating the identity map gives 1/2, despite 1/4 for independent draws.
    assert sum(y in allowed and states[y] in allowed for y in states) == 2
    return len(tables)**2


def run():
    states = 1 << 512
    k, s = 1 << 33, 1 << 21
    factor = Fraction(k + 2, k)
    assert factor == 1 + Fraction(1, 1 << 32)
    per_tile = Fraction(0)
    levels = []
    for log_n, log_c, q in ((19, 18, 1500), (16, 14, 1000), (12, 10, 1000), (8, 6, 1000)):
        n, width = 1 << log_n, 1 << log_c
        radius = (n - width - 1) // 3
        assert n - radius - 1 >= width + radius
        a = Fraction(n - radius - 1, n)
        # The seed contributes no draws. The last block contributes four or eight.
        d = [0] + [min(8, q - j) for j in range(0, q, 8)]
        blocks = len(d) - 1
        assert blocks <= 188 and sum(d) == q
        sizes = [states * a**digits for digits in d]
        assert all(x.denominator == 1 for x in sizes)
        envelope = sizes[-1]
        integer_cutoff = int(envelope) + 1
        for live in reversed(sizes[:-1]):
            mean = live * envelope / states
            envelope = mean * factor
            threshold = int(envelope) + 1
            assert k * s * (k + 2) <= 1 << 96 <= threshold
            assert mean * (k + 2) <= threshold * k
            # Integer recurrence checked independently by IndexSampling.public_counts.
            numerator = int(live) * (integer_cutoff - 1) * (k + 2)
            integer_cutoff = max(k * s * (k + 2), numerator // (states * k) + 1)
            assert numerator <= states * integer_cutoff * k and integer_cutoff <= threshold
        bound = envelope / states
        assert bound == a**q * factor**blocks
        assert integer_cutoff <= states >> (394 if q == 1500 else 415)
        per_tile += bound
        levels.append(dict(domain=n, strict_radius=radius, draws=q, blocks=blocks,
                           miss_bits_floor=(bound.denominator // bound.numerator).bit_length() - 1))

    # 64 counter bits, eight level bits, four labels, four schedules,
    # and up to 188 choices each for a chain length and a step within it.
    assert 2**64 * 256 * 4 * 4 * 188**2 <= 2**96
    miss_failure_bits = s - (1 << 19) - 96
    point_failure_bits = 1024 - 512 - 96
    assert min(miss_failure_bits, point_failure_bits) == 416
    preimages = 1024 * 189**2
    assert preimages == 36_578_304 < 1 << 26
    session = 336 * per_tile
    assert Fraction(1, 1 << 387) < session < Fraction(1, 1 << 386)
    return dict(scope="Independent uniform seed after fixing the random index tables. No QROM lift.",
                levels=levels, union_over_336_tiles_bits_floor=386,
                individual_table_family_exception_bits=[miss_failure_bits, point_failure_bits],
                joint_table_exception_bits=415, endpoint_preimages_at_most=preimages,
                toy_map_pairs=toy_chain())


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
