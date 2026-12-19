"""Exact adaptive two-row field observations conditional on five public mixtures in F5.

Each original polynomial has three independent prefix coefficients and one secret cubic coefficient.
The two secret coefficients sum to fixed leakage. The observer sees one correction, chooses a nonzero
slope, receives both full mixed polynomials and adaptively opens original and OOD cells at the same
columns. The field-only experiment omits commitments, salts and Fiat–Shamir. These monomial rows
exercise the rank argument independently of the Circle implementation.
"""

from collections import Counter
from itertools import product
import json

P = 5
FIELD = range(P)
POINTS = (0, 1, 2, 3)
PREFIXES = list(product(FIELD, repeat=3))


def value(row, t):
    a, b, c, d = row
    return (a + t * (b + t * (c + t * d))) % P


def query_path(cells, start, stop_early):
    """The next absolute position, stopping and repeated reads depend on actual observations."""
    view = []
    remaining = list(POINTS)
    q = start
    while len(remaining) > 1:
        read = cells[q]
        view.append((q, *read))
        remaining.remove(q)
        if stop_early and read[0] == 0:
            break
        if read[1] == 0:
            view.append((q, *read))
        q = remaining[(read[0] + read[3]) % len(remaining)]
    return tuple(view)


def conditional_histogram(secret, correction, stop_early):
    # Fix one complete public pre-view for this correction. The two cubic coefficients obey
    # L(Z) = L(A) + g * correction, with L(A)=1. Every pair of original prefixes has one
    # matching pair of OOD polynomials B=(Z-A)/g and therefore equal conditional mass.
    g = 1 + correction % (P - 1)
    inv = pow(g, -1, P)
    fixed = ((1, correction, 2, 3), (2, 1, 4, (1 + g * correction - 3) % P))
    start = (correction + value(fixed[0], 1)) % len(POINTS)
    tables = []
    for message, mixed in zip((secret, (1 - secret) % P), fixed):
        encoded = []
        for prefix in PREFIXES:
            a = (*prefix, message)
            b = tuple((z - x) * inv % P for z, x in zip(mixed, a))
            encoded.append(tuple((value(a, q), value(b, q)) for q in POINTS))
        tables.append(encoded)
    observed = Counter()
    extracted = set()
    for left, right in product(*tables):
        cells = tuple((*x, *y) for x, y in zip(left, right))
        observed[query_path(cells, start, stop_early)] += 1
        # All four distinct positions determine the cubic coefficient: the third difference
        # is six times that coefficient, and six is one in F5. Every prefix cancels.
        extracted.add((left[3][0] - 3 * left[2][0] + 3 * left[1][0] - left[0][0]) % P)
    assert sum(observed.values()) == P ** 6 and extracted == {secret}
    return observed


def run():
    sources = (0, 2)
    rows = []
    for correction in FIELD:
        # A prior disclosure of the first OOD cubic coefficient identifies the original
        # cubic from the fixed mixed coefficient 3, even with full original prefix rank.
        slope = 1 + correction % (P - 1)
        prior_ood = [(3 - secret) * pow(slope, -1, P) % P for secret in sources]
        assert prior_ood[0] != prior_ood[1]
        assert [(3 - slope * b) % P for b in prior_ood] == list(sources)
        modes = []
        for stops in (False, True):
            first, second = (conditional_histogram(secret, correction, stops) for secret in sources)
            assert first == second
            assert len(first) == (10_105 if stops else P**6)
            budgets = sorted({len({row[0] for row in view}) for view in first})
            assert budgets == ([1, 2, 3] if stops else [3])
            assert any(len({row[0] for row in view}) < len(view) for view in first)
            modes.append({'stopping_by_first_cell': stops, 'distinct_view_count': len(first),
                          'distinct_columns_observed': budgets})
        rows.append({'ood_correction': correction, 'slope': 1 + correction % (P - 1), 'modes': modes})
    return {'field': P, 'prefix_width': 3, 'source_cubic_coefficients': list(sources),
            'conditional_tapes_per_source_and_mode': P**6, 'conditional_views': rows,
            'conditional_tv_up_to_three_columns': 0, 'four_column_tv': 1,
            'tv_with_prior_ood_logical_coefficient': 1}


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True, indent=2))
