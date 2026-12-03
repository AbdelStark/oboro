"""Finite MF-2 projection from docs/spec/02-field-pcs-and-zk-core.md §6.3.

Two digit witnesses have the same two public contractions with W=(1,2).
Fix r=2, digit combiner beta=3 and sumcheck mask combiner alpha=2 in F5.
One uniform tape consists of two PSC message pads, three unrestricted quadratic
mask coefficients, and three independent tail pads for each of the two digits.
The opened column is fixed separately in each of four checks.

The joint observation contains both masked endpoints, the quadratic mask's
Boolean sum, the three masked product coefficients, the endpoint reconciliation
scalar, both two-coordinate u1 folds, and one encoded cell per participating
row. These calculations compare two exact distributions for that projection.
They omit commitments, salts, Fiat–Shamir, additional columns, other layers
and epochs. The executable single-matrix fixture has a homogeneous Stele-U,
a separate OOD row and a challenge for its PSC fold; this toy is distinct.
"""

import json
from collections import Counter
from itertools import product
from math import prod


P = 5
FIELD = range(P)
R, BETA, ALPHA = 2, 3, 2
WEIGHT = (1, 2)
WITNESSES = (((1, 0), (2, 0)), ((4, 1), (0, 1)))


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def interpolate(row, x):
    return ((1 - x) * row[0] + x * row[1]) % P


def evaluate(poly, x):
    a, b, c = poly
    return (a + x * (b + x * c)) % P


def algebra_view(witness, endpoints):
    """Histogram conditional on the two displayed masked endpoints."""
    # Multiply the linear interpolants W(X) and d0(X) + beta*d1(X).
    v0, v1 = (a + BETA * b for a, b in zip(*witness))
    w0, w1 = WEIGHT
    data = (v0 * w0, (v1 - v0) * w0 + (w1 - w0) * v0, (v1 - v0) * (w1 - w0))
    sums = [sum(w * d for w, d in zip(WEIGHT, digit)) % P for digit in witness]
    require(sums == [1, 2], "different public contractions")
    pads = [m - interpolate(digit, R) for m, digit in zip(endpoints, witness)]
    masked_claim = (endpoints[0] + BETA * endpoints[1]) * interpolate(WEIGHT, R)
    observed = Counter()
    for mask in product(FIELD, repeat=3):
        mask_sum = (evaluate(mask, 0) + evaluate(mask, 1)) % P
        shown = tuple((d + ALPHA * u) % P for d, u in zip(data, mask))
        reconcile = (ALPHA * evaluate(mask, R)
                     - (pads[0] + BETA * pads[1]) * interpolate(WEIGHT, R)) % P
        require((evaluate(shown, 0) + evaluate(shown, 1)) % P
                == (sums[0] + BETA * sums[1] + ALPHA * mask_sum) % P, "Boolean sum")
        require(evaluate(shown, R) == (masked_claim + reconcile) % P, "endpoint identity")
        observed[mask_sum, shown, reconcile] += 1
    return observed


def column_view(digit, endpoint, t):
    """Observed fold and three evaluated rows, conditional on one endpoint."""
    pad = (endpoint - interpolate(digit, R)) % P
    observed = Counter()
    for a, b, c in product(FIELD, repeat=3):
        tail = (interpolate((a, b), R) + c) % P
        cells = ((digit[0] + t * a) % P, (digit[1] + t * b) % P, (pad + t * c) % P)
        require((interpolate(cells[:2], R) + cells[2]) % P == (endpoint + t * tail) % P,
                "fold and evaluation disagree")
        observed[(endpoint, tail), cells] += 1
    return observed


def run():
    pairs = list(product(FIELD, repeat=2))
    algebra = [{m: algebra_view(witness, m) for m in pairs} for witness in WITNESSES]
    # A data-only fold displays the unpadded message coordinate for each digit.
    # For these two witnesses the point masses differ. This one-coordinate
    # marginal already gives TV=1 in any extended view that contains it.
    unmasked = [tuple(interpolate(digit, R) for digit in witness) for witness in WITNESSES]
    require(unmasked[0] != unmasked[1], "data-only contrast must distinguish the fixtures")
    columns = []
    checks = 0
    # In this toy [4,2] MDS code, t=x+2y on (1,0),(0,1),(-1,0),(0,-1).
    for q, t in enumerate((1, 2, 4, 3)):
        openings = [{(g, m): column_view(digit, m, t) for g, digit in enumerate(witness)
                     for m in FIELD} for witness in WITNESSES]
        checks += sum(sum(hist.values()) for side in openings for hist in side.values())
        mass = support = 0
        for m0, m1 in pairs:
            # Conditioning on m fixes each independently uniform PSC pad uniquely.
            # The remaining three factors depend on disjoint three-word tapes.
            # The displayed endpoints distinguish these 25 conditional slices.
            sides = [(algebra[i][m0, m1], openings[i][0, m0], openings[i][1, m1])
                     for i in range(2)]
            require(sides[0] == sides[1], "conditional joint factor differs by witness")
            mass += prod(sum(hist.values()) for hist in sides[0])
            support += prod(len(hist) for hist in sides[0])
        require(mass == support == P ** 11, "joint support or tape mass")
        columns.append({"column": q, "evaluation_point": t, "tapes_per_witness": mass,
                        "distinct_views_per_witness": support, "tv": 0,
                        "data_only_message_tv": 1})
    require(checks == 10_000, "number of independent column consistency checks")
    return {"prime": P, "public_digit_contractions": [1, 2], "fixed_columns": columns,
            "column_consistency_checks": checks}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True, indent=2))
