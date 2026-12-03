"""Exact World B arithmetic (spec 03 §1.2/§2.1) and finite Stele-U masks (RFC-0004 §1).

The budget check takes the lifting inequality and the per-configuration numerator
totals as inputs. Deriving these totals from an authenticated per-round schedule
and composing a 16-M31 trace-distance bound with PCS remain outstanding in #11.
"""

import json
from collections import Counter
from fractions import Fraction
from itertools import product


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def world_b():
    cardinality = (2**31 - 1)**12
    queries, sessions, lift = 2**100, 2**20, 8
    multiplier = lift * sessions * (2 * queries + 1)**2
    target, pcs = Fraction(1, 2**128), Fraction(1, 2**360)

    def error(numerator):
        return multiplier * (Fraction(numerator, cardinality) + pcs)

    maximum = (cardinality * (target / multiplier - pcs)) // 1
    require(maximum == 520_191 and error(maximum) <= target < error(maximum + 1),
            "World B integer boundary")
    other = 107_048
    require(maximum - other == 413_143, "remaining lookup budget")

    # Each numerator is an input to the published accounting formula. In
    # particular the two net totals are taken as printed, independently of
    # the prose about eliminated rounds accompanying them.
    configurations = {
        "8b_base_c1": 191_014, "8b_base_c2": 264_742, "8b_segmented": 422_436,
        "8b_vocab_shared": 346_662, "8b_vocab_two_instances": 428_581,
        "8b_joint_shared_gross": 347_463, "8b_joint_shared_net": 319_833,
        "8b_joint_two_instances_gross": 429_382, "8b_joint_two_instances_net": 409_679,
        "8b_bsync_shared": 354_339, "8b_bsync_two_instances": 436_258,
        "maverick": 468_910, "8b_independent_request_challenges": 22_186_368,
    }
    ledger = {}
    for label, numerator in configurations.items():
        bound = error(numerator)
        # floor(100 * -log2(bound)), using only integer products and shifts.
        ratio = (bound.denominator**100) // (bound.numerator**100)
        centibits = ratio.bit_length() - 1
        admitted = bound <= target
        require(admitted == (label != "8b_independent_request_challenges"),
                f"World B ledger decision: {label}")
        ledger[label] = {"numerator": numerator, "remaining": maximum - numerator,
                         "security_centibits_floor": centibits, "within_128_bit_budget": admitted}

    return {"field_prime": 2**31 - 1, "extension_degree": 12, "query_log2": 100,
            "session_log2": 20, "lift_factor": lift, "pcs_error_log2": -360,
            "required_bits": 128, "maximum_numerator": maximum,
            "non_lookup_numerator": other, "remaining_lookup_budget": maximum - other,
            "published_numerators": ledger}


def stele_u(p):
    """Count complete mixed-round transcripts in point-value representation.

    Plain has coefficient width 3, Equality width 2 and AtZero width 2.
    The last two companions are 1, giving U = aX + bX² + cY + d + eZ.
    Every equality parameter and every pair of prefix challenges is tested.
    No PCS commitments, OOD openings or protocol-wide ZK simulation are included.
    """
    field = range(p)
    inverse_two = pow(2, -1, p)  # Only for interpolation at 0,1,2 in F3 and F5.
    tapes = list(product(field, repeat=5))
    for z, x, y in product(field, repeat=3):
        transcripts = set()
        claims = Counter()
        for a, b, c, d, e in tapes:
            def polynomial(i, j, k):
                return (a*i + b*i*i + c*j + d + e*k) % p

            # Evaluate the suffix functionals on Boolean corners. Keep every
            # round message, including the coordinates fixed by consistency.
            f0, f1, f2 = (((1-z)*polynomial(i, 0, 0) + z*polynomial(i, 1, 0)) % p
                          for i in range(3))
            g0, g1 = polynomial(x, 0, 0), polynomial(x, 1, 0)
            h0, h1 = polynomial(x, y, 0), polynomial(x, y, 1)
            claim = (f0 + f1) % p
            # Newton interpolation of the quadratic from its three values.
            fx = f0 + x*(f1-f0) + x*(x-1)*inverse_two*(f2-2*f1+f0)
            require((fx - (1-z)*g0 - z*g1) % p == 0, "equality-round handoff")
            require((g0 + y*(g1-g0) - h0) % p == 0, "at-zero-round handoff")
            transcripts.add((f0, f1, f2, g0, g1, h0, h1))
            claims[claim] += 1

        # Given arbitrary f0,f1,f2 and the slopes of g,h, the two handoffs
        # uniquely fix g0 and h0. Thus there are precisely p^5 admissible
        # transcripts and p^4 for each claim f0+f1. Counting full tuples also
        # checks that distinct random tapes give distinct transcripts.
        require(len(transcripts) == p**5, f"Stele-U bijection over F{p}")
        require(all(claims[t] == p**4 for t in field), f"public claim fibers over F{p}")
    return {"field_prime": p, "coefficient_widths": [3, 2, 2],
            "challenge_triples_checked": p**3, "tapes_per_triple": len(tapes),
            "distinct_transcripts_per_triple": len(transcripts),
            "transcripts_per_public_claim": claims[0]}


def run():
    return {"world_b": world_b(), "stele_u": [stele_u(p) for p in (3, 5)]}


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
