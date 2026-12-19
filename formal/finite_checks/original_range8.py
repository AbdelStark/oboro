"""Finite controls for masked range polynomials, with exact production error accounting."""
from fractions import Fraction
from math import log2


def mul(a, b, p):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = (out[i + j] + x*y) % p
    return out


def evaluate(a, x, p):
    y = 0
    for v in reversed(a):
        y = (y*x + v) % p
    return y


def membership(row, alphabet, p):
    out = [1]
    for v in alphabet:
        out = mul(out, [(row[0] - v) % p, *row[1:]], p)
    return out


def moment(rows, alpha, alphabet, p):
    acc = [0] * (len(alphabet) * (len(rows[0]) - 1) + 1)
    for row in reversed(rows):
        acc = [(a*alpha + b) % p for a, b in zip(acc, membership(row, alphabet, p))]
    return acc


def exhaustive():
    # Two alphabet members, one original data and one fresh range PSC, one logical
    # cell and complete two-coefficient mask rows. The constant of each is zero.
    p, alphabet, cases = 7, (0, 1), 0
    for t in range(1, p):
        for g in range(1, p):
            for value in alphabet:
                for online in range(p):
                    changed = 1 - value
                    pad = (online + (value-changed)*pow(t, -1, p)) % p
                    a = membership([value, online], alphabet, p)
                    b = membership([changed, pad], alphabet, p)
                    delta = [(new-old) % p for new, old in zip(b, a)]
                    assert delta[0] == evaluate(delta, t, p) == 0
                    for mask in ([0, i, j] for i in range(p) for j in range(p)):
                        # R=0 suffices by additive translation symmetry.
                        altered_mask = [(x-d) % p for x, d in zip(mask, delta)]
                        altered_ood = [d*pow(g, -1, p) % p for d in delta]
                        assert [(x+y) % p for x, y in zip(a, mask)] == [
                            (x+y) % p for x, y in zip(b, altered_mask)]
                        assert [(x+g*y) % p for x, y in zip(altered_mask, altered_ood)] == mask
                        assert evaluate(altered_ood, t, p) == 0
                        cases += 1
    # For any false cell and any first message with zero constant, the false
    # equation in the original slope has at most two roots (set B=0 by translation).
    false_cases, max_pass = 0, 0
    for value in range(2, p):
        for pad in range(p):
            true = membership([value, pad], alphabet, p)
            for x in range(p):
                for y in range(p):
                    residual = [true[0], (true[1]-x) % p, (true[2]-y) % p]
                    hits = sum(evaluate(residual, s, p) == 0 for s in range(1, p))
                    assert hits <= 2
                    max_pass = max(max_pass, hits)
                    false_cases += 1
    # Removing either barrier admits a false record for every nonzero coin.
    for s in range(1, p):
        true = membership([3, 5], alphabet, p)
        late = [0, evaluate(true, s, p) * pow(s, -1, p) % p]
        assert evaluate(late, s, p) == evaluate(true, s, p)
    for g in range(1, p):
        # A false B(s)=1 can be hidden by choosing the supplied R(s) after gamma.
        bad_r = -pow(g, -1, p) % p
        assert (1 + g*bad_r) % p == 0
    # Without the precommitted range mask, an issuer knowing s can choose a
    # fresh M=-W/s and claim G=0 with B=R=0 at every slope.
    for s in range(1, p):
        false_weight = 3
        late_mask = -false_weight * pow(s, -1, p) % p
        assert membership([evaluate([false_weight, late_mask], s, p)], alphabet, p) == [0]
    print(f"F7 fixed-coin translations={cases}, invalid coefficient records={false_cases}, max good slopes={max_pass}")


def signed_profile():
    p, alphabet = 2**31 - 1, tuple(range(-128, 128))
    assert len(set(v % p for v in alphabet)) == 256
    for w in range(-130, 131):
        assert (membership([w], alphabet, p)[0] == 0) == (-128 <= w <= 127)
    # Test the full degree-256 masked signed polynomial in the actual prime field.
    rows = [[-128, 18], [0, 23], [31, 4], [127, 22]]
    t = moment(rows, 71, alphabet, p)
    assert len(t) == 257 and t[0] == 0
    for s in (1, 23, 57, 98):
        explicit = sum(pow(71, k, p)*membership([evaluate(row, s, p)], alphabet, p)[0]
                       for k, row in enumerate(rows)) % p
        assert explicit == evaluate(t, s, p)
    rows[2][0] = 333
    assert moment(rows, 71, alphabet, p)[0] != 0
    # Equal aggregation without a challenge can cancel two invalid cells
    # at alpha=-1. Source roots must already bind these cells.
    assert moment([[128, 31], [-129, 25]], p-1, alphabet, p)[0] == 0
    assert moment([[128, 31], [-129, 25]], 2, alphabet, p)[0] != 0
    # Exact rational bounds for original (W,C1,C0), pair (W,M), pair (B,R),
    # logical compression, degree-256 identity and post-R(s) nonzero gamma.
    for ext in (12, 16):
        field = p**ext
        eps = Fraction(2*512 + 683 + 683 + 15 + 256 + 1, field - 1)
        eps += Fraction(4096-512, 4096)**1950
        eps += Fraction(4096-683, 4096)**1950
        eps += Fraction(4096-683, 4096)**1500
        assert eps < Fraction(1, 2**360)
        print(f"Ext{ext} one row, 16 weights, exact interactive error bits={-log2(float(eps)):.9f}")


if __name__ == "__main__":
    exhaustive()
    signed_profile()
