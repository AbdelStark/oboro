"""Enumerate the complete F3 view of a masked root N/D gate, including adaptive coins."""
import json
from itertools import product


def bilinear(left_n, left_d, right_n, right_d, eta):
    return left_n * right_d + left_d * right_n + eta * left_d * right_d


def run():
    p = 3
    field = range(p)
    trials = list(product(field, repeat=8))
    checked = 0
    for ln, ld, rn, rd in product(field, repeat=4):
        parent_n = (ln * rd + ld * rn) % p
        parent_d = (ld * rd) % p
        observed = bytearray(p**8)
        for tn, td, un, ud, vn, vd, pad, quad in trials:
            wn, wd = (parent_n + tn) % p, (parent_d + td) % p
            eta = (wn + wd**2) % p
            d1 = (bilinear(ln, ld, vn, vd, eta) + bilinear(un, ud, rn, rd, eta) - pad) % p
            d2 = (bilinear(un, ud, vn, vd, eta) - quad) % p
            slope = 1 + (wn + wd + eta + d1 + d2) % (p - 1)
            xn, xd, yn, yd = ((w + slope * m) % p for w, m in ((ln, un), (ld, ud), (rn, vn), (rd, vd)))
            bridge = (-(tn + eta * td) + slope * pad + slope**2 * quad) % p
            # The entire public view is determined by the eight coded words.
            # eta, slope, the bridge, the next branch, and its two masked values
            # are then deterministic. The eight digits are part of the view.
            reconstructed = (bilinear(xn, xd, yn, yd, eta) - wn - eta * wd - slope * d1 - slope**2 * d2) % p
            assert reconstructed == bridge
            index = 0
            for digit in (wn, wd, d1, d2, xn, xd, yn, yd):
                index = p * index + digit
            assert not observed[index]
            observed[index] = 1
        assert all(observed)
        checked += len(trials)

    # In F5 the false scalar coefficient has exactly two passing slopes. If
    # the adversary chooses its correction after that slope, all four pass.
    p = 5
    assert [g for g in range(1, p) if (1 - g**2) % p == 0] == [1, 4]
    assert all((1 + g * (-pow(g, -1, p))) % p == 0 for g in range(1, p))
    assert sum(eta * (1 - g**2) % p == 0 for eta in range(p) for g in range(1, p)) == 12
    # All four child masks are still free. Without the quadratic pad, the
    # raw product is determined by the four visible mixed cells and a guess
    # for the original children. Both examples have the same valid parent.
    def raw_quadratic_views(left_n):
        return {((left_n + un) % p, ud, vn, vd, bilinear(un, ud, vn, vd, 1) % p)
                for un, ud, vn, vd in product(range(p), repeat=4)}
    assert (0, 0, 0, 1, 0) in raw_quadratic_views(0) - raw_quadratic_views(1)
    return {"field": 3, "ordered_child_pairs": 81, "complete_tapes": checked,
            "equiprobable_joint_views_per_child_pair": 6561, "wrong_parent_passing_nonzero_slopes_f5": [1, 4]}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("finite checks require Python assertions")
    print(json.dumps(run(), sort_keys=True))
