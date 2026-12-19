"""Two-round F3 F13 arithmetic transcripts and conditional multirow opening views."""
import json
from collections import Counter
from itertools import product

P = 3
KERNEL = (0, 1, 2, 1)
WEIGHTS = ((1, -1, 0, 1), (-1, 0, 1, 0))


def lerp(a, b, x):
    return (a + x * (b - a)) % P


def mle(words, x, y):
    return lerp(lerp(*words[:2], y), lerp(*words[2:], y), x)


def coeffs(v):
    a, f1, f2 = v
    c = ((f2 - 2 * f1 + a) * pow(2, -1, P)) % P
    return (a, (f1 - a - c) % P, c)


def evaluate(row, x):
    return sum(v * pow(x, i, P) for i, v in enumerate(row)) % P


def pack(free):
    b0, c0, a1, c1, t, pad = free
    b1 = (-(b0 + c0) * pow(2, -1, P) - 2 * a1 - c1) % P
    return (0, b0, c0, a1, b1, c1, t, pad)


def stele(tape, x, y):
    return (evaluate(tape[:3], x) * y + evaluate(tape[3:6], y)) % P


def arithmetic(w, free):
    tape = pack(free)

    def gate(x, y):
        return (mle(KERNEL, x, y) * mle(w, x, y) + stele(tape, x, y) + tape[6] * x * y) % P

    masked_sum = sum(gate(x, y) for x in (0, 1) for y in (0, 1)) % P
    first = coeffs([sum(gate(x, y) for y in (0, 1)) % P for x in range(P)])
    x = (masked_sum + first[0] + 2 * first[2]) % P
    second = coeffs([gate(x, y) for y in range(P)])
    y = (x + second[1] + 2 * second[2]) % P
    a = (mle(w, x, y) + tape[7]) % P
    d = (stele(tape, x, y) + tape[6] * x * y - mle(KERNEL, x, y) * tape[7]) % P
    assert (evaluate(first, 0) + evaluate(first, 1)) % P == masked_sum
    assert (evaluate(second, 0) + evaluate(second, 1)) % P == evaluate(first, x)
    assert evaluate(second, y) == (mle(KERNEL, x, y) * a + d) % P
    return masked_sum, first, x, second, y, a, d


def fold(w, x):
    return tuple(lerp(w[j], w[2 + j], x) for j in (0, 1))


def forms(model, tape, x, y):
    return ((lerp(*model, y) + tape[7]) % P,
            (stele(tape, x, y) + tape[6] * x * y - mle(KERNEL, x, y) * tape[7]) % P)


def equal_length_pairs(left, right):
    if len(left) != len(right):
        raise ValueError("different field-vector lengths")
    return zip(left, right)


def mix(a, b, slope):
    return tuple((left + slope * right) % P for left, right in equal_length_pairs(a, b))


def prequery(view, w, tape):
    initial, first, x, second, y, a, d = view
    ood = ((1, 2), pack((x, 1, y, 2, a, d)))
    correction = forms(*ood, x, y)
    slope = 1 + (a + d + sum(correction)) % (P - 1)
    model = mix(fold(w, x), ood[0], slope)
    mask = mix(tape, ood[1], slope)
    z = ((sum(first) % P,) + model, (sum(second) % P,) + mask)
    first_query = (initial + sum(z[0]) + sum(z[1])) % P
    return correction, slope, z, first_query


def leaves(view, pre, w, tape):
    _, _, x, _, y, a, d = view
    correction, slope, z, q = pre
    inverse = pow(slope, -1, P)
    original_model = fold(w, x)
    ood = [tuple((mixed - raw) * inverse % P for mixed, raw in equal_length_pairs(zrow[1:], row))
           for zrow, row in equal_length_pairs(z, (original_model, tape))]
    assert forms(*ood, x, y) == correction and forms(original_model, tape, x, y) == (a, d)
    assert ood[1][0] == 0 and sum(stele(ood[1], i, j) for i in (0, 1) for j in (0, 1)) % P == 0
    histogram = Counter()
    for prefix0, prefix1, tape_prefix in product(range(P), repeat=3):
        model_prefix = lerp(prefix0, prefix1, x)
        oo_prefix = [(row[0] - value) * inverse % P for row, value in zip(z, (model_prefix, tape_prefix))]
        rows = ((prefix0, *w[:2]), (prefix1, *w[2:]), (oo_prefix[0], *ood[0]),
                (tape_prefix, *tape), (oo_prefix[1], *ood[1]))
        column = tuple(evaluate(row, q) for row in rows)
        assert (lerp(column[0], column[1], x) + slope * column[2]) % P == evaluate(z[0], q)
        assert (column[3] + slope * column[4]) % P == evaluate(z[1], q)
        # Repetition and stopping depend on the complete five-member physical leaf.
        observations = (column,) if sum(column) % 2 else (column, column)
        histogram[observations] += 1
    return histogram


def run():
    tables = []
    for w in WEIGHTS:
        table = {}
        for free in product(range(P), repeat=6):
            view = arithmetic(w, free)
            assert view not in table
            table[view] = pack(free)
        tables.append(table)
    assert tables[0].keys() == tables[1].keys()
    count = 0
    challenges, slopes, queries, lengths = set(), set(), set(), set()
    for view in tables[0]:
        pre = prequery(view, WEIGHTS[0], tables[0][view])
        first, second = [leaves(view, pre, w, table[view]) for w, table in equal_length_pairs(WEIGHTS, tables)]
        assert first == second and sum(first.values()) == P**3
        count += sum(first.values())
        challenges.add((view[2], view[4]))
        slopes.add(pre[1])
        queries.add(pre[3])
        lengths.update(map(len, first))
    assert challenges == set(product(range(P), repeat=2)) and slopes == {1, 2}
    assert queries == set(range(P)) and lengths == {1, 2}
    unmasked = [sum(a * b for a, b in zip(w, KERNEL)) % P for w in WEIGHTS]
    assert len(set(unmasked)) == 2
    return {"field": P, "logical_rows": 2, "arithmetic_rounds": 2, "source_aggregates": unmasked,
            "arithmetic_views_per_source": len(tables[0]), "challenged_coordinate_pairs": len(challenges),
            "common_mixed_views_per_arithmetic_view": 1, "prefix_tapes_per_conditional_view": P**3,
            "joint_conditional_tapes_per_source": count, "max_distinct_columns": 1,
            "raw_cells_per_opened_column": 5, "distinct_slopes": sorted(slopes), "query_indices": sorted(queries),
            "observed_path_lengths": sorted(lengths), "conditional_histograms_equal": True}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("finite checks require Python assertions")
    print(json.dumps(run(), sort_keys=True, indent=2))
