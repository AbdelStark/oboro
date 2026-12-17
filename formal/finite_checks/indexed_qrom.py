"""Finite checks for the candidate public reduction in formal/indexed-qrom.md."""
from fractions import Fraction
from itertools import product
import json


def prefixes():
    """Exhaust masked two-bit limbs with one discarded high bit, width three."""
    blocks = []
    for raw in product(range(8), repeat=3):
        live = tuple(x & 3 for x in raw if x & 3 != 3)
        blocks.append(live)
    for target in product(range(3), repeat=3):
        # Even an entirely rejected first block must be charged.
        assert sum(target[:len(b)] == b for b in blocks) == 4**3
    return len(blocks)


def partial_words():
    """All pairs of F3 repetition words, with any subset of the four columns missing."""
    field = range(3)
    alphabet = list(product(field, repeat=2))
    tables = 0
    attained = 0
    for table in product([None] + alphabet, repeat=4):
        # e=1, D=4. Missing columns always count against agreement.
        near = [a for a in alphabet if table.count(a) >= 3]
        assert len(near) <= 1
        hits = 0
        for r in field:
            def fold(x, r=r):
                return None if x is None else (x[0] + r * (x[1] - x[0])) % 3
            word = [fold(x) for x in table]
            candidates = [a for a in field if word.count(a) >= 3]
            if near:
                assert candidates == [fold(near[0])]
            hits += bool(candidates)
            for a in field:
                if a not in candidates:
                    assert 4 - word.count(a) >= 2
        if not near:
            bound = max(0, 2 - table.count(None))
            assert hits <= bound
            attained = max(hits, attained)
        tables += 1
    assert attained == 2
    return tables


def delayed_links():
    """Exhaust updates to partial databases for one short proof."""
    values = range(8)
    options = [None, *values]

    def endpoint(i, v):
        return v % 4 if i == 1 and v is not None else v

    def collision(table):
        assigned = [a for a in table if a is not None]
        return len(set(assigned)) != len(assigned)

    def bad(table, raw, effective):
        ends = [endpoint(i, v) for i, v in enumerate(table)]
        a, b, c = table
        return collision(table) or collision(ends) or (
            a == raw and ends[1] == effective and (a + b) % 8 == c)

    cases = 0
    noncollision = [0, 0, 0]
    for raw, effective in product(values, range(4)):
        for i, left, right in product(range(3), options, options):
            rest = [left, right]
            rest.insert(i, None)
            old = bad(rest, raw, effective)
            # Complete a missing link to a query already present, or
            # select a bad final challenge if the prefix already exists.
            targets = (raw, effective, None if rest[1] is None else (raw + rest[1]) % 8)
            ends = [endpoint(j, x) for j, x in enumerate(rest)]
            for y in values:
                new = rest.copy()
                new[i] = y
                marked = bad(new, raw, effective)
                assert not old or marked
                if not old and marked and y not in rest and endpoint(i, y) not in ends:
                    assert endpoint(i, y) == targets[i]
                    noncollision[i] += 1
                cases += 1
    assert min(noncollision) > 0
    return cases


def local_blocks():
    """Exact 16-answer compression matrix. Last basis vector is the empty cell."""
    m = 16
    indices = range(m + 1)
    # S=I-vv*, v=|empty>-|uniform>. Store m*S as integers.
    v = [-1] * m + [4]
    swap = [[m * (i == j) - v[i] * v[j] for j in indices] for i in indices]
    assert all(sum(a * b for a, b in zip(swap[i], swap[j])) == m**2 * (i == j)
               for i in indices for j in indices)
    assert all(swap[i][i] == m - 1 for i in range(m))
    for u in range(m):
        phase = [(-1)**((u & y).bit_count()) for y in indices]
        query = [[sum(a * s * b for a, s, b in zip(row, phase, col)) for col in swap]
                 for row in swap]
        # Bound squared Frobenius norm from good to bad by summing
        # the off-diagonal row masses, one per bad ordinary answer.
        for i in range(m):
            mass = sum(a*a for j, a in enumerate(query[i]) if j != i)
            assert m * mass <= 8 * m**4
    return m


def logged_calls():
    """Enumerate both branches of a controlled query over a two-bit oracle."""
    letters = range(4)
    count = 0
    for table in product(letters, repeat=4):
        for x, y, keep in product(letters, letters, range(2)):
            # Swap a blank response in before a saved query, then swap both.
            active, slot = y, 0
            if keep:
                active, slot = slot, active
            active ^= table[x]
            if keep:
                active, slot = slot, active
            xp, pair = (0, (x, slot)) if keep else (x, (0, 0))
            seen = (0, table[0]) if pair[0] == 0 else pair
            assert table[seen[0]] == seen[1]
            if keep:
                assert (xp, active, seen) == (0, y, (x, table[x]))
            else:
                assert (xp, active, pair) == (x, y ^ table[x], (0, 0))
            count += 1
    assert count == 8192
    return count


def run():
    # Tightening the numerical inputs would not validate the reduction.
    m = 1 << 512
    q = 1 << 101
    sessions, tiles = 1 << 20, 336
    assert (1 << 100) + sessions * ((1 << 79) + tiles * (1 << 64)) <= q
    endpoint = 1024 * 189**2
    # Event layout is 64-byte state, u64 counter, three lengths and payloads.
    labels = (b"predecessor-symbols", b"terminal-predecessor",
              b"batched-l0-symbols", b"batched-tail-symbols")
    lengths = [64 + 8 + 24 + len(b"indices") + len(label) + 1 for label in labels]
    assert lengths == [123, 124, 122, 124]
    # Even just the rank-block tags suffice in the smallest frozen panel.
    assert 16 + 31 * (1024 // 256) > max(lengths)
    assert all((n - 14) % 64 for n in lengths)

    def transfer(density):
        return 6 * q * q * density + Fraction(2*q, m)

    first = Fraction(3*q + 1, m)
    alias = Fraction(q * (1 + endpoint), m)
    links = Fraction((q + 1) * ((1 << 16) + endpoint), m)
    limb = Fraction(4**16, m)
    assert limb == Fraction(1, 1 << 480)
    fields = tiles * 87382 * limb
    indices = Fraction(tiles, 1 << 394)
    step = alias + links + fields + indices
    assert transfer(first) < Fraction(1, 1 << 204)
    bound = transfer(step) + Fraction(1, 1 << 204) + Fraction(1, 1 << 415)
    assert step < Fraction(1, 1 << 384)
    assert Fraction(1, 1 << 180) < bound < Fraction(1, 1 << 179)
    assert sessions * bound < Fraction(1, 1 << 159)
    return dict(scope="Conditional arithmetic only. FO-QROM-1 and FO-PCS-3 remain open.",
                toy_logged_calls=logged_calls(), toy_blocks=prefixes(), toy_partial_tables=partial_words(),
                toy_delayed_links=delayed_links(), toy_oracle_range=local_blocks(),
                step_density_bits_floor=384, conditional_total_bits_floor=179)


if __name__ == "__main__":
    print(json.dumps(run(), sort_keys=True))
