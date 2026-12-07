// Independent full-tape enumeration over F3. Run with Node.js, without packages.
import assert from "node:assert/strict";

const F = [0, 1, 2];
const mod = (x) => ((x % 3) + 3) % 3;
const interpolate = (a, b, x) => mod(a + x * (b - a));

function ternaryTuples(width) {
  let tuples = [[]];
  for (let i = 0; i < width; i++) {
    tuples = tuples.flatMap((tuple) => F.map((v) => [...tuple, v]));
  }
  return tuples;
}

// Fixed-length base-3 encodings distinguish all possible observations.
function encode(words) {
  return words.reduce((value, trit) => 3 * value + trit, 0);
}

// A homogeneous Stele polynomial obeys h(0) + h(1) = 2a + b + c = 0.
function tape(a, c, t, pad) {
  return [a, mod(-2 * a - c), c, t, pad];
}

function maskAt([a, b, c, t], x) {
  return mod(a + x * (b + x * c + t));
}

function tapeAtColumn(prefix, [a, b, c, t, pad], q) {
  return mod(prefix + q * (a + q * (b + q * (c + q * (t + q * pad)))));
}

// K(x) = 2 + x, W(x) = w0 + x*(w1-w0). The complete round polynomial is
// K(x)*W(x) + h(x) + t*x. The observer chooses a coordinate from its coefficients.
function arithmeticViews(w) {
  const views = new Map();
  for (const free of ternaryTuples(4)) {
    const original = tape(...free);
    const [a, b, c, t, pad] = original;
    const dw = mod(w[1] - w[0]);
    const j0 = mod(2 * w[0] + a);
    const j1 = mod(2 * dw + w[0] + b + t);
    const j2 = mod(dw + c);
    const sum = mod(2 * j0 + j1 + j2);
    const x = mod(sum + j0 + 2 * j2);
    const terminal = mod(interpolate(...w, x) + pad);
    const correction = mod(maskAt(original, x) - (2 + x) * pad);
    assert.equal(sum, mod(2 * w[0] + t));
    assert.equal(mod((2 + x) * terminal + correction), mod(j0 + x * (j1 + x * j2)));
    const view = encode([sum, j0, j1, j2, x, terminal, correction]);
    assert(!views.has(view));
    views.set(view, {w, original, sum, x, terminal});
  }
  return views;
}

const prefixes = ternaryTuples(3);
const oodTapes = ternaryTuples(7).map(([m, modelPrefix, tapePrefix, ...free]) => ({
  m, modelPrefix, tapePrefix, mask: tape(...free),
}));
const coverage = {
  coordinates: new Set(), corrections: new Set(), slopes: new Set(),
  queries: new Set(), returnedLengths: new Set(),
};

function histogram({w, original, sum, x, terminal}) {
  const y = interpolate(...w, x);
  const values = new Uint32Array(oodTapes.length * prefixes.length);
  let count = 0;
  coverage.coordinates.add(x);
  for (const ood of oodTapes) {
    const da = mod(ood.m + ood.mask[4]);
    const dd = mod(maskAt(ood.mask, x) - (2 + x) * ood.mask[4]);
    const slope = 1 + (2 * da + dd + sum + terminal) % 2;
    coverage.corrections.add(encode([da, dd]));
    coverage.slopes.add(slope);
    const mixedModel = mod(y + slope * ood.m);
    const mixedTape = original.map((v, j) => mod(v + slope * ood.mask[j]));

    for (const [prefix0, prefix1, tapePrefix] of prefixes) {
      const zw = mod(interpolate(prefix0, prefix1, x) + slope * ood.modelPrefix);
      const zt = mod(tapePrefix + slope * ood.tapePrefix);
      const q = mod(sum + 2 * zw + mixedModel + zt + mixedTape[0] + mixedTape[3]);
      const raw = [
        mod(prefix0 + q * w[0]),
        mod(prefix1 + q * w[1]),
        mod(ood.modelPrefix + q * ood.m),
        tapeAtColumn(tapePrefix, original, q),
        tapeAtColumn(ood.tapePrefix, ood.mask, q),
      ];
      const length = 1 + (raw.reduce((a, b) => a + b, 0) % 2);
      coverage.queries.add(q);
      coverage.returnedLengths.add(length);
      // A repeated identical query returns the same five cells. Its count and
      // the first response uniquely specify the whole variable-length transcript.
      values[count++] = encode([
        da, dd, zw, mixedModel, zt, ...mixedTape, ...raw, q, length - 1, slope - 1,
      ]);
    }
  }
  assert.equal(count, values.length);
  return values.sort();
}

// 18 ternary positions fit in uint32, so sorting compares complete transcripts
// with their exact uniform-tape multiplicities, without a hash collision bound.
assert(3 ** 18 < 2 ** 32);
const left = arithmeticViews([0, 0]);
const right = arithmeticViews([1, 2]);
assert.equal(left.size, 81);
assert.equal(right.size, 81);
for (const [key, one] of left) {
  assert(right.has(key));
  const l = histogram(one);
  const r = histogram(right.get(key));
  for (let i = 0; i < l.length; i++) assert.equal(l[i], r[i]);
}
assert.deepEqual(coverage.coordinates, new Set(F));
assert.equal(coverage.corrections.size, 9);
assert.deepEqual(coverage.slopes, new Set([1, 2]));
assert.deepEqual(coverage.queries, new Set(F));
assert.deepEqual(coverage.returnedLengths, new Set([1, 2]));
console.log(JSON.stringify({
  field: 3, true_sums: [0, 2], arithmetic_views: left.size,
  tapes_per_arithmetic_view: prefixes.length * oodTapes.length,
  complete_tapes_per_source: left.size * prefixes.length * oodTapes.length,
  correction_pairs: coverage.corrections.size, matched_joint_histograms: left.size,
  coordinates: [...coverage.coordinates].sort(), slopes: [...coverage.slopes].sort(),
  columns: [...coverage.queries].sort(), returned_lengths: [...coverage.returnedLengths].sort(),
}));
