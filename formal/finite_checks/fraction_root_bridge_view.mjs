// Exhaust the ideal F3 singleton fraction-root bridge with one adaptive raw opening.
// Run with node formal/finite_checks/fraction_root_bridge_view.mjs. Only Node's standard library is needed.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';

const p = 3;
const mod = x => ((x % p) + p) % p;
const encode = digits => digits.reduce((word, digit) => p * word + digit, 0);
const alphabet = 3 ** 8;
const rows = new Uint8Array(alphabet * 8);
for (let word = 0; word < alphabet; ++word) {
  let remaining = word;
  for (let i = 7; i >= 0; --i) {
    rows[8 * word + i] = remaining % p;
    remaining = Math.floor(remaining / p);
  }
}
function bilinear(left, right, eta) {
  return mod(left[0]*right[1] + left[1]*right[0] + eta*left[1]*right[1]);
}
function scalarViews(left, right) {
  const H = [bilinear(left, right, 0), mod(left[1] * right[1])];
  const byView = Array(alphabet);
  for (let word = 0; word < alphabet; ++word) {
    const mask = rows.subarray(8 * word, 8 * word + 8);
    const [tn, td, un, ud, vn, vd, P, Q] = mask;
    const W = [mod(H[0] + tn), mod(H[1] + td)];
    const eta = mod(W[0] + W[1] * (1 + W[0]));
    const e1 = mod(bilinear(left,[vn,vd],eta) + bilinear([un,ud],right,eta) - P);
    const e2 = mod(bilinear([un,ud],[vn,vd],eta) - Q);
    const g = 1 + (mod(W[0] + 2*W[1] + e1*e2 + 2*e1 + e2) % 2);
    const X = [mod(left[0] + g*un), mod(left[1] + g*ud)];
    const Y = [mod(right[0] + g*vn), mod(right[1] + g*vd)];
    const Z = mod(-tn - eta*td + g*P + g*g*Q);
    assert.equal(bilinear(X,Y,eta), mod(W[0] + eta*W[1] + Z + g*e1 + g*g*e2));
    const s = mod(X[0] + X[1]*Y[1] + Y[0] + Z + e1);
    const child = X.map((x, i) => mod((1-s)*x + s*Y[i]));
    const earlier = [...W, e1, e2, ...X, ...Y];
    const index = encode(earlier);
    assert.equal(byView[index], undefined);
    // The full earlier field tuple determines eta, g, Z, s and child on valid inputs.
    const allFields = [...W, eta, e1, e2, g, ...X, ...Y, Z, s, ...child];
    // This salt-free toy observer chooses its column only after seeing the mixed prefix.
    const offset = mod(W[0] + 2*W[1] + e1 + e2*e1 + X[0] + 2*X[1] + Y[0] + Y[1]*Y[0] + s + Z);
    const queries = [0,1,2].map(prefix => mod(prefix + offset));
    byView[index] = {mask, allFields, queries, eta, g, Z};
  }
  assert.equal(byView.filter(Boolean).length, alphabet);
  return {H, byView};
}

// For one fixed earlier view enumerate all independent eight-row prefixes. Prefix is
// the coefficient of 1 in an affine row. Logical mask is its coefficient of T.
function accumulate(state, counts, sign, queryTally) {
  const { mask, queries, eta, g, Z } = state;
  const c0 = 2, c1 = mod(-eta), c6 = g, c7 = mod(g*g);
  for (let at = 0; at < rows.length; at += 8) {
    const mixedPrefix = (c0*rows[at] + c1*rows[at+1] + c6*rows[at+6] + c7*rows[at+7]) % p;
    const query = queries[mixedPrefix];
    ++queryTally[query];
    let raw = 0, authenticatedMix = 0;
    for (let i = 0; i < 8; ++i) {
      const field = (rows[at+i] + query*mask[i]) % p;
      raw = 3*raw + field;
      if (i === 0) authenticatedMix += c0*field;
      else if (i === 1) authenticatedMix += c1*field;
      else if (i === 6) authenticatedMix += c6*field;
      else if (i === 7) authenticatedMix += c7*field;
    }
    if (authenticatedMix % p !== (mixedPrefix + query*Z) % p) throw Error('physical mixed-cell discrepancy');
    // Within this conditional group query is recoverable from the published mixed
    // prefix. The eight base-3 raw digits encode every role, including zero-weight U,V.
    const key = alphabet*mixedPrefix + raw;
    const before = counts[key];
    counts[key] += sign;
    if (before !== (sign === 1 ? 0 : 1)) throw Error('full conditional histogram mismatch');
  }
}

const A = scalarViews([2,1], [0,2]);
const B = scalarViews([0,2], [1,2]);
assert.deepEqual(A.H, [1,2]);
assert.deepEqual(B.H, [2,1]);
const counts = new Int16Array(3*alphabet);
const tallyA = [0,0,0], tallyB = [0,0,0];
const supportHash = createHash('sha256');
for (let group = 0; group < alphabet; ++group) {
  const a = A.byView[group], b = B.byView[group];
  assert.deepEqual(a.allFields, b.allFields);
  assert.deepEqual(a.queries, b.queries);
  accumulate(a, counts, 1, tallyA);
  // Canonical byte per prefix/raw-vector tuple in each lexicographic early-field group.
  supportHash.update(Buffer.from(counts));
  accumulate(b, counts, -1, tallyB);
  if (counts.some(x => x !== 0)) throw Error('unmatched complete view');
}
assert.deepEqual(tallyA,tallyB);
assert.equal(tallyA.reduce((a,b) => a+b, 0), alphabet*alphabet);
process.stdout.write(JSON.stringify({
  parents:[A.H,B.H], conditional_scalar_views:alphabet, prefixes_per_view:alphabet,
  tapes_per_source:alphabet*alphabet, distinct_complete_views_per_source:alphabet*alphabet,
  histogram_multiplicity:1, adaptive_query_histogram_per_source:tallyA,
  canonical_conditional_support_sha256:supportHash.digest('hex')
}, null, 2) + '\n');
