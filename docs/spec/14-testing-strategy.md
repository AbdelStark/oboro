# 14. Testing the verifier

[Specification](../../SPEC.md)  /  Previous · [Security engineering](13-security-engineering.md)  /  Next · [Performance budgets](15-performance-budget.md)

A useful rejection test starts with something the verifier accepts. Change one fact, preserve the surrounding evidence and check that the verifier rejects for the intended reason. A byte flip can test the parser. An arithmetic test needs an input that reaches the arithmetic check.

## Run the checks

From the repository root, with the [build requirements](../../CONTRIBUTING.md#build-and-test-offline) installed, run

```sh
export CARGO_TARGET_DIR="${TMPDIR:-/tmp}/oboro-target"
cargo test --locked --offline -p oboro --test negative_controls
cargo test --locked --offline -p oboro --test spec_constants
cargo test --locked --offline -p oboro-core --test error_registry
python3 -B -m unittest discover -s formal
python3 -B formal/check.py
```

The [specification checks](../../crates/oboro/tests/spec_constants.rs) compare selected model dimensions, scan counts and crossover points with the text. The [registry test](../../crates/oboro-core/tests/error_registry.rs) checks the published error assignments. The [formal checks](../../formal/README.md) reproduce finite evidence and keep unresolved mathematical obligations visible.

For one local command covering the Rust and Python suites, optional interfaces, release builds and minimum Rust version, see [`scripts/brr/ci-local.sh --full`](../../scripts/brr/ci-local.sh). It needs the stable tools and Rust 1.80.0 installed. The [CI definition](../../.github/workflows/ci.yml) also runs isolated fuzz and supply-chain jobs.

## Example 1. A token can match for the wrong reason

BF16 rounding can map different integer sums to the same output. A test that checks only final logits can miss a change to the claimed arithmetic.

The [indexed opening test](../../crates/oboro/tests/support/input_slice_opening/wire/indexed.rs) constructs a small tile and a valid opening. The rows round to the same BF16 word. It changes the indexed claims and constructs openings using an early evaluation point, an early round challenge, an incorrect sum or an incorrect terminal value. The normal verifier rejects each case. The session test also moves a short group across a reply boundary.

```sh
cargo test --locked --offline -p oboro --test negative_controls nc32_2_
cargo test --locked --offline -p oboro --test negative_controls nc33_
```

A different test is needed for **fidelity**. The [engine study](../measurements/llama31-8b-fidelity/RESULTS.md) feeds the same prefixes to different implementations and counts matching choices. The [proof tests](../../crates/oboro/tests/negative_controls.rs) ask whether the verifier enforces Oboro's specified computation. High agreement on a corpus cannot replace those checks.

## Example 2. A field identity can hide an integer error

Over M31, $255 + 256 \times 8{,}388{,}607 = 2^{31}-1$ reduces to zero. A check of the residue alone would accept this decomposition of zero. The quotient is outside the permitted signed-byte range. The `nc1` test checks that the verifier enforces the missing integer condition.

For a new reduction, lookup compression or batching optimization, add a deterministic control in [`negative_controls.rs`](../../crates/oboro/tests/negative_controls.rs) or a test module it includes. Name the violated invariant, show the honest input passes, construct the false claim and assert the corresponding rejection. Use the real opening and verification entry point whenever the claim concerns an opening. [Contributor requirements](../../AGENTS.md) · [Test design](../rfcs/RFC-0013-constructive-negative-control-harness.md)

## Finding the relevant test

| Family | What a test changes |
| :--- | :--- |
| `nc1` to `nc3` | Integer quotient, order of digit claims or order of request claims before challenges |
| `nc4` to `nc6` | Mask consumption, parity of the Circle tail or RMSNorm radix |
| `nc7` to `nc8` | Tied expert, sparse route, pushforward counts, causal maximum, rotary pair or cache alignment |
| `nc9` to `nc11` | Header, proof messages, authenticated paths, grinding, numerator cap or PCS query barrier |
| [`nc12`](../../crates/oboro/tests/support/public_hardware_bounds.rs) to `nc13` | Accumulator range, byte order, carry, proximity regime or query floor |
| `nc14` to `nc15` | Fraction-tree selectors, cut weights, BF16 midpoints, sticky tails or served unary values |
| `nc16` | [Decode limits](../../crates/oboro/tests/support/public_decoder_limits.rs), debug output and [reservation recovery](../../crates/oboro/tests/support/epoch_persistence.rs) |
| [`nc30` to `nc31`](../../crates/oboro/tests/support/input_slice_opening.rs) | Omitted input planes, signs, carry corrections, grouped sums or position coefficients |
| [`nc32` to `nc33`](../../crates/oboro/tests/support/input_slice_opening/wire/indexed.rs) | Indexed row membership, packing, challenge order, padding or session boundaries |

These names group multiple tests. A control on a clear operator, a private subprotocol or a public fixture covers only that boundary. The [roadmap](../roadmap/IMPLEMENTATION.md) lists what a full private verifier still needs.

## What runs elsewhere

| Environment | Coverage | Limit |
| :--- | :--- | :--- |
| [Pull requests](../../.github/workflows/ci.yml) | Linux and macOS workspace checks, verifier-only dependencies, C and Python clients, optional CUDA host code, SIMD, release, documentation, formal records and Rust 1.80.0 | A host build cannot establish device throughput. |
| [Fuzz workers](../../fuzz/fuzz_targets/) | Proof, manifest, Q44 frontier and statement JSON decoders, plus scalar versus parallel SIMD comparison | Separate manifest and lockfile. A passing sample covers the inputs exercised. |
| [Nightly](../../.github/workflows/nightly.yml) | Larger deterministic sweeps, Miri and line coverage | Coverage measures which lines ran. It cannot certify soundness. |
| [Device validation](07-gpu-prover-and-roofline-benchmarks.md) | Compare device results with independent CPU arithmetic, exercise boundaries and retain counters | A kernel result applies to that workload. A session timing requires the full pipeline. |

To repeat the nightly property sweep locally, use the larger of the two supported [case counts](../../tests/support/seeded.rs).

```sh
OBORO_PROPERTY_CASES=4096 cargo test --release --locked --offline \
  -p oboro-core --test field_sweeps -p oboro-pcs --test pcs_properties
```

Reproduce the accepted statement and checked output when testing a randomized prover. Fresh salts and masks can change proof bytes. For a finite distribution argument, state which observations and randomness the check enumerates. A histogram of transcripts cannot establish zero total variation distance.
