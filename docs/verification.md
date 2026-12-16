# What a verified reply means

[Documentation](README.md) / Verification

Suppose a provider returns a sequence of tokens. You want to know whether a particular model, given a particular prompt, would choose them. Oboro checks a reproducible mathematical statement about those token IDs. Here is what you can infer from a successful public verification.

| Question | Answer |
| :--- | :--- |
| Would the registered graph choose every supplied reply ID? | Yes, under the arithmetic and proof assumptions below. The verifier checks the entire greedy continuation. |
| Did the registrar use the intended checkpoint? | You must establish this independently. The receipt binds to a registry. |
| Did this server actually run that model when I asked? | A matching receipt could have been made later or on another machine. |
| Would my deployment return the same text? | Tokenization, prompt templates, arithmetic, sampling and stopping rules all matter. Compare [measured agreement](measurements/README.md#how-often-do-the-tokens-match). |
| Is the answer safe, honest or factually correct? | A model can choose a false or unsafe answer. The receipt says nothing about its merits. |
| Can I use private prompts or weights? | The session reveals token IDs, intermediate information and openings of weight data. Use public data only. |

## Why rounding once matters

Consider one output of a projection. Multiply the rows `[256, 1, −256]` and `[1, 1, 1]` element by element, then add. Every input is exactly representable in BF16.

| Arithmetic | After two terms | After three |
| :--- | ---: | ---: |
| Exact sum, then round the result to BF16 | 257 | **1** |
| Round the running sum to BF16 at every addition | 256 | **0** |

Above 256, adjacent BF16 values are two units apart. The value 257 sits exactly halfway between 256 and 258. Ties go to the even significand, so rounding that partial sum loses the 1. This is a toy example of two different arithmetic contracts. It does not describe a specific GPU kernel.

Oboro's public projection claim uses the first rule. It admits finite BF16 operands and results, with explicit handling of subnormals, midpoints and signed zero. Other operators have their own rules. For example, [rotary embedding](../crates/oboro/src/public_bf16_singleton/pair.rs) rounds individual multiplies and adds. Replacing the entire graph with a single real-valued expression would change the claim.

## From floating point to integer sums

Consider a second dot product, `[129, −2] · [3, 1]`. In base 128, the first operand 129 is `1 + 1 × 128`. Collect products that multiply the same power of 128. These sums are called **diagonals** because the digit indices in each sum add to the same number.

| Power | Products | Sum |
| :--- | :--- | ---: |
| 0 | 1 × 3 + (−2) × 1 | 1 |
| 1 | 1 × 3 | 3 |

The exact result is `1 + 3 × 128 = 385`. It rounds to **384** in BF16. A dishonest prover could replace the first sum with zero and still get 384. Checking just the output word would miss that change.

In general the weight tensor and activation vector each have a binary scale. Remove the scales, write the signed digits as polynomials and multiply.

$$
W_k(T) = \sum_i w_{k,i}T^i, \qquad X_k(T) = \sum_j x_{k,j}T^j
$$

$$
\sum_k W_k(T)X_k(T) = \sum_s C_s T^s
$$

There are two uses for this identity.

- To recover a number, evaluate the right side at 128 over the integers, restore the two power-of-two scales, then [round once](../crates/oboro-ir/src/native_fp/accumulator.rs).
- To check the sums, evaluate both sides at a random field element after the prover has committed to the claims. A wrong coefficient changes the polynomial even when the final BF16 word stays the same.

### Where the integer check enters

A field alone cannot distinguish an integer from that integer plus the field modulus. Oboro uses the prime $p = 2^{31}-1$ and bounds each complete diagonal before doing field arithmetic.

A finite BF16 significand occupies at most two adjacent [base-128 digits](../crates/oboro-ir/src/native_fp/digit_grid.rs), each with magnitude at most 127. For a fixed digit index sum, at most two products per input coordinate contribute. With reduction width $K$, the honest and reported sums must both lie in $[-B,B]$ for $B=2K\cdot127^2$.

At the maximum supported width of 16,384, the difference has magnitude at most **1,057,030,144**. The verifier calls `check_integer_span` on this bound before embedding a coefficient. It fits under the repository limit of 1,073,741,823. A false in-range sum cannot disappear by wrapping modulo $p$.

## How one opening checks many products

For one registered tile, the complete format uses one polynomial per position and output row. Write $C_{t,o}$ for the polynomial at position $t$ and row $o$. The [joint opening](rfcs/RFC-0009-public-bf16-joint-opening.md#source-layout-and-the-single-opening) checks the identity

```math
\sum_{t,o} \lambda_t E_o C_{t,o}(z)
=
\sum_k \left(\sum_o E_o W_{o,k}(z)\right)
       \left(\sum_t \lambda_t X_{t,k}(z)\right).
```

The right side factors because the weights stay fixed across positions. The verifier knows the activations from [causal replay](architecture.md#two-passes-over-the-same-evidence). It can ask for one weighted evaluation of the committed matrix.

1. The SHA-512 transcript binds the header, registered tile root, session shape, every ordered context and every claims digest for that tile.
2. Derive the digit point $z$, multilinear row weights $E_o$ and position coefficients $\lambda_t$ in the degree-16 extension of M31. The first position has weight one. Coefficients continue across group and reply boundaries.
3. The Circle-Ligerito polynomial commitment scheme reduces it to smaller claims. Each level commits its root before that level's column queries. The verifier checks authentication paths, consistency across levels and the terminal evaluation.

Order matters. If a prover knew two nonzero weights in advance, it could add an error to one claim and cancel it in another. The [transcript](../crates/oboro-core/src/transcript.rs) fixes the claims first. Random queries test the encoding of committed data. Every position still contributes to the graph and its output checks.

### How the smaller formats differ

**Indexed.** For each output, retain groups of high-order sums. A separately trusted catalog bounds what the omitted digits can contribute. Both ends of the resulting interval must round to identical finite BF16 bits. Ambiguity requires more information. A [polynomial and sumcheck](rfcs/RFC-0023-indexed-public-diagonals.md) bind the selected groups back to the original tile. The joint check above describes the complete format only.

**Windowed.** Publish output words and prove the rounding constraints in [windows of positions](rfcs/RFC-0017-windowed-bf16-rounding.md). The prover commits to additional witness data and links the rounding argument to the weight opening. This saves traffic at a substantial [measured GPU cost](measurements/README.md#five-replies-on-one-h100).

## How to read the security numbers

The verifier models the probability that a false claim passes the **interactive** checks, assuming binding commitments and fresh random challenges. It adds errors over reductions, recursive levels and tiles. The [Policy 3 calculation](spec/02-field-pcs-and-zk-core.md) uses the strict unique-decoding condition $e < D/3$, where $D$ is code distance. It excludes conjectural proximity regimes.

The actual receipt uses SHA-512 to derive challenges from a transcript. Turning the interactive analysis into a concrete bound for this noninteractive protocol against quantum adversaries is [separate work](spec/03-pq-qrom-security-accounting.md). A large value in the `interactive_bits` field cannot establish 128-bit post-quantum security. Nor does a soundness calculation establish secrecy.

The [confidential design](../SPEC.md) targets perfect transcript privacy. The strict matrix verifier currently rejects with `OBR-VRFY-013`. Neither the public model experiments nor the local fixture provide confidential verification. See the [security policy](../SECURITY.md) before handling artifacts.

## Try a rejection

The repository includes deterministic tests where a wrong computation can retain plausible output words. Run these on a CPU from the repository root.

```sh
export CARGO_TARGET_DIR="${TMPDIR:-/tmp}/oboro-target"
cargo test --locked --offline -p oboro --test negative_controls nc32_2_
cargo test --locked --offline -p oboro --test negative_controls nc33_
```

The [first test](../crates/oboro/tests/negative_controls.rs) swaps indexed rows with unchanged rounding. The second tries to move a short group between contexts and to change a cut without changing a word. A passing test means the verifier rejected the altered evidence.

[Run the public fixture](USAGE.md) · [Read the threat model](spec/01-statement-and-threat-model.md) · [Inspect proof obligations](../formal/README.md)
