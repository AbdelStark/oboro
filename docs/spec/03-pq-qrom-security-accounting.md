# 03. Security accounting

[Specification](../../SPEC.md)  /  Previous · [Commitments](02-field-pcs-and-zk-core.md)  /  Next · [Weight access and routing](04-single-pass-weights-and-maverick-moe.md)

The verifier can compute a probability bound from an explicit ledger. Two harder questions remain. Does the ledger include every relevant event, and does the proposed reduction apply to the actual noninteractive transcript? This chapter specifies the arithmetic and marks those proof obligations separately.

The public model verifier reports **interactive** estimates conditional on binding and registration. The degree-12 World B calculation below belongs to the integer design and the [public matrix fixture](../USAGE.md). The two numbers have different meanings.

## 1. World B

### 1.1 What a round costs

For each round $r$, record an upper bound $n_r/|K|$ on its error after fixing all earlier messages. Charge the sum of those numerators, $N=\sum_r n_r$. A parallel schedule does not justify replacing the sum with the largest term.

The proposed round-by-round (RBR) reduction accounts for adaptive sessions and quantum queries to the random oracle. Its multiplier is an assumption to prove. The [formal registry](../../formal/obligations.json) labels this obligation `FO-QROM-1`.

### 1.2 Why the limit is 520,191

Fix $Q_{\text{RO}} = 2^{100}$ SHA-512 oracle queries, $Q_{\text{sess}} = 2^{20}$ adaptive sessions, the proposed factor $C_{\text{lift}} = 8$ and the independent commitment budget $\varepsilon_{\text{PCS}} \le 2^{-360}$. Use $p=2^{31}-1$ and $|K|=p^{12}$.

Define $A=C_{\text{lift}}Q_{\text{sess}}(2Q_{\text{RO}}+1)^2$. The numerical admission rule is

$$
A\left(\frac{N}{p^{12}}+\varepsilon_{\text{PCS}}\right) \le 2^{-128}.
$$

With the full PCS allowance, take the floor of $p^{12}(2^{-128}/A-2^{-360})$.

$$N_{\text{tot}} := \sum_{r=1}^{R_{\text{rounds}}} \text{num}_r \le N_{\max,\text{tot}} = \mathbf{520{,}191}.$$

With non-lookup sumcheck, RLC, and PCS rounds consuming $N_{\text{other}} = 107{,}048$ on dense `32`-layer `Llama 3.1 8B`, the remaining Zero-PoW lookup numerator budget is `413,143`.

The [numerical gate](../../crates/oboro-core/src/transcript.rs) compares conservative probabilities directly against exact powers of two. It uses logarithms for reporting only. A displayed value of 128.00 bits can round away a failure. The [boundary test](../../crates/oboro/tests/spec_constants.rs) admits 520,191 and rejects 520,192.

The degree-16 trace-distance proposal has a different expression, $C_{\text{lift}}Q_{\text{RO}}\sqrt{n/p^{16}}$ for a single session. It needs its own adaptive composition rule and PCS accounting. Changing the challenge field alone does not certify a failed configuration. [Ledger tracker](https://github.com/AbdelStark/oboro/issues/11)

## 2. Sharing lookup challenges

A lookup proves membership or multiplicity constraints by combining fractions at random points. Independent challenges cost a separate error allowance for each instance. One shared challenge is useful only if all relevant inputs are already bound.

| Design | Consequence for the budget |
| :--- | :--- |
| A30, independent split | The $s=10,c=2$ study charges 10,905,108,480. It exceeds the limit. |
| Q49-80r, shared within a layer | Table terms alone exceed 10,485,600. |
| Q49-1r or Q49-Gseg | Commit to the multiplicities and pushforwards, then share the challenges across an epoch or authorized segment. |
| Q47 | Taking the maximum round term would need a separate theorem. This rule is excluded. |

### 2.1 Example ledgers

These are inputs to the [exact arithmetic check](../../formal/finite_checks/budget_and_masks.py). The last column rounds the computed bits **down** to two decimal places. A full-system claim would require a derivation from the authenticated round schedule. The entries are calculations for alternative configurations, not timings or cumulative increments.

| Configuration | Total numerator | Room below 520,191 | Modeled bits |
| :--- | ---: | ---: | ---: |
| 8B, $s=7,c=1$ | 191,014 | 329,177 | 129.42 |
| 8B, $s=7,c=2$ | 264,742 | 255,449 | 128.96 |
| 8B, two segments, $s=7,c=2$ | 422,436 | 97,755 | 128.29 |
| Private vocabulary, shared / two instances | 346,662 / 428,581 | 173,529 / 91,610 | 128.57 / 128.27 |
| Joint digit claims and broadcast RoPE, gross | 347,463 / 429,382 | 172,728 / 90,809 | 128.57 / 128.27 |
| Synchronous batch of 64 | 354,339 / 436,258 | 165,852 / 83,933 | 128.54 / 128.25 |
| Maverick, 48 blocks, conservative two-instance case | 468,910 | 51,281 | 128.14 |

The vocabulary study uses two tables of width $2^{16}$ at $T=16{,}384$. The joint row uses the published gross counts. The corresponding net values are 319,833 and 409,679. Maverick uses four vocabulary tables and 24 degree-127 routing terms. The latter contribute 3,048.

For comparison, 64 independent copies of the 346,662 ledger would cost 22,186,368. That workload fails this gate. A shared proof must enforce the message order in [chapter 04](04-single-pass-weights-and-maverick-moe.md).

### 2.2 Checks required by Q49-1r

1. Bind `wit_root`, `mu_stack` and the phase-two pushforward commitments before drawing $(\beta,\alpha,\gamma)$. Choosing multiplicities afterward changes the residual as a function of its test point.
2. Exclude poles and require the remaining challenge domain to exceed the residual numerator degree. In the [finite example](../../formal/README.md#assumptions-behind-the-finite-results), the table is $`\{0,1\}`$ and the query is 2. Over the field of size five, removing three poles leaves only two points for a quadratic. A fixed false residual can vanish on both. The maximum collision counts are 10/10, 14/28 and 22/88 in fields of sizes 5, 7 and 11 respectively.
3. Carry numerator and denominator pairs through the fraction tree. Check the public selector at both the original and final point and verify cut-layer product weights. An inverse witness alone cannot constrain a zero denominator. See [the lookup reduction](../rfcs/RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md).

## 3. Transcript order

`Transcript512` has no `Clone` or `Copy` implementation. Its typed operations enforce stage order. Absorb the mask commitments before sumcheck challenges, all joined claims before batching challenges, and each PCS root before its corresponding column queries. The verifier derives the same schedule independently.

C4 requires `grind_bits == 0` for `Sumcheck`, `Rlc`, `Sz` and `Mask`. The current profile has no proof-of-work fallback. A proposed relation using its own Fiat-Shamir hash would require a separate argument excluding circular dependence.

## 4. Hash accounting

Use SHA-512 for the Fiat-Shamir transcript, Merkle leaves and internal nodes. The design budgets a collision term with bit margin $w-3\log_2 Q_{\text{RO}}-4$. At width 512 and $Q_{\text{RO}}=2^{100}$ this gives 208 bits for that term. It is only one part of the end-to-end bound. A shorter digest, another permutation or a faster checksum cannot be substituted without changing the protocol and its analysis.

### 4.1 Why a concrete BCS bound needs another argument here

Consider mapping each index block of the [public model](../../crates/oboro/src/public_bf16_model/layout.rs) to a separate Fiat-Shamir round. There are two obstacles to a direct application of the [Cslib BCS theorem](https://www.cslib.io/cslib-frontier/CslibFrontier/Crypto/Quantum/QROM/BcsQrom.html).

1. The [`hfs_inv` hypothesis](https://github.com/cslib-community/cslib-frontier/blob/7c25159ebb6c524deab1ccb0128ec99b9b4c1baf/CslibFrontier/Crypto/Quantum/QROM/BcsQrom.lean#L269-L272) requires a left inverse on every challenge history, even for one fixed statement and list of roots. At level zero, each full block gives eight 19-bit indices. Four blocks have $2^{608}$ possible decoded histories. In the fifth [`Transcript512::event`](../../crates/oboro-core/src/transcript.rs) input the counter, tag, label and level are fixed. Only the 512-bit chain varies. A left inverse for all these histories cannot exist. This is a counting argument, independent of how difficult a hash collision would be to find.
2. Consider just the sampling test, with a fixed set of 87,382 mismatches among 524,288 columns. At $e=87{,}381$ this is the first distance outside the strict radius. Write $a=436906/524288$. The probability of missing the set in 1,500 independent draws is $a^{1500}<2^{-394}$. At any prefix with only misses, the next full block misses with probability $a^8>0.23$. The last four draws have an even higher miss probability. If every block allowed an escape fraction smaller than $a^8$, at least one all-miss continuation would stay in the rejecting state at every step. That gives a complete all-miss path in that state, contradicting acceptance by this sampling test. Its joint probability cannot serve as that per-block bound.

The [exact checks](../../formal/finite_checks/circle_distance.py) concern this mapping and the sampling test alone. They establish neither a forgery nor a lower bound on security for Oboro. A reduction for the actual hash chain must handle the full challenge distribution, committed messages and adaptive sessions. FO-QROM-1 remains open.

### 4.2 What an independent seed would buy

For a fixed family of expansion tables, count the seeds that miss a set of at least $e+1$ columns. A [backwards counting argument](../../formal/index-sampling.md) gives a simultaneous bound for the four public schedules, outside an exceptional set of tables of probability below $2^{-415}$ in the random-oracle model. With a fresh independent 512-bit seed, the sampling term summed over 336 tiles is below $2^{-386}$. The [finite check](../../formal/finite_checks/index_sampling.py) computes the thresholds and [Lean](../../formal/IndexSampling.lean) checks the full chain of independent tables and the four count thresholds.

The fraction of seeds alone does not bound adaptive quantum selection or give an inverse for the earlier transcript history. FO-QROM-1 remains open.

### 4.3 Candidate argument for the public indexed profile

The [database argument](../../formal/indexed-qrom.md) treats the hash of a field block and the seed for a whole vector of indices separately. It accounts for incomplete Merkle paths by counting each unavailable column against the error radius. It is specific to one honestly registered public model and the five 512+512 requests. The [toy checks](../../formal/finite_checks/indexed_qrom.py) test the arithmetic and small examples. The predicate, single-query analysis and correspondence to the actual verifier require review. The calculation does not establish the World B lift or change a security status.

## 5. Setup and private randomness

Derive public parameters, domain separators and static tables deterministically. Keep private masks, randomizer tails and leaf salts independent of public setup. Use fresh 64-byte salts on Merkle leaves and an approved randomness source with at least 256 bits of seed entropy for the proposed private construction.

A 128-bit seed has only about 64 bits of generic quantum search cost. Increasing a seed length addresses search cost. It does not turn computational pseudorandomness into statistical zero knowledge. The [engineering requirements](13-security-engineering.md) cover isolation and reuse.

## 6. Open proof obligations

The registry and both security chapters must agree. Run `python3 -B formal/check.py` from the repository root to reproduce the [finite checks](../../formal/README.md).

| Obligation ID | Mathematical statement | Status | Available evidence |
| :--- | :--- | :--- | :--- |
| `FO-QROM-1` | Multi-session adaptive RBR lifting with `C_lift = 8` for the Fiat-Shamir transcript and Merkle commitments | `open_formal_obligation` | Exact integer evaluation of the proposed inequality. The lifting theorem remains open. |
| `FO-QROM-2` | Q49 precommitted multiplicities and SelectedProduct fraction-tree RBR soundness | `open_formal_obligation` | Exhaustive fixed-residual boundary counts over the fields of orders 5, 7 and 11. |
| `FO-PCS-3` | Distance of the dyadic Circle code and correlated agreement under Policy 3 | `open_formal_obligation` | Exact small codes, exact sampling thresholds and independent checks of the proximity term. |
| `FO-ZK-4` | Joint multi-epoch statistical simulator for the ideal masked algebraic observations | `open_formal_obligation` | Finite checks of specified Stele-U, coupled-row and odd-tail projections. Full transcript privacy remains open. |
| `FO-EXCL-5` | Q47 parallel composition and Q39 half-distance decoding | `excluded` | Neither conjecture enters the soundness bound. |
