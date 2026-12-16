# 01. Statement and threat model

[Specification](../../SPEC.md)  /  Previous · [Scope](00-overview.md)  /  Next · [Commitments](02-field-pcs-and-zk-core.md)

An application asks whether specific token IDs follow from a registered model under a fixed decoding rule. The application chooses the question. A proof producer supplies evidence. The expected model, prompt, output policy and reply must come from outside that evidence.

## 1. The statement a verifier checks

### Public Llama session

Write $F_R(x_{0:i})$ for the logit vector at position $i$ of the registered graph $R$ on the prefix through $i$. For a prompt of length $m$ and a reply of length $n$, concatenate their IDs into $x$. For every $j$ from zero through $n-1$, require

$$
x_{m+j}=\min\operatorname{argmax}_{0\leq v<V} F_R(x_{0:m+j-1})_v.
$$

The minimum fixes ties. The prompt is supplied, so its tokens have no greedy constraint. Its positions still run through the whole graph. The last reply ID is checked without another forward pass. Each request starts from empty history, with $1\leq m,n\leq512$. A session contains one to five ordered requests and has one verdict.

The verifier trusts a SHA-512 pin for the model registry. The registrar checks the full checkpoint, mapping from logical roles to physical tensors, digit conversion, zero padding, encoding and salted roots. The indexed profile additionally trusts a pin for an independently enrolled digit-plane norm catalog. An underestimated bound could change a rounded output. Binding a dishonest catalog to a hash would preserve that error.

The verifier obtains the requested IDs from its caller, checks the embedding paths and computes each projection input from preceding results. It binds the same claims across the [two replay passes](../architecture.md#two-passes-over-the-same-evidence). A false projection that rounds to the right word must still satisfy its opening. The graph fixes every operator's rounding rule.

A successful check establishes a relation to a checkpoint under these assumptions. It cannot authenticate the original prompt text before tokenization, the time or machine of serving, or the truth of any generated text. The [Maverick singleton](../measurements/README.md#one-maverick-token) and [matrix fixture](../USAGE.md) check different, smaller statements.

### Confidential target relation

For the proposed confidential protocol, let $x$ contain the authorized public statement and $w$ the private witness. The relation requires all six predicates at once.

$$
\mathcal R(x,w)=P_{\rm hdr}\land P_{\rm reg}\land P_{\rm lin}
\land P_{\rm attn}\land P_{\rm nonlin}\land P_{\rm io}.
$$

| Predicate | Required evidence |
| :--- | :--- |
| Header | An admitted protocol version, arithmetic profile and regime. The transport length is checked exactly, then normalized to zero in the compact transcript header. |
| Registration | The active epoch, every required model root and any rolling commitments match the authorized model. Architecture, lookup and rotary table digests fix the static graph. |
| Linear operations | All projection outputs use the specified weights and inputs, including the correct router and expert inputs. |
| Attention | Causal masks, positions and previous cache roots match the session and prefix lineage. The next root commits to the updated history. |
| Nonlinear operations | Ranges, carries, normalization, activation, lookup and rounding constraints hold under the chosen profile. |
| I/O | Token rows, checked positions, requested decoding rules and the returned sequence agree with the authorization. |

The intended batch size is 1 to 64. The witness comprises weights and commitment randomness, forward values, cache data, carries and quotients, attained maxima, routing choices, lookup multiplicities and masks. Commit to `mu_stack` and the phase-two pushforward before sampling the lookup challenges. See [field and commitment rules](02-field-pcs-and-zk-core.md).

### Model geometry

These are blueprint counts. Context capacities in the table describe model geometry. The public verifier limits above still apply.

| Parameter | Llama 3.1 8B Instruct (dense) | Llama 4 Maverick 17B-128E Instruct (text) |
| :--- | :--- | :--- |
| Layers ($L$) | `32` dense SwiGLU layers | `48` interleaved layers: `24` even dense ($l \bmod 2 = 0$) + `24` odd MoE ($l \bmod 2 = 1$) |
| Model width ($d$) & GQA heads | $d = 4{,}096$ (`32` Q / `8` KV, $d_h = 128$) | $d = 5{,}120 = 2^{12} + 2^{10}$ (`40` Q / `8` KV, $d_h = 128$, `use_qk_norm = false`) |
| FFN / MoE geometry | Dense $f = 14{,}336 = 8{,}192 + 4{,}096 + 2{,}048$ | Even dense $f = 16{,}384$, odd MoE: `128` routed ($f_e = 8{,}192$, top-1 sigmoid input gate) + `1` shared ($f_e = 8{,}192$) |
| Positional & causal law | Scaled RoPE ($\theta_0 = 500{,}000$) on all `32` layers (`128K` ctx) | `36` `iRoPE` local `8,192`-chunked layers ($l \bmod 4 \neq 3$, $O(T \cdot 8192)$ linear) + `12` `NoPE` global layers ($l \bmod 4 = 3$, $\tau_c = 1 + 0.1 \ln(1 + c)$) (`128K..1M` ctx) |
| Vocabulary ($V$, $V_p$) | $V = 128{,}256$ ($V_p = 2^{17} = 131{,}072$), untied `Emb` + `Wh` | $V = 202{,}048$ ($V_p = 2^{18} = 262{,}144$), untied `Emb` + `Wh` |
| Total vs active parameters | `8,030,261,248` total text (`8,029,995,008` matrix + `266,240` `RMSNorm`) / `8,030,261,248` (`100%`) active (`8,858,370,048` pow2-padded `M31` cells; `8,053,063,680` dyadic) | `400,711,352,320` (`400.71B`) matrix + `496,640` `RMSNorm` = `400,711,848,960` total text (`386.55B` = `96.47%` in routed experts) vs `17,184,194,560` (`17.18B` w/ `Emb+Wh`; `16,149,708,800` w/o `Emb`) active matrix per token |

A source is a model matrix, including the embedding table. A tile is a range of projection output rows. The 226 sources of the dense blueprint and the 336 projection tiles of the public record count different objects. The padded cell counts concern the integer layout in [chapter 04](04-single-pass-weights-and-maverick-moe.md).

## 2. Adversaries and trust

### 2.1 A dishonest prover

The prover can choose its witness, hardware schedule, accumulation order, message bytes and publication time. It can supply malformed data, mix two requests or answer with a different model. The verifier derives the shape, request order and expected openings from the trusted statement. Reject missing or additional evidence, out-of-range values, changed contexts and any failed opening.

Soundness concerns acceptance of a false statement. It does not force a prover to publish a proof. Under the World B target, the adversary has up to $2^{100}$ quantum oracle queries and $2^{20}$ adaptive sessions. The target error is at most $2^{-128}$ with zero proof of work. The [security budget](03-pq-qrom-security-accounting.md) is conditional on a reduction that remains open.

### 2.2 A curious or adaptive verifier

Public receipts intentionally disclose the tokens, their intermediate computation and queried portions of the registered encoding. Salting the commitment leaves does not hide data included in an opening.

For confidential verification, require that a simulator given the allowed public data can produce the same distribution of transcript views, with total variation distance zero in the specified idealization. This must continue to hold across authorized openings of a model. A computational pseudorandom generator, a local rank test or a single simulated round alone cannot establish the full claim.

The proposed public data include graph shape, regime flags, roots, fixed-fanout cluster counts and declared public I/O. Private I/O exposes padded capacities and the output policy, including any public seed. A private route must hide which experts ran. Commitment selection, message length, retry counts and logs can leak information even if field elements are masked.

| Requirement | Failure it addresses |
| :--- | :--- |
| Open virtual evaluations only with their coupled PSC masks | Exposing a virtual column or an unmasked partial fold |
| Enforce all four [mask ledger rules](../rfcs/RFC-0004-mask-ledger-and-zero-materialization-zk.md) | Missing, reused or unconsumed blinding slots |
| Use odd Circle randomizer tails and independent 64-byte leaf salts | Rank loss on conjugate pairs and predictable leaf hashes |
| Bind the session and epoch, rotate after the authorized budget and require monotone recovery | Reusing a mask after a crash or snapshot restore |

The proposed working commitment rotation period is 64 epochs. The [epoch design](13-security-engineering.md) must still establish recovery under the chosen threat model. The [formal registry](../../formal/README.md) records the remaining simulation obligations.

### 2.3 Who authorizes the tokens?

`P-Pub` exposes the prompt and output IDs. For the general statement, the [output rule](../../crates/oboro-core/src/wire/checked_output.rs) encodes either lowest-index greedy selection or canonical inverse-CDF sampling with a public seed and fixed-point parameters. The measured Llama sessions use greedy selection only.

The [V2 private I/O design](../rfcs/RFC-0001-wire-formats-obro-obrm.md#client-authenticated-private-io-in-proof-version-2) binds a request escrow digest, padded capacity and hiding token-source root. The committed rows fix the prompt boundary, completion, checked positions and inactive slots. Embedding and output checks use the same source over the padded domain. V1 escrow for a disclosed stream exposes the exact dimensions.

Before generation the client fixes the output rule and seed. After receiving the reply it checks the full openings or constructs the commitments itself. Each client, or its authorized delegate, authenticates the completed source, slot and context. The application enforces freshness. The verifier binds the authorized statement before the first challenge. Channel authentication is a separate security assumption. [Private I/O relation](../rfcs/RFC-0004-mask-ledger-and-zero-materialization-zk.md#6-p-zk-io-shielding)

## 3. Arithmetic profiles

The [wire enum](../../crates/oboro-core/src/wire.rs) identifies a contract. Recognizing a tag does not enable every prover or verifier for that contract.

| Byte | Profile | Arithmetic |
| :--- | :--- | :--- |
| `0x01` | `ExactCqis12M31WorldB` | Deterministic integer graph, degree-12 challenges and World B accounting |
| `0x02` | `ExactCqis16M31Td` | Integer graph with a separate degree-16 trace-distance budget |
| `0x03` | `NativeFp8Ziv` | Block-scaled E4M3 |
| `0x04` | `NativeBf16Ziv` | Finite BF16 |
| `0x05` | `NativeMxfp4Ziv` | E2M1 with E8M0 scales over blocks of 32 |

For Exact-CQIS, serving and proving must use the same deterministic graph, scales, lookup tables, saturation and tie rules. Equality to that reference says nothing about agreement with a stock floating-point deployment. A changed graph needs its own digest and quality evaluation.

The native design requires one specified rounding of each exact projection dot product. Unary operators have separately stated tolerances of half or one unit in the last place. Ambiguous intervals require refinement or exact accumulation. The [arithmetic chapter](06-nonlinear-cqis-and-native-fp.md) documents the static bounds. The measured BF16 receipts have their own [public encoding](../NAMING.md#llama-31-evidence).

## 4. Independent regime choices

| Axis | Choices | Consequence |
| :--- | :--- | :--- |
| Weight storage | `M-Cached` or `M-Stream` | Keep a host codeword or repeat the systematic scan after query selection. |
| Batch timing | `B-Sync` or `B-Async` | Derive shared challenges only after every claim, or handle distinct pre-fixed request points. |
| Routing | `DenseNone`, `MoeActiveTouch` or `MoePrivateZk` | Disclose active expert access explicitly or bind all expert commitments when the route must stay private. |
| Token disclosure | `P-Pub` or `P-ZK` | Fix whether the verifier can see the token IDs. |

Bit 2 of `RegimeFlags` marks a non-dense model. The [statement submode](../../crates/oboro-core/src/wire/statement.rs) distinguishes the two routing regimes. Private routing or I/O requires bit 3, `ZK_TV0`. That bit alone proves no privacy property.

## 5. Boundaries of the claim

A policy accepting a token close to the winning score changes the output predicate. Checking a sample of layers or tokens changes coverage. Neither is authorized here. Random challenge selection inside a polynomial commitment verifies a different property, the consistency of encoded data with an evaluation claim. See the [external comparison](../comparison.md#which-tokens-count-as-correct) for the corresponding measurement boundaries.
