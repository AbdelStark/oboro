# 17. Glossary

[Specification](../../SPEC.md)  /  Previous · [Releases](16-release-and-versioning.md)

[Public inference](#public-inference) · [Proofs](#proofs-and-commitments) · [Arithmetic](#arithmetic) · [Privacy](#privacy-and-reuse) · [Cost](#cost-and-comparisons) · [Research identifiers](#research-identifiers)

## Public inference

For a worked example, [follow the first reply token](../architecture.md#where-the-first-reply-token-comes-from).

| Term | Meaning in Oboro |
| :--- | :--- |
| **Checkpoint** | The trained parameters, usually distributed as tensor files. The registrar reads these files. The public verifier works from commitments and openings. |
| **Graph** | The exact operations, constants, tensor shapes and rounding rules that map input tokens to scores. Two graphs can use identical weights yet return different tokens. |
| **Registry** | The public description of the registered model, including its commitment roots. A trusted **pin** is a digest the application obtained independently. |
| **Request** | The prompt token IDs and the entire expected reply, including the boundary between them. |
| **Position** | One input token's place in a sequence. Its output predicts the next token. A 512 + 512 request therefore evaluates 1,023 positions. |
| **Prefill and decode** | Processing the prompt and then extending the sequence one token at a time. The last prompt position predicts the first reply token. |
| **Logits and greedy selection** | One score per vocabulary token. Choose the largest score, using the lowest ID among ties. |
| **Projection** | Multiplying an activation by a learned matrix. One output coordinate is a dot product. |
| **Tile** | A registered range of outputs from one projection matrix. Several tiles can belong to the same projection. |
| **Group or cohort** | Up to 32 adjacent positions in one request. A **frame** carries evidence for one tile over one group. |
| **Session** | One to five public Llama requests whose openings are checked together. Each request keeps its own attention history. |
| **Receipt** | The public evidence needed for replay. It includes claims, authentication data and openings. See [file identifiers](../NAMING.md). |
| **GQA and KV** | Grouped-query attention shares key and value heads across query heads. A KV cache keeps the keys and values of earlier positions. |
| **iRoPE and NoPE** | In Maverick, 36 layers use rotary positions within 8,192-token chunks. The other 12 omit rotary embeddings and allow global causal attention. |
| **DLSM-KV** | A proposed cache that merges authenticated blocks in powers of two. Absolute positions identify the keys. [Cache design](05-attention-irope-and-kv-cache.md) |
| **MoE** | Mixture of experts. A router selects which expert computation to use. A visible access pattern can disclose that choice. |

## Proofs and commitments

| Term | Meaning |
| :--- | :--- |
| **Statement** | The proposition an application wants checked. The public input specifies which model, tokens and relation it concerns. |
| **Witness** | The data supporting the statement, such as intermediate activations. A witness can be public or private. |
| **Commitment** | A short value binding the prover to data before a later challenge. The Merkle **root** authenticates the committed tree. |
| **Claim and opening** | A claim gives a result. An opening supplies evidence linking one or more claims to a commitment. |
| **PCS** | Polynomial commitment scheme. It lets a verifier check evaluations without retrieving the entire polynomial. |
| **MLE** | Multilinear extension. The unique polynomial of degree at most one in each variable whose values on Boolean inputs reproduce a table. |
| **Sumcheck** | A protocol that reduces a claimed sum over Boolean inputs to a polynomial evaluation at a random point. |
| **RLC** | Random linear combination. The verifier combines several fixed claims using fresh challenge coefficients. |
| **Transcript and Fiat-Shamir** | The ordered record of messages. Fiat-Shamir derives challenges by hashing the record so far. [`Transcript512`](../../crates/oboro-core/src/transcript.rs) uses SHA-512. |
| **Circle-Ligerito** | The commitment design that encodes rows on the M31 unit circle and recursively checks folded evaluations. |
| **Policy 3 / UDR** | The strict unique-decoding regime $3e < D$ for error count $e$ and distance $D$. [Decoding assumptions](02-field-pcs-and-zk-core.md#32-policy-3-and-the-error-terms) |
| **Interactive bits** | The negative base-two logarithm of a conditional error bound with verifier-sampled challenges. This omits the cost of deriving challenges from the transcript. |
| **QROM** | Quantum random oracle model. A security argument in this model accounts for an adversary with quantum access to the oracle. |
| **GR-4 / World B** | The project's proposed accounting for the round-by-round (RBR) reduction, including a cap on summed error numerators. [Open assumptions](03-pq-qrom-security-accounting.md) |

## Arithmetic

| Term | Meaning |
| :--- | :--- |
| **BF16** | A 16-bit floating-point format with one sign bit, eight exponent bits and seven stored fraction bits. |
| **ULP and RNE** | A unit in the last place measures local spacing. Round-to-nearest, ties-to-even chooses the representable value with an even low significand bit at a midpoint. |
| **Diagonal** | In a base-128 product, the sum of all digit products with the same combined exponent. [Numerical example](../verification.md#from-floating-point-to-integer-sums) |
| **Norm catalog** | Trusted bounds on weight digit planes for indexed omission. These bounds are separate from the network's learned RMSNorm weights. |
| **Ziv test** | Round both endpoints of a certified interval. If they disagree, refine the interval or evaluate the remaining terms exactly. |
| **Exact-CQIS** | A deterministic integer and fixed-point graph with specified scales, rounding and lookup tables. Exactness applies to that graph. |
| **Native-FP** | A family of floating-point profiles with a specified rounding relation. The public BF16 projections round the exact dot product once. |
| **M31** | The prime field modulo $p=2^{31}-1$. The signed integer bound used by Oboro is `HALF_M31`, or 1,073,741,823. |
| **CM31, QM31, OM31** | Degree 2, 4 and 8 extensions of M31. The [field tower](02-field-pcs-and-zk-core.md#2-challenge-fields) also defines degree 12 and 16 challenge fields. |
| **12-M31 and 16-M31** | `Ext12M31` and `Ext16M31`. One challenge takes 12 or 16 M31 limbs. Field size alone cannot determine protocol security. |
| **Shout, LogUp and BDT-GKR** | Lookup approaches based on selection, rational identities and checking a layered reduction, respectively. [Lookup design](../rfcs/RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md) |
| **GEMV and GEMM** | Matrix-vector and matrix-matrix multiplication. `MAX_SAFE_INT32_K` bounds one signed-by-unsigned accumulation. `Acc96` is a wider accumulator for field products. |

## Privacy and reuse

| Term | Meaning |
| :--- | :--- |
| **TV = 0** | Zero total variation distance. The verifier's view and the simulated view must have identical distributions for the authorized public input. This is a research goal. |
| **P-Pub and P-ZK** | Public token IDs and the proposed private I/O profile. The public experiments expose token IDs. |
| **Active touch and private MoE** | The former permits visible expert access. The latter must bind all expert commitments and account for leakage across the full transcript. |
| **Stele-U and PSC** | Masking polynomials used for sumcheck messages and the terminal evaluation. A coupled opening folds the committed mask row alongside the data. |
| **MaskLedger** | Tracks which masks belong to the current epoch and whether each required slot was used exactly once. |
| **Epoch** | A one-use reservation against a working commitment's mask budget. The [epoch store](13-security-engineering.md#why-an-epoch-stays-spent-after-a-crash) persists consumption. |
| **Registered and working roots** | $M_0^{\mathrm{reg}}$ identifies the registered source. A rotated working root needs evidence of equivalence to the registered data. |
| **Randomizer tail** | Extra coefficients used to hide information in opened columns. The Circle construction requires a positive odd length $r_{\mathrm{rand}}$ and sufficient rank. |
| **VZP** | Virtual zero-padding. The shape specifies trailing zero rows without storing them as witness columns. |
| **W-shield** | A proposed way to hide repeated inner openings. No unbounded-use guarantee follows from the current epoch store. |

## Cost and comparisons

| Term | Meaning |
| :--- | :--- |
| **GPU-seconds** | Sum of occupied GPU time over devices. Two devices allocated together for ten seconds cost twenty GPU-seconds. |
| **Per reply** | Divide the cost of a complete session by its reply count. That average can differ substantially from the latency a user waits. |
| **GB and GiB** | $10^9$ and $2^{30}$ bytes respectively. MB and MiB use $10^6$ and $2^{20}$. |
| **HBM** | High-bandwidth memory on a GPU. A count of logical matrix bytes cannot tell how much traffic reached HBM. |
| **Roofline** | A bound derived from work, bandwidth or compute capacity. `DerivedRoofline` identifies a model. `MeasuredHardware` applies only to the recorded hardware and workload. |
| **M-Cached and M-Stream** | Keep the encoded level-zero weights on the host or recompute them on demand. These [storage regimes](04-single-pass-weights-and-maverick-moe.md) imply different scan counts. |
| **B-Sync and B-Async** | Share a synchronized challenge schedule or handle independently fixed requests. `JointClaimBatch` and `Digit-RLC` name the proposed batching reductions. |
| **JoinedTailPlan** | A proposed way to share later commitment work across registered sources while preserving each source's identity. |

## Research identifiers

Older notes use short identifiers. The [test index](14-testing-strategy.md#finding-the-relevant-test) connects them to executable controls. The [formal registry](../../formal/README.md) tracks the `FO-` obligations separately.

| Identifier | Rule or design |
| :--- | :--- |
| R1 / T75, R2 | Bound digits and quotients as integers. Draw the digit combiner after fixing the claims. |
| MF-1, MF-2, MF-3 | Preserve the layer in bilinear folds, include the mask row in each opening and bind all requests before batch challenges. |
| G1 to G4 | Reject repeat reads, unknown slots, outstanding obligations and cross-epoch reuse. |
| C4, NC-0630 | No grinding on algebraic challenges. Draw column queries only after the level root. |
| Q43, Q44 | Prove that a maximum has an attaining index $j^*$. Deduplicate shared Merkle paths while checking the required queries. |
| Q49-1r, Q51 | Precommit lookup multiplicities before shared challenges. Evaluate the prefix indicator for multiplicity claims. |
| NC-0124, NC-0134 | Align cache blocks to absolute 1,024-key boundaries. Split gated activations before field reduction. |
| NC-0500 to NC-0506 | Check causality, attained maxima, normalization, grouped heads and block carries. |
| NC-1342, F13 | Check selectors at both points and key each cut-weight total by its instance. |
| NC-MoE-1 to NC-MoE-3, NC-iRoPE-4 | Bind the expert set, pushforward counts and tie rule. Reject pairs across local rotary chunks. |
| NC-ZivFP-5, `OUT_RADIX = 13` | Require correct midpoint handling and the [RMSNorm split](06-nonlinear-cqis-and-native-fp.md) that fits both bounds. |
| B1 to B6 | Test accumulator length, limb shifts, signed weights, claimed values, row order and operand format. |

### Reading older citations

Some notes retain identifiers from the Stele research tree at `41fa6146`. A number from that tree can mean something else in the [Oboro RFC index](../rfcs/README.md). In particular, Stele 0008 concerns lookup costs, 0014 the HBM budget, 0021 the integer graph and 0026 the shared lookup schedule. `Suite 3 v15` and the `T` labels refer to earlier checks. `e22-04`, `e18-05`, `E16-40a`, `e20-22-e45`, `L2a`, `L3a` and `L3b` name historical runs.

`H821-Compat` identifies an isolated router comparison. `OPEN_ML_GATE` marks an arithmetic change that needs separate model evaluation. For Oboro itself cite the full RFC filename, especially for the two documents numbered 0009.
