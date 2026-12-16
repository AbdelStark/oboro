# 13. Security engineering

[Specification](../../SPEC.md)  /  Previous · [Observability](12-observability.md)  /  Next · [Tests](14-testing-strategy.md)

**Use only public data with the current inference prover.** The public receipts disclose intermediate values, weight openings and, for the Maverick example, routing information. The strict matrix verifier returns `OBR-VRFY-013`. The [threat model](01-statement-and-threat-model.md) defines the confidential goal. Follow the [security policy](../../SECURITY.md) for private reporting.

## Who has to be trusted?

| Party | Responsibility | What can go wrong if this step is skipped |
| :--- | :--- | :--- |
| Registrar | Commit to the intended tensors, layout and arithmetic, then authenticate the resulting registry | A valid computation can use a different model. |
| Application | Authorize token IDs, the prompt boundary, the reply length and the order of requests | The verifier can answer a different question from the one the user asked. |
| Indexed registrar | Authenticate the bounds in the digit-plane norm catalog and tie them to the registry | Missing digit terms would lack independently certified bounds. |
| Verifier | Apply the selected relation, resource limits, arithmetic and transcript order | Parsing a plausible receipt could be confused with accepting a proof. |
| Private prover operator, in the proposed design | Protect entropy, masks, secret memory and the authority that allocates epochs | Separate valid proofs can jointly disclose information. |

The public verifier must tolerate an untrusted issuer and untrusted proof storage. It can check the computation even if the original server no longer exists. It cannot establish who served the text, when the proof was made or whether the checkpoint was trained as advertised.

## Before accepting a receipt

1. Obtain the expected registry and request digests through an independent channel. In indexed mode include the catalog digest. For the [matrix fixture](09-public-api.md#one-public-matrix-product), authorize the manifest and statement together.
2. Enforce [transport and allocation bounds](10-data-model.md#check-bounds-before-allocation) before parsing untrusted vectors. Treat the archive index as a way to locate evidence. It cannot choose a new root, a new position or a shorter computation.
3. Derive projection inputs from the registered graph. Check the entire history used by attention and the lowest-ID winner for every required reply position. For [joint openings](../architecture.md#two-passes-over-the-same-evidence), bind the second pass to the first by digest.
4. Use the specified SHA-512 transcript and the exact message order for that relation. Bind the commitments and ordered claims before the challenges that test them. For the confidential target, enforce the [phase barriers and zero grinding rule](03-pq-qrom-security-accounting.md#3-transcript-order).
5. Reject missing or extra evidence. Only a complete verification under the requested policy yields a verdict. Report the scope of any [conditional error estimate](03-pq-qrom-security-accounting.md) alongside it.

## Randomness and secret storage

The [OS randomness source](../../crates/oboro-core/src/secret.rs) starts with 64 bytes from `/dev/urandom` on Unix. Its HMAC-SHA-512 counter stream obtains fresh key material after 16 MiB. An unsupported platform or a failed entropy read returns an error. Keep `deterministic-test-rng` confined to tests. Each salted Merkle leaf uses a fresh 64-byte salt.

To sample an M31 limb, take 31 bits and retry the all-ones value. Reducing a uniform 64-bit word modulo $2^{31}-1$ would give residues 0 through 3 one extra preimage each. When a challenge must be nonzero, [resample the entire extension element](../../crates/oboro-core/src/transcript.rs). Replacing zero with one would double the probability of one.

The [mask ledger](../../crates/oboro-pcs/src/mask_ledger.rs) tracks obligations by slot and epoch. Reject unregistered slots, repeat reads, unused obligations at finalization and cross-epoch reuse. A committed mask must also participate in its [coupled opening](02-field-pcs-and-zk-core.md). A ledger entry by itself cannot hide a value released elsewhere.

For private data, account for copies as well as owners.

- [`Redacted<T>`](../../crates/oboro-core/src/redact.rs) limits formatting and invokes [volatile clearing](../../crates/oboro-zeroize/src/lib.rs) for owned initialized storage. Clear elements before shortening a vector if doing so would lose access to them.
- Temporary host copies, worker buffers, pinned memory, GPU allocations and crash dumps have separate lifetimes. Dropping a Rust wrapper cannot erase copies in those places.
- A confidential deployment would need evidence for observable timing, data-dependent access, buffer reuse and [logs](12-observability.md). The public experiments provide no such assurance.

## Why an epoch stays spent after a crash

Consider two openings of $a+m$ and $b+m$ in the same field. Subtracting them reveals $a-b$. Neither observation alone exposes that difference. Reusing the same masking material across jobs can defeat an argument that holds for either job in isolation.

The [epoch store](../../crates/oboro-prover/src/epoch.rs) assigns a finite number of slots to a working commitment. Use a single authoritative store per registered model. The [public fixture with a store](../../crates/oboro-prover/src/observed.rs) exercises the following order.

| Last durable event | Safe interpretation |
| :--- | :--- |
| No reservation | Reserve the expected index atomically. The store advances before it returns a lease. |
| Reservation only | The index is spent, even if the prover crashed or never returned a proof. |
| Completion | The lease is bound to one proof digest. After a lost response the same digest can be acknowledged again. A different digest must fail. |
| Exhaustion | Stop using this commitment. Preparing the next one does not authorize it. |

The Linux and macOS [filesystem journal](../../crates/oboro-prover/src/epoch/wal.rs) supports generation zero and up to 64 epochs. It serializes access, checks the hash chain and persists reservations and completions. [Preparation for rotation](../../crates/oboro-prover/src/epoch/rotation.rs) is separate from verifying equivalence and authorizing a replacement root.

### Snapshot rollback

The local journal (Tier A) targets crash recovery. Restoring a machine together with an older valid journal also restores its old counter. A hash chain cannot by itself detect that event. `EpochStorePolicy::RequireRollbackProtection` rejects the local backend. The [demo](12-observability.md#inspect-a-public-audit-log) explicitly opts in to it.

Tier B proposes a hardware monotonic authority. Tier C proposes an external authority outside the snapshot boundary. Both would need to prevent duplicate reservations **and** fence a resumed process that already holds a lease. A backend label does not establish either property. See [the epoch design](../rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md).

## Code and dependency boundaries

The nine domain crates forbid unsafe Rust in their libraries. Review the separate support boundaries for [volatile clearing](../../crates/oboro-zeroize/src/lib.rs), [file locks](../../crates/oboro-file-lock/src/lib.rs), [SIMD SHA-512](../../crates/oboro-sha512-simd/src/lib.rs) and [CUDA](../../crates/oboro-cuda-sys/src/lib.rs). The [C bridge](../../crates/oboro-bridge-ffi/src/lib.rs) lives outside the workspace. Its callers own their host buffers.

Keep the workspace build offline. Check the [verifier dependency tree](08-architecture.md#what-to-build) separately whenever features or dependencies change. The [test guide](14-testing-strategy.md) covers executable rejection cases.

## What remains to prove

The [formal tracker](../../formal/README.md) states the assumptions of each finite check. A successful test of a sampler, journal or numerical inequality cannot supply a missing proof of composition.

| Obligation ID | Mathematical statement | Current status | Runtime evidence and limits |
| :--- | :--- | :--- | :--- |
| `FO-QROM-1` | Adaptive multi-session RBR lifting with `C_lift = 8` | `open_formal_obligation` | The World B calculator enforces the numerical threshold conditional on the master inequality. The 16-M31 multi-session fallback still needs a composition rule. |
| `FO-QROM-2` | Q49 precommitted multiplicities, field margin and SelectedProduct state-function bound | `open_formal_obligation` | The typed transcript orders phase-2 roots before lookup challenges. A public fraction-tree checker covers the selected-product arithmetic. |
| `FO-PCS-3` | Stereographic Circle distance and correlated agreement at `e < (N−C)/3` | `open_formal_obligation` | The scheduler enforces Policy 3 and checks the direct-opening probability budget. Authenticated recursive folds and composition remain open. |
| `FO-ZK-4` | Joint multi-epoch simulator for ledger, coupled folds, odd tails and fresh masks | `open_formal_obligation` | The ledger enforces single-use obligations. Finite tests cover specific algebraic observations under ideal uniform randomness. Full transcript privacy and rollback-safe persistence require separate evidence. |
| `FO-EXCL-5` | Parallel `max_r` composition and Circle half-distance decoding | `excluded` | The scheduler rejects `Q39HalfDistance`. The World B calculator uses the round sum. |
