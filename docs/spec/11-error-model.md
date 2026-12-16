# 11. Interpreting a rejection

[Specification](../../SPEC.md)  /  Previous · [Encodings](10-data-model.md)  /  Next · [Observability](12-observability.md)

## 1. Start with the code

The [matrix example](../USAGE.md#change-the-question) produces a manifest, an expected statement and a proof. Here are three ways to get a rejection from the same verifier build.

| Change to the accepted example | Code | Exit | What to check |
| :--- | :--- | ---: | :--- |
| Increase the expected epoch by one | `OBR-VRFY-008` | 1 | Does the proof cover the authorized request and model? |
| Set byte 7 of the proof to `01` | `OBR-WIRE-006` | 3 | Did the sender use the [canonical header](10-data-model.md#matrix-proof-and-manifest)? |
| Omit `--public-fixture` | `OBR-VRFY-013` | 1 | The build has no admitted confidential verifier. |

With `--format json` the first invocation writes the following diagnostic to standard error.

```json
{
  "schema_version": 1,
  "error": {
    "code": "OBR-VRFY-008",
    "exit_code": 1,
    "message": "The supplied statement or model does not match the artifact."
  }
}
```

Branch on `error.code`. The prose can change. A nonzero status never supplies a partial verdict. For a five-request session, a failed opening invalidates the entire session.

## 2. Decide whether to retry

The [Rust error trait](../../crates/oboro-core/src/error.rs) exposes `code()`, `error_code()` and `is_retryable()`. The [SDK wrapper](../../crates/oboro/src/error.rs) preserves the cause and its code. Use `ErrorCode::numeric_code()` for an integer status at the C boundary and `cli_exit_code()` for the process status. These numbers serve different purposes.

| Failure | Response |
| :--- | :--- |
| Rejected proof or policy | Keep the original authorized statement and requested assurance. A retry against values copied out of the proof would answer a different question. |
| Invalid encoding | Reject the entire object. A decoder must not repair out-of-range field values, ignore trailing bytes or silently try another relation. |
| Retryable resource failure | Correct the condition first. For example, enlarge a caller-owned output buffer for `OBR-FFI-004`. For a bad shard checksum, reacquire the registered shard and check it again. |
| Epoch failure | Treat a spent reservation as spent. Working commitment exhaustion can require an authenticated rotation. Rollback or ambiguous persistence needs [recovery against trusted state](13-security-engineering.md). Restarting the process does not restore an epoch. |

For diagnostics, record the stable code and public operation. Avoid formatting an entire chain of underlying errors into a shared log. See the [logging rules](12-observability.md).

## 3. Machine Error Code Registry

Each namespace owns a block of 100 integers. The first is the base. For example, `OBR-VRFY-013` maps to $10000 + 13 = 10013$ and has CLI exit status 1.

| Prefix | Numeric block | Owner | CLI exits |
| :--- | :--- | :--- | :--- |
| `OBR-WIRE-` | `1000..1099` | Headers and payloads | 3 |
| `OBR-TRAN-` | `2000..2099` | Transcript and security accounting | 1 |
| `OBR-SPAN-` | `3000..3099` | Integer bounds | 1 |
| `OBR-PCS-` | `4000..4099` | Circle, decoding radius and Merkle paths | 1 |
| `OBR-MASK-` | `5000..5099` | Mask obligations | 1 |
| `OBR-IR-` | `6000..6099` | Arithmetic and operator relations | 1, 5 |
| `OBR-MOE-` | `7000..7099` | Routing, attention and cache state | 1 |
| `OBR-CUDA-` | `8000..8099` | Device code and hardware evidence | 5, 6 |
| `OBR-PRVR-` | `9000..9099` | Prover and checkpoint reader | 1, 4, 5 |
| `OBR-VRFY-` | `10000..10099` | Verification | 1 |
| `OBR-EPCH-` | `11000..11099` | Epoch store and rotation | 1, 4, 5 |
| `OBR-CLI-` | `12000..12099` | Command parser | 2 |
| `OBR-FFI-` | `13000..13099` | C bridge | 2, 5, 6 |
| `OBR-AUDT-` | `14000..14099` | Audit chain | 1, 4 |

### 3.1 Assigned codes

Read each range in suffix order. “Yes” means a change in operational state can resolve the failure. The table also reserves identifiers for planned checks. An assigned number alone does not establish that a verifier implements the check.

| Prefix | Suffixes | CLI exit | Retryable | Classification in suffix order |
| :--- | :--- | ---: | :--- | :--- |
| OBR-WIRE | 001..011 | 3 | No | Short header, magic, version, profile, flags, reserved byte, missing ZK flag, payload length, malformed payload, noncanonical field limb, size cap |
| OBR-WIRE | 012..015 | 3 | No | Regime combination, section envelope, extension scalar width, UTF-8/URI |
| OBR-TRAN | 001..004 | 1 | No | Forbidden grinding, causal stage or level, numerator cap, insufficient security |
| OBR-TRAN | 005..009 | 1 | No | Incomplete lookup commitments, virtual claim batch, field or domain, sampling exhausted, invalid error or lift bound |
| OBR-SPAN | 001 | 1 | No | Integer span |
| OBR-PCS | 001..008 | 1 | No | Non-TCB regime, invalid geometry or capacity, zero queries, even/zero randomizer, root mismatch, insufficient UDR security, invalid Circle point or pole, malformed Merkle geometry |
| OBR-MASK | 001..007 | 1 | No | Repeated commitment or read, missing slot, unconsumed slot, cross-epoch or request reuse, invalid mask polynomial or payload, or packed domain below its minimum |
| OBR-IR | 001..010 | 1 | No | Quotient, RLC, batch order, RMSNorm radix, carry, booleanity, causality, selector, cut weight, midpoint |
| OBR-IR | 011 | 5 | No | Static Ziv fallback budget |
| OBR-IR | 012..016 | 1 | No | Digit range, decomposition, contraction span, batch geometry, attained maximum |
| OBR-IR | 017 | 1 | No | Invalid weight-source layout or storage regime |
| OBR-IR | 018..019 | 1 | No | Invalid checked-row gather or output-head geometry |
| OBR-IR | 020..022 | 1 | No | Invalid attention row, score interval or partition evidence |
| OBR-IR | 023 | 1 | No | Invalid public range lookup inputs or domain |
| OBR-IR | 024 | 1 | No | Invalid public Exact-CQIS operator input or static domain |
| OBR-IR | 025 | 1 | No | Native projection input, bound, exponent or finite-domain violation |
| OBR-IR | 026 | 1 | No | Served BF16 unary value outside its certified half-ULP interval |
| OBR-MOE | 001..016 | 1 | No | Tie-break, sparse tree, pushforward, cross-chunk pair, KV alignment, winner range, router attainment, lookup pole, clamped logit domain, router table or scale, pushforward geometry, routed expert source membership, public expert selector, vocabulary selector, token outside vocabulary, vocabulary lookup pole |
| OBR-MOE | 017 | 1 | No | Invalid sub-vocabulary argmax fold or tournament |
| OBR-MOE | 018..020 | 1 | No | Invalid attention tile or head mapping, noncanonical value limb, or inconsistent probability or projection claim |
| OBR-MOE | 021..026 | 1 | No | Invalid rotary geometry, Q14 coefficients, rotated lane, expected table root, NoPE query-scale schedule, or incompatible rotary arithmetic profile |
| OBR-MOE | 027..028 | 1 | No | Invalid KV geometry or checkpoint lineage |
| OBR-CUDA | 001..002 | 5 | No | INT32 reduction limit, HBM budget |
| OBR-CUDA | 003..005 | 6 | Yes | Device unavailable, kernel launch, DMA failure |
| OBR-CUDA | 006 | 6 | No | GEMV dimensions |
| OBR-CUDA | 007 | 5 | No | Hardware promotion evidence incomplete or rejected |
| OBR-PRVR | 001 | 4 | No | Entropy failure |
| OBR-PRVR | 002 | 4 | Yes | Shard checksum |
| OBR-PRVR | 003..004 | 1 | No | Prover geometry, serving semantics |
| OBR-PRVR | 005 | 4 | Yes | Host I/O |
| OBR-PRVR | 006 | 1 | No | Invalid checkpoint input or unknown tensor |
| OBR-PRVR | 007 | 5 | Yes | Checkpoint reader memory budget |
| OBR-VRFY | 001..009 | 1 | No | Sumcheck, PSC at zero, terminal identity, coupled row, query index, model codeword, witness codeword, header/statement, epoch outside statement |
| OBR-VRFY | 010..012 | 1 | No | Digit claim, verifier policy, digit decomposition |
| OBR-VRFY | 013 | 1 | No | Confidential proving or verification requested without an admitted privacy profile |
| OBR-VRFY | 020..021 | 1 | No | NC-1342 selector, F13 cut weight |
| OBR-VRFY | 025..026 | 1 | No | Native-FP midpoint, enclosure |
| OBR-EPCH | 001 | 5 | Yes | Working commitment exhausted |
| OBR-EPCH | 002 | 1 | No | Epoch rollback detected |
| OBR-EPCH | 003 | 5 | No | Certified model lifetime exhausted |
| OBR-EPCH | 004 | 4 | No | Epoch journal corrupt or backend unavailable |
| OBR-EPCH | 005 | 1 | No | Reservation, model, proof digest or epoch mismatch |
| OBR-EPCH | 006 | 5 | No | Local WAL permission required or authenticated rotation unavailable |
| OBR-CLI | 001 | 2 | No | Invalid arguments or a command unavailable in this build |
| OBR-FFI | 001..003 | 2 | No | Invalid ABI argument, unknown session handle, invalid session state |
| OBR-FFI | 004 | 5 | Yes | Caller output buffer too small |
| OBR-FFI | 005 | 6 | No | Contained boundary panic or internal failure |
| OBR-FFI | 006 | 5 | Yes | Session resource limit |
| OBR-AUDT | 001 | 1 | No | Audit record, chain or expected checkpoint mismatch |
| OBR-AUDT | 002 | 4 | No | Audit sink I/O failure or poisoned writer |

---

The [registry test](../../crates/oboro-core/tests/error_registry.rs) checks every assignment in both directions, including numeric values, process exits and retry flags. Keep the table and [Rust definitions](../../crates/oboro-core/src/error.rs) in the same change.

```sh
cargo test --locked --offline -p oboro-core --test error_registry
```
