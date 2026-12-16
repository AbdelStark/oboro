# Protocol and engineering decisions

[Documentation](../README.md) / RFCs

An RFC records a design and its constraints. **Accepted** means the design is settled for its milestone. Check the [implementation map](../roadmap/IMPLEMENTATION.md) for what runs and the [measurement records](../measurements/README.md) for what was timed.

## How a public receipt works

Start with the [public BF16 joint opening](RFC-0009-public-bf16-joint-opening.md). This amendment shares the number 0009 with the native arithmetic proposal. The opening explains how one weight tile can authenticate many projection outputs. The later experiments vary what the prover sends.

| Question | Read |
| :--- | :--- |
| How can the prover send the rounded output alone? | [0015 · Rounding argument](RFC-0015-succinct-bf16-rounding-argument.md) |
| Could different tiles share an opening? | [0016 · Cross-tile batching](RFC-0016-cross-tile-batched-obpo.md) |
| How do we keep large rounding arguments within bounds? | [0017 · Windows](RFC-0017-windowed-bf16-rounding.md), [0018 · Range products](RFC-0018-public-range-products.md), [0019 · Opening schedules](RFC-0019-public-opening-schedules.md) and [0020 · Sparse carries](RFC-0020-sparse-public-carries.md) |
| When can a prover omit low-order digits? | [0021 · Input slices](RFC-0021-public-input-slices.md) and [0022 · Grouped sums](RFC-0022-grouped-public-diagonals.md) |
| Can each output retain a different set of digits? | [0023 · Indexed diagonals](RFC-0023-indexed-public-diagonals.md) |
| What changes when several replies share a proof? | [0024 · Indexed sessions](RFC-0024-indexed-public-sessions.md) |

RFCs 0015 through 0024 belong to the v0.5 proposals and experiments. Some have working prototypes. The [format table](../NAMING.md#llama-31-evidence) identifies the versions used in measured sessions. An experimental version is specific to its protocol.

## Accepted designs by milestone

### v0.2 · Common primitives

| RFC | Decision |
| :--- | :--- |
| [0001 · Wire formats](RFC-0001-wire-formats-obro-obrm.md) | How the proof and model envelopes identify their contents |
| [0002 · Fields and transcript](RFC-0002-field-tower-and-linear-transcript.md) | Where challenges live and when they can be sampled |
| [0003 · Circle-Ligerito](RFC-0003-circle-ligerito-policy3-pcs.md) | How coefficient commitments open under strict Policy 3 |
| [0004 · Mask ledger](RFC-0004-mask-ledger-and-zero-materialization-zk.md) | How to track single-use masks for virtual columns |
| [0011 · Rust API and errors](RFC-0011-rust-public-api-and-error-taxonomy.md) | Which crates own public types, checks and failures |

### v0.3 · Shared work and model state

| RFC | Decision |
| :--- | :--- |
| [0005 · Weight access](RFC-0005-single-pass-weights-and-batch-regimes.md) | What a cached codeword or synchronized batch can save |
| [0006 · Maverick](RFC-0006-maverick-moe-and-vocab-crossovers.md) | How routed experts and vocabulary lookups scale |
| [0007 · Attention](RFC-0007-long-context-attention-irope-and-dlsm-kv.md) | Where causality, local rotary positions and cache boundaries apply |

### v0.4 · Model semantics and tests

| RFC | Decision |
| :--- | :--- |
| [0008 · Integer nonlinearities](RFC-0008-exact-cqis-waterfalls-and-bdt-gkr.md) | How to reduce exact integer operators to checked identities |
| [0009 · Native arithmetic](RFC-0009-native-fp-ziv-single-rounding.md) | When a floating-point interval fixes a unique output |
| [0013 · Negative controls](RFC-0013-constructive-negative-control-harness.md) | How to demonstrate rejection of a specific invalid witness |
| [0014 · Model certification](RFC-0014-model-certification-and-serving-bridge.md) | Which checkpoint, trace and I/O a verifier can rely on |

### v1.0 · Hardware and operations

| RFC | Decision |
| :--- | :--- |
| [0010 · GPU kernels](RFC-0010-gpu-prover-kernels-and-hbm-streaming.md) | Which arithmetic bounds and memory budgets apply to GPU work |
| [0012 · Observability and epochs](RFC-0012-zk-safe-observability-and-epoch-state.md) | Which values may be logged and how to prevent epoch reuse |

## Cite the right project

A bare RFC link in this directory names an Oboro proposal. Prefix historical citations with `Stele RFC`. In particular, Stele RFC-0008 covers lookup costs, Stele RFC-0014 covers an HBM budget, Stele RFC-0021 covers integer semantics and Stele RFC-0026 covers lookup challenges. Identical numbers in Oboro describe different decisions.

## Writing or amending an RFC

Allocate the next unused four-digit number and add the file to this index in the same pull request. Link the full filename. A new RFC starts as **Draft** and moves to **Proposed** when ready for review. **Accepted** fixes the design. **Implemented** requires the specified unit, integration and rejection tests to pass. **Superseded** links to its replacement. **Withdrawn** records why work stopped.

Use this template for a new RFC. Specify concrete signatures, byte offsets, bounds and errors. Keep unresolved choices under Open Questions with an owner and milestone. Do not leave placeholder decisions elsewhere.

```markdown
# RFC-NNNN: <Title>

- Status: <Draft | Proposed | Accepted | Implemented | Superseded | Withdrawn>
- Authors: @<handle>
- Created: YYYY-MM-DD
- Target milestone: <v0.2 | v0.3 | v0.4 | v0.5 | v1.0>

## Summary
## Motivation
## Goals
## Non-Goals
## Proposed Design
## Alternatives Considered
## Drawbacks
## Migration / Rollout
## Testing Strategy
## Open Questions
## References
```

Before accepting or amending a design, check the six [engineering invariants](../../AGENTS.md). Cover the security and arithmetic profiles, transcript ordering, integer span, mask ownership, constructive rejection tests and the distinction between measured and modeled costs. Use `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }` for a roofline.

A breaking change to an implemented, released interface needs a new RFC. A change to the proof or manifest framing also needs a protocol version bump under [RFC 0001](RFC-0001-wire-formats-obro-obrm.md).
