# Oboro documentation

[Project home](../README.md) · [Run locally](USAGE.md) · [Measurements](measurements/README.md) · [Specification](../SPEC.md)

Start with [one token](architecture.md#where-the-first-reply-token-comes-from). The verifier has checked 511 prompt positions. It now has to decide whether the first reply token follows from the model. That example connects the transformer, the receipt and the trust placed in the registrar.

## Choose a question

| I want to understand… | Read first | Then try |
| :--- | :--- | :--- |
| What the model actually computed | [Trace a position through attention and the MLP](architecture.md) | [Compare next-token decisions with two serving engines](measurements/llama31-8b-fidelity/RESULTS.md) |
| What an outside auditor learns | [What a verified reply means](verification.md) | [Identify the trusted inputs and public data](spec/01-statement-and-threat-model.md) |
| Why verification works | [Turn a BF16 dot product into a polynomial](verification.md#from-floating-point-to-integer-sums) | [Derive the joint opening](rfcs/RFC-0009-public-bf16-joint-opening.md#source-layout-and-the-single-opening) |
| How much the proof costs | [Read the H100 and H200 tables](measurements/README.md) | [Recompute the H100 figures locally](measurements/README.md#recalculate-the-h100-table) |
| How other provers differ | [Compare Oboro, FlashProve and SASH](comparison.md) | [Check what each guarantee covers](comparison.md#which-verifier-does-the-guarantee-cover) |
| How to check a proof | [Prove one matrix product](USAGE.md#prove-one-matrix-product) | [Make verification fail](USAGE.md#change-the-question) |

## What runs today

- The [public Llama 3.1 session](architecture.md#two-passes-over-the-same-evidence) checks up to five replies together. Each has up to 512 prompt and 512 reply tokens.
- The [public Maverick experiment](measurements/README.md#one-maverick-token) checks one text position, including the selected experts. The route is visible.
- The [local matrix example](USAGE.md) exercises the Rust CLI and proof format without downloading a model. It has a smaller statement than either model run.

The [roadmap](roadmap/IMPLEMENTATION.md) separates these results from the confidential design. Use public inputs and public weights. Read the [security policy](../SECURITY.md) before sharing any artifacts.

## Technical reference

| Resource | What belongs there |
| :--- | :--- |
| [Specification](../SPEC.md) | Relations, arithmetic bounds, security targets and implementation contracts |
| [RFCs](rfcs/README.md) | Design decisions, concrete reductions and format proposals |
| [Formal work](../formal/README.md) | Proof obligations, assumptions and executable checks |
| [Experiment index](measurements/experiments.md) | Reproduction notes, individual runs and earlier designs |
| [Glossary](spec/17-glossary.md) and [file formats](NAMING.md) | Terms, public type names and the magic bytes on disk |
| [Contributing](../CONTRIBUTING.md) | Build commands, crate dependencies and requirements for a change |
