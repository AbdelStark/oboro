# Security policy

## Reporting privately

To request a confidential channel, open a GitHub issue titled **Private security contact requested**. Provide a way for the maintainer to contact you privately, such as a temporary email alias. Keep the issue body limited to that contact information. Before sending details, ask the repository owner to confirm the private responder’s account or key on the contact-only issue. Match that identity on the private channel. If GitHub shows a **Report a vulnerability** button for this repository, you can send the report directly through that form. [Contact the maintainers](https://github.com/AbdelStark/oboro/issues/new) · [Repository security page](https://github.com/AbdelStark/oboro/security)

In the private report, identify the affected commit or release, the entry point, the expected security property, the observed behavior and its impact. Include the operating system and feature flags when relevant. A small synthetic fixture or a redacted diagnostic code is sufficient to start triage. Keep production tokens, model weights, activations, blinding randomness, salts, credentials and customer proofs out of the report.

## Supported code

Maintainers triage findings on `main`, currently the 0.1 reference implementation. Include the commit ID when reporting from a checkout. For an older revision, identify the earliest affected version you know and whether the behavior persists on `main`. Fixes target `main`. Security advisories identify affected revisions, the first fixed revision and any available release or mitigation. The [public inference verifier](docs/verification.md) checks model replies. The confidential protocol remains a research target. [Implementation status](README.md) · [Release policy](docs/spec/16-release-and-versioning.md)

## Security boundaries

- **Verification and arithmetic.** Report acceptance of an invalid statement, a transcript or commitment ordering error, insufficient PCS or soundness accounting, or a mismatch between the admitted arithmetic profile and the inference relation. Include how the verifier obtained its expected public manifest and statement. The public matrix fixture checks a limited relation. The strict verifier rejects requests for the unavailable confidential relation. [Public statement and threat model](docs/spec/01-statement-and-threat-model.md)
- **Privacy.** Report disclosure through proof bytes, mask reuse, output, logging or diagnostics beyond the declared public data for the selected mode. The BF16 reply verifier exposes tokens, intermediate evidence and parts of the weights. Public Maverick receipts also disclose routing decisions. Closed-weight transcript privacy requires evidence for the entire joint view, including repeated openings. [Security engineering](docs/spec/13-security-engineering.md)
- **Epoch reuse.** Tier A (`CrashOnly`) targets process and power-loss recovery. Restoring the VM and its local journal together restores both to an older state. The Tier B/C designs require an authenticated monotonic hardware counter or an external authority outside the snapshot boundary. Report the store, failure sequence and which authority survived. [Epoch threat model](docs/rfcs/RFC-0012-zk-safe-observability-and-epoch-state.md)
- **Availability and host interfaces.** Report hostile artifacts that exceed documented memory or work caps, unbounded allocations, panics across an ABI boundary, or unsafe behavior on supported inputs. Include the declared and actual lengths and public operation when possible. [Error model](docs/spec/11-error-model.md)
- **Hardware evidence.** A security report can concern a backend producing a different result, skipping a required check or exposing private material. Numerical rooflines and CPU emulation carry the `DerivedRoofline` evidence classification. A `MeasuredHardware` claim requires the specified hardware promotion evidence. [Performance budget](docs/spec/15-performance-budget.md)

## Response and coordinated disclosure

Maintainers aim to acknowledge the initial contact within **three business days**, give an initial assessment within **seven business days** of receiving sufficient private details, and update the reporter at least every **14 calendar days** while an accepted report remains open. If the first contact receives no response, follow up on the contact-only issue with its date.

The maintainer and reporter agree on mitigations, credit and a publication date privately. The disclosure target is **90 calendar days from receipt of sufficient details**, with earlier notice for active harm or an available fix. Record any agreed extension and its reason. Publish the affected and fixed revisions, impact and operator action in the advisory. A previously exposed secret can require rotation or retirement even after the code is fixed. [Security advisories](https://github.com/AbdelStark/oboro/security/advisories)
