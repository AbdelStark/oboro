# Changelog

Cargo versions identify the software release. The version byte in an OBRO proof or OBRM manifest identifies its wire schema. The reference baseline below is dated by its source commit. [Release and versioning policy](docs/spec/16-release-and-versioning.md)

## Unreleased

### Added

- Added public two-token Llama 3.1 8B proving and checkpoint-free CPU replay with authenticated causal attention and position-one RoPE. [#187](https://github.com/AbdelStark/oboro/issues/187)

- Added public active-expert Maverick singleton proving and checkpoint-free CPU replay against independently authenticated raw model and projection registries. [#185](https://github.com/AbdelStark/oboro/issues/185)

- Added the full 48-block public BF16 Maverick witness generator, including checked expert-bank extraction, active routing and exact CPU checks for all H100 projection outputs. [#183](https://github.com/AbdelStark/oboro/issues/183)

- Added full public Llama 3.1 8B singleton proving on CUDA and checkpoint-free CPU replay against an independently pinned model registry. [#181](https://github.com/AbdelStark/oboro/issues/181)

- Added portable public BF16 projection receipts with a separately authenticated registration entry and a checkpoint-free CPU replay command. [#179](https://github.com/AbdelStark/oboro/issues/179)

- Added a public singleton Llama 3.1 8B witness generator that checks every GPU projection output against a CPU exact-dot oracle through all 32 blocks and the vocabulary head. [#177](https://github.com/AbdelStark/oboro/issues/177)

- Added public verification from a selected Llama token through its registered embedding and first BF16 RMSNorm to every layer-zero Q output. [#175](https://github.com/AbdelStark/oboro/issues/175)

- Added a public BF16 projection proof that checks all rounded outputs against registered signed weight digits, with a CUDA example on the complete Llama 3.1 8B layer-zero query projection. [#173](https://github.com/AbdelStark/oboro/issues/173)

- Added recursive public Circle openings over two to nine levels and a CUDA example that opens the complete Llama 3.1 8B layer-zero query-projection weight tensor. [#171](https://github.com/AbdelStark/oboro/issues/171)

- Added a provisional mask-prefix Circle row layout with cumulative opening capacity and checked logical weights. [#167](https://github.com/AbdelStark/oboro/issues/167)
- Added complete multi-shard BF16 Llama 3.1 8B checkpoint inventory inspection. [#169](https://github.com/AbdelStark/oboro/issues/169)

- Added a public two-level Circle opening that authenticates a reduced inner product across different Circle domains. [#165](https://github.com/AbdelStark/oboro/issues/165)

- Added the public Circle terminal fold check for both extension fields. [#163](https://github.com/AbdelStark/oboro/issues/163)

- Added canonical six-section proof and three-section manifest codecs, independent statement anchoring, and CLI inspection for the public single-matrix format (RFC-0001). [#77](https://github.com/AbdelStark/oboro/pull/77) · [#91](https://github.com/AbdelStark/oboro/pull/91) · [#94](https://github.com/AbdelStark/oboro/pull/94)
- Added public token binding, host projection validation, and an isolated C and Python serving adapter. The adapter verifies the public single-matrix fixture (RFC-0014). [#138](https://github.com/AbdelStark/oboro/pull/138) · [#142](https://github.com/AbdelStark/oboro/pull/142) · [#144](https://github.com/AbdelStark/oboro/pull/144)
- Added Hopper contractions, Circle transforms, salted hashing and authenticated disk-backed codeword reads. The hardware qualification command records missing or failed gates (RFC-0010). [#153](https://github.com/AbdelStark/oboro/pull/153) · [#155](https://github.com/AbdelStark/oboro/pull/155) · [#157](https://github.com/AbdelStark/oboro/pull/157) · [#159](https://github.com/AbdelStark/oboro/pull/159)
- Added annotated-tag dry-run packaging, V1 public artifact compatibility checks, SHA-512 checksums, and an SPDX inventory. [#162](https://github.com/AbdelStark/oboro/pull/162)

### Changed

- The verifier can use runtime-selected SHA-512 compression and optional parallel Q44 authentication after the transcript fixes its queries. Its default build remains portable (RFC-0002). [#103](https://github.com/AbdelStark/oboro/pull/103) · [#161](https://github.com/AbdelStark/oboro/pull/161)

### Deprecated

None.

### Removed

- Removed `Transcript512::absorb_m31` and the `oboro_cli` functions `print_models_report`, `print_flashprove_comparison` and `run_end_to_end_demo`. Nothing called them. Absorb a base-field element with `absorb_bytes`, and run the reports through `oboro_cli::run`. [#223](https://github.com/AbdelStark/oboro/pull/223)

### Fixed

- A durable file-backed epoch store now checks the expected epoch when reserving, burns interrupted reservations, and quarantines uncertain writes on a trusted local filesystem (RFC-0012). [#149](https://github.com/AbdelStark/oboro/pull/149)

### Security

- **[SECURITY]** Strict verification rejects confidential claims for the public single-matrix proof. Applications checking disclosed data must explicitly select the public fixture policy (RFC-0004). [#90](https://github.com/AbdelStark/oboro/pull/90)
- **[SECURITY]** The World B threshold uses the probability bound for acceptance. Policy 3 accounting includes both committed tables and enforces the PCS cutoff (RFC-0002, RFC-0003). [#83](https://github.com/AbdelStark/oboro/pull/83) · [#86](https://github.com/AbdelStark/oboro/pull/86)

## 0.1.0 - 2026-12-03

### Added

- Established the reference workspace with M31 extension arithmetic, the linear SHA-512 transcript, single-matrix contraction proving and verification, CPU model planners, and the original constructive negative controls. The prototype payload predates the canonical section envelopes. [Initial source](https://github.com/AbdelStark/oboro/commit/a9e1e4fb4646da42676bdc22738ded0db79b79c9) · [#1](https://github.com/AbdelStark/oboro/pull/1)
