# `OBRY` v2 Served BF16 Output Entropy Study & Canonical Codec Benchmark (`agent-dev-01`)

- **Evidence Class (measurements)**: `cpu_host_surrogate` (`measured_hardware_claims_permitted: false`)
- **Evidence Class (5-reply Llama 3.1 8B Stage A projections)**: `DerivedRoofline { measured_hardware_claims_permitted: false }`
- **Host**: `agent-dev-01` (16-core AMD EPYC-Milan, AVX2 + SHA-NI, single-core `--release` timing, best of 21 iterations with `--features proving,simd-sha512`, `RUSTFLAGS="-C target-cpu=native"`)
- **Benchmark source**: [`crates/oboro/examples/obry_entropy_bench.rs`](../../crates/oboro/examples/obry_entropy_bench.rs)
- **Machine-readable output**: [`docs/measurements/obry-bf16-entropy-cpu-surrogate.json`](./obry-bf16-entropy-cpu-surrogate.json)
- **Implementation**: [`crates/oboro/src/public_bf16_projection/obry_packed.rs`](../../crates/oboro/src/public_bf16_projection/obry_packed.rs) (`#![forbid(unsafe_code)]`, zero external crates)

## 1. Motivation (Answering the RFC-0015 Open Question)

Under Stage A of [RFC-0015](../rfcs/RFC-0015-succinct-bf16-rounding-argument.md), deleting `OBPC` v2 diagonal frames leaves raw served BF16 outputs (`OBRY` v1, `15.391 GB` across 5 Llama 3.1 8B replies) as **81–82%** of the total Stage A receipt (`~18.68–19.12 GB`). RFC-0015 explicitly posed the question of whether a canonical lossless bitplane encoding (`OBRY` v2) can save `>= 10%` (`>= 1.5 GB`) without regressing CPU headroom.

Real Llama 3.1 8B layer-0 served projection outputs (`docs/measurements/llama31-8b-layer0-q/served-default.bf16`, `4,096` BF16 words) expose massive structural redundancy in the 8-bit BF16 exponent plane:

| Bitplane | Raw Bits | Empirical Entropy (`served-default.bf16`) | Redundancy |
|---|---:|---:|---:|
| Sign (`bit 15`) | `1.000` | `1.0000` | `0.000` |
| Exponent (`bits 14..7`) | `8.000` | **`2.7018`** | **`5.298` bits** (`88.84%` in top-5 exponents `124..=128`) |
| Mantissa (`bits 6..0`) | `7.000` | `6.9427` | `0.057` |
| Split bitplane floor `H(sm) + H(exp)` | `16.000` | **`10.6249`** | **`-33.59%`** |

Splitting each BF16 word into raw byte `sm = ((w >> 8) & 0x80) | (w & 0x7f)` (`8` bits, untouched) and exponent `exp = (w >> 7) & 0xff` (`0..=254`, finite-only) captures virtually all compressible entropy without touching the nearly uniform mantissa bits.

## 2. Canonical `OBRY` v2 Wire Specification

- **Frame header**: 16-byte standard `OBRY` header (`b"OBRY"`, `version = 2` or fallback `version = 1`, `reserved = [0, 0, 0]`, `LE64(payload_len)`).
- **Transcript / Pass-1–Pass-2 digest domain**: 4-run parallel SHA-512 under `OBORO-OBRY-frame-v2` (`obry_v2_frame_digest`), strictly domain-separated from `OBORO-OBRY-frame-v1`.
- **Anti-decompression-bomb invariant**: Both `encode_obry_v2_into` and `decode_obry_v2_into` enforce `HEADER_BYTES + 2 * P * R <= cap` **before** allocating or decoding.
- **Bit-exactness & finiteness**: All 256 non-finite BF16 bit patterns (`exp == 255`) are rejected fail-closed on both encode and decode. Signed zero `-0.0` (`0x8000`) is strictly distinguished from `+0.0` (`0x0000`) and preserved bit-for-bit.
- **Blocks**: Contiguous blocks of `BLOCK_WORDS = 256` words (final block `1..=256` words). Each block starts with a 1-byte tag (`0..=16`; `17..=255` reserved and rejected fail-closed):
  - `tag == 0`: `AllPlusZero` (`0x0000`, `1` B total).
  - `tag in 1..=8`: Dense inner mode `inner = tag - 1`:
    - `0`: `Raw` LE16 finite words (`1 + 2n` B).
    - `1`: `ConstExp` (`[tag][exp: u8][sm: n B]`).
    - `2..=4`: `Window` sliding-window delta-escape (`low = 2, 3, 4`; `span = 3, 7, 15`; `[tag][e_min][sm][codes][esc_exps]`).
    - `5..=7`: `Rice` split-stream Escaped Rice (`k = 0, 1, 2`; `Q_ESC = 8`; `[tag][base][sm][low_bits][unary][esc_exps]`, with `low_bits = 0` pinned canonically on escaped rows).
  - `tag in 9..=16`: `SparsePlusZero` (`[tag][nz_bitmap: ceil(n/8) B][inner payload for nz != 0x0000 words]`, requiring `1 <= nz < n` and rejecting `+0.0` inside the nonzero stream).
- **Strict Global Bijection**: Deterministic tie-breaking (`smallest tag`, `smallest e_min`, `smallest base`), zero trailing padding bits on every bit-packed stream, `select_block_mode(decoded).0 == parsed_mode`, `v2.len() < raw_total`, and rejection of `OBRY` v1 fallback whenever canonical `OBRY` v2 is strictly shorter. Every accepted byte sequence satisfies `encode_obry_v2(decode_obry_v2(bytes)) == bytes`.

## 3. Empirical CPU-Host Results (`agent-dev-01`, `cpu_host_surrogate`)

| Dataset | `H(exp)` | `H(sm)+H(exp)` | `OBRY` v2 b/w | Saved vs v1 | Ver | Enc (raw MB/s) | Dec (raw MB/s) | Hash Speedup |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|
| `RealL0-Q-served-default` | `2.702` | `10.625` | `10.898` | **`-31.88%`** | `v2` | `583.8` | `779.6` | `1.47x` |
| `RealL0-Q-served-after-rmsnorm` | `2.704` | `10.630` | `10.904` | **`-31.85%`** | `v2` | `580.5` | `779.6` | `1.45x` |
| `RealL0-Q-served-fp32` | `2.704` | `10.633` | `10.897` | **`-31.90%`** | `v2` | `564.9` | `743.5` | `1.46x` |
| `RealL0-RMSNorm-out` | `3.796` | `11.711` | `12.057` | **`-24.64%`** | `v2` | `798.5` | `754.8` | `1.32x` |
| `RealL0-Input` | `3.797` | `11.708` | `12.057` | **`-24.64%`** | `v2` | `796.3` | `754.0` | `1.33x` |
| `Synth-Llama8B-Q` (`9.52%` wt) | `2.551` | `10.522` | `10.811` | **`-32.43%`** | `v2` | `683.5` | `680.2` | `1.47x` |
| `Synth-Llama8B-KV` (`4.76%` wt) | `2.538` | `10.506` | `10.820` | **`-32.37%`** | `v2` | `756.6` | `732.4` | `1.47x` |
| `Synth-Llama8B-O` (`9.52%` wt) | `2.541` | `10.511` | `10.811` | **`-32.43%`** | `v2` | `769.9` | `736.8` | `1.47x` |
| `Synth-Llama8B-Gate` (`33.33%` wt) | `2.548` | `10.519` | `10.868` | **`-32.08%`** | `v2` | `735.6` | `732.0` | `1.47x` |
| `Synth-Llama8B-Up` (`33.33%` wt) | `2.540` | `10.511` | `10.824` | **`-32.35%`** | `v2` | `753.4` | `750.1` | `1.48x` |
| `Synth-Llama8B-Down-HeavyTail` (`9.52%` wt) | `2.786` | `10.757` | `11.001` | **`-31.24%`** | `v2` | `727.8` | `715.5` | `1.45x` |
| **Llama 3.1 8B 6-Role Weighted** | — | **`10.538`** | **`10.853`** | **`-32.17%`** | **`v2`** | **`737.0`** | **`726.8`** | **`1.47x`** |
| `Synth-Llama8B-LmHead-Logits` | `2.538` | `10.508` | `10.807` | `-32.45%` | `v2` | `715.1` | `765.2` | `1.47x` |
| `Synth-Sparse50-PlusZero` | `2.268` | `7.225` | `6.463` | `-59.60%` | `v2` | `294.8` | `719.7` | `2.45x` |
| `Synth-ConstExp-Band` | `0.000` | `7.998` | `8.063` | `-49.61%` | `v2` | `2,634.1` | `16,717.3` | `1.96x` |
| `Stress-UniformFinite-FallbackV1` | `7.993` | `15.992` | `16.000` | `0.00%` | `v1` | `158.5` | `167.6` | `1.00x` |

- **Within `0.315` bits/word of theoretical bitplane Shannon entropy** (`10.853` vs `10.538 b/w`; `0.274 b/w` gap on real `served-default.bf16`).
- **4-run parallel SHA-512 frame hashing accelerates by `1.47x`** (`2,041.0` vs `1,390.6` raw MB/s) directly from hashing `32%` fewer bytes.

## 4. Analytical Stage A 5-Reply Projection (`DerivedRoofline`)

> `EvidenceClass::DerivedRoofline { measured_hardware_claims_permitted: false }` — analytical scaling of CPU-host rates onto RFC-0015 Stage A's `15.391 GB` (`3.078 GB/reply`) 5-reply Llama 3.1 8B served-output volume.

- **Served-output wire bytes**: `15.391 GB` (`OBRY` v1) -> **`10.440 GB`** (`OBRY` v2, role-weighted **`-4.951 GB` / `-32.17%`**; `10.484 GB` at the real Layer-0 Q rate) — **> 3.2x** the RFC-0015 `>= 10%` (`>= 1.5 GB`) threshold.
- **CPU budget per reply (`3.078 GB` raw)**:
  - Single-core encode: `4.18 s` (`~0.52 s` wall across 8 cores), offset by `-0.71 s` saved on single-core 4-run SHA-512 -> **`+3.47 CPU-s/reply` net** (`~2.5%` of the 140 CPU-s H100 host headroom).
  - Single-core decode (with full canonical bijection verification): `4.24 s` (`~0.53 s` wall across 8 cores), offset by `-0.71 s` saved on SHA-512 -> **`+3.53 CPU-s/reply` net**.
- **Combined Stage A 5-reply receipt (`DerivedRoofline`)**: `10.44 GB` (`OBRY` v2) + `2.18 GB` (`OBPO` v4/v5 compact L0+31-bit openings, PR #254) + `0.51 GB` (`OBRS` v1 `c22`) + `0.11 GB` (manifests/headers) = **`~13.24 GB`** (down from `18.68 GB` raw Stage A and `119.44 GB` on `main`, a **`~9.02x`** total receipt reduction).
