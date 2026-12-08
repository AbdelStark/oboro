# Canonical M31 scaling in the public CPU verifier

The single-core verifier accepted the same 61,301,104,640-byte H200 proof before and after the field change. The original build took 1,918.39 seconds and the optimized build took 1,679.25 seconds. Both produced identical 10,167,554-byte native outputs, including every winner, full-vocabulary digest and all 32,736 per-layer state and trace digest pairs. The original proof also verified on a physically independent Apple M4 Max. [Timings and hashes](llama31-8b-h200-m31-scaling.json)

In one ten-second Apple CPU sample during recursive opening verification, 2,753 of 7,636 stacks ended in degree-16 scaling or its inner iterator. The arithmetic change uses the bound on a product of two canonical M31 elements. With $p=2^{31}-1$, the product is at most $(p-1)^2$. Adding its low 31 bits to its high bits gives at most $2p-3$. A single conditional subtraction produces the canonical residue. The degree-16 implementation scales the four quartic coefficients in tower order.

| Exact scale-and-add implementation | Median seconds, 25,165,824 calls |
|---|---:|
| Original | 0.7881 |
| Bounded product reduction | 0.4055 |
| Explicit quartic scales with inlining | 0.4756 |
| Combined | 0.3212 |

The 256-column loop follows `reduced_weights` on deterministic full-width inputs. An Intel Xeon Platinum 8568Y+ executed one warmup and four timed trials of each variant on logical CPU 174. The execution order rotated across positions. Every running coefficient contributed to the same SHA-512 output in all 20 executions. Run `cargo run --release --locked --offline -p oboro-core --example measure_ext16_scale` with an external `CARGO_TARGET_DIR` to reproduce the loop. Copy the same example into the historical checkout when reproducing the baseline. [Benchmark source](../../crates/oboro-core/examples/measure_ext16_scale.rs)

| Original v1 proof on logical CPU 175 | Receiver commit | Native elapsed, s | Adapter elapsed, s | Peak RSS, GiB |
|---|---|---:|---:|---:|
| Baseline | `dda753b` | 1,918.39 | 1,919.69 | 0.57 |
| Candidate | `8381811` | 1,679.25 | 1,680.56 | 0.57 |

Both executables used serial verification, direct indexed USTAR reads and the same Rust 1.89.0 compiler. The original ran first, followed by the candidate on the same core. Other verification jobs and off-host archival shared server storage. Each build has one full-proof observation with ordinary OS cache retention. Controlled cold-cache runs and a repeated steady-state timing distribution remain unmeasured. [Reproduction procedure](llama31-8b-adapter-verify.md)
