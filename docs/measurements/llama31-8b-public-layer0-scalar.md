# Reproduce the layer-zero scalar receipt sweep

This experiment starts from public residual rows for 1, 8 or 32 positions in one fixed Llama 3.1 8B prefix. For each position the verifier checks seven projection roles and recomputes the complete first decoder block, including causal attention. The authenticated result is the complete ordered sequence of BF16 residual words. [Inputs, output digests and trials](llama31-8b-public-layer0-scalar.json)

1. Select source `d992fb2ebaca683337fc0563bd8adb08d0e97a31` and the four release shards and registered salts from the [two-position registry](llama31-8b-public-pair-proof.json). The ten layer-zero tiles use slots zero through six. Retain the registrar's public registry SHA-512 independently. Use the fixed prefix in [the tokenizer fixture](../../tests/fixtures/llama31-block-prefix.json).
2. On a CPU node run the independent reference under Python with NumPy 2.1.3. Supply the pinned tokenizer and prior two-position oracle. This generates OBBI bytes and an expected output digest for each length, each position's residual and trace digests, and inputs and outputs for all seven projection roles.

   ```sh
   OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 MKL_NUM_THREADS=3 \
     python3 scripts/llama31-block-oracle.py MODEL_DIR ORACLE_DIR \
     --tokenizer TOKENIZER_JSON --pair-oracle TWO_POSITION_ORACLE_JSON --captures
   ```

3. Use Rust 1.90.0 and set `OBORO_CUDA_ARCH=sm_90a` on the issuer build host. Build the CUDA issuer and the CPU-only verifier from the same commit, in separate target directories.

   ```sh
   cargo build --locked --offline --release -p oboro \
     --features cuda,simd-sha512 --example prove_llama_singleton
   cargo build --locked --offline --release -p oboro --no-default-features \
     --features verifier-only,simd-sha512 --example replay_llama_pair
   ```

4. Allocate one H100 NVL, 16 CPUs and 58 GiB for each fresh trial. Copy the chosen OBBI to `RUN/public/input.bin` and the pinned model registry to `RUN/public/registry.bin`. Re-read and hash the seven physical BF16 tensor spans, ten registered salt files and the cohort's captures before starting the timer. Launch four simultaneous processes on disjoint CPU sets with half-open slot ranges `[0,4)`, `[4,5)`, `[5,6)` and `[6,7)`. Each covers all T positions.

   ```sh
   prove_llama_singleton block RUN PRIVATE_REGISTRATION ORACLE_DIR/captures \
     REGISTRY_SHA512 OBBI_SHA512 0 T SLOT_FIRST SLOT_END SHARD1 SHARD2 SHARD3 SHARD4
   ```

5. End the warm timer when all four processes have closed their outputs. Hash and transfer the public package to an independent CPU node. Match every received file's SHA-256 and length against its issuer manifest. Start the verifier with its externally supplied input and expected output pins.

   ```sh
   replay_llama_pair block PUBLIC_DIR REGISTRY_SHA512 OBBI_SHA512 EXPECTED_RESIDUALS_SHA512
   ```

6. Compare the receiver's full vectors of residual and execution-trace hashes to the independent reference at every position. Retain the result and resource measurements for each trial. The order used was a T=1 warmup, then `[1,8,32]`, `[8,32,1]` and `[32,1,8]`, always with empty receipt directories. On an honest T=8 package apply the four independent mutations recorded in the results, then recheck the original package.

Wall time covers all four worker processes. Per-phase counters sum overlapping worker intervals. GPU allocation, transport and checkpoint-free CPU replay have separately recorded Slurm jobs. The one-second board samples cover GPU busy percentage, total board memory and power. [Raw evidence identifiers and measurements](llama31-8b-public-layer0-scalar.json)
