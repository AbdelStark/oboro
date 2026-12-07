FROM rust@sha256:c9ac3fa8945b61dede1e4500d25028aa8fd8a8fe46365fcf9c0422f8d999b9b0 AS rust
FROM pytorch/pytorch@sha256:0cf3402e946b7c384ba943ee05c90b4c5a4a05227923921f2b0918c011cfaf56 AS toolchain
COPY --from=rust /usr/local/rustup/toolchains/1.89.0-x86_64-unknown-linux-gnu/ /opt/rust/
ENV PATH=/opt/rust/bin:/opt/conda/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin CARGO_TARGET_DIR=/tmp/target
FROM toolchain AS compiler
# x86-64-v3 (AVX2) cuts issuance by a tenth with identical claims; check-runtime.py refuses older CPUs.
ENV CARGO_HOME=/tmp/cargo RUSTC=/opt/rust/bin/rustc RUSTDOC=/opt/rust/bin/rustdoc RUSTFLAGS="--sysroot /opt/rust -C target-cpu=x86-64-v3"
WORKDIR /opt/oboro/src
ADD source.tar .
RUN OBORO_CUDA_ARCH=sm_90a cargo build --offline --locked --release -j2 -p oboro --features cuda,simd-sha512 --example prove_llama_singleton && \
    cp /tmp/target/release/examples/prove_llama_singleton /opt/oboro/issuer && \
    cargo build --offline --locked --release -j2 -p oboro --no-default-features --features verifier-only,simd-sha512,parallel-reply --example replay_llama_pair && \
    cp /tmp/target/release/examples/replay_llama_pair /opt/oboro/receiver
# bf16_forward.cu includes bf16_gemv.cu: one library serves both numerical paths.
RUN nvcc -arch=sm_90 -std=c++17 -O3 --ftz=false -Xcompiler -fPIC --shared scripts/fidelity/bf16_forward.cu -o /opt/oboro/bf16_gemv.so

FROM pytorch/pytorch@sha256:0cf3402e946b7c384ba943ee05c90b4c5a4a05227923921f2b0918c011cfaf56
WORKDIR /opt/oboro
COPY --from=compiler /opt/oboro/issuer /opt/oboro/receiver /opt/oboro/bf16_gemv.so ./
COPY --from=compiler /opt/oboro/src/scripts/inferenceproofs-adapter.py /opt/oboro/src/scripts/inferenceproofs-verify.py /opt/oboro/src/scripts/llama31-h200-session.py /opt/oboro/src/scripts/llama31-l1-numeric.py /opt/oboro/src/scripts/llama31-l1-batch.py /opt/oboro/src/scripts/llama31-device-generate.py /opt/oboro/src/scripts/llama31-kv-step-oracle.py /opt/oboro/src/scripts/llama31_l1_capture.py /opt/oboro/src/scripts/llama31_l1_model_pins.py /opt/oboro/src/scripts/llama31_block_arithmetic.py /opt/oboro/src/scripts/llama31_block_rope.py ./src/scripts/
COPY --from=compiler /opt/oboro/src/scripts/fidelity/canonical.py /opt/oboro/src/scripts/fidelity/canonical_ops.py /opt/oboro/src/scripts/fidelity/canonical_linear.py /opt/oboro/src/scripts/fidelity/observations.py ./src/scripts/fidelity/
COPY --from=compiler /opt/oboro/src/docs/measurements/llama31-8b-public-singleton-proof.json /opt/oboro/src/docs/measurements/llama31-8b-public-pair-proof.json ./src/docs/measurements/
COPY --from=compiler /opt/oboro/src/crates/oboro-ir/src/native_fp/bf16-unary-v1.bin ./src/crates/oboro-ir/src/native_fp/
COPY --from=compiler /opt/oboro/src/crates/oboro/src/public_bf16_singleton/rope-positions-0-31.bin ./src/crates/oboro/src/public_bf16_singleton/
COPY --from=compiler /opt/oboro/src/crates/oboro/src/public_bf16_singleton/rope-positions-0-1023.bin ./src/crates/oboro/src/public_bf16_singleton/
COPY inputs /opt/oboro/inputs
COPY build-info.json ./
ENV OBORO_BF16_GEMV=/opt/oboro/bf16_gemv.so OBORO_BF16_FORWARD=/opt/oboro/bf16_gemv.so OBORO_REPLAY_ARCHIVES=1 OBORO_PACKED_CLAIMS=1 PYTHONPATH=/opt/oboro/deps PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HOME=/tmp
RUN dpkg-deb -x inputs/libunwind8_*.deb /opt/oboro/trace && \
    dpkg-deb -x inputs/strace_*.deb /opt/oboro/trace && \
    printf '%s\n' '#!/bin/sh' 'exec /lib64/ld-linux-x86-64.so.2 --library-path /opt/oboro/trace/usr/lib/x86_64-linux-gnu /opt/oboro/trace/usr/bin/strace "$@"' > /usr/local/bin/strace && \
    chmod 755 /usr/local/bin/strace && strace --version && \
    /opt/conda/bin/python -m pip install --no-deps --no-index --target /opt/oboro/deps /opt/oboro/inputs/*.whl && \
    /opt/conda/bin/python -c "import torch,numpy,safetensors; assert (str(torch.__version__),numpy.__version__,safetensors.__version__)==('2.6.0+cu124','2.1.3','0.5.3')" && \
    mkdir -p numeric-env/bin && ln -s /opt/conda/bin/python numeric-env/bin/python
COPY inputs.json /opt/iproofs/inputs.json
USER 10001:10001
WORKDIR /tmp
ENTRYPOINT ["/opt/conda/bin/python","/opt/oboro/src/scripts/inferenceproofs-adapter.py"]
