# Oboro public projection bridge

This adapter runs one public Exact-CQIS projection on a 16×32 signed-byte matrix. The host checks all 32 captured activations, all 16 integer logits, and the served token under lowest-index greedy selection. The single-matrix verifier treats the application's 64-byte IO digest as opaque. The client must bind the intended application inputs and outputs into that digest independently and pin the authorized model manifest and statement through a trusted channel before accepting a proof. This fixture provides public projection assurance.

Build the library in the Oboro checkout and add `python` to `PYTHONPATH`. Python 3.9+ and the standard library suffice for the worker callback. The forward hook also uses the calling application's PyTorch installation.

```sh
CARGO_TARGET_DIR=/tmp/oboro-target cargo build --release --locked --offline \
  --manifest-path crates/oboro-bridge-ffi/Cargo.toml
export PYTHONPATH="$PWD/python"
# On macOS use liboboro_bridge_ffi.dylib.
export OBORO_BRIDGE_LIBRARY=/tmp/oboro-target/release/liboboro_bridge_ffi.so
```

Pass a trusted local library path to `Bridge`. Create and close each session in the worker process that owns it. This example uses a zero matrix, so all logits tie and greedy selects token zero. Its IO digest is an example of a locally agreed application commitment.

```python
import hashlib
import os
from array import array
from oboro_bridge import Bridge

bridge = Bridge(os.environ["OBORO_BRIDGE_LIBRARY"])
w = array("b", [0]) * 512
expected_x = array("h", range(32))
io_digest = hashlib.sha512(b"public zero-matrix demo, input 0..31, output 0").digest()
with bridge.open_public_fixture(w, expected_x, io_digest) as session:
    pinned_model = session.manifest()
    pinned_statement = session.statement()
    # Here the same trusted application set up the session. A remote verifier
    # needs independently authenticated copies of both pins.
    session.worker_step(array("h", range(32)), array("q", [0]) * 16, 0)
    proof = session.prove()

report = bridge.verify_public_fixture(pinned_model, pinned_statement, proof)
print(report.verified_queries)
```

`Bridge.verify(manifest, statement, proof)` applies strict verification and raises `BridgeError` with code `10013` for this public fixture. `BridgeError.code` preserves the C status number. A rejected capture can be corrected and resubmitted before the first successful capture. Later captures are rejected. Repeated `prove()` calls return the cached bytes. `close()` is idempotent and the context manager closes on exceptions.

## Serving callbacks

Call `session.worker_step(activations, logits, served_token)` from an authorized vLLM worker callback after the application has the real projection outputs and selected token. The application supplies the callback and its placement in the serving engine. The adapter checks one projection. Full-model execution and scheduler integration remain application responsibilities.

| Argument | Signed host dtype | Accepted shapes |
| --- | --- | --- |
| Authorized row-major weights | int8 | `(512,)` or `(16, 32)` |
| Expected or captured activation | int16 | `(32,)` or `(1, 32)` |
| Captured logits | int64 | `(16,)` or `(1, 16)` |

Pass native-endian, C-contiguous host buffers such as `array` or `memoryview`. Supply the actual served token as a Python `int`. The ABI calls are synchronous, borrow caller-owned host buffers for their duration, and copy the data the session retains. Public artifact reads return independently owned `bytes`. Python and PyTorch intermediates and allocator buffers can retain copies after the call or after session cleanup. Use only public operands with this adapter.

For PyTorch, register `session.forward_hook` on a public projection module taking a single `torch.int16` input and returning `(torch.int64 logits, served_token)`. The token may be a Python `int` or scalar `torch.int32` or `torch.int64`. The hook preserves the module's result. Registration authorizes copying these bounded tensors to the CPU and synchronizing the device when necessary. Only host integers cross the ABI.

```python
with bridge.open_public_fixture(w, expected_x, io_digest) as session:
    with projection_module.register_forward_hook(session.forward_hook):
        logits, served_token = projection_module(input_tensor)
    proof = session.prove()
```

Run the Python tests against the built library. The PyTorch case runs when the interpreter has PyTorch installed.

```sh
python3 -m unittest discover -s python/oboro_bridge/tests -v
```
