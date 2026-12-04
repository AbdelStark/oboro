"""Offline cross-checks for the digest inventory consumed by the public verifier."""

import contextlib
import hashlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "fetch-maverick-bf16.py"
SPEC = importlib.util.spec_from_file_location("maverick_inventory", SCRIPT)
fetch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch)


class InventoryTests(unittest.TestCase):
    def test_inventory_order_and_independent_source_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "common").mkdir()
            (directory / "bank-audit").mkdir()
            banks = {}
            tapes = bytearray()
            for layer in range(1, 48, 2):
                for kind in ("gate_up", "down"):
                    name = f"bank-{layer}-{kind}"
                    banks[layer, kind] = name, 0, 0
                    tape = hashlib.sha512(name.encode()).digest() * 128
                    fetch.bank_digest_path(directory, name).write_bytes(tape)
                    tapes.extend(tape)
            pin = hashlib.sha512(tapes).hexdigest()
            shard = "ordinary"
            payload = bytearray()
            tensors = {}
            values = {}
            # Physical and lexical order differ. Include one excluded tensor
            # whose bytes still have to match the upstream whole-file checksum.
            for i in reversed(range(460)):
                key = f"language_model.{i:03d}" if i else "vision_model.weight"
                raw = i.to_bytes(2, "little")
                off = len(payload)
                payload.extend(raw)
                tensors[key] = {"data_offsets": [off, off + 2]}
                if i:
                    values[key] = hashlib.sha512(raw).digest()
            path = directory / "common" / shard
            data = b"head" + payload
            path.write_bytes(data)
            manifest = {shard: (len(data), hashlib.sha256(data).hexdigest())}
            catalog = {shard: (4, tensors)}
            with (
                patch.object(fetch, "inventory", return_value=manifest),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                fetch.seal_inventory(directory, catalog, banks, pin)
                expected = (
                    b"OBMI\x01\0\0\0"
                    + b"".join(values[n] for n in sorted(values))
                    + tapes
                )
                self.assertEqual((directory / "inventory.bin").read_bytes(), expected)
                with self.assertRaisesRegex(ValueError, "independently pinned"):
                    fetch.seal_inventory(directory, catalog, banks, "ff" * 64)
                path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
                with self.assertRaisesRegex(ValueError, "ordinary file differs"):
                    fetch.seal_inventory(directory, catalog, banks, pin)
                self.assertEqual((directory / "inventory.bin").read_bytes(), expected)


if __name__ == "__main__":
    unittest.main()
