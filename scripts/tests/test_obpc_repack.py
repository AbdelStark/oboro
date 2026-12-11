import hashlib
import json
import os
import runpy
import tempfile
from types import SimpleNamespace
from unittest.mock import patch
import struct
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None

repack = (
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "h200/repack.py"))
    if np is not None
    else None
)


def reference(values):
    out = bytearray()
    for block in range(0, len(values), 128):
        for stream in values[block:block + 128].T:
            words = [(int(v) << 1) ^ (int(v) >> 31) for v in stream]
            width = max(words).bit_length()
            out.append(width)
            bits = sum(w << (i * width) for i, w in enumerate(words))
            out.extend(bits.to_bytes((len(words) * width + 7) // 8, "little"))
    return out


@unittest.skipIf(np is None, "requires numpy")
class Diagonals(unittest.TestCase):
    def test_signed_extremes_odd_tail_all_widths_and_malformed_padding(self):
        random = np.random.default_rng(42)
        for rows in (1, 7, 127, 128, 129, 263):
            x = random.integers(-(1 << 31), 1 << 31, size=(rows, 7), dtype="<i4")
            x[:, 0], x[:, 1], x[:, 2] = 0, -1, 1
            x[0, 3], x[0, 4] = -(1 << 31), (1 << 31) - 1
            data = repack["encode_blocks"](x)
            self.assertEqual(data, reference(x))
            repack["check_blocks"](data, x)
        # Produce every allowed minimal width in one tile, including the signed i32 endpoint.
        z = np.array([0] + [1 << (w - 1) for w in range(1, 33)], dtype="<u4")
        x = ((z >> 1) ^ (np.uint32(0) - (z & 1))).view("<i4")[None, :]
        code = repack["encode_blocks"](x)
        self.assertEqual(code, reference(x))
        repack["check_blocks"](code, x)
        one = np.array([[-1]], dtype="<i4")
        for bad in (b"", b"\x01", b"\x01\x81", b"\x02\x01", b"\x21\x01", b"\x00", b"\x01\x01\x00"):
            with self.assertRaises(ValueError):
                repack["check_blocks"](bad, one)

    def test_complete_frame_keeps_context_served_words_and_falls_back_when_larger(self):
        for words, version in (([0] * 5, 2), ([-(1 << 31)] * 5, 1)):
            payload = bytes(range(64)) + struct.pack("<5H", 1, 2, 3, 4, 5) + struct.pack("<5i", *words)
            raw = b"OBPC\x01\0\0\0" + len(payload).to_bytes(8, "little") + payload
            packed, before, after = repack["transcode"](raw, 5, [1])
            self.assertEqual(packed[4], version)
            self.assertEqual(packed[16:90], raw[16:90])
            self.assertEqual(int.from_bytes(packed[8:16], "little"), len(packed) - 16)
            self.assertEqual(before, 20)
            self.assertEqual(after, 1 if version == 2 else 21)
            if version == 1:
                self.assertEqual(packed, raw)


@unittest.skipIf(np is None, "requires numpy")
class Publication(unittest.TestCase):
    def test_interrupted_part_resumes_and_publishes_only_canonical_part_names(self):
        names = [f"group-{g:02}.tar" for g in range(32)] + ["openings.tar"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parts, dest, records = root / "original", root / "parts", root / "records"
            parts.mkdir()
            records.mkdir()
            items = []
            for name in names:
                data = name.encode()
                (parts / name).write_bytes(data)
                items.append(dict(name=name, bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))
            manifest = root / "input.json"
            manifest.write_text(json.dumps(items))
            args = SimpleNamespace(parts=parts, source_manifest=manifest, destination=dest, group=None,
                                   max_additional_bytes=1 << 20)
            inflight = records / "inflight"
            inflight.mkdir()
            (inflight / "candidate.tar").write_bytes(b"unfinished private file")
            stage = root / ".parts.partial"
            stage.mkdir()
            (stage / names[0]).write_bytes(b"coded")  # interruption between publishing part and record

            def stub_group(_source, target, _positions):
                target.write_bytes(b"coded")
                return dict(v2_frames=1)

            driver = repack["repack"]
            with patch.dict(driver.__globals__, write_group=stub_group), patch("builtins.print"):
                driver(args, records)
            self.assertEqual(sorted(p.name for p in dest.iterdir()), names)
            self.assertTrue(os.path.samefile(parts / "openings.tar", dest / "openings.tar"))
            inventory = json.loads((records / "parts.json").read_bytes())
            self.assertEqual([x["name"] for x in inventory], names)
            for x in inventory:
                self.assertEqual(x["sha256"], hashlib.sha256((dest / x["name"]).read_bytes()).hexdigest())
