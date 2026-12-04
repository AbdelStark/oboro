"""Offline checks for authenticated full-shard and partial-range Maverick staging."""

import contextlib
import hashlib
import importlib.util
import io
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[1] / "fetch-maverick-bf16.py"
SPEC = importlib.util.spec_from_file_location("fetch_maverick_bf16", SCRIPT)
fetch = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch)


class Response(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status = status
        self.headers = headers


class RangeTests(unittest.TestCase):
    def test_exact_status_extent_encoding_and_body_are_required(self):
        for status, headers, body in (
            (200, {"Content-Length": "3"}, b"abc"),
            (206, {"Content-Range": "bytes 0-2/9"}, b"abc"),
            (206, {"Content-Range": "bytes 2-4/10"}, b"abc"),
            (206, {"Content-Range": "bytes 2-4/9", "Content-Length": "4"}, b"abc"),
            (206, {"Content-Range": "bytes 2-4/9", "Content-Encoding": "gzip"}, b"abc"),
            (206, {"Content-Range": "bytes 2-4/9"}, b"abcd"),
        ):
            reply = Response(body, status, headers)
            with (
                self.subTest(status=status, headers=headers, body=body),
                patch.object(fetch.urllib.request, "urlopen", return_value=reply),
                self.assertRaises(ValueError),
            ):
                fetch.get("bank", 9, 2, 5)
        with patch.object(
            fetch.urllib.request, "urlopen", side_effect=AssertionError("network")
        ):
            for lo, hi in [(-1, 4), (1, 1), (3, 2), (4, 10)]:
                with self.assertRaises(ValueError):
                    list(fetch.blocks("bank", 9, lo, hi))
            with self.assertRaises(ValueError):
                fetch.get("bank", 2 * fetch.BLOCK, 0, 2 * fetch.BLOCK)

    def test_whole_object_and_resume_after_short_body(self):
        whole = Response(b"abcdef", 200, {"Content-Length": "6"})
        with patch.object(fetch.urllib.request, "urlopen", return_value=whole):
            self.assertEqual(b"".join(fetch.blocks("bank", 6, 0, 6)), b"abcdef")
        # A first response ends after two bytes. Those delivered bytes must
        # appear exactly once even when the second server response succeeds.
        first = Response(b"bc", 206, {"Content-Range": "bytes 1-4/6"})
        second = Response(b"de", 206, {"Content-Range": "bytes 3-4/6"})
        with (
            patch.object(
                fetch.urllib.request, "urlopen", side_effect=[first, second]
            ) as requests,
            patch.object(fetch.time, "sleep"),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(fetch.get("bank", 6, 1, 5), b"bcde")
        self.assertEqual(
            [call.args[0].get_header("Range") for call in requests.call_args_list],
            ["bytes=1-4", "bytes=3-4"],
        )

    def test_failed_end_check_cannot_publish_the_final_block(self):
        class BrokenEof(Response):
            def read(self, size):
                if self.tell() == 3:
                    raise ConnectionResetError("EOF check interrupted")
                return super().read(size)

        broken = BrokenEof(b"abc", 206, {"Content-Range": "bytes 0-2/3"})
        repaired = Response(b"abd", 206, {"Content-Range": "bytes 0-2/3"})
        with (
            patch.object(
                fetch.urllib.request, "urlopen", side_effect=[broken, repaired]
            ),
            patch.object(fetch.time, "sleep"),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            self.assertEqual(fetch.get("bank", 3, 0, 3), b"abd")


class StagingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.requests = []
        self.objects = {}
        self.pins = {}
        self.banks = {}
        self.header = struct.pack("<Q", 2) + b"{}"
        for which, stride in [("gate_up", 9), ("down", 7)]:
            data = self.header + b"".join(bytes([i]) * stride for i in range(128))
            self.objects[which] = data
            self.pins[which] = len(data), hashlib.sha256(data).hexdigest()
            self.banks[1, which] = which, len(self.header), stride
            header = self.root / "catalog" / (which + ".header")
            header.parent.mkdir(exist_ok=True)
            header.write_bytes(self.header)
        self.enter = contextlib.ExitStack()
        self.addCleanup(self.enter.close)
        self.enter.enter_context(
            patch.object(fetch, "inventory", return_value=self.pins)
        )
        self.enter.enter_context(
            patch.object(fetch.urllib.request, "urlopen", side_effect=self.open_range)
        )
        self.enter.enter_context(patch.object(fetch, "BLOCK", 11))
        self.enter.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.log = self.enter.enter_context(contextlib.redirect_stderr(io.StringIO()))

    def open_range(self, request, timeout):
        self.assertTrue(request.full_url.startswith(fetch.BASE))
        name = request.full_url.removeprefix(fetch.BASE).split("?")[0]
        self.assertEqual(request.get_header("Accept-encoding"), "identity")
        lo, end = map(
            int, request.get_header("Range").removeprefix("bytes=").split("-")
        )
        body = self.objects[name]
        self.requests.append((name, lo, end + 1))
        return Response(
            body[lo : end + 1], 206, {"Content-Range": f"bytes {lo}-{end}/{len(body)}"}
        )

    def test_parent_hash_includes_header_and_all_128_ordered_slices(self):
        for bank in self.banks.values():
            fetch.audit(self.root, bank)
            name, offset, stride = bank
            tape = fetch.bank_digest_path(self.root, name)
            self.assertEqual(tape.stat().st_size, 128 * 64)
            for expert in range(128):
                expected = hashlib.sha512(bytes([expert]) * stride).digest()
                self.assertEqual(
                    fetch.registrar_pin(self.root, name, expert, True), expected
                )
            original = tape.read_bytes()
            # Same-length corruption in an inactive slot must defeat the parent check.
            body = self.objects[name]
            self.objects[name] = body[:-1] + b"!"
            with self.assertRaisesRegex(ValueError, "parent differs"):
                fetch.audit(self.root, bank)
            self.objects[name] = body
            # A different valid JSON header must likewise defeat the parent check.
            header = self.root / "catalog" / (name + ".header")
            header.write_bytes(struct.pack("<Q", 2) + b"[]")
            with self.assertRaisesRegex(ValueError, "parent differs"):
                fetch.audit(self.root, bank)
            self.assertEqual(tape.read_bytes(), original)
            self.assertIn((name, offset, len(body)), self.requests)

    def test_exact_expert_byte_offsets_and_rejection_of_other_expert(self):
        for bank in self.banks.values():
            fetch.audit(self.root, bank)
        self.requests.clear()
        for expert in [0, 63, 127]:
            fetch.selected(self.root, 1, expert, self.banks, True)
            for which, offset, stride in self.banks.values():
                start = offset + expert * stride
                self.assertIn((which, start, start + stride), self.requests)
                cached = fetch.expert_file(self.root, 1, expert, which)
                self.assertEqual(cached.read_bytes(), bytes([expert]) * stride)
        self.assertEqual(len(self.requests), 6)
        cache = fetch.expert_file(self.root, 1, 63, "gate_up")
        cache.write_bytes(fetch.expert_file(self.root, 1, 0, "gate_up").read_bytes())
        with self.assertRaisesRegex(ValueError, "cached expert payload differs"):
            fetch.selected(self.root, 1, 63, self.banks, True)
        cache.unlink()
        self.objects["gate_up"] = self.objects["gate_up"].replace(
            bytes([63]) * 9, b"!" * 9
        )
        with self.assertRaisesRegex(ValueError, "range differs"):
            fetch.selected(self.root, 1, 63, self.banks, True)
        self.assertFalse(cache.exists())

    def test_partial_range_provenance_and_tape_size_are_checked(self):
        with self.assertRaisesRegex(ValueError, "missing completed"):
            fetch.selected(self.root, 1, 5, self.banks, True)
        self.assertEqual(self.requests, [])
        fetch.selected(self.root, 1, 5, self.banks, False)
        self.assertIn("registrar tape match=False", self.log.getvalue())
        tape = fetch.bank_digest_path(self.root, "gate_up")
        tape.parent.mkdir()
        for length in (8191, 8193, 16 << 20):
            with tape.open("wb") as target:
                target.truncate(length)
            with self.assertRaisesRegex(ValueError, "tape extent"):
                fetch.selected(self.root, 1, 5, self.banks, False)

    def test_verify_common_rehashes_whole_file_offline(self):
        name = "ordinary"
        body = b"entire-ordinary-shard"
        self.objects[name] = body
        self.pins[name] = len(body), hashlib.sha256(body).hexdigest()
        with patch.object(fetch, "bank_roles", return_value=self.banks):
            fetch.common(self.root, {}, 1)
            path = self.root / "common" / name
            self.assertEqual(path.read_bytes(), body)
            self.assertEqual(self.requests, [(name, 0, len(body))])
            with patch.object(
                fetch.urllib.request, "urlopen", side_effect=AssertionError("network")
            ):
                fetch.common(self.root, {}, 1, check_only=True)
                path.write_bytes(b"X" + body[1:])
                with self.assertRaisesRegex(ValueError, "incorrect ordinary shard"):
                    fetch.common(self.root, {}, 1, check_only=True)
            self.objects[name] = b"Y" + body[1:]
            with self.assertRaisesRegex(ValueError, "LFS digest"):
                fetch.common(self.root, {}, 1)
            self.assertEqual(path.read_bytes(), b"X" + body[1:])
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_header_pin_precedes_publication_and_repairs_stale_cache(self):
        pin = hashlib.sha512(self.header * 2).hexdigest()
        path = self.root / "catalog" / "gate_up.header"
        stale = struct.pack("<Q", 2) + b"[]"
        path.write_bytes(stale)
        with patch.object(fetch, "HEADER_PIN", pin):
            with self.assertRaisesRegex(ValueError, "catalog differs"):
                fetch.headers(self.root, fetch=False)
            self.assertFalse(self.requests)
            self.objects["gate_up"] = stale + self.objects["gate_up"][len(stale) :]
            with self.assertRaisesRegex(ValueError, "catalog differs"):
                fetch.headers(self.root, fetch=True)
            self.assertEqual(path.read_bytes(), stale)
            self.objects["gate_up"] = (
                self.header + self.objects["gate_up"][len(stale) :]
            )
            self.assertEqual(
                fetch.headers(self.root, fetch=True)["gate_up"], (len(self.header), {})
            )
            self.assertEqual(path.read_bytes(), self.header)


if __name__ == "__main__":
    unittest.main()
