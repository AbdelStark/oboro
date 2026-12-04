"""Fixed-layout capture for the public 8B graph. Inputs and outputs are raw BF16 LE."""

import hashlib
from pathlib import Path

import numpy as np

BLOCK = (
    ("self_attn.q_proj", 4096, 4096),
    ("self_attn.k_proj", 4096, 1024),
    ("self_attn.v_proj", 4096, 1024),
    ("self_attn.o_proj", 4096, 4096),
    ("mlp.gate_proj", 4096, 14336),
    ("mlp.up_proj", 4096, 14336),
    ("mlp.down_proj", 14336, 4096),
)
SLOTS = [
    (f"model.layers.{layer}.{role}.weight", k, r)
    for layer in range(32)
    for role, k, r in BLOCK
]
SLOTS.append(("lm_head.weight", 4096, 128256))
OFFSETS = np.cumsum([0] + [2 * (k + r) for _, k, r in SLOTS]).tolist()
STRIDE = OFFSETS[-1]
VOCAB = 128256
PASSED_WORD_MAX = 0x7F7F

# Exact occupied binary bit indices of a finite BF16 magnitude. Sentinel
# values for signed zeros do not change either extremum of a nonzero row.
LOW = np.full(32768, 32767, dtype=np.int16)
HIGH = np.full(32768, -32768, dtype=np.int16)
for word in range(1, PASSED_WORD_MAX + 1):
    e, f = divmod(word, 128)
    m = (128 if e else 0) + f
    unit = max(e, 1) - 134
    LOW[word] = unit + (m & -m).bit_length() - 1
    HIGH[word] = unit + m.bit_length() - 1


def digit_count(row):
    mag = row & 0x7FFF
    if row.dtype != np.uint16 or not row.size or mag.max() > PASSED_WORD_MAX:
        raise ValueError("invalid input word or extent")
    delta = int(HIGH[mag].max()) - int(LOW[mag].min())
    return 1 + max(delta, 0) // 7


class Capture:
    def __init__(self, out, steps):
        self.steps = steps
        self.slot_count = 0
        self.grids = bytearray()
        self.hash = hashlib.sha512()
        self.stream = out.open("xb", buffering=1 << 20)

    def append(self, slot, name, x, y):
        wanted, k, r = SLOTS[slot]
        if (
            self.slot_count >= self.steps * len(SLOTS)
            or slot != self.slot_count % len(SLOTS)
            or name != wanted
            or x.shape != (k,)
            or y.shape != (r,)
            or x.dtype != np.uint16
            or y.dtype != np.uint16
        ):
            raise ValueError("incomplete or misordered projection capture")
        self.grids.append(digit_count(x))
        for row in (x, y):
            raw = np.ascontiguousarray(row, dtype="<u2").tobytes()
            self.hash.update(raw)
            self.stream.write(raw)
        self.slot_count += 1

    def finish(self):
        if (
            self.slot_count != self.steps * len(SLOTS)
            or self.stream.tell() != self.steps * STRIDE
        ):
            raise ValueError("capture has incorrect extent")
        self.stream.close()


def winner(raw):
    if (
        raw.shape != (VOCAB,)
        or raw.dtype != np.uint16
        or np.any((raw & 0x7FFF) > PASSED_WORD_MAX)
    ):
        raise ValueError("invalid vocabulary output")
    # Every finite BF16 value is exact in binary32. np.argmax breaks ties at first index.
    return int(np.argmax((raw.astype(np.uint32) << 16).view(np.float32)))


def check_feedback(prompt, reply, decisions):
    if (
        len(prompt) != 512
        or len(reply) != 512
        or len(decisions) != 1023
        or any(
            type(t) is not int or not 0 <= t < VOCAB
            for row in (prompt, reply, decisions)
            for t in row
        )
        or decisions[511:] != reply
    ):
        raise ValueError("incomplete or incorrect greedy feedback")


def read_row(stream, position, slot):
    _, k, r = SLOTS[slot]
    stream.seek(position * STRIDE + OFFSETS[slot])
    blob = stream.read((k + r) * 2)
    if len(blob) != (k + r) * 2:
        raise ValueError("truncated capture row")
    row = np.frombuffer(blob, dtype="<u2")
    return row[:k], row[k:]
