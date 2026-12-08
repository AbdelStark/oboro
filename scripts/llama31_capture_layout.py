"""Byte layout of one captured position of the public 8B graph, without third-party imports.

Each slot holds its input words, then its output words, raw BF16 LE.
"""
from itertools import accumulate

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
OFFSETS = list(accumulate((2 * (k + r) for _, k, r in SLOTS), initial=0))
STRIDE = OFFSETS[-1]
VOCAB = 128256
