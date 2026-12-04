"""Lossless full-vocabulary records for the preregistered short-prefix fidelity study."""

import hashlib
import json
import re
from pathlib import Path

import numpy as np

VOCAB = 128256
STUDY_SHA256 = "11f033ef506eb1b52aeb8a0fcc487b56a38e5a4c7d806d5bf73fa329a5c8a92f"


def widen(vector, dtype):
    arr = np.asarray(vector)
    if dtype == "bf16le" and arr.dtype.kind == "u" and arr.dtype.itemsize == 2:
        raw = arr.astype("<u2", copy=False)
        full = (raw.astype("<u4") << 16).view("<f4")
    elif dtype == "f32le" and arr.dtype.kind == "f" and arr.dtype.itemsize == 4:
        raw = arr.astype("<f4", copy=False)
        full = raw
    else:
        raise ValueError(f"expected raw {dtype} vocabulary values")
    if raw.shape != (VOCAB,) or not np.isfinite(full).all():
        raise ValueError("incomplete or nonfinite vocabulary")
    return raw, full


def describe(logits, prediction, gold):
    scores = logits.astype(np.float64)
    first = int(np.argmax(scores))
    peak = scores[first]
    if not 0 <= prediction < VOCAB or scores[prediction] != peak:
        raise ValueError(
            "reported greedy token does not maximize the unnormalized logits"
        )
    if not 0 <= gold < VOCAB:
        raise ValueError("invalid gold token")
    logz = float(peak + np.log(np.exp(scores - peak).sum(dtype=np.float64)))
    g = float(scores[gold] - logz)
    scores[prediction] = -np.inf
    runner = int(np.argmax(scores))
    return {
        "prediction": prediction,
        "logit_argmax": first,
        "runner_up": runner,
        "margin": float(peak - scores[runner]),
        "gold_logprob": g,
    }


class ObservationWriter:
    def __init__(self, out_dir, engine, dtype):
        if dtype not in ("bf16le", "f32le"):
            raise ValueError("unsupported logit representation")
        self.out = Path(out_dir)
        self.engine = engine
        self.dtype = dtype
        self.ids = set()
        self.done = False

    def __enter__(self):
        self.out.mkdir(parents=True, exist_ok=False)
        (self.out / "logits").mkdir()
        self.stream = (self.out / "engine.jsonl").open("x")
        return self

    def add(self, row, logits, prediction, rollout_tokens=None):
        id_ = row["id"]
        prediction = int(prediction)
        if self.done or not re.fullmatch("[a-f0-9]{64}", id_) or id_ in self.ids:
            raise ValueError("duplicate or invalid observation")
        raw, full = widen(logits, self.dtype)
        payload = raw.tobytes()
        entry = dict(
            id=id_,
            engine=self.engine,
            logits_sha512=hashlib.sha512(payload).hexdigest(),
            **describe(full, prediction, row["gold"]),
        )
        if row["rollout"]:
            tokens = (
                [int(i) for i in rollout_tokens] if rollout_tokens is not None else []
            )
            if (
                len(tokens) != 16
                or tokens[0] != prediction
                or any(not 0 <= i < VOCAB for i in tokens)
            ):
                raise ValueError(
                    "incorrect greedy rollout extent, token or initial prediction"
                )
            entry["rollout_tokens"] = tokens
        elif rollout_tokens is not None:
            raise ValueError("unexpected rollout for fixed cohort")
        (self.out / "logits" / f"{id_}.{self.dtype}").write_bytes(payload)
        self.stream.write(json.dumps(entry, allow_nan=False) + "\n")
        self.stream.flush()
        self.ids.add(id_)

    def finish(self, metadata=None):
        if not self.ids or self.done:
            raise ValueError("missing or already finalized observations")
        info = {
            "engine": self.engine,
            "rows": len(self.ids),
            "study_sha256": STUDY_SHA256,
            "logits_dtype": self.dtype,
            "raw_vocabulary": VOCAB,
            "observations_sha256": hashlib.sha256(
                (self.out / "engine.jsonl").read_bytes()
            ).hexdigest(),
        }
        extra = metadata or {}
        for k, v in info.items():
            if k in extra and extra[k] != v:
                raise ValueError(f"conflicting engine metadata: {k}")
        manifest = {**extra, **info}
        (self.out / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n"
        )
        self.done = True
        return manifest

    def __exit__(self, typ, value, traceback):
        self.stream.close()
        if typ is None and not self.done:
            raise ValueError("call finish() before closing the evidence writer")
