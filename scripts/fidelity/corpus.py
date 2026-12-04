#!/usr/bin/env python3
"""Rebuild the frozen, source-disjoint #192 token windows without running a model."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs/measurements/llama31-8b-fidelity"
SEED = "oboro-llama31-8b-fidelity-192-v1"
LENGTHS = (4, 8, 16, 32)


def encoded(data):
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def rank(*parts):
    return hashlib.sha256(encoded([SEED, *parts])).hexdigest()


def units(domain, data):
    if domain == "language":
        for article in json.loads(data)["data"]:
            yield article["title"], [p["context"] for p in article["paragraphs"]]
    else:
        for record in map(json.loads, data.splitlines()):
            if domain == "code":
                yield record["task_id"], [record["code"]]
            else:
                yield record["question"], [record["answer"]]


def acquire(cache, manifest, tokenizer_path):
    cache.mkdir(parents=True, exist_ok=True)
    tok_pin = json.loads(
        (ROOT / "docs/measurements/llama31-8b-public-pair-proof.json").read_bytes()
    )["statement"]["tokenizer"]
    if hashlib.sha256(tokenizer_path.read_bytes()).hexdigest() != tok_pin["sha256"]:
        raise ValueError("incorrect released tokenizer SHA-256")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    used_windows = set()
    used_texts = set()
    records = []
    for spec in manifest:
        domain = spec["domain"]
        path = cache / domain
        if path.exists():
            data = path.read_bytes()
        else:
            with urlopen(spec["url"], timeout=120) as response:
                data = response.read(spec["bytes"] + 1)
        if (
            len(data) != spec["bytes"]
            or hashlib.sha256(data).hexdigest() != spec["sha256"]
        ):
            raise ValueError(f"{domain} dataset checksum mismatch")
        if not path.exists():
            path.write_bytes(data)
        choices = {}
        for label, texts in units(domain, data):
            unit = rank("unit", domain, label)
            texts.sort(key=lambda t: rank("passage", unit, t))
            if unit in choices:
                raise ValueError("duplicate document/task identity")
            choices[unit] = texts
        for split, n in [("calibration", 3), ("development", 10), ("holdout", 84)]:
            for T in reversed(LENGTHS):
                cell = []
                for unit in sorted(choices, key=lambda u: rank("select", split, T, u)):
                    for passage in choices[unit]:
                        text_id = rank("canonical-text", " ".join(passage.split()))
                        if text_id in used_texts:
                            continue
                        tokens = tokenizer.encode(passage, add_special_tokens=False).ids
                        if len(tokens) < T or any(i >= 128000 for i in tokens):
                            continue
                        start = int(rank("window", unit, T, text_id), 16) % (
                            len(tokens) - T + 1
                        )
                        window = [128000, *tokens[start : start + T - 1]]
                        gold = tokens[start + T - 1]
                        if tuple(window) in used_windows:
                            continue
                        id_ = rank("record", split, domain, unit, start, window, gold)
                        cell.append(
                            dict(
                                id=id_,
                                split=split,
                                domain=domain,
                                source_unit=unit,
                                tokens=window,
                                gold=gold,
                                rollout=False,
                            )
                        )
                        used_windows.add(tuple(window))
                        used_texts.add(text_id)
                        break
                    if len(cell) == n:
                        break
                if len(cell) != n:
                    raise ValueError(
                        f"insufficient distinct {domain} {T}-token windows for {split}"
                    )
                for row in cell:
                    del choices[row["source_unit"]]
                if split == "holdout" and T < 32:
                    for row in sorted(cell, key=lambda r: rank("rollout", r["id"]))[:4]:
                        row["rollout"] = True
                records.extend(cell)
    assert len({r["source_unit"] for r in records}) == len(records) == 1164
    return b"".join(encoded(r) + b"\n" for r in sorted(records, key=lambda r: r["id"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source_cache", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    payload = acquire(
        a.source_cache, json.loads((DOC / "sources.json").read_bytes()), a.tokenizer
    )
    a.output.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest())
