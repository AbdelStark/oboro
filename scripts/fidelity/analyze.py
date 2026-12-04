#!/usr/bin/env python3
"""Score held-out logits and matched greedy continuations against the frozen #192 protocol."""

import argparse
import hashlib
import json
from collections import Counter
from itertools import combinations
from math import isclose, sqrt
from pathlib import Path

import numpy as np
from observations import STUDY_SHA256, VOCAB, describe, widen

ENGINES = ("hf-bf16", "vllm-bf16", "canonical-bf16", "w8a16", "w16a8", "w8a8")
Z95 = 1.6448536269514722


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_conformance(engine, manifest):
    if engine in ENGINES[:2]:
        return
    evidence = manifest.get("conformance", {})
    if engine == "canonical-bf16":
        # Independent CPU oracle, #190 layer 0 at 32 positions and #187 full model.
        expected = {
            "layer_zero_32_residuals_sha512": "5d9cb32d2a01e0bda34b8a9700d843a22a1e781382ab429c08599fe71eb1c71d8abc872a7f83c87996939d00b1cbc71290118f29cc793e22c191b63a91e8965c",
            "layer_zero_checked_projection_rows": 224,
            "full_model_pair_logits_sha512": [
                "4947c25729c6548886c88a3958c68717c474e9d71e55effc88605343664c9807570dc0ca05a4af699850f33c87d961023e5cb57f6befb56dd065642f5cfdeae8",
                "105d43d34a4b2fa2905930519f4080c4e27e3aefe13db587a4cdb8cd869b1510f284d7c85dc8081114b9cdd21d686291b5fc27ada41a49b135a4ea8843f9f866",
            ],
        }
    else:
        expected = {
            "independent_integer_projection_dots": 225,
            "tokens": [128000, 9906],
        }
    require(
        evidence == expected,
        f"{engine}: own-profile reference checks missing or inconsistent",
    )


def index(path, engine, expected, all_ids):
    manifest = json.loads((path / "manifest.json").read_bytes())
    encoded = (path / "engine.jsonl").read_bytes()
    entries = [json.loads(line) for line in encoded.splitlines()]
    rows = {r["id"]: r for r in entries}
    require(
        len(entries) == len(rows) == manifest["rows"]
        and manifest.get("split") in {"all", "holdout"}
        and rows.keys() == (all_ids if manifest["split"] == "all" else expected),
        f"{engine}: incomplete or repeated observations",
    )
    require(
        manifest["engine"] == engine
        and manifest["study_sha256"] == STUDY_SHA256
        and not manifest.get("smoke")
        and hashlib.sha256(encoded).hexdigest() == manifest["observations_sha256"],
        f"{engine}: invalid engine manifest",
    )
    require(
        manifest["logits_dtype"] in ("f32le", "bf16le")
        and manifest["raw_vocabulary"] == VOCAB,
        f"{engine}: invalid logit convention",
    )
    check_conformance(engine, manifest)
    return manifest, rows


def scores(root, engine, manifest, observed, row):
    suffix = manifest["logits_dtype"]
    p = root / engine / "logits" / f"{row['id']}.{suffix}"
    payload = p.read_bytes()
    require(
        len(payload) == VOCAB * (2 if suffix == "bf16le" else 4)
        and hashlib.sha512(payload).hexdigest() == observed["logits_sha512"],
        f"raw vocabulary/output digest mismatch: {engine}/{row['id']}",
    )
    _, logits = widen(
        np.frombuffer(payload, dtype="<u2" if suffix == "bf16le" else "<f4"), suffix
    )
    stats = describe(logits, observed["prediction"], row["gold"])
    require(
        all(v == observed[k] for k, v in stats.items() if k != "gold_logprob")
        and isclose(
            stats["gold_logprob"], observed["gold_logprob"], rel_tol=0.0, abs_tol=1e-13
        )
        and observed["engine"] == engine,
        "record conflicts with raw vocabulary",
    )
    rollout = observed.get("rollout_tokens")
    require(
        (rollout is None)
        if not row["rollout"]
        else (
            len(rollout) == 16
            and rollout[0] == observed["prediction"]
            and all(0 <= x < VOCAB for x in rollout)
        ),
        "rollout missing or inconsistent",
    )
    # Binary64 exponentials can differ by a few last-place bits across hosts.
    # Always derive the comparison from the authenticated raw vocabulary.
    return logits, {**observed, **stats}


def wilson(matches, n):
    p = matches / n
    d = 1 + Z95 * Z95 / n
    return (
        p
        + (Z95 * Z95) / (2 * n)
        - Z95 * sqrt(p * (1 - p) / n + (Z95 * Z95) / (4 * n * n))
    ) / d


def bucket(margin):
    if margin == 0:
        return "tie"
    if margin <= 0.125:
        return "(0,0.125]"
    if margin <= 0.5:
        return "(0.125,0.5]"
    return ">0.5"


def row_metrics(a, b, sa, sb):
    delta = np.abs(sa.astype(np.float64) - sb)
    rank = a["prediction"]
    alt = b["prediction"]
    first = None
    if "rollout_tokens" in a:
        first = next(
            (
                i
                for i, (l, r) in enumerate(
                    zip(a["rollout_tokens"], b["rollout_tokens"], strict=True), start=1
                )
                if l != r
            ),
            17,
        )
    return {
        "match": rank == alt,
        "delta_nll": a["gold_logprob"] - b["gold_logprob"],
        "margin_group": bucket(a["margin"]),
        "raw_bit_differences": int(np.count_nonzero(sa.view("<u4") != sb.view("<u4"))),
        "max_abs": float(delta.max()),
        "sum_abs": float(delta.sum()),
        "first": first,
        "reference_token": rank,
        "test_token": alt,
        "reference_margin": a["margin"],
        "test_margin": b["margin"],
        "reference_gold_logprob": a["gold_logprob"],
        "test_gold_logprob": b["gold_logprob"],
        "reference_score_at_reference": float(sa[rank]),
        "reference_score_at_test": float(sa[alt]),
        "test_score_at_reference": float(sb[rank]),
        "test_score_at_test": float(sb[alt]),
    }


def metrics(items):
    n = len(items)
    matches = sum(r["match"] for r in items)
    return {
        "prompts": n,
        "top1_matches": matches,
        "top1_agreement": matches / n,
        "wilson_lower_95": wilson(matches, n),
        "mean_paired_delta_nll": float(np.mean([r["delta_nll"] for r in items])),
        "vocabulary_words": n * VOCAB,
        "unequal_logit_words": sum(r["raw_bit_differences"] for r in items),
        "max_abs_logit": max(r["max_abs"] for r in items),
        "mean_abs_logit": sum(r["sum_abs"] for r in items) / (n * VOCAB),
    }


def interval(items):
    groups = {}
    for r in items:
        groups.setdefault((r["domain"], len(r["tokens"])), []).append(r["delta_nll"])
    require(
        len(groups) == 12 and all(len(v) == 84 for v in groups.values()),
        "incomplete bootstrap strata",
    )
    rng = np.random.Generator(np.random.PCG64(192))
    cum = np.zeros(10000, dtype=np.float64)
    for key in sorted(groups):
        data = np.asarray(groups[key])
        idx = rng.integers(0, len(data), size=(len(cum), len(data)))
        cum += np.sum(data[idx], axis=1)
    return float(np.quantile(cum / len(items), 0.95, method="higher"))


def report(items):
    overall = metrics(items)
    overall["paired_delta_nll_upper_95"] = interval(items)
    strata = {}
    for feature in ["domain", "length", "margin_group"]:
        groups = {}
        for row in items:
            key = str(len(row["tokens"])) if feature == "length" else row[feature]
            groups.setdefault(key, []).append(row)
        strata[feature] = {k: metrics(v) for k, v in sorted(groups.items())}
    roll = Counter(r["first"] for r in items if r["first"] is not None)
    require(sum(roll.values()) == 36, "missing fixed rollout subset")
    examples = []
    for row in (r for r in items if not r["match"]):
        examples.append(
            {
                k: row[k]
                for k in (
                    "id",
                    "domain",
                    "tokens",
                    "gold",
                    "reference_token",
                    "test_token",
                    "reference_margin",
                    "test_margin",
                    "reference_gold_logprob",
                    "test_gold_logprob",
                    "reference_score_at_reference",
                    "reference_score_at_test",
                    "test_score_at_reference",
                    "test_score_at_test",
                )
            }
        )
        if len(examples) == 3:
            break
    return {
        "overall": overall,
        "strata": strata,
        "rollouts": {
            "prompts": 36,
            "complete_agreements": roll[17],
            "first_divergence_1_based": {str(i): roll[i] for i in range(1, 17)},
        },
        "discordant_examples": examples,
    }


def analyze(study, root, engines):
    raw = study.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == STUDY_SHA256, "unknown study")
    corpus = [json.loads(line) for line in raw.splitlines()]
    all_ids = {r["id"] for r in corpus}
    rows = sorted(
        [r for r in corpus if r["split"] == "holdout"],
        key=lambda r: r["id"],
    )
    expected = {r["id"] for r in rows}
    require(len(rows) == len(expected) == 1008, "incorrect held-out denominator")
    captures = {name: index(root / name, name, expected, all_ids) for name in engines}
    pairs = {p: [] for p in combinations(engines, 2)}
    gold = {e: [] for e in engines}
    for r in rows:
        parsed = {e: records[r["id"]] for e, (_, records) in captures.items()}
        verified = {
            e: scores(root, e, captures[e][0], obs, r) for e, obs in parsed.items()
        }
        arrays = {e: values[0] for e, values in verified.items()}
        parsed = {e: values[1] for e, values in verified.items()}
        for e, obs in parsed.items():
            gold[e].append(-obs["gold_logprob"])
        for (ref, test), vals in pairs.items():
            vals.append(
                {
                    **r,
                    **row_metrics(parsed[ref], parsed[test], arrays[ref], arrays[test]),
                }
            )
    summary = {f"{a}__{b}": report(v) for (a, b), v in pairs.items()}
    out = {
        "schema_version": 1,
        "kind": "heldout_llama31_short_prefix_fidelity",
        "study_sha256": STUDY_SHA256,
        "heldout": 1008,
        "engines": {k: v[0] for k, v in captures.items()},
        "mean_gold_nll": {k: float(np.mean(v)) for k, v in gold.items()},
        "comparisons": summary,
    }
    if "w8a8" in engines:
        gates = {}
        for stock in ENGINES[:2]:
            value = summary[stock + "__w8a8"]["overall"]
            gates[stock] = {
                "top1": value["wilson_lower_95"] >= 0.99,
                "nll": value["paired_delta_nll_upper_95"] <= 0.02,
            }
        out["w8a8_gates"] = gates
        out["w8a8_promoted"] = all(
            ok for verdict in gates.values() for ok in verdict.values()
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("engine_root", type=Path)
    p.add_argument("--stock-only", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            analyze(a.study, a.engine_root, ENGINES[:2] if a.stock_only else ENGINES),
            indent=2,
            allow_nan=False,
        )
    )
