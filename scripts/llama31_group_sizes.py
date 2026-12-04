"""Wire sizing for prospective bounded groups over the registered 8B projection layout."""

import hashlib
import json
import struct
from functools import cache
from itertools import accumulate
from math import comb

GROUPS = (32,) * 31 + (31,)
ROLES = 225
CAP = 32 << 20
FRAMING = 80
MAX_DIGITS = 38


@cache
def likely_unique(depth, queries):
    """Prove a conservative leaf count for fresh, unselected uniform draws."""
    domains = {(19, 1500): 1430, (16, 1000): 880, (12, 1000): 625, (8, 1000): 192}
    u = domains[depth, queries]
    n, m = 1 << depth, u - 1
    repeats = queries - m
    # U <= m implies either description of the same event. Union-bound over
    # all m-element subsets of leaves, or all subsets of repeated draws.
    # Even after conditioning on earlier draws, the next repeats with
    # probability at most (q-1)/n. Compare against 2^-160 in integers.
    if not (
        comb(n, m) * m**queries << 160 < n**queries
        or comb(queries, repeats) * (queries - 1) ** repeats << 160 < n**repeats
    ):
        raise ValueError("distinct leaf lower bound lacks its declared confidence")
    return u


@cache
def recursive_extent(rows, k, digits):
    """Derive both wire endpoints from the registered Ext16 level schedule."""
    row_bits, k_bits, digit_bits = ((v - 1).bit_length() for v in (rows, k, digits))
    cols = min(18, row_bits + k_bits)
    physical_rows = 1 << (row_bits + k_bits + digit_bits - cols)
    levels = [(cols + 1, min(6, cols + 1), physical_rows, 1500)]
    scalar_bytes = 0
    while cols > 8:
        row_rounds = min(4, cols - 6)
        cols -= row_rounds
        levels.append((cols + 2, min(6, cols + 1), 16 << row_rounds, 1000))
        scalar_bytes += 64 + 3 * row_rounds * 64
    scalar_bytes += 64 << cols
    lower = statistical_floor = upper = scalar_bytes
    for depth, cap, words, queries in levels:
        fixed = 26 + ((1 << (depth - cap)) + 7) // 8
        # If all draws coincide, exactly one salted column and its full
        # authentication path are encoded. Splitting any occupied subtree
        # cannot decrease the sum of unique salts and missing siblings.
        lower += fixed + 4 * words + 64 * (depth + 1)
        unique = min(queries, 1 << depth)
        frontier = 2 + sum(min(1 << d, unique) for d in range(1, depth))
        upper += fixed + 4 * words * unique + 64 * frontier
        typical = likely_unique(depth, queries)
        # At internal height i, a subtree covers at most 2^i queried leaves.
        covered = 2 + sum((typical + (1 << i) - 1) >> i for i in range(1, depth))
        statistical_floor += fixed + 4 * words * typical + 64 * covered
    return lower, statistical_floor, upper


def group(tiles, n, sums):
    """sums[slot] is the sum of canonical activation digit counts at that slot."""
    total = max_prefix = over_prefix = over_frame = 0
    peak = (0, 0, 0)
    for slot, offset, rows, dw, body in tiles:
        prefix = FRAMING + rows * (2 * n + 4 * (n * (dw - 1) + sums[slot]))
        total += prefix
        max_prefix = max(max_prefix, prefix)
        over_prefix += prefix > CAP
        over_frame += prefix + body > CAP
        peak = max(peak, (prefix + body, slot, offset))
    return {
        "prefix_bytes": total,
        "max_prefix_bytes": max_prefix,
        "max_all_draw_frame_bytes": peak[0],
        "max_slot": peak[1],
        "max_offset": peak[2],
        "prefixes_over_cap": over_prefix,
        "all_draw_bounds_over_cap": over_frame,
    }


def admitted_digit_sums(tiles, n):
    # All tiles of a role share its activation, including the final ragged tile.
    upper = [MAX_DIGITS * n] * ROLES
    for slot, _, rows, dw, body in tiles:
        limit = (CAP - body - FRAMING - 2 * n * rows) // (4 * rows) - n * (dw - 1)
        upper[slot] = min(upper[slot], limit)
    if min(upper) < n:
        raise ValueError("the minimum supported activation width cannot be admitted")
    return upper


def envelope(tiles, widths_by_group, body_min, statistical_floor, body_max, external):
    if len(widths_by_group) != len(GROUPS):
        raise ValueError("wrong number of groups")
    groups = [group(tiles, n, sums) for n, sums in zip(GROUPS, widths_by_group)]
    peak = max(range(len(groups)), key=lambda g: groups[g]["max_all_draw_frame_bytes"])
    prefix = sum(g["prefix_bytes"] for g in groups)
    return {
        "all_group_prefix_bytes": prefix,
        "minimum_64gib_parts_for_receipts_if_uniform_leaf_thresholds_hold": (
            (prefix + statistical_floor - 1) // (64 << 30) + 1
        ),
        "known_public_components_floor_bytes": prefix + body_min + external,
        "known_component_floor_bytes_if_uniform_leaf_thresholds_hold": prefix
        + statistical_floor
        + external,
        "all_draw_receipt_upper_bytes": prefix + body_max,
        "known_public_components_upper_bytes": prefix + body_max + external,
        "largest_prefix_bytes": max(g["max_prefix_bytes"] for g in groups),
        "largest_all_draw_frame": {
            "group": peak,
            **{
                k: groups[peak][k]
                for k in ("max_all_draw_frame_bytes", "max_slot", "max_offset")
            },
        },
        "total_prefixes_over_cap": sum(g["prefixes_over_cap"] for g in groups),
        "total_all_draw_bounds_over_cap": sum(
            g["all_draw_bounds_over_cap"] for g in groups
        ),
        "groups_failing_uniform_size_preflight": [
            i for i, g in enumerate(groups) if g["all_draw_bounds_over_cap"]
        ],
        "passes_uniform_size_preflight": all(
            g["all_draw_bounds_over_cap"] == 0 for g in groups
        ),
    }


def digit_sums(widths):
    if (
        len(widths) != sum(GROUPS) * ROLES
        or min(widths) < 1
        or max(widths) > MAX_DIGITS
    ):
        raise ValueError("invalid row-major numerical projection widths")
    return [
        [
            sum(widths[start * ROLES + slot : (start + n) * ROLES : ROLES])
            for slot in range(ROLES)
        ]
        for n, start in zip(GROUPS, accumulate(GROUPS, initial=0))
    ]


def retained_session(requests, registry_bytes):
    """Keep five released proofs simultaneously and one verifier-owned registry."""
    if len(requests) != 5:
        raise ValueError("incomplete five-request session")

    def share_registry(field):
        return sum(r[field] - registry_bytes for r in requests) + registry_bytes

    return {
        "known_floor_bytes": share_registry("known_public_components_floor_bytes"),
        "known_floor_bytes_if_uniform_leaf_thresholds_hold": share_registry(
            "known_component_floor_bytes_if_uniform_leaf_thresholds_hold"
        ),
        "known_all_draw_upper_bytes": share_registry(
            "known_public_components_upper_bytes"
        ),
        "nonshareable_all_draw_receipt_upper_bytes": sum(
            r["all_draw_receipt_upper_bytes"] for r in requests
        ),
        "max_all_draw_frame_bytes": max(
            r["largest_all_draw_frame"]["max_all_draw_frame_bytes"] for r in requests
        ),
        "all_draw_bounds_over_cap": sum(
            r["total_all_draw_bounds_over_cap"] for r in requests
        ),
    }


def registered_tiles(projections, layout_bytes, preflight_pin):
    rows = []
    if projections is not None:
        for slot, p in enumerate(projections):
            output, k, d = (p[key] for key in ("rows", "k", "weight_digits"))
            tile_rows = 1 << (28 - (k - 1).bit_length() - (d - 1).bit_length())
            rows.extend(
                (slot, off, min(tile_rows, output - off), k, d)
                for off in range(0, output, tile_rows)
            )
    if layout_bytes is not None:
        if hashlib.sha256(layout_bytes).hexdigest() != preflight_pin:
            raise ValueError("layout differs from the measured 336-tile preflight")
        observed = [
            tuple(row[key] for key in ("slot", "offset", "rows", "k", "weight_digits"))
            for row in map(json.loads, layout_bytes.splitlines())
        ]
        if rows and observed != rows:
            raise ValueError(
                "registered role geometry differs from measured #196 preflight"
            )
        rows = observed
    digest = hashlib.sha256(b"".join(struct.pack("<5I", *r) for r in rows)).hexdigest()
    if digest != "b9d5b21f80b7415de7b25701f01802976431741ee7bb032ef3540b3ad75017e9":
        raise ValueError("changed slot, tile offset, shape or registered digit width")
    return rows, digest


def size_groups(
    bounds, layout_bytes, short, widths=None, corpus=None, projections=None
):
    preflight_pin = short["cohorts"]["32"]["package"]["preflight_sha256"]
    registered, layout_pin = registered_tiles(projections, layout_bytes, preflight_pin)
    templates = {(r, k, d): b for r, k, d, b, _ in bounds["inventory"]["templates"]}
    body_floor = statistical_floor = 0
    tiles = []
    for s, o, r, k, d in registered:
        lower, likely, upper = recursive_extent(r, k, d)
        if upper != templates[r, k, d]:
            raise ValueError("level schedule differs from the frozen wire sizing")
        body_floor += lower
        statistical_floor += likely
        tiles.append((s, o, r, d, upper))
    protocol = bounds["protocol"]
    if (
        len(tiles),
        len({(s, o) for s, o, *_ in tiles}),
        sum(t[-1] for t in tiles),
        CAP,
        FRAMING,
        MAX_DIGITS,
    ) != (
        336,
        336,
        protocol["body_upper_bytes_all_tiles"],
        protocol["frame_cap_bytes"],
        protocol["framing_and_context_per_tile_bytes"],
        protocol["reserved_activation_digits"],
    ):
        raise ValueError("registered geometry or wire budget changed")
    groups, positions = len(GROUPS), sum(GROUPS)
    reg = short["cohorts"]["32"]["package"]["registry_bytes"]
    emb = short["cohorts"]["32"]["package"]["embedding_bytes"] // 32
    activation = 2 * positions * bounds["inventory"]["sum_of_role_input_widths"]
    external = reg + positions * emb + activation
    body = groups * sum(tile[-1] for tile in tiles)
    body_floor *= groups
    statistical_floor *= groups

    def scenario(digits):
        return envelope(tiles, digits, body_floor, statistical_floor, body, external)

    maximum = scenario([[MAX_DIGITS * n] * ROLES for n in GROUPS])
    minimum = scenario([[n] * ROLES for n in GROUPS])
    accepted = scenario([admitted_digit_sums(tiles, n) for n in GROUPS])
    if accepted["total_all_draw_bounds_over_cap"]:
        raise ValueError("admitted-width envelope exceeds a frame budget")

    soundness = protocol["sdk_aggregate_interactive_bits_at_T8_and_T32"]
    if (
        soundness != short["cohorts"]["32"]["numerical"]["interactive_soundness_bits"]
        or soundness < 386
    ):
        raise ValueError("changed joint interactive budget")
    result = {
        "evidence_class": "DerivedRoofline",
        "measured_hardware_claims_permitted": False,
        "scope": "Conditional on a new authenticated cross-group causal graph with the same OBPR v2 framing, matrix tile layout, whole vocabulary at each position and existing per-role activation sidecars. The grouped verifier would need authenticated KV, absolute-position RoPE through position 1022 and exact causal softmax over up to 1023 terms. Group size preflight precedes Fiat–Shamir draws. Current generation admits only fixed BOS/Hello starting from empty history.",
        "layout_preflight_sha256": preflight_pin,
        "registered_tile_geometry": {
            "role_source": "llama31-8b-public-singleton.json",
            "source_sha256": "da605455980aa311f8f601923a59e19bab0a6102197b02a5d7e85fdcd541737f",
            "preflight_five_le32_geometry_words_sha256": layout_pin,
            "order": "slot, row offset, row count, K, global weight digits; one LE32 tuple per tile in receipt order",
        },
        "positions": positions,
        "positions_per_group": list(GROUPS),
        "frame_limit_bytes": CAP,
        "openings_per_reply": groups * len(tiles),
        "q44_opening_segments_per_reply": 4 * groups * len(tiles),
        "projection_activation_bytes": activation,
        "registry_bytes_once": reg,
        "embedding_opening_bytes": positions * emb,
        "recursive_body_upper_bytes": body,
        "recursive_body_floor_bytes": body_floor,
        "uniform_draw_storage_diagnostic": {
            "minimum_distinct_leaves_by_level": [1430, 880, 625, 192],
            "domain_sizes": [1 << i for i in (19, 16, 12, 8)],
            "draws": [1500, 1000, 1000, 1000],
            "any_threshold_failure_probability_per_reply_upper": "2^-144",
            "any_threshold_failure_probability_per_five_reply_session_upper": "2^-142",
            "recursive_body_lower_bytes_if_all_thresholds_hold": statistical_floor,
            "per_reply_public_component_floor_bytes_if_all_thresholds_hold": minimum[
                "known_component_floor_bytes_if_uniform_leaf_thresholds_hold"
            ],
            "five_releases_shared_registry_floor_bytes_if_all_thresholds_hold": 5
            * minimum["known_component_floor_bytes_if_uniform_leaf_thresholds_hold"]
            - 4 * reg,
            "assumption": "Fresh uniform draws with replacement on each honest query barrier, without selecting seeds or retrying for size. For each segment the union bound on too few distinct leaves is below 2^-160. Sum over 43,008 or 215,040 segments, respectively. This is a storage-event probability separate from the protocol soundness error.",
        },
        "body_floor_basis": "Each of the four segments contains a full frontier bitmap, at least one full physical column, and at least depth+1 salts plus missing-sibling hashes. Repeated transcript draws can name one leaf. Add every successor root, round scalar and terminal coefficient.",
        "known_public_components_floor_bytes": minimum[
            "known_public_components_floor_bytes"
        ],
        "storage_scope": "Known bytes include the trusted model registry, one authenticated embedding path per position, all projection-activation sidecars and all OBPR frames. Additional request, group lineage, transport and work buffers depend on the proposed protocol.",
        "one_digit_everywhere": minimum,
        "unrestricted_38_digits": maximum,
        "upper_with_every_role_uniformly_admitted": accepted,
        "two_copies_known_component_upper_bytes_if_admitted": 2
        * accepted["known_public_components_upper_bytes"],
        "one_session_retained_releases": {
            "releases": 5,
            "shared_registry_bytes": reg,
            "known_bytes_floor": 5 * minimum["known_public_components_floor_bytes"]
            - 4 * reg,
            "known_bytes_upper_if_each_passes": 5
            * accepted["known_public_components_upper_bytes"]
            - 4 * reg,
            "retention_rule": "RFC-0005 checks and hashes all release directories after prove exits. These counts retain the five batch-one releases on one volume and count the registry once. Separate receiver copies, weights, registered salts, OS/cache and temporary work are additional.",
            "adapter_max_part_bytes": 64 << 30,
            "adapter_max_parts_per_release": 10_000,
            "parts_note": "The 10,752 OBPR frames alone exceed 10,000 parts if exposed individually. Bounded aggregate parts can hold multiple individually capped 32 MiB frames.",
            "hosted_h200_minimum_free_disk_bytes": 500 << 30,
            "observed_h200_free_disk_bytes": None,
            "accessible_lucid_node_inventory": {
                "observed_utc": "2026-12-04T17:44:59Z",
                "artifact": "epic189-capacity/slurm-20261204-1744Z.txt",
                "sha256": "32e1a0d3b0f10af5c249c2fb34bba7b211ebf2b484d45bbdec2e2b18d71771ff",
                "gpu_totals_after_deduplicating_nodes": {
                    "H100_SXM": 8,
                    "H100_NVL": 2,
                    "RTX_PRO_6000": 3,
                },
                "advertised_H200_on_these_nodes": 0,
            },
            "lucid_h100_issuer_free_bytes_at_8850": bounds["disk"][
                "measured_alternate_staging"
            ]["issuer"]["available_bytes"],
            "lucid_cpu_receiver_free_bytes_at_8852": bounds["disk"][
                "measured_alternate_staging"
            ]["receiver"]["available_bytes"],
            "capacity_basis": "The 500 GiB hosted H200 provisioning minimum covers the entire work directory. The Lucid H100 and CPU measurements were snapshots on separate hosts, with four checkpoint shards and 336 original salt files already present on the H100 node.",
        },
        "live_full_KV_at_last_evaluated_position_bytes": positions * 32 * 2 * 1024 * 2,
        "conditional_projection_security": {
            "single_group_reported_interactive_bits": soundness,
            "projection_only_32_group_union_bits_approx": soundness - 5,
            "projection_only_guaranteed_integer_bits": 381,
            "assumptions": "For T=31 and 32 the weighted digit reduction charges the same degree, including one position-coefficient degree, and uses the same registered PCS levels. Each of 32 adaptively reached distinct groups must bind the full ordered request, absolute positions and authenticated prior state before challenges and validate all graph predecessors and greedy feedback. The union needs no group independence. Cross-group authentication, Fiat–Shamir and multi-session composition need their own admission.",
        },
        "counted_configuration": {
            "requests_per_session": 5,
            "sessions": 3,
            "projection_openings_per_session": 5 * groups * len(tiles),
            "projection_openings_over_15_replies": 15 * groups * len(tiles),
            "oboro_measured_h200_gpu_seconds_per_reply": None,
            "oboro_h200_overhead_multiple": None,
        },
    }
    if widths is not None:
        result["slot1_prompt0"] = {
            "scope": "Observed widths from this one serving request. Prefix sizes follow exactly from these widths. Recursive sizes are bounds for every query draw. Every other request needs its own preflight.",
            "numerical_widths_slurm_job": 8903,
            "numerical_widths_source_commit": "a51a09f82fd9a2d9ee386ea16cc42eff3ec72648",
            "numerical_summary_sha256": "9ee51b0d7e5b3a32c6613e2887d0c537c8149231c230cec90b32539cda7e08f1",
            "independent_integer_width_check": {
                "slurm_cpu_job": 8904,
                "source_commit": "e6f0ffc35bb8cddc78fc368d05a7f0878fe2cffd",
                "report_sha256": "264b1b3013a4527226b4ad18f94bbb10270fee612df1fc3c80da0bfe422334cd",
                "checked_role_positions": positions * ROLES,
            },
            "capture_sha512": "13c7f575296795725b3e1a05f6ee4b979ca016b6cec38df7d07c078aa829a3a98baf3010bb5c7818760f9b6a1e29ab5ed2b35d804db5ceabc8ca9254f55ebf52",
            "widths_sha512": hashlib.sha512(widths).hexdigest(),
            "width_layout": "1023 positions × 225 registered projection slots, one canonical grid width per byte",
            "observed_digit_counts": {d: widths.count(d) for d in sorted(set(widths))},
            **scenario(digit_sums(widths)),
        }
    if corpus is not None:
        if [(row["slot"], row["request_index"]) for row, _ in corpus] != [
            (s, i) for s in range(1, 4) for i in range(5)
        ]:
            raise ValueError("expected three ordered sessions of five requests")
        requests = [
            {**row, **scenario(digit_sums(raw_widths))} for row, raw_widths in corpus
        ]
        sessions = [retained_session(requests[i : i + 5], reg) for i in range(0, 15, 5)]
        result["frozen_fifteen_requests"] = {
            "requests": requests,
            "sessions_in_slot_order": sessions,
            "projected_individually_authenticated_frames": 15 * groups * len(tiles),
            "exact_numerical_prefix_bytes_across_fifteen_replies": sum(
                request["all_group_prefix_bytes"] for request in requests
            ),
            "all_frame_bytes_at_most": max(s["max_all_draw_frame_bytes"] for s in sessions),
            "largest_session_known_bytes_upper": max(
                s["known_all_draw_upper_bytes"] for s in sessions
            ),
            "all_counted_frames_admissible_for_every_draw": all(
                s["all_draw_bounds_over_cap"] == 0 for s in sessions
            ),
            "projection_only_conditional_interactive_bits_at_least": {
                "one_five_reply_session": 378,
                "all_three_sessions": 377,
            },
            "disk_scope": "A session retains five separately request-bound proof releases and one verifier registry. Sessions may run sequentially. If all 15 releases are retained together, share the registry once across them. Further request, KV handoff and bounded transport envelope bytes remain outside the modeled public components.",
            "all_fifteen_retained_known_upper_bytes_one_registry": sum(
                s["known_all_draw_upper_bytes"] for s in sessions
            )
            - 2 * reg,
        }
    return result
