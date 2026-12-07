"""Public projection of one sealed adapter run_native row.

The adapter logs the receiver argv, temporary working directory, pre-launch monotonic time and the
returned subprocess code after the call completes. Re-encoding must reproduce the original JSONL
bytes. OS-sampled executable identity, syscalls and elapsed times have separate evidence.
"""

import json
import re
from datetime import datetime, timezone

from control_native_commands import COUNTS, native_line, sha


def published_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def read_member(rel, data, manifest_sha256):
    role, call, name = rel.parts[-3:]
    if role not in COUNTS or not re.fullmatch(r"call-[1-9][0-9]?", call) or name != "command.json":
        raise ValueError("unexpected native command path")
    number = int(call[5:])
    if number > COUNTS[role] or not 0 < len(data) <= 2048:
        raise ValueError("native command bounds")
    value = json.loads(data)
    if not isinstance(value, dict) or set(value) != {
        "role", "call", "manifest_sha256", "observed_utc", "source_sha256", "source_bytes",
        "request_sha512", "registry_sha512", "job_sha256", "registry_sha256", "scratch_suffix",
        "started_mono_ns", "exit_code",
    }:
        raise ValueError("native command projection fields")
    # The guest uses the compact observer encoder. The offhost mirror and published bundle
    # use the indented encoder. Each path has just one serialization of the complete object.
    compact = (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    if data != compact and data != published_bytes(value):
        raise ValueError("noncanonical native command projection")
    if type(value["call"]) is not int or (value["role"], value["call"], value["manifest_sha256"]) != (
        role, number, manifest_sha256,
    ):
        raise ValueError("native command path or manifest binding")
    for key in ("manifest_sha256", "source_sha256", "registry_sha256", "job_sha256"):
        if not isinstance(value[key], str) or not re.fullmatch(r"sha256:[a-f0-9]{64}", value[key]):
            raise ValueError("native command SHA-256 field")
    if any(not isinstance(value[k], str) for k in (
        "scratch_suffix", "registry_sha512", "request_sha512", "observed_utc"
    )):
        raise ValueError("native command string fields")
    observed = datetime.fromisoformat(value["observed_utc"])
    if observed.tzinfo != timezone.utc or observed.isoformat() != value["observed_utc"]:
        raise ValueError("native command observation time")
    raw = native_line(value["registry_sha512"], value["request_sha512"], value["scratch_suffix"],
                      value["started_mono_ns"], value["exit_code"])
    if type(value["source_bytes"]) is not int or len(raw) != value["source_bytes"] or sha(raw) != value["source_sha256"]:
        raise ValueError("native command source digest")
    return value
