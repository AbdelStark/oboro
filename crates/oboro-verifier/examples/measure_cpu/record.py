"""Run from the repository root with CARGO_TARGET_DIR outside the checkout.

python3 crates/oboro-verifier/examples/measure_cpu/record.py result.json
python3 crates/oboro-verifier/examples/measure_cpu/record.py --check result.json
"""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def cpu():
    if sys.platform == "darwin":
        def sysctl(key):
            return command("sysctl", "-n", key)
        return {
            "model": sysctl("machdep.cpu.brand_string"),
            "physical_cores": int(sysctl("hw.physicalcpu")),
            "logical_cpus": int(sysctl("hw.logicalcpu")),
            "system_memory_bytes": int(sysctl("hw.memsize")),
            "os": command("sw_vers", "-productVersion"),
            "cpu_affinity": "OS scheduler",
            "arm_feat_sha512": int(sysctl("hw.optional.arm.FEAT_SHA512")),
        }
    fields = dict(line.split(":", 1) for line in Path("/proc/cpuinfo").read_text().split("\n\n")[0].splitlines() if ":" in line)
    info = {k.strip(): v.strip() for k, v in fields.items()}
    topo = [row.split(",") for row in command("lscpu", "-p=CPU,SOCKET,CORE").splitlines() if not row.startswith("#")]
    return {
        "model": info["model name"],
        "physical_cores": len({(socket, core) for _, socket, core in topo}),
        "logical_cpus": len(topo),
        "relevant_isa": sorted(set(info.get("flags", "").split()) & {"avx2", "sha_ni", "sha512"}),
        "system_memory_bytes": os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
        "os": platform.platform(),
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
    }


def source_digest():
    # Path followed by NUL, little-endian u64 length and exact bytes.
    files = [Path("Cargo.toml"), Path("Cargo.lock")]
    for name in ["core", "pcs", "verifier", "sha512-simd", "zeroize"]:
        crate = Path("crates") / ("oboro-" + name)
        files.append(crate / "Cargo.toml")
        files.extend(crate.glob("build.rs"))
        files.extend((crate / "src").rglob("*.rs"))
    files.extend(Path("crates/oboro-verifier/examples/measure_cpu").glob("*.rs"))
    h = hashlib.sha512()
    for path in sorted(files, key=str):
        data = path.read_bytes()
        h.update(str(path).encode() + b"\x00" + len(data).to_bytes(8, "little") + data)
    return h.hexdigest()


FEATURES = ["", "simd-sha512", "simd-sha512,parallel-q44"]


def measure(features, target):
    args = ["cargo", "+1.97.0", "build", "--release", "--offline", "--locked",
            "-p", "oboro-verifier", "--example", "measure_cpu"]
    if features:
        args += ["--features", features]
    subprocess.run(args, check=True)
    exe = target / "release" / "examples" / "measure_cpu"
    with tempfile.TemporaryFile() as output:
        p = subprocess.Popen([exe, "fuzz/corpus"], stdout=output)
        _, status, usage = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        if p.returncode:
            raise RuntimeError(f"benchmark exited with {p.returncode}")
        output.seek(0)
        records = [json.loads(line) for line in output]
    return {
        "features": features.split(",") if features else [],
        "executable_sha512": hashlib.sha512(exe.read_bytes()).hexdigest(),
        "process_peak_rss_bytes": usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "records": records,
    }


def check(doc):
    assert doc["schema_version"] == 1
    assert len(doc["runs"]) == 3
    segment_pins = {}
    for run, features in zip(doc["runs"], FEATURES):
        assert ",".join(run["features"]) == features
        settings, *rows = run["records"]
        parallel = "parallel-q44" in run["features"]
        assert settings["parallel_q44"] == parallel
        if not features:
            assert settings["merkle_backend"] == "scalar"
        assert settings["warmup_passes"] == 1 and settings["samples"] == 7
        expected_cases = {"public_fixture"} if parallel else {"public_fixture", "narrow", "wide"}
        assert {r["case"] for r in rows} == expected_cases
        for case in expected_cases:
            header, *samples = [r for r in rows if r["case"] == case]
            assert [r["sample"] for r in samples] == list(range(7))
            if case == "public_fixture":
                assert header["verified_draws"] == 872 and header["proof_bytes"] == 220694
                for row in samples:
                    elapsed = sum(row[name + "_ns"] for name in [
                        "preflight_and_decode", "transcript_and_sumcheck", "merkle", "column_checks"])
                    assert 0 < elapsed <= row["instrumented_total_ns"] and row["public_api_ns"] > 0
            else:
                d, count, cells = (23, 1369, 1) if case == "narrow" else (19, 616, 33792)
                assert [header[k] for k in ("depth", "queries", "rows", "cap")] == [d, count, cells, 11]
                assert header["column_bytes"] == 4 * count * cells
                assert header["encoded_bytes"] == (26 + (1 << (d-11))//8 +
                    64 * (header["siblings"] + count) + header["column_bytes"])
                assert (header["encoded_bytes"] > 32*1024**2) == (case == "wide")
                assert header["encoded_bytes"] <= header["wire_limit_bytes"]
                for row in samples:
                    assert 0 < row["decode_ns"] + row["verify_segment_ns"] == row["decode_and_verify_ns"]
                    assert row["prepared_verify_ns"] > 0
            assert segment_pins.setdefault(case, header) == header


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        check(json.loads(Path(sys.argv[2]).read_bytes()))
        return
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    target = Path(os.environ["CARGO_TARGET_DIR"]).resolve()
    if Path.cwd().resolve() in [target, *target.parents]:
        raise SystemExit("use a target directory outside the checkout")
    if any(os.environ.get(k) for k in ["RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_TARGET"]):
        raise SystemExit("run with the default Cargo release target and rustc flags")
    digest = source_digest()
    doc = {
        "schema_version": 1,
        "evidence_class": "MeasuredHardware",
        "scope": "A complete frozen public single-matrix proof and two separate synthetic authenticated Q44 segments.",
        "model_tier": None,
        "cpu": cpu(),
        "architecture": platform.machine(),
        "rustc": command("rustc", "+1.97.0", "-Vv"),
        "release_profile": "workspace default; no target-cpu=native",
        "base_revision": os.environ.get("OBORO_BENCH_REVISION") or command("git", "rev-parse", "HEAD"),
        "source_sha512": digest,
        "metadata_utc": command("date", "-u", "+%Y-%m-%dT%H:%M:%SZ"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_mem_per_node_MiB": os.environ.get("SLURM_MEM_PER_NODE"),
        "slurm_node": os.environ.get("SLURMD_NODENAME"),
        "protocol": "Wall times are nanoseconds. Public API and phase samples are separate successful calls. Each serial segment sample decodes, authenticates with a fresh plan, then authenticates with a reused plan and scratch. Peak RSS covers the whole example process, including input generation. Clocks and concurrent system activity are uncontrolled.",
        "runs": [measure(features, target) for features in FEATURES],
    }
    assert digest == source_digest(), "source changed during measurement"
    check(doc)
    Path(sys.argv[1]).write_text(json.dumps(doc, indent=2) + "\n")


if __name__ == "__main__":
    main()
