#!/usr/bin/env python3
"""Measure a single, already-built libFuzzer worker, excluding build processes."""

import argparse
from pathlib import Path
import re
import resource
import subprocess
import sys
import tempfile
import time


SECONDS = 60
RSS_MIB = 64
MIN_EXECUTIONS = 100_000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--edges-only", action="store_true",
                        help="retain corpus units for edge coverage without hit-count buckets")
    args = parser.parse_args()
    if sys.platform not in ("linux", "darwin"):
        parser.error("RSS measurement requires Linux or macOS")
    if not args.corpus.is_dir() or not any(p.is_file() for p in args.corpus.iterdir()):
        parser.error("the regression corpus must contain at least one seed")

    with tempfile.TemporaryDirectory() as work:
        # Generated units live in the first directory. The checked-in seeds stay
        # read-only. libFuzzer chooses its mutation size from those seeds.
        generated = Path(work) / "corpus"
        generated.mkdir()
        flags = [f"-max_total_time={SECONDS}", f"-rss_limit_mb={RSS_MIB}",
                 "-seed=1", "-verbosity=0", "-print_final_stats=1"]
        if args.edges_only:
            flags.append("-use_counters=0")
        command = [args.worker.resolve(), *flags, generated, args.corpus.resolve()]
        start = time.monotonic()
        with tempfile.TemporaryFile() as output:
            try:
                result = subprocess.run(command, cwd=work, stdout=output,
                                        stderr=subprocess.STDOUT, timeout=SECONDS + 30)
            except subprocess.TimeoutExpired:
                sys.exit("libFuzzer exceeded its wall-clock deadline")
            elapsed = time.monotonic() - start
            # This script has only one child. The OS remembers its exact peak
            # even if it freed memory between libFuzzer's own periodic checks.
            peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            peak_bytes = peak * 1024 if sys.platform == "linux" else peak
            executions = 0
            output.seek(0)
            for line in output:
                sys.stdout.buffer.write(line)
                count = re.fullmatch(rb"stat::number_of_executed_units:\s*(\d+)\s*", line)
                if count:
                    executions = int(count[1])

    print(f"{args.worker.name}: {elapsed:.2f} s, {executions} executions, "
          f"kernel peak RSS {peak_bytes} bytes")
    if result.returncode:
        sys.exit(f"libFuzzer exited with status {result.returncode}")
    if peak_bytes > RSS_MIB * 1024**2:
        sys.exit(f"worker exceeded {RSS_MIB} MiB RSS")
    if elapsed < SECONDS or executions < MIN_EXECUTIONS:
        sys.exit(f"expected at least {SECONDS} s and {MIN_EXECUTIONS} executions")


if __name__ == "__main__":
    main()
