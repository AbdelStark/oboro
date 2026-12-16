"""Pure-stdlib helpers for Bet 3 generator prefill scheduling and setup overlap.

Shared by scripts/brr/e2e.py, scripts/llama31-device-generate.py, and host unit
tests without requiring torch or numpy.
"""

from concurrent.futures import ThreadPoolExecutor
import json

PREFILL_POSITIONS = 512
GROUP_POSITIONS = 32


def parse_prompts(records, vocabulary, expected=None):
    """Check the batch before allocating any per-request capture files."""
    prompts = [json.loads(line) for line in records]
    if (not 1 <= len(prompts) <= 5 or (expected is not None and len(prompts) != expected)
            or any(not isinstance(row, list) or len(row) != PREFILL_POSITIONS
                   or any(type(t) is not int or not 0 <= t < vocabulary for t in row)
                   for row in prompts)):
        raise ValueError("expected one to five 512-token prompts matching the batch")
    return prompts


def resolve_prefill_schedule(
    total=PREFILL_POSITIONS,
    chunk=128,
    first_chunk=None,
    schedule=None,
    group_size=GROUP_POSITIONS,
):
    """Return a validated tuple of prefill chunk sizes summing to `total`.

    When `schedule` is given (comma-separated string or iterable of ints), it
    takes precedence. Otherwise, `first_chunk` (defaulting to `chunk`) runs
    first, followed by as many `chunk`-sized evaluations as fit, ending with the
    remainder (e.g. `first_chunk=32, chunk=128` -> `(32, 128, 128, 128, 96)`).

    Every chunk must be a positive multiple of `group_size` (32) so each chunk
    completes an integer number of issuer claim groups and keeps captures
    bit-identical across schedules.
    """
    if total <= 0 or group_size <= 0 or total % group_size != 0:
        raise ValueError("total must be a positive multiple of group_size")

    if schedule is not None and schedule != "":
        if isinstance(schedule, str):
            raw_parts = [part.strip() for part in schedule.split(",") if part.strip()]
            if not raw_parts:
                raise ValueError("empty prefill schedule")
            chunks = tuple(int(part) for part in raw_parts)
        else:
            chunks = tuple(int(part) for part in schedule)
        if not chunks:
            raise ValueError("empty prefill schedule")
    else:
        if chunk <= 0 or chunk > total or chunk % group_size != 0:
            raise ValueError(
                f"prefill chunk {chunk} must be a positive multiple of {group_size} <= {total}"
            )
        first = chunk if first_chunk is None else int(first_chunk)
        if first <= 0 or first > total or first % group_size != 0:
            raise ValueError(
                f"first prefill chunk {first} must be a positive multiple of {group_size} <= {total}"
            )
        out = [first]
        remaining = total - first
        while remaining > 0:
            step = min(chunk, remaining)
            out.append(step)
            remaining -= step
        chunks = tuple(out)

    if any(size <= 0 or size % group_size != 0 for size in chunks):
        raise ValueError(f"every prefill chunk must be a positive multiple of {group_size}: {chunks}")
    if sum(chunks) != total:
        raise ValueError(f"prefill chunks {chunks} sum to {sum(chunks)}, expected {total}")
    return chunks


def early_group_steps(chunks, group_size=GROUP_POSITIONS):
    """Return `(early_first_groups, early_batch_groups)` for issuer lane polling.

    The issuer lanes poll until the captures hold `first_groups` on pass 0, then
    `batch_groups` more on each subsequent pass. For `(32, 128, 128, 128, 96)`
    this yields `(1, 4)` so every prefill chunk triggers an immediate pass at
    cumulative groups `1, 5, 9, 13, 16`.
    """
    if not chunks or any(size <= 0 or size % group_size != 0 for size in chunks):
        raise ValueError(f"invalid prefill chunks for group size {group_size}: {chunks}")
    first_groups = chunks[0] // group_size
    batch_groups = (chunks[1] if len(chunks) > 1 else chunks[0]) // group_size
    return first_groups, batch_groups


class DeferredPinVerifier:
    """Hash pinned checkpoint files concurrently while GPU setup proceeds.

    Call `verify()` strictly before evaluating position 0; every expected digest
    must match or `ValueError` is raised fail-closed. Always call `close()` (or
    use as a context manager) to clean up worker threads.
    """

    def __init__(self, hasher, items):
        """`items` is a sequence of `(label, path, expected_digest)` tuples."""
        self._items = list(items)
        if not self._items:
            raise ValueError("expected at least one pinned artifact")
        self._pool = ThreadPoolExecutor(max_workers=len(self._items))
        self._futures = [
            (label, expected, self._pool.submit(hasher, path))
            for label, path, expected in self._items
        ]
        self._verified = False

    def verify(self):
        """Wait for all concurrent hashes and fail closed on any mismatch."""
        try:
            for label, expected, future in self._futures:
                actual = future.result()
                if actual != expected:
                    raise ValueError(f"unrecognized {label}")
            self._verified = True
        finally:
            self.close()

    @property
    def verified(self):
        return self._verified

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
