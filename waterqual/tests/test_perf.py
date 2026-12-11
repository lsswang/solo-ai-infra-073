"""Performance regression guards (small N, quick)."""

import random
import time

from waterqual import ComplianceOperator


def test_update_is_local_not_full_rescan():
    """A single retransmission update must not scale with total record count."""
    random.seed(0)
    n = 40_000
    op = ComplianceOperator(theta=8.0, mode="compact")
    for i in range(n):
        sec = f"S{i % 32}"
        nd = (i % 2 == 0)
        op.ingest_one([f"T{i:08d}", 1, sec,
                       None if nd else (i % 25) + 0.5,
                       ((i % 11) + 0.5), nd])

    # 500 single-record local updates; each touches one row + one section.
    t0 = time.perf_counter()
    for k in range(500):
        j = random.randrange(n)
        op.ingest_one([f"T{j:08d}", 1000 + k, f"S{j % 32}", 20.0, 0.5, False])
    elapsed_ms = (time.perf_counter() - t0) * 1000
    per_update = elapsed_ms / 500
    assert per_update < 1.0, f"update {per_update:.3f} ms >= 1 ms"


def test_total_compute_small_scale():
    random.seed(1)
    n = 40_000
    op = ComplianceOperator(theta=8.0)
    t0 = time.perf_counter()
    for i in range(n):
        sec = f"S{i % 32}"
        nd = (i % 3 == 0)
        op.ingest_one([f"T{i:08d}", 1, sec,
                       None if nd else (i % 30),
                       ((i % 9) + 0.5), nd])
    for s in op.sections():
        op.estimate(s)
    elapsed = time.perf_counter() - t0
    # 40k is 1/8 of 320k; allow a generous ceiling well under 3 s.
    assert elapsed < 3.0, f"small-scale compute {elapsed:.2f}s"
