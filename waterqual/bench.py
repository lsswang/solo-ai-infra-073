"""Full-scale benchmark: 320k lab records, retransmissions + stale frames.

Checks the three hard requirements:
  * full ingest + all-section estimate within 3000 ms
  * single-record retransmission local update < 1 ms (no full rescan)
  * peak memory under 72 MB

Run:  python -m waterqual.bench [--mode compact|index]
"""

import argparse
import random
import resource
import time
import tracemalloc

from .core import ComplianceOperator


def gen_base(n=320_000, n_sections=64, seed=42):
    """Generate the unique base records (one frame each)."""
    random.seed(seed)
    base = []
    for i in range(n):
        sec = f"S{i % n_sections}"
        tid = f"T{i:09d}"
        nd = random.random() < 0.45
        if nd:
            val, lod = None, random.uniform(0.5, 12.0)
        else:
            val, lod = random.uniform(0.0, 30.0), random.uniform(0.1, 6.0)
        base.append([tid, 1, sec, val, lod, nd])
    return base


def gen_frames(n=320_000, n_sections=64, retrans=0.15, stale=0.15, seed=42):
    """Return frames in random arrival order with retransmissions and stale.

    Kept for API compatibility / small-scale use.  The 320k benchmark streams
    with :func:`iter_frames` instead so it does not hold every frame in memory.
    """
    base = gen_base(n, n_sections, seed)
    random.seed(seed + 1)
    frames = list(base)
    for _ in range(int(n * retrans)):
        f = base[random.randrange(n)]
        nd = random.random() < 0.45
        if nd:
            val, lod = None, random.uniform(0.5, 12.0)
        else:
            val, lod = random.uniform(0.0, 30.0), random.uniform(0.1, 6.0)
        frames.append([f[0], 2, f[2], val, lod, nd])
    for _ in range(int(n * stale)):
        f = base[random.randrange(n)]
        frames.append([f[0], 0, f[2], f[3], f[4], f[5]])
    random.shuffle(frames)
    return frames, base


def iter_frames(n=320_000, n_sections=64, retrans=0.15, stale=0.15, seed=42):
    """Stream frames (base + retransmissions + stale) without materialising all."""
    random.seed(seed + 1)
    for i in range(n):
        sec = f"S{i % n_sections}"
        tid = f"T{i:09d}"
        nd = random.random() < 0.45
        if nd:
            val, lod = None, random.uniform(0.5, 12.0)
        else:
            val, lod = random.uniform(0.0, 30.0), random.uniform(0.1, 6.0)
        yield [tid, 1, sec, val, lod, nd]
    for _ in range(int(n * retrans)):
        j = random.randrange(n)
        sec = f"S{j % n_sections}"
        nd = random.random() < 0.45
        if nd:
            val, lod = None, random.uniform(0.5, 12.0)
        else:
            val, lod = random.uniform(0.0, 30.0), random.uniform(0.1, 6.0)
        yield [f"T{j:09d}", 2, sec, val, lod, nd]
    for _ in range(int(n * stale)):
        j = random.randrange(n)
        sec = f"S{j % n_sections}"
        nd = random.random() < 0.45
        if nd:
            val, lod = None, random.uniform(0.5, 12.0)
        else:
            val, lod = random.uniform(0.0, 30.0), random.uniform(0.1, 6.0)
        yield [f"T{j:09d}", 0, sec, val, lod, nd]


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run(mode="compact", n=320_000):
    # ---- timing pass (no tracing: tracemalloc distorts wall time ~8x) ----
    op = ComplianceOperator(theta=8.0, mode=mode)
    t0 = time.perf_counter()
    for f in iter_frames(n):
        op.ingest_one(f)
    ingest_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for s in op.sections():
        op.estimate(s)
    estimate_ms = (time.perf_counter() - t0) * 1000.0

    # ---- memory pass: fresh operator, traced peak ----
    op_mem = ComplianceOperator(theta=8.0, mode=mode)
    tracemalloc.start()
    for f in iter_frames(n):
        op_mem.ingest_one(f)
    for s in op_mem.sections():
        op_mem.estimate(s)
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del op_mem

    # single-record local update latency (no full rescan): update + refresh ONLY
    # the touched section's non-parametric distribution.
    random.seed(123)
    update_lat = []
    refresh_lat = []
    for k in range(2000):
        j = random.randrange(n)
        sec = f"S{j % 64}"
        nd = random.random() < 0.45
        if nd:
            val, lod = None, random.uniform(0.5, 12.0)
        else:
            val, lod = random.uniform(0.0, 30.0), random.uniform(0.1, 6.0)
        frame = [f"T{j:09d}", 10_000 + k, sec, val, lod, nd]
        t = time.perf_counter()
        op.ingest_one(frame)
        t1 = time.perf_counter()
        op.estimate(sec)
        t2 = time.perf_counter()
        update_lat.append((t1 - t) * 1000.0)
        refresh_lat.append((t2 - t1) * 1000.0)

    update_lat.sort()
    refresh_lat.sort()

    def pct(l, p):
        return l[min(len(l) - 1, int(len(l) * p))]

    print(f"mode={mode}  unique={op.stats()['unique']}  backend=index={op._indexed}")
    print(f"  ingest (416k frames) : {ingest_ms:8.1f} ms")
    print(f"  all-section estimates: {estimate_ms:8.1f} ms")
    print(f"  total                : {ingest_ms + estimate_ms:8.1f} ms   (limit 3000)")
    print(f"  update   p50/p99/max : {pct(update_lat,0.5):.4f} / "
          f"{pct(update_lat,0.99):.4f} / {update_lat[-1]:.4f} ms   (limit 1, no rescan)")
    print(f"  refresh  p50/p99/max : {pct(refresh_lat,0.5):.4f} / "
          f"{pct(refresh_lat,0.99):.4f} / {refresh_lat[-1]:.4f} ms   (one section only)")
    print(f"  tracemalloc peak     : {peak/1e6:6.2f} MB   (limit 72)")
    print(f"  process RSS max      : {rss_mb():6.2f} MB")
    return {
        "ingest_ms": ingest_ms,
        "estimate_ms": estimate_ms,
        "peak_mb": peak / 1e6,
        "update_p99": pct(update_lat, 0.99),
        "refresh_p99": pct(refresh_lat, 0.99),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="compact", choices=["compact", "index"])
    ap.add_argument("-n", type=int, default=320_000)
    a = ap.parse_args()
    run(a.mode, a.n)
