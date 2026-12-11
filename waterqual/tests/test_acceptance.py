"""The spec's three "三路并核" acceptance tracks, consolidated.

1. Naive fill-zero / fill-half / delete all mis-judge clean and polluted
   sections in opposite directions.
2. Multi-LOD accuracy, all-ND double boundary, unit-scaling, shuffle and
   batch-split exactness.
3. Console: crossing flip, stale projection, missing permission / full retest,
   and immutable (read-only) issued notices.
"""

import math
import random

import pytest

from waterqual import (
    ComplianceOperator, RegulationConsole, estimate,
    OPEN, RESTRICT, ESCALATE, QUEUE,
)


# ---- Track 1: naive methods reverse the verdict --------------------------- #
def test_track1_naive_methods_reverse_verdicts():
    # Polluted section: every true value > red line, half hidden by coarse LOD.
    det = [12.0] * 500
    lods = [15.0] * 500           # true values ~12 < 15 -> ND, still > theta=5
    est = estimate(det, lods, 5.0)
    fill_zero = len(det) / (len(det) + len(lods))     # 0.5  (halved)
    delete = 1.0                                       # all detected over
    assert est.ratio == pytest.approx(1.0, abs=1e-9)
    assert fill_zero < est.ratio               # fill-zero under-counts
    assert delete >= est.ratio                 # delete over-counts

    # Clean section with a coarse limit: every true value is far below the red
    # line, yet a limit of 20 hides them all as ND.  Naive fill-half (10 > 5)
    # or deletion would claim ~100% over; the honest answer is *undetermined*
    # -- it refuses to fabricate a verdict.
    clean = estimate([], [20.0] * 1000, 5.0)
    assert clean.ratio_status == "undetermined"
    assert clean.ratio is None
    naive_half_over = 1.0    # 20/2 = 10 > 5 -> "all over"
    assert naive_half_over > (clean.ratio or 0.0)

    # A provable-clean section: every limit <= theta, so zero is exact.
    provable = estimate([], [4.0] * 1000, 5.0)
    assert provable.ratio_status == "zero"
    assert provable.ratio == 0.0


# ---- Track 2: multi-LOD / boundary / invariance --------------------------- #
def test_track2_multilod_against_truth():
    random.seed(42)
    latent = [math.exp(random.gauss(2.0, 1.0)) for _ in range(20000)]
    det, lods = [], []
    for x in latent:
        lod = random.uniform(0.5, 18.0)
        (lods if x < lod else det).append(lod if x < lod else x)
    theta = 8.0
    true = sum(1 for x in latent if x > theta) / len(latent)
    assert abs(estimate(det, lods, theta).ratio - true) < 0.02


def test_track2_all_nd_double_boundary():
    assert estimate([], [1.0, 2.0, 3.0], 5.0).ratio == 0.0
    assert estimate([], [1.0, 20.0], 5.0).ratio_status == "undetermined"


@pytest.mark.parametrize("scale", [0.001, 1.0, 500.0])
def test_track2_scaling_shuffle_batch(scale):
    random.seed(3)
    frames = []
    for i in range(4000):
        sec = f"S{i % 6}"
        nd = random.random() < 0.5
        frames.append([f"T{i}", 1, sec,
                       None if nd else random.random() * 20,
                       (random.uniform(0.5, 10) if nd else random.uniform(0.1, 5)),
                       nd])

    op = ComplianceOperator(theta=7.0)
    op.ingest(frames)
    base = {s: op.estimate(s) for s in op.sections()}

    # scaled units
    scaled = [[t, v, s, None if val is None else val * scale, lod * scale, nd]
              for (t, v, s, val, lod, nd) in frames]
    ops = ComplianceOperator(theta=7.0 * scale)
    ops.ingest(scaled)
    # shuffled
    sh = frames[:]; random.shuffle(sh)
    osh = ComplianceOperator(theta=7.0); osh.ingest(sh)
    # batch split
    ob = ComplianceOperator(theta=7.0)
    for i in range(0, len(frames), 37):
        ob.ingest(frames[i:i + 37])

    for s in base:
        a = base[s]
        for other in (ops, osh, ob):
            b = other.estimate(s)
            assert a.ratio_status == b.ratio_status
            if a.ratio is not None:
                assert abs(a.ratio - b.ratio) < 1e-9
            if a.median is not None:
                scale_f = scale if other is ops else 1.0
                assert abs(a.median * scale_f - b.median) < 1e-7 * max(1, scale)


# ---- Track 3: console behaviour ------------------------------------------- #
class _Op:
    def __init__(self):
        from waterqual import Estimate
        self.Estimate = Estimate
        self.snap = {}
    def set(self, sec, ratio, ver, status="estimated"):
        r = ratio
        self.snap[sec] = (self.Estimate(r, status, r, r, 1.0, "estimated",
                                        10, 6, 4, 9.0, 4.0), ver)
    def snapshot(self, sec):
        return self.snap[sec]


def test_track3_crossing_stale_resources_immutable():
    op = _Op(); c = RegulationConsole(op, red_line=0.10)
    op.set("A", 0.05, 1); assert c.sync("A") is None
    op.set("A", 0.20, 2); n = c.sync("A")
    assert n.kind == RESTRICT
    # stale / duplicate projection ignored
    op.set("A", 0.01, 1); assert c.sync("A") is None
    # fixed conclusion, immutable notice
    with pytest.raises(AttributeError):
        n.ratio = 0.0
    # missing valve -> escalate; full retest -> queue; healthy neighbor ok
    c.register("B", valve_permission=False, retest_slots=2)
    c.register("C", valve_permission=True, retest_slots=0)
    c.register("D", valve_permission=True, retest_slots=1)
    op.set("B", 0.3, 1); op.set("C", 0.3, 1); op.set("D", 0.3, 1)
    assert c.sync("B").kind == ESCALATE
    assert c.sync("C").kind == QUEUE
    assert c.sync("D").kind == RESTRICT
