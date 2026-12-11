"""End-to-end tests for the water-quality compliance operator and console.

Run with:  python -m pytest -q  (or: python -m pytest waterqual/tests -q)
"""

import math
import random

import pytest

from waterqual import (
    ComplianceOperator,
    RegulationConsole,
    estimate,
    km_median,
    OPEN,
    RESTRICT,
    ESCALATE,
    QUEUE,
)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def build_frames(seed, n_sections=8, per_section=800, lod_low=0.5, lod_high=12.0,
                 det_frac=0.55, spread=30.0):
    random.seed(seed)
    frames = []
    for s in range(n_sections):
        sec = f"S{s}"
        for i in range(per_section):
            if random.random() < det_frac:
                val = random.random() * spread
                lod = random.uniform(0.1, 6.0)
                nd = False
            else:
                val = None
                lod = random.uniform(lod_low, lod_high)
                nd = True
            frames.append((f"{sec}-{i}", 1, sec, val, lod, nd))
    return frames


def reference_ratio(frames, section, theta):
    det, lods = [], []
    for tid, ver, sec, val, lod, nd in frames:
        if sec != section:
            continue
        (lods if nd else det).append(lod if nd else val)
    return estimate(det, lods, theta)


# --------------------------------------------------------------------------- #
# 1. The bias the spec warns about: fill-zero / fill-half / delete
# --------------------------------------------------------------------------- #
def test_naive_fill_zero_understates_polluted_section():
    """Filling NDs with 0 halves a heavy-polluted section's true ratio.

    Half the samples use a fine limit and are detected above the red line; half
    use a coarse limit (15) that hides true values of 8..14 -- every one of
    which is still above the red line of 5 but recorded only as ND.
    """
    random.seed(1)
    det, lods = [], []
    for _ in range(1000):
        det.append(random.uniform(8.0, 20.0))   # fine sensor, above theta
    for _ in range(1000):
        lods.append(15.0)                       # coarse sensor hides >theta

    theta = 5.0
    est = estimate(det, lods, theta)
    assert est.ratio_status == "estimated"
    assert est.ratio > 0.99                     # honestly ~100% over

    naive_zero = len(det) / (len(det) + len(lods))  # undetected -> 0
    assert abs(naive_zero - 0.5) < 1e-9             # halved!
    assert est.ratio > naive_zero + 0.4


def test_naive_delete_overstates_clean_section():
    """Deleting NDs turns a mostly-clean section into "all over the line".

    True state: 90% of samples are clean (0.3), the coarse limit 5 hides them
    all as ND; one in ten is genuinely 8 (over the red line of 5) and is
    detected.  The honest ratio is 0.10.  Deleting the NDs leaves only the
    enriched detected set and claims 100% over the line.
    """
    det = [8.0] * 100        # polluted tenth, above theta
    lods = [5.0] * 900       # clean ninetiethes, hidden as ND below limit

    theta = 5.0
    est = estimate(det, lods, theta)
    assert est.ratio_status == "estimated"
    assert abs(est.ratio - 0.10) < 1e-9         # honest

    naive_del = len([x for x in det if x > theta]) / len(det)  # delete NDs
    assert naive_del == 1.0                      # claims every sample over
    assert naive_del > est.ratio + 0.8


def test_fill_zero_understates_vs_delete_overstates_same_data():
    """Same mixed data: fill-zero < KM < delete, demonstrating opposite bias."""
    random.seed(3)
    latent = [math.exp(random.gauss(2.0, 0.9)) for _ in range(6000)]
    det, lods = [], []
    for x in latent:
        lod = random.uniform(1.0, 15.0)
        if x < lod:
            lods.append(lod)
        else:
            det.append(x)
    theta = 8.0
    est = estimate(det, lods, theta)
    n = len(det) + len(lods)
    naive_zero = len([x for x in det if x > theta]) / n
    naive_del = len([x for x in det if x > theta]) / len(det)
    true = sum(1 for x in latent if x > theta) / len(latent)
    assert naive_zero <= est.ratio <= naive_del
    assert abs(est.ratio - true) < 0.02
    # the naive methods are materially biased
    assert naive_zero < true - 0.05
    assert naive_del > true + 0.05


# --------------------------------------------------------------------------- #
# 2. Multi-LOD correctness against ground truth
# --------------------------------------------------------------------------- #
def test_multi_lod_ratio_matches_truth():
    random.seed(4)
    latent = [math.exp(random.gauss(2.2, 1.0)) for _ in range(30000)]
    det, lods = [], []
    for x in latent:
        lod = random.uniform(0.5, 20.0)  # many different limits
        if x < lod:
            lods.append(lod)
        else:
            det.append(x)
    for theta in (3.0, 5.0, 10.0, 20.0):
        est = estimate(det, lods, theta)
        true = sum(1 for x in latent if x > theta) / len(latent)
        if theta <= max(det):
            assert est.ratio_status == "estimated"
            assert abs(est.ratio - true) < 0.02


def test_multi_lod_median_matches_truth():
    random.seed(5)
    latent = [math.exp(random.gauss(2.0, 1.0)) for _ in range(30000)]
    det, lods = [], []
    for x in latent:
        lod = random.uniform(0.5, 18.0)
        if x < lod:
            lods.append(lod)
        else:
            det.append(x)
    med = km_median(det, lods)
    true_med = sorted(latent)[len(latent) // 2]
    assert med is not None
    assert abs(med - true_med) / true_med < 0.03


# --------------------------------------------------------------------------- #
# 3. All-ND double boundary
# --------------------------------------------------------------------------- #
def test_all_nd_all_below_red_line_is_zero():
    est = estimate([], [2.0, 3.0, 5.0], 10.0)
    assert est.ratio_status == "zero"
    assert est.ratio == 0.0


def test_all_nd_crossing_red_line_undetermined():
    est = estimate([], [2.0, 12.0, 30.0], 10.0)
    assert est.ratio_status == "undetermined"
    assert est.ratio is None
    # honest interval: at most the fraction of limits above theta could hide
    assert est.ratio_lower == 0.0
    assert abs(est.ratio_upper - 2 / 3) < 1e-12


def test_nd_below_red_line_never_fabricated():
    # Mixed, but the only ND limits above theta coexist with detections above
    # -> identified and estimated, not flagged undetermined.
    det = [1.0, 2.0, 3.0, 50.0]
    lods = [20.0, 30.0]
    est = estimate(det, lods, 10.0)
    assert est.ratio_status == "estimated"
    assert 0.0 < est.ratio < 1.0


def test_theta_equal_max_detection_boundary():
    # theta == max(detected): no detection is *strictly* above the line.
    # Without an exceeding ND limit the ratio is provably zero ...
    est = estimate([5.0], [], 5.0)
    assert est.ratio_status == "zero"
    assert est.ratio == 0.0
    # ... but if an ND limit exceeds theta a value could hide above -> unknown.
    est = estimate([5.0], [8.0], 5.0)
    assert est.ratio_status == "undetermined"
    assert est.ratio is None


def test_median_undetermined_only_without_detections():
    # The largest detection always has P(X > x) = 0 <= 0.5, so the reverse-KM
    # median is identified whenever any detection exists.
    est = estimate([100.0], [1.0, 2.0, 3.0], 50.0)
    assert est.median_status == "estimated"
    assert est.median == 100.0
    # With no detections at all the median cannot be located.
    est = estimate([], [1.0, 2.0, 3.0], 50.0)
    assert est.median_status == "undetermined"
    assert est.median is None



# --------------------------------------------------------------------------- #
# 4. Unit scaling, shuffling, batch splitting — exact invariance
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("scale", [1.0, 0.001, 1000.0])
def test_unit_scaling_equivariance(scale):
    frames = build_frames(6, n_sections=4, per_section=500)
    theta = 8.0
    op = ComplianceOperator(theta=theta)
    op.ingest(frames)
    scaled = [(tid, ver, sec,
               None if val is None else val * scale,
               lod * scale, nd)
              for (tid, ver, sec, val, lod, nd) in frames]
    op2 = ComplianceOperator(theta=theta * scale)
    op2.ingest(scaled)
    for sec in ("S0", "S1", "S2", "S3"):
        a = op.estimate(sec)
        b = op2.estimate(sec)
        assert a.ratio_status == b.ratio_status
        if a.ratio is not None:
            assert abs(a.ratio - b.ratio) < 1e-9
        if a.median is not None:
            assert abs(a.median * scale - b.median) < 1e-9 * scale


def test_shuffle_invariance():
    frames = build_frames(7, n_sections=4, per_section=600)
    op = ComplianceOperator(theta=8.0)
    op.ingest(frames)
    base = {s: op.estimate(s) for s in ("S0", "S1", "S2", "S3")}
    random.seed(9)
    shuffled = frames[:]
    random.shuffle(shuffled)
    op2 = ComplianceOperator(theta=8.0)
    op2.ingest(shuffled)
    for s in base:
        a, b = base[s], op2.estimate(s)
        assert a.ratio_status == b.ratio_status
        assert (a.ratio is None and b.ratio is None) or abs(a.ratio - b.ratio) < 1e-12
        assert (a.median is None and b.median is None) or abs(a.median - b.median) < 1e-12


def test_batch_split_invariance():
    frames = build_frames(8, n_sections=4, per_section=600)
    op = ComplianceOperator(theta=8.0)
    op.ingest(frames)
    base = {s: op.estimate(s) for s in ("S0", "S1", "S2", "S3")}

    op2 = ComplianceOperator(theta=8.0)
    for chunk in _chunks(frames, 7):
        op2.ingest(chunk)
    for s in base:
        a, b = base[s], op2.estimate(s)
        assert a.ratio_status == b.ratio_status
        assert (a.ratio is None and b.ratio is None) or abs(a.ratio - b.ratio) < 1e-12
        assert (a.median is None and b.median is None) or abs(a.median - b.median) < 1e-12


def _chunks(seq, k):
    step = max(1, len(seq) // k)
    for i in range(0, len(seq), step):
        yield seq[i:i + step]


# --------------------------------------------------------------------------- #
# 5. De-duplication / stale frames
# --------------------------------------------------------------------------- #
def test_retransmission_higher_version_wins():
    op = ComplianceOperator(theta=5.0)
    op.ingest([("T1", 1, "A", 1.0, 0.1, False)])
    op.ingest([("T1", 2, "A", 100.0, 0.1, False)])
    est = op.estimate("A")
    assert est.n == 1
    assert est.max_detected == 100.0


def test_stale_lower_version_dropped():
    op = ComplianceOperator(theta=5.0)
    op.ingest([("T1", 5, "A", 100.0, 0.1, False)])
    op.ingest([("T1", 3, "A", 1.0, 0.1, False)])  # stale
    est = op.estimate("A")
    assert est.max_detected == 100.0
    assert op.stats()["accepted"] == 1


def test_equal_version_stable_tiebreak_order_independent():
    # Two equal-version frames differing in value: canonical winner must not
    # depend on arrival order.
    a = ("T1", 2, "A", 5.0, 0.1, False)
    b = ("T1", 2, "A", 9.0, 0.1, False)
    op1 = ComplianceOperator(theta=5.0); op1.ingest([a, b])
    op2 = ComplianceOperator(theta=5.0); op2.ingest([b, a])
    assert op1.estimate("A").max_detected == op2.estimate("A").max_detected


def test_duplicate_frames_idempotent():
    frames = build_frames(10, n_sections=3, per_section=400)
    op = ComplianceOperator(theta=8.0)
    op.ingest(frames)
    base = {s: op.estimate(s) for s in ("S0", "S1", "S2")}
    op.ingest(frames)  # replay all duplicates
    for s in base:
        assert op.estimate(s).ratio == base[s].ratio


def test_retransmission_updates_section_membership():
    op = ComplianceOperator(theta=5.0)
    op.ingest([("T1", 1, "A", 100.0, 0.1, False)])
    op.ingest([("T1", 2, "B", 100.0, 0.1, False)])  # moves section
    assert op.estimate("A").n == 0
    assert op.estimate("B").n == 1


# --------------------------------------------------------------------------- #
# 6. Compact vs index modes identical
# --------------------------------------------------------------------------- #
def test_modes_identical():
    frames = build_frames(12, n_sections=5, per_section=700)
    op_c = ComplianceOperator(theta=7.0, mode="compact")
    op_i = ComplianceOperator(theta=7.0, mode="index")
    op_c.ingest(frames); op_i.ingest(frames)
    for s in op_c.sections():
        a, b = op_c.estimate(s), op_i.estimate(s)
        assert a.ratio_status == b.ratio_status
        assert (a.ratio is None and b.ratio is None) or abs(a.ratio - b.ratio) < 1e-12
        assert (a.median is None and b.median is None) or abs(a.median - b.median) < 1e-12


# --------------------------------------------------------------------------- #
# 7. Regulator console
# --------------------------------------------------------------------------- #
class _FakeOp:
    def __init__(self):
        from waterqual import Estimate
        self.snap = {}
        self.Estimate = Estimate

    def set(self, sec, ratio, ver, status="estimated"):
        r = ratio
        self.snap[sec] = (self.Estimate(r, status, r, r, 1.0, "estimated",
                                        100, 60, 40, 10.0, 5.0), ver)

    def snapshot(self, sec):
        return self.snap[sec]


def test_console_crossing_open_to_restrict_once():
    op = _FakeOp(); c = RegulationConsole(op, red_line=0.10)
    op.set("A", 0.05, 1)
    assert c.sync("A") is None
    op.set("A", 0.20, 2)
    n = c.sync("A")
    assert n is not None and n.kind == RESTRICT
    # duplicate projection does nothing
    assert c.sync("A") is None


def test_console_stale_projection_ignored():
    op = _FakeOp(); c = RegulationConsole(op, red_line=0.10)
    op.set("A", 0.20, 5); assert c.sync("A").kind == RESTRICT
    op.set("A", 0.01, 4); assert c.sync("A") is None  # stale version
    assert c.outfalls["A"].status == RESTRICT


def test_console_fixed_conclusion_not_reopened():
    op = _FakeOp(); c = RegulationConsole(op, red_line=0.10)
    op.set("A", 0.20, 1); c.sync("A")
    op.set("A", 0.01, 2); c.sync("A")  # dip after fixed conclusion
    assert c.outfalls["A"].over is True
    assert c.outfalls["A"].status == RESTRICT


def test_console_missing_valve_escalates():
    op = _FakeOp(); c = RegulationConsole(op, red_line=0.10)
    c.register("B", valve_permission=False, retest_slots=3)
    op.set("B", 0.30, 1)
    n = c.sync("B")
    assert n.kind == ESCALATE


def test_console_full_retest_queues():
    op = _FakeOp(); c = RegulationConsole(op, red_line=0.10)
    c.register("C", valve_permission=True, retest_slots=0)
    op.set("C", 0.30, 1)
    n = c.sync("C")
    assert n.kind == QUEUE


def test_console_neighbor_with_resources_still_restricts():
    op = _FakeOp(); c = RegulationConsole(op, red_line=0.10)
    c.register("B", valve_permission=False, retest_slots=3)  # blocked
    c.register("D", valve_permission=True, retest_slots=1)   # healthy
    op.set("B", 0.30, 1); op.set("D", 0.30, 1)
    nb = c.sync("B"); nd = c.sync("D")
    assert nb.kind == ESCALATE
    assert nd.kind == RESTRICT


def test_console_fixed_conclusion_downgrade_after_revoke():
    op = _FakeOp(); c = RegulationConsole(op, red_line=0.10)
    c.register("D", valve_permission=True, retest_slots=2)
    op.set("D", 0.30, 1); first = c.sync("D")
    assert first.kind == RESTRICT
    n2 = c.revoke_valve("D")
    assert n2.kind == ESCALATE
    # original notice untouched
    assert c.outfalls["D"].notices[0].kind == RESTRICT
    assert c.outfalls["D"].notices[0] is first


def test_console_fixed_conclusion_downgrade_after_zero_quota():
    op = _FakeOp(); c = RegulationConsole(op, red_line=0.10)
    c.register("E", valve_permission=True, retest_slots=2)
    op.set("E", 0.30, 1); c.sync("E")
    n2 = c.zero_retest("E")
    assert n2.kind == QUEUE


def test_notice_immutable():
    op = _FakeOp(); c = RegulationConsole(op, red_line=0.10)
    op.set("A", 0.20, 1); n = c.sync("A")
    with pytest.raises(AttributeError):
        n.ratio = 0.0


def test_undetermined_ratio_does_not_trigger_restrict():
    op = _FakeOp(); c = RegulationConsole(op, red_line=0.10)
    op.set("A", None, 1, status="undetermined")
    assert c.sync("A") is None
    assert c.outfalls["A"].over is False


# --------------------------------------------------------------------------- #
# 8. End-to-end: operator + console drive a real flip
# --------------------------------------------------------------------------- #
def test_end_to_end_retransmission_crosses_line():
    # Section starts clean, then retransmissions reveal heavy pollution.
    op = ComplianceOperator(theta=10.0)
    theta = 10.0
    clean = [(f"T{i}", 1, "OUT", 1.0, 0.5, False) for i in range(100)]
    op.ingest(clean)
    console = RegulationConsole(op, red_line=0.10)
    assert console.sync("OUT") is None  # ratio 0
    # retransmit a big block as detected high values (higher version)
    polluted = [(f"T{i}", 2, "OUT", 50.0, 0.5, False) for i in range(100)]
    op.ingest(polluted)
    n = console.sync("OUT")
    assert n is not None and n.kind == RESTRICT


# --------------------------------------------------------------------------- #
# 9. Cross-mode equality on retransmitted / stale traffic
# --------------------------------------------------------------------------- #
def test_modes_identical_with_retrans_and_stale():
    random.seed(21)
    base = []
    for i in range(5000):
        sec = f"S{i % 8}"
        nd = random.random() < 0.5
        base.append([f"T{i}", 1, sec,
                     None if nd else random.random() * 30,
                     random.uniform(0.5, 12) if nd else random.uniform(0.1, 6), nd])
    frames = list(base)
    for _ in range(1500):
        f = base[random.randrange(len(base))]
        nd = random.random() < 0.5
        frames.append([f[0], 2, f[2],
                       None if nd else random.random() * 30,
                       random.uniform(0.5, 12) if nd else random.uniform(0.1, 6), nd])
    for _ in range(1500):
        f = base[random.randrange(len(base))]
        frames.append([f[0], 0, f[2], f[3], f[4], f[5]])  # stale
    random.shuffle(frames)

    oc = ComplianceOperator(theta=8.0, mode="compact")
    oi = ComplianceOperator(theta=8.0, mode="index")
    oc.ingest(frames); oi.ingest(frames)
    assert oc.stats()["unique"] == oi.stats()["unique"]
    for s in oc.sections():
        a, b = oc.estimate(s), oi.estimate(s)
        assert a.ratio_status == b.ratio_status
        assert (a.ratio is None and b.ratio is None) or abs(a.ratio - b.ratio) < 1e-12
        assert (a.median is None and b.median is None) or abs(a.median - b.median) < 1e-12


# --------------------------------------------------------------------------- #
# 10. Version monotonicity and stale projection at the console
# --------------------------------------------------------------------------- #
def test_operator_section_version_bumps_on_change():
    op = ComplianceOperator(theta=10.0)
    op.ingest([("T1", 1, "A", 1.0, 0.5, False)])
    v1 = op.section_version("A")
    op.ingest([("T1", 2, "A", 50.0, 0.5, False)])  # real change
    v2 = op.section_version("A")
    assert v2 > v1
    op.ingest([("T1", 1, "A", 1.0, 0.5, False)])  # stale -> no bump
    assert op.section_version("A") == v2

