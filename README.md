# waterqual — multi-detection-limit water-quality compliance operator

A statistically honest compliance operator for multi-centre water-quality labs
whose chromatographs have **different detection limits**.  Each lab reports
either an exact value or a non-detect (ND) plus that lab's limit; the true
value is only known to be *below* the limit.  The operator also powers a
**outfall regulation console** that turns threshold crossings into immutable
notices.

## Why the naive approaches are wrong

Mixed detection limits are **left-censored data**.  The usual shortcuts both
fail, in opposite directions:

| method              | clean section            | heavy-polluted section        |
|---------------------|--------------------------|-------------------------------|
| fill ND with `0`    | ok                       | **under-counts** (ratio halved)|
| fill ND with `LOD/2`| can **fabricate** exceedance | biased                     |
| delete NDs          | **over-counts** (all over) | over-counts                  |

Both are demonstrated in `tests/test_waterqual.py` (the fill-zero / delete
tests), matching the spec's "填零低估 / 删样高估" warning.

We instead use the **reverse Kaplan–Meier** estimator.  Reverse the sign,
`Y = -X`: NDs become ordinary right-censored observations at `-LOD` and
detections become events at `-x`.  Then

```
P(X > θ) = 1 - P(Y >= -θ)
```

computed from the KM product of `(1 - dᵢ/nᵢ)` over event times below `-θ`.
This is the non-parametric MLE for left-censored data and needs no distributional
assumption about the different limits.

## Identifiability: the two honest extremes

`P(X > θ)` is *identified* only when a detection lies strictly above the red
line (`θ < max(detected)`).  Otherwise:

* **all ND, every limit ≤ θ** → the exceedance ratio is **exactly 0** (no true
  value can exceed the line);
* **at least one ND limit > θ** → the ratio is **undetermined** (`None`), and
  we report the honest interval `[0, (#LOD > θ)/n]` instead of a fabricated
  point estimate.

The median is a detected value (the KM CDF only jumps at events); if the 0.5
crossing lies beyond the largest detection it is reported as undetermined.

## Storage organisation (the memory / latency trade-off)

The spec calls for two interchangeable organisations, chosen by load:

* **`mode="compact"`** (default) — per test id we keep only the *winning*
  record in flat `array` columns, a compact open-addressing id map, and one
  small `array('i')` index per section.  A refresh re-estimates **only that
  section**.  Cheapest memory; refresh cost is bounded by the section's sample
  size.
* **`mode="index"`** — the compact rows **plus** a sorted detected list and a
  sorted limit list per section.  Refreshes read the sorted structures directly
  (no per-query sort / collection), giving near-constant updates at a higher
  per-record index footprint.

Both modes share the same ingest, de-duplication and estimation maths and
produce **bit-identical** results (verified over 50k retransmitted/stale
records and in the test suite).

### De-duplication and staleness

Each test id keeps its **maximum version** ("更新次序").  Lower-version frames
are dropped as stale; equal-version frames are resolved by a deterministic
canonical tie-break, so results are independent of arrival order and of how a
batch is split.  Accepted changes bump that section's monotonic version, which
the console uses to reject stalled projections.

## Regulator console

`RegulationConsole` reads `(ratio, section_version)` snapshots and:

* flips an outfall from `OPEN` ("达标开放") to `RESTRICT` ("限流加复检") **once**
  when a retransmission lifts the ratio across the red line;
* ignores stale/duplicate projections;
* keeps a fixed over-limit conclusion (a later dip never silently re-opens it);
* gates a fresh restrict on **both** valve-control permission and a retest
  slot — otherwise emits `ESCALATE` ("上报待权") or `QUEUE` ("排队待检"), while
  a neighbouring outfall that has both still gets its restrict notice normally;
* after a fixed conclusion, revoking valve control or zeroing the retest quota
  emits a *new* downgrade notice without mutating the original;
* every `Notice` is **immutable** (`frozen` dataclass).

## API

```python
from waterqual import ComplianceOperator, RegulationConsole

op = ComplianceOperator(theta=10.0, mode="compact")   # red line in report units
op.ingest([
    # (test_id, version, section, value, lod, is_nd)
    ("T1", 1, "S1", 12.3, 0.5, False),   # detected
    ("T2", 1, "S1", None, 8.0, True),    # non-detect, limit 8.0
])
est = op.estimate("S1")
est.ratio          # P(X > theta) or None if undetermined
est.ratio_status   # "estimated" | "zero" | "undetermined" | "empty"
est.median         # reverse-KM median or None

console = RegulationConsole(op, red_line=0.10)
console.register("OUT-1", valve_permission=True, retest_slots=2)
console.sync("OUT-1")   # -> Notice | None
```

Frames may also be dicts (keys `test_id/检测编号`, `version/更新次序`,
`section/断面`, `value/测值`, `lod/检出下限`, `nd/未检出`).

## Performance (32 万条, retransmissions + stale)

Measured by `python -m waterqual.bench --mode {compact,index}`:

| metric                          | compact        | index          | limit   |
|---------------------------------|----------------|----------------|---------|
| ingest 416k frames              | ~1.2 s         | ~1.2 s         |         |
| all-section estimates           | ~0.07 s        | ~0.03 s        |         |
| **total compute**               | **~1.3 s**     | **~1.2 s**     | 3000 ms |
| single-record update (no rescan)| 0.005–0.01 ms  | 0.005–0.01 ms  | < 1 ms  |
| section refresh (one section)   | ~0.8 ms        | **~0.5 ms**    | < 1 ms  |
| **operator memory (traced peak)**| **~24 MB**    | **~33 MB**     | 72 MB   |

The single-record **local update is never a full rescan**: it touches one id
map slot, one row, and one section.  The compact mode's per-section refresh is
the only O(sample-size) step, exactly the trade-off the spec describes;
`index` mode keeps it near-constant.

## Tests

```
python -m pytest waterqual/tests -q
```

Covers: fill-zero/delete bias, multi-LOD accuracy vs. latent ground truth,
all-ND double boundary, unit scaling, shuffle and batch-split invariance,
de-duplication/staleness, compact-vs-index equality, the full console state
machine, notice immutability, and an operator→console retransmission flip.
