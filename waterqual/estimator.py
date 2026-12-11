"""Multi-detection-limit estimators for water-quality compliance.

The data model
--------------
A lab reports, for each sample, either

* a **detected** exact value ``x`` (a float), or
* a **non-detect** (ND) together with the lab's *detection limit* ``l``:
  the true value is known only to satisfy ``x < l``.  Each lab has its own
  sensitivity, so a single section can mix many different limits.

That is textbook **left-censored** data.  Filling NDs with ``0`` (or ``l/2``)
biases the exceedance proportion downward, deleting them biases it upward.
The non-parametric maximum-likelihood answer is the *reverse Kaplan-Meier*
estimator: reverse the sign, ``Y = -X``, so NDs become ordinary
**right-censored** observations at ``-l`` and detected values become events at
``-x``.  Then

    P(X > theta) = P(Y < -theta) = 1 - P(Y >= -theta)

and ``P(Y >= -theta)`` is the left limit of the KM survival curve, built from
the product of ``(1 - d_i / n_i)`` over every event time below ``-theta``.

Identifiability
---------------
``P(X > theta)`` is *identified* whenever an event lies at or above the red
line (``theta <= max(detected)``).  When ``theta`` is above every detection we
fall back to the two honest extremes required by the spec:

* every ND limit is ``<= theta`` (so every true value is ``< theta``)  -> the
  exceedance proportion is **exactly 0**;
* at least one ND limit is ``> theta`` (a true value could hide above theta)
  -> the proportion is **undetermined**; we never invent a point estimate.

For the undetermined case we still return the *honest* interval
``[0, (#ND with limit > theta)/n]`` rather than a fabricated number.

The median is a detected value (the KM CDF only jumps at events) or, when the
0.5 crossing falls beyond the largest detection, ``None`` / undetermined.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

__all__ = ["Estimate", "estimate", "threshold_exceedance", "km_median"]


@dataclass(frozen=True)
class Estimate:
    """Result of estimating a section's distribution at a threshold."""

    ratio: Optional[float]          # exceedance proportion, or None if undetermined
    ratio_status: str               # "estimated" | "zero" | "undetermined" | "empty"
    ratio_lower: Optional[float]    # honest lower bound (=-inf info) for undetermined
    ratio_upper: Optional[float]    # honest upper bound for undetermined
    median: Optional[float]         # median level, or None
    median_status: str              # "estimated" | "undetermined" | "empty"
    n: int
    n_detected: int
    n_nd: int
    max_detected: Optional[float]
    max_lod: Optional[float]


def _km_pass(detected: Sequence[float], lods: Sequence[float], theta: float):
    """One ascending pass over reversed (right-censored) data.

    Returns ``(ratio_km, median)`` where ``ratio_km`` is the reverse-KM
    ``P(X > theta)`` (only meaningful when ``theta <= max(detected)``) and
    ``median`` is the smallest detected value whose survival is ``<= 0.5``
    (or ``None`` when the crossing lies beyond the largest detection).
    """
    m = len(detected) + len(lods)
    # y = -x ; event flag 1 for detected, 0 for censored ND.
    obs = [(-x, 1) for x in detected]
    obs.extend((-l, 0) for l in lods)
    obs.sort(key=lambda t: t[0])  # ascending y  ==  descending x

    s0 = -theta
    g = 1.0          # running survival P(Y > y) after processed groups
    g_ratio = 1.0    # survival restricted to event times strictly below s0
    median = None
    i = 0
    while i < m:
        y = obs[i][0]
        j = i
        d = 0
        has_det = False
        while j < m and obs[j][0] == y:
            if obs[j][1]:
                d += 1
                has_det = True
            j += 1
        if has_det:
            # P(X > v) with v = -y, excluding the atoms at v itself.
            e_v = 1.0 - g
            if e_v <= 0.5:
                # Walking v downward, E(v) is non-decreasing; keep the last
                # (smallest) v still satisfying E(v) <= 0.5  -> the median.
                median = -y
        if d:
            at_risk = m - i
            factor = 1.0 - d / at_risk
            g *= factor
            if y < s0:  # strict: detected == theta does not exceed theta
                g_ratio *= factor
        i = j
    return 1.0 - g_ratio, median


def estimate(
    detected: Iterable[float],
    lods: Iterable[float],
    theta: float,
) -> Estimate:
    """Estimate ``P(X > theta)`` and the median for one section.

    Parameters
    ----------
    detected:
        Exact measured values (``X == x``).
    lods:
        Detection limits of the non-detects (``X < l``).
    theta:
        The compliance red line (threshold) in the same units as the values.
    """
    det = list(detected)
    nds = list(lods)
    n = len(det) + len(nds)
    if n == 0:
        return Estimate(None, "empty", None, None, None, "empty",
                        0, 0, 0, None, None)

    max_det = max(det) if det else None
    max_lod = max(nds) if nds else None

    # One pass gives both the KM ratio and the median (when a detection exists).
    if det:
        ratio_km, median = _km_pass(det, nds, theta)
        median_status = "estimated" if median is not None else "undetermined"
    else:
        ratio_km, median = 0.0, None
        median_status = "undetermined"

    # ---- exceedance proportion, with the two honest extremes --------------
    # P(X > theta) is identified only when a detection lies *strictly* above
    # theta (theta < max_det).  At theta >= max_det the tail is governed by
    # the ND limits: if any limit exceeds theta a true value could hide above
    # the line (undetermined); otherwise every value is provably below (zero).
    if max_det is None or max_det <= theta:
        ambiguous = 0
        for l in nds:
            if l > theta:
                ambiguous += 1
        if ambiguous:
            ratio = None
            ratio_status = "undetermined"
            ratio_lower = 0.0
            ratio_upper = ambiguous / n
        else:
            ratio = 0.0
            ratio_status = "zero"
            ratio_lower = 0.0
            ratio_upper = 0.0
    else:
        ratio = ratio_km
        if ratio < 0.0:
            ratio = 0.0
        elif ratio > 1.0:
            ratio = 1.0
        ratio_status = "estimated"
        ratio_lower = ratio
        ratio_upper = ratio

    return Estimate(
        ratio=ratio,
        ratio_status=ratio_status,
        ratio_lower=ratio_lower,
        ratio_upper=ratio_upper,
        median=median,
        median_status=median_status,
        n=n,
        n_detected=len(det),
        n_nd=len(nds),
        max_detected=max_det,
        max_lod=max_lod,
    )


def threshold_exceedance(
    detected: Iterable[float], lods: Iterable[float], theta: float
) -> Optional[float]:
    """Convenience: just the exceedance proportion (``None`` if undetermined)."""
    return estimate(detected, lods, theta).ratio


def km_median(detected: Iterable[float], lods: Iterable[float]) -> Optional[float]:
    """Convenience: just the reverse-KM median (``None`` if undetermined)."""
    det = list(detected)
    if not det:
        return None
    _, median = _km_pass(det, list(lods), float("-inf"))
    return median
