"""Compact, order-independent record store and compliance operator.

Two organisation modes are provided, as the workload requires:

``"compact"``
    Per test id we keep only the *winning* (highest-version) record in flat
    :mod:`array` columns, plus a compact open-addressing id map and one small
    ``array('i')`` of row ids per section.  A query re-estimates **only the
    requested section** from its rows.  Lowest memory; query cost bounded by
    the section's sample size.

``"index"``
    The same compact rows *plus* a sorted detected-values list and a sorted
    detection-limits list per section.  Queries read the sorted structures
    directly (no per-query sort), giving fast exceedance counts / medians at
    the price of a higher per-record index footprint.

Both modes share identical ingest, de-duplication, staleness handling and
estimation maths, so their results are bit-for-bit identical.

Frame de-duplication
--------------------
Each test id keeps its maximum ``version`` ("更新次序").  Frames with a lower
version are *stale* and dropped; frames with an equal version are resolved by a
deterministic canonical tie-break so the outcome is independent of arrival
order and of how a batch is split.  An accepted change bumps that section's
monotonic version, which the regulator console uses to reject stalled/stale
projections.
"""

from __future__ import annotations

import bisect
from array import array
from typing import Iterable, Optional

from .estimator import Estimate, _km_pass  # noqa: F401  (re-used maths)

__all__ = ["ComplianceOperator", "Frame", "make_frame"]

_EMPTY = 0xFFFFFFFFFFFFFFFF


class Frame:
    """A normalised lab frame.

    ``value`` is the exact measurement for a detection; for a non-detect it is
    ``None`` and ``lod`` carries the lab's detection limit (upper bound).
    """

    __slots__ = ("test_id", "version", "section", "value", "lod", "nd")

    def __init__(self, test_id, version, section, value, lod, nd):
        self.test_id = test_id
        self.version = int(version)
        self.section = section
        self.value = None if value is None else float(value)
        self.lod = None if lod is None else float(lod)
        self.nd = bool(nd)

    def canonical(self):
        """Total-order key used only for equal-version tie-breaking."""
        v = float("-inf") if self.value is None else self.value
        return (self.version, self.section, 1 if self.nd else 0,
                float("-inf") if self.lod is None else self.lod, v)


def make_frame(obj) -> Frame:
    """Accept tuples, dicts or :class:`Frame` and normalise to a Frame."""
    if isinstance(obj, Frame):
        return obj
    if isinstance(obj, dict):
        tid = obj.get("test_id", obj.get("检测编号"))
        ver = obj.get("version", obj.get("更新次序", 0))
        sec = obj.get("section", obj.get("断面"))
        nd = obj.get("nd", obj.get("未检出", obj.get("未检出标志", False)))
        val = obj.get("value", obj.get("测值"))
        lod = obj.get("lod", obj.get("检出下限"))
        if nd and lod is None and val is not None:
            # tolerate "value" holding the limit when flagged non-detect
            lod, val = val, None
        return Frame(tid, ver, sec, val, lod, nd)
    # tuple/list: (test_id, version, section, value_or_None, lod, nd)
    tid, ver, sec, val, lod, nd = obj
    if nd and lod is None and val is not None:
        lod, val = val, None
    return Frame(tid, ver, sec, val, lod, nd)


class _IdMap:
    """Open-addressing byte-string -> row map with exact verification.

    Stores the id bytes in a single blob so a hash hit is confirmed against the
    original key (collision-safe).  Load factor is kept <= 0.7.
    """

    __slots__ = ("cap", "keys", "vals", "n", "blob", "off")

    def __init__(self, cap: int = 1024):
        cap = 1 << max(3, (cap - 1).bit_length())
        self.cap = cap
        self.keys = array("Q", [_EMPTY]) * cap
        self.vals = array("i", [-1]) * cap
        self.n = 0
        self.blob = bytearray()
        self.off = array("q", [0])

    def _bytes(self, row: int) -> bytes:
        return self.blob[self.off[row]:self.off[row + 1]]

    def _grow(self):
        oldk, oldv, oldcap = self.keys, self.vals, self.cap
        cap = oldcap * 2
        self.cap = cap
        self.keys = array("Q", [_EMPTY]) * cap
        self.vals = array("i", [-1]) * cap
        mask = cap - 1
        keys, vals = self.keys, self.vals
        for i in range(oldcap):
            k = oldk[i]
            if k != _EMPTY:
                j = k & mask
                while keys[j] != _EMPTY:
                    j = (j + 1) & mask
                keys[j] = k
                vals[j] = oldv[i]

    def get(self, b: bytes) -> int:
        h = hash(b) & 0xFFFFFFFFFFFFFFFF
        mask = self.cap - 1
        j = h & mask
        keys = self.keys
        while True:
            k = keys[j]
            if k == _EMPTY:
                return -1
            if k == h and self._bytes(self.vals[j]) == b:
                return self.vals[j]
            j = (j + 1) & mask

    def put(self, b: bytes) -> int:
        h = hash(b) & 0xFFFFFFFFFFFFFFFF
        mask = self.cap - 1
        j = h & mask
        keys = self.keys
        while True:
            k = keys[j]
            if k == _EMPTY:
                break
            if k == h and self._bytes(self.vals[j]) == b:
                return self.vals[j]
            j = (j + 1) & mask
        row = self.n
        self.n += 1
        self.keys[j] = h
        self.vals[j] = row
        self.blob.extend(b)
        self.off.append(len(self.blob))
        if self.n * 10 >= self.cap * 7:
            self._grow()
        return row


class _Section:
    __slots__ = ("idx", "name", "rows", "version", "det", "lod",
                 "det_rows", "nd_rows")

    def __init__(self, idx: int, name: str, indexed: bool):
        self.idx = idx
        self.name = name
        self.rows = array("i")          # all row ids (used for membership moves)
        self.version = 0                # monotonic, bumped on accepted change
        self.det = [] if indexed else None   # sorted detected values (index mode)
        self.lod = [] if indexed else None   # sorted ND limits (index mode)
        # compact mode: detected / ND row ids kept pre-split so a refresh can
        # collect values with C-level map instead of a Python loop.
        self.det_rows = array("i") if not indexed else None
        self.nd_rows = array("i") if not indexed else None


class ComplianceOperator:
    """Ingest lab frames; report per-section exceedance ratio and median.

    Parameters
    ----------
    theta:
        Compliance red line (same units as reported values).
    mode:
        ``"compact"`` (default, memory-first) or ``"index"`` (latency-first).
    """

    def __init__(self, theta: float = 1.0, mode: str = "compact"):
        if mode not in ("compact", "index"):
            raise ValueError("mode must be 'compact' or 'index'")
        self.theta = float(theta)
        self.mode = mode
        self._indexed = mode == "index"

        self._ids = _IdMap(1024)
        # flat per-row columns
        self._sec = array("i")
        self._ver = array("q")
        self._val = array("d")
        self._lod = array("d")
        self._nd = bytearray()

        self._sections = {}          # name -> _Section
        self._by_idx = []            # idx -> _Section
        self._accepted = 0
        self._frames = 0

    # ------------------------------------------------------------------ #
    # ingest
    # ------------------------------------------------------------------ #
    def ingest(self, frames: Iterable) -> dict:
        for f in frames:
            self.ingest_one(f)
        return self.stats()

    def ingest_one(self, raw) -> bool:
        """Ingest one frame.  Returns True iff it changed the stored state."""
        f = raw if isinstance(raw, Frame) else make_frame(raw)
        self._frames += 1
        sec = self._section(f.section, create=True)
        tid = f.test_id
        key = tid.encode() if isinstance(tid, str) else bytes(tid)
        row = self._ids.get(key)

        if row < 0:
            row = self._ids.put(key)
            self._sec.append(sec.idx)
            self._ver.append(f.version)
            self._val.append(f.value if f.value is not None else 0.0)
            self._lod.append(f.lod if f.lod is not None else 0.0)
            self._nd.append(1 if f.nd else 0)
            sec.rows.append(row)
            if self._indexed:
                self._index_add(sec, f.nd, f.value, f.lod)
            else:
                (sec.nd_rows if f.nd else sec.det_rows).append(row)
            self._bump(sec)
            self._accepted += 1
            return True

        stored_ver = self._ver[row]
        if f.version < stored_ver:
            return False  # stale
        if f.version == stored_ver:
            if f.canonical() <= self._canonical_row(row):
                return False  # duplicate or loses tie-break
        # accept: replace in place
        old_sec = self._by_idx[self._sec[row]]
        old_nd = bool(self._nd[row])
        old_val = self._val[row]
        old_lod = self._lod[row]
        changed = (old_nd != f.nd or old_val != (f.value or 0.0)
                   or old_lod != (f.lod or 0.0) or old_sec is not sec
                   or f.version != stored_ver)

        self._ver[row] = f.version
        self._val[row] = f.value if f.value is not None else 0.0
        self._lod[row] = f.lod if f.lod is not None else 0.0
        self._nd[row] = 1 if f.nd else 0

        if old_sec is not sec:
            self._sec[row] = sec.idx
            try:
                old_sec.rows.remove(row)
            except ValueError:
                pass
            sec.rows.append(row)
        if self._indexed:
            self._index_remove(old_sec, old_nd, old_val, old_lod)
            self._index_add(sec, f.nd, f.value, f.lod)
        else:
            self._compact_move(old_sec, sec, row, old_nd, f.nd)
        if not changed:
            return False
        self._accepted += 1
        self._bump(sec)
        if old_sec is not sec:
            self._bump(old_sec)
        return True

    def _canonical_row(self, row):
        return (self._ver[row], self._by_idx[self._sec[row]].name,
                1 if self._nd[row] else 0, self._lod[row], self._val[row])

    def _section(self, name, create=False) -> Optional[_Section]:
        s = self._sections.get(name)
        if s is None and create:
            s = _Section(len(self._by_idx), name, self._indexed)
            self._sections[name] = s
            self._by_idx.append(s)
        return s

    def _bump(self, sec: _Section):
        sec.version += 1

    def _compact_move(self, old_sec, sec, row, old_nd, new_nd):
        """Keep compact-mode pre-split rows consistent after an update."""
        if old_sec is sec and old_nd == new_nd:
            return
        # remove from old bucket
        old_bucket = old_sec.nd_rows if old_nd else old_sec.det_rows
        if old_sec is sec:
            # same section: value changed kind, drop from old split
            try:
                old_bucket.remove(row)
            except ValueError:
                pass
        else:
            for bucket in (old_sec.det_rows, old_sec.nd_rows):
                try:
                    bucket.remove(row)
                except ValueError:
                    pass
        # insert into new bucket
        (sec.nd_rows if new_nd else sec.det_rows).append(row)

    # index-mode sorted-list maintenance -------------------------------- #
    def _index_add(self, sec, nd, value, lod):
        if nd:
            bisect.insort(sec.lod, 0.0 if lod is None else float(lod))
        else:
            bisect.insort(sec.det, float(value))

    def _index_remove(self, sec, nd, value, lod):
        if nd:
            v = 0.0 if lod is None else float(lod)
            lst = sec.lod
        else:
            v = float(value)
            lst = sec.det
        i = bisect.bisect_left(lst, v)
        if i < len(lst) and lst[i] == v:
            del lst[i]

    # ------------------------------------------------------------------ #
    # query
    # ------------------------------------------------------------------ #
    def estimate(self, section: str, theta: Optional[float] = None) -> Estimate:
        sec = self._sections.get(section)
        if sec is None:
            return Estimate(None, "empty", None, None, None, "empty",
                            0, 0, 0, None, None)
        theta = self.theta if theta is None else theta
        if self._indexed:
            det = sec.det
            lod = sec.lod
        else:
            val, lodc = self._val, self._lod
            det = list(map(val.__getitem__, sec.det_rows))
            lod = list(map(lodc.__getitem__, sec.nd_rows))
            det.sort()
            lod.sort()
        return _estimate_sorted(det, lod, theta)

    def snapshot(self, section: str, theta: Optional[float] = None):
        """Return ``(Estimate, section_version)`` for a section."""
        sec = self._sections.get(section)
        ver = sec.version if sec is not None else 0
        return self.estimate(section, theta), ver

    def section_version(self, section: str) -> int:
        sec = self._sections.get(section)
        return sec.version if sec is not None else 0

    def sections(self):
        return list(self._sections)

    def stats(self) -> dict:
        return {
            "frames": self._frames,
            "accepted": self._accepted,
            "unique": self._ids.n,
            "sections": len(self._sections),
            "mode": self.mode,
        }


def _estimate_sorted(det, lod, theta):
    """Estimate from *sorted* detected / limit lists.

    A single descending pass over distinct detected values yields both the
    exceedance product and the reverse-KM median.  The count of ND limits
    ``<= x`` is maintained by a monotone pointer (no per-value ``bisect``).
    The pass stops as soon as the median crossing and the ratio product are
    both known, so a section refresh usually reads only the upper tail.
    """
    n = len(det) + len(lod)
    if n == 0:
        return Estimate(None, "empty", None, None, None, "empty",
                        0, 0, 0, None, None)
    max_det = det[-1] if det else None
    max_lod = lod[-1] if lod else None

    median = None
    ratio_prod = 1.0
    if det:
        need_ratio = max_det > theta
        # p = count of ND limits <= current x (monotone non-increasing)
        p = bisect.bisect_right(lod, max_det)
        prod = 1.0                      # product over detected values > x
        captured = not need_ratio       # ratio product is not needed
        i = len(det) - 1
        while i >= 0:
            x = det[i]
            while p > 0 and lod[p - 1] > x:
                p -= 1
            if not captured and x <= theta:
                ratio_prod = prod      # product over detected values > theta
                captured = True
            if (1.0 - prod) <= 0.5:
                median = x             # E(x) <= 0.5: still a valid median
            elif captured:
                break                  # E(x) > 0.5 and ratio known: nothing left
            j = i
            while j >= 0 and det[j] == x:
                j -= 1
            d = i - j
            at_risk = (i + 1) + p      # count of X <= x
            prod *= (1.0 - d / at_risk)
            i = j
        if not captured:
            ratio_prod = prod
        median_status = "estimated"
    else:
        median_status = "undetermined"

    # exceedance proportion --------------------------------------------------
    # Identified only when a detection lies strictly above theta; otherwise the
    # tail is bounded by the ND limits -> hard zero or undetermined.
    if max_det is None or max_det <= theta:
        ambiguous = len(lod) - bisect.bisect_right(lod, theta)
        if ambiguous:
            ratio, status = None, "undetermined"
            lo, hi = 0.0, ambiguous / n
        else:
            ratio, status, lo, hi = 0.0, "zero", 0.0, 0.0
    else:
        ratio = 1.0 - ratio_prod
        if ratio < 0.0:
            ratio = 0.0
        elif ratio > 1.0:
            ratio = 1.0
        status = "estimated"
        lo = hi = ratio

    return Estimate(
        ratio=ratio,
        ratio_status=status,
        ratio_lower=lo,
        ratio_upper=hi,
        median=median,
        median_status=median_status,
        n=n,
        n_detected=len(det),
        n_nd=len(lod),
        max_detected=max_det,
        max_lod=max_lod,
    )
