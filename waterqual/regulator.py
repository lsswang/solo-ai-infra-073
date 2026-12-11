"""Outfall regulation console driven by the compliance operator.

The console consumes ``(ratio, section_version)`` snapshots from a
:class:`waterqual.core.ComplianceOperator` and turns threshold *crossings* into
regulatory notices.  Its guarantees:

* **Crossing detection.**  For a given outfall it compares the new snapshot
  with the last one it projected.  A *retransmission* that lifts the exceedance
  ratio across the red line flips the outfall from ``OPEN`` ("达标开放") to
  ``RESTRICT`` ("限流加复检") exactly once.
* **Stale projections ignored.**  Snapshots whose section version is not newer
  than the last projected version are dropped ("旧投影停滞").
* **Fixed conclusion.**  Once an outfall is over the line the verdict is fixed;
  a later dip below does *not* silently re-open it.
* **Resource gating.**  A fresh restrict action requires *both* valve-control
  permission ("阀控权") and a retest slot ("复检名额").  When either is missing
  the outfall enters ``ESCALATE`` ("上报待权") or ``QUEUE`` ("排队待检"); a
  neighbouring outfall that has both still receives its restrict notice
  normally.
* **Immutable notices.**  Every emitted :class:`Notice` is frozen; attempting to
  mutate its fields raises.  Re-issuing is a no-op.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

__all__ = [
    "Notice",
    "OutfallState",
    "RegulationConsole",
    "OPEN",
    "RESTRICT",
    "ESCALATE",
    "QUEUE",
]

OPEN = "OPEN"          # 达标开放
RESTRICT = "RESTRICT"  # 限流加复检
ESCALATE = "ESCALATE"  # 上报待权
QUEUE = "QUEUE"        # 排队待检


@dataclass(frozen=True)
class Notice:
    """An immutable regulatory notice."""

    outfall: str
    kind: str                 # OPEN | RESTRICT | ESCALATE | QUEUE
    ratio: Optional[float]
    version: int
    reason: str


@dataclass
class OutfallState:
    """Mutable console bookkeeping for one outfall."""

    name: str
    valve_permission: bool = True   # 阀控权限
    retest_slots: int = 1           # 复检名额
    last_version: int = -1
    last_ratio: Optional[float] = None
    status: str = OPEN
    over: bool = False              # conclusion fixed as over
    escalations: int = 0
    notices: list = field(default_factory=list)


class RegulationConsole:
    """State machine mapping compliance snapshots to outfall notices."""

    def __init__(self, operator, red_line: float = 0.10):
        self.op = operator
        self.red_line = float(red_line)
        self.outfalls: Dict[str, OutfallState] = {}

    # ------------------------------------------------------------------ #
    # registration / resources
    # ------------------------------------------------------------------ #
    def register(self, outfall: str, valve_permission: bool = True,
                 retest_slots: int = 1) -> OutfallState:
        st = self.outfalls.get(outfall)
        if st is None:
            st = OutfallState(outfall, valve_permission, retest_slots)
            self.outfalls[outfall] = st
        else:
            st.valve_permission = valve_permission
            st.retest_slots = retest_slots
        return st

    def grant_valve(self, outfall: str):
        self._get(outfall).valve_permission = True

    def revoke_valve(self, outfall: str) -> Optional[Notice]:
        """Revoke valve control; a fixed RESTRICT conclusion downgrades."""
        st = self._get(outfall)
        st.valve_permission = False
        return self._downgrade_if_needed(st)

    def set_retest_slots(self, outfall: str, slots: int) -> Optional[Notice]:
        st = self._get(outfall)
        st.retest_slots = max(0, int(slots))
        return self._downgrade_if_needed(st)

    def zero_retest(self, outfall: str) -> Optional[Notice]:
        """Zero out the retest quota; a fixed RESTRICT conclusion downgrades."""
        st = self._get(outfall)
        st.retest_slots = 0
        return self._downgrade_if_needed(st)

    def _downgrade_if_needed(self, st: OutfallState) -> Optional[Notice]:
        """When a fixed over-limit outfall loses a resource, emit a new notice.

        The already-issued RESTRICT notice is never modified; a fresh
        ESCALATE/QUEUE notice is appended instead.
        """
        if not st.over or st.status != RESTRICT:
            return None
        if not st.valve_permission:
            st.status = ESCALATE
            st.escalations += 1
            n = Notice(st.name, ESCALATE, st.last_ratio, st.last_version,
                       "上报待权：固定超标结论下收回阀控权")
            st.notices.append(n)
            return n
        if st.retest_slots <= 0:
            st.status = QUEUE
            st.escalations += 1
            n = Notice(st.name, QUEUE, st.last_ratio, st.last_version,
                       "排队待检：固定超标结论下清零复检名额")
            st.notices.append(n)
            return n
        return None

    def _get(self, outfall: str) -> OutfallState:
        st = self.outfalls.get(outfall)
        if st is None:
            st = OutfallState(outfall)
            self.outfalls[outfall] = st
        return st

    # ------------------------------------------------------------------ #
    # projection
    # ------------------------------------------------------------------ #
    def project(self, outfall: str, ratio: Optional[float], version: int,
                ratio_status: str = "estimated") -> Optional[Notice]:
        """Feed a compliance snapshot for one outfall.

        Returns a newly emitted :class:`Notice`, or ``None`` when nothing
        regulatory changed (stale snapshot, duplicate, or still open).
        """
        st = self._get(outfall)

        # Stale / duplicate projection: ignore.
        if version <= st.last_version:
            return None
        st.last_version = version
        st.last_ratio = ratio

        # An undetermined ratio cannot trigger a restrict action; keep the
        # existing conclusion but do not invent compliance.
        if ratio is None or ratio_status == "undetermined":
            return None

        over_now = ratio > self.red_line

        if st.over:
            # Conclusion already fixed: never silently re-open.
            return None

        if not over_now:
            if st.status != OPEN:
                # ratio came back below without an earlier fixed conclusion
                st.status = OPEN
            return None

        # Fresh crossing over the red line -> fix the conclusion and act.
        st.over = True
        notice = self._act_restrict(st, ratio, version)
        return notice

    def _act_restrict(self, st: OutfallState, ratio: float, version: int) -> Notice:
        """Decide how to realise a restrict action given held resources."""
        if st.valve_permission and st.retest_slots > 0:
            st.retest_slots -= 1
            st.status = RESTRICT
            n = Notice(st.name, RESTRICT, ratio, version,
                       "限流加复检：超标占比越线，阀控权与复检名额齐备")
            st.notices.append(n)
            return n
        if not st.valve_permission:
            st.status = ESCALATE
            st.escalations += 1
            n = Notice(st.name, ESCALATE, ratio, version,
                       "上报待权：结论超标但缺少阀控权限")
            st.notices.append(n)
            return n
        # permission present but no retest slot
        st.status = QUEUE
        st.escalations += 1
        n = Notice(st.name, QUEUE, ratio, version,
                   "排队待检：结论超标但复检名额已满")
        st.notices.append(n)
        return n

    # ------------------------------------------------------------------ #
    # convenience: pull from operator
    # ------------------------------------------------------------------ #
    def sync(self, outfall: str, section: Optional[str] = None) -> Optional[Notice]:
        """Read the operator's snapshot for a section and project it."""
        section = section if section is not None else outfall
        est, ver = self.op.snapshot(section)
        return self.project(outfall, est.ratio, ver, est.ratio_status)
