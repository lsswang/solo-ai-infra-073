"""Multi-detection-limit water-quality compliance operator + regulator console.

Public API
----------
``ComplianceOperator``  ingest lab frames, report per-section exceedance ratio
                        and median (compact / index organisation modes).
``RegulationConsole``   turn threshold crossings into immutable notices.
``estimate``            standalone reverse-Kaplan-Meier estimator.
"""

from .estimator import Estimate, estimate, km_median, threshold_exceedance
from .core import ComplianceOperator, Frame, make_frame
from .regulator import (
    RegulationConsole,
    Notice,
    OutfallState,
    OPEN,
    RESTRICT,
    ESCALATE,
    QUEUE,
)

__all__ = [
    "Estimate",
    "estimate",
    "km_median",
    "threshold_exceedance",
    "ComplianceOperator",
    "Frame",
    "make_frame",
    "RegulationConsole",
    "Notice",
    "OutfallState",
    "OPEN",
    "RESTRICT",
    "ESCALATE",
    "QUEUE",
]

__version__ = "1.0.0"
