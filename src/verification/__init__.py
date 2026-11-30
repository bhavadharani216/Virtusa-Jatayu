"""Deterministic verification and resolution components for TruthGuard."""

from src.verification.contradiction_detector import (
    ConflictType,
    DetectedConflict,
    detect_numerical_contradictions,
)
from src.verification.models import (
    ClaimStatus,
    ClaimVerification,
    StalenessFinding,
    SynthesizedClaim,
    SynthesizerOutput,
    VerificationReport,
)
from src.verification.resolution_engine import (
    DocumentDecision,
    ReasonCode,
    ResolutionEngine,
    ResolutionResult,
)
from src.verification.supersession_checker import (
    SupersessionLink,
    find_supersession_links,
)
from src.verification.temporal_checker import (
    TemporalAssessment,
    analyze_temporal_signals,
    compare_dates,
    get_primary_date,
    parse_version_tuple,
)

__all__ = [
    "ClaimStatus",
    "ClaimVerification",
    "ConflictType",
    "DetectedConflict",
    "detect_numerical_contradictions",
    "DocumentDecision",
    "ReasonCode",
    "ResolutionEngine",
    "ResolutionResult",
    "StalenessFinding",
    "SupersessionLink",
    "SynthesizedClaim",
    "SynthesizerOutput",
    "find_supersession_links",
    "TemporalAssessment",
    "analyze_temporal_signals",
    "compare_dates",
    "get_primary_date",
    "parse_version_tuple",
    "VerificationReport",
]
