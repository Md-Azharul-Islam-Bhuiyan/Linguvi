"""AI Detector Package."""

from .detector import (
    AIDetectionEngine,
    AIDetectionReport,
    AISegmentSpan,
    HUMAN_REVIEW_DISCLAIMER,
)

__all__ = [
    "AIDetectionEngine",
    "AIDetectionReport",
    "AISegmentSpan",
    "HUMAN_REVIEW_DISCLAIMER",
]
