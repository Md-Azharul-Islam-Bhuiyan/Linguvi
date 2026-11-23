"""Positive Burstiness and Sentence Rhythm Metrics."""

import math
from typing import Tuple, List
try:
    import regex as re
except ImportError:
    import re


def calculate_burstiness_cv(text: str) -> Tuple[float, float, float]:
    """Calculates sentence length coefficient of variation (CV = std / mean).

    Returns: (cv, mean_length, std_dev)
    """
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 3]
    if not sentences:
        return 0.20, 10.0, 2.0

    lengths = [len(s.split()) for s in sentences]
    mean_l = sum(lengths) / len(lengths)
    variance = sum((l - mean_l) ** 2 for l in lengths) / len(lengths)
    std_dev = math.sqrt(variance)
    cv = std_dev / (mean_l or 1.0)

    return round(cv, 3), round(mean_l, 1), round(std_dev, 2)


def is_target_burstiness_achieved(cv: float, register: str = "academic") -> bool:
    """Checks whether CV meets register-specific targets:

    Formal academic: 0.30 - 0.50
    Editorial / Conversational: 0.40 - 0.70
    """
    if register == "academic":
        return cv >= 0.30
    return cv >= 0.40
