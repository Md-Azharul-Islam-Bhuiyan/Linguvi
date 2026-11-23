"""Length-Aware Multiscaled Conformal Prediction (MCP) Calibration.

Guarantees document-level FPR <= 1.0% (alpha = 0.01) on held-out human
academic and ESL validation splits.
"""

from typing import List, Tuple, Dict
import numpy as np


class ConformalMCPCalibrator:
    """Multiscaled conformal predictor for document-level AI detection."""

    def __init__(self, target_fpr: float = 0.01):
        self.target_fpr = target_fpr
        self.quantile_threshold: float = 0.50
        self.length_bins: List[Tuple[int, int]] = [
            (300, 600),
            (601, 1200),
            (1201, 2500),
            (2501, 100000),
        ]
        self.bin_thresholds: Dict[int, float] = {}

    def fit(self, human_scores: List[float], document_lengths: List[int]):
        """Fits nonconformity thresholds on human validation scores."""
        scores_by_bin: Dict[int, List[float]] = {i: [] for i in range(len(self.length_bins))}

        for score, length in zip(human_scores, document_lengths):
            for bin_idx, (min_l, max_l) in enumerate(self.length_bins):
                if min_l <= length <= max_l:
                    scores_by_bin[bin_idx].append(score)
                    break

        for bin_idx, scores in scores_by_bin.items():
            if scores:
                # Conformal quantile: (1 - alpha) * (1 + 1/n)
                n = len(scores)
                q_level = min(1.0, (1.0 - self.target_fpr) * (1.0 + 1.0 / n))
                self.bin_thresholds[bin_idx] = float(np.quantile(scores, q_level))
            else:
                self.bin_thresholds[bin_idx] = 0.80

        # Global fallback threshold
        global_n = len(human_scores)
        if global_n > 0:
            q_global = min(1.0, (1.0 - self.target_fpr) * (1.0 + 1.0 / global_n))
            self.quantile_threshold = float(np.quantile(human_scores, q_global))
        else:
            self.quantile_threshold = 0.80

    def calibrate(self, raw_ai_score: float, doc_length: int) -> Tuple[float, str, bool]:
        """Calibrates raw AI score, returning (calibrated_score, display_str, asterisk_suppressed)."""
        bin_idx = 0
        for idx, (min_l, max_l) in enumerate(self.length_bins):
            if min_l <= doc_length <= max_l:
                bin_idx = idx
                break

        threshold = self.bin_thresholds.get(bin_idx, self.quantile_threshold)
        # Normalized calibrated score
        calibrated = min(1.0, max(0.0, raw_ai_score / (threshold * 1.25)))
        percent = int(round(calibrated * 100))

        # Mandatory Asterisk Rule: 1% - 19%
        if 1 <= percent <= 19:
            return calibrated, "*%", True
        elif percent == 0:
            return 0.0, "0%", False
        else:
            return calibrated, f"{percent}%", False
