"""Length-Aware Multiscaled Conformal Prediction (MCP) Calibration.

Guarantees document-level FPR <= 1.0% (alpha = 0.01) on held-out human
academic and ESL validation splits.
"""

import json
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import numpy as np


class ConformalMCPCalibrator:
    """Multiscaled conformal predictor for document-level AI detection."""

    def __init__(self, target_fpr: float = 0.01):
        self.target_fpr = target_fpr
        self.quantile_threshold: float = 0.50
        self.length_bins: List[Tuple[int, int]] = [
            (1, 299),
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

        # Global fallback threshold
        global_n = len(human_scores)
        if global_n > 0:
            q_global = min(1.0, (1.0 - self.target_fpr) * (1.0 + 1.0 / global_n))
            self.quantile_threshold = float(np.quantile(human_scores, q_global))
        else:
            self.quantile_threshold = 0.50

        for bin_idx, scores in scores_by_bin.items():
            if len(scores) >= 5:
                # Conformal quantile: (1 - alpha) * (1 + 1/n)
                n = len(scores)
                q_level = min(1.0, (1.0 - self.target_fpr) * (1.0 + 1.0 / n))
                self.bin_thresholds[bin_idx] = float(np.quantile(scores, q_level))
            elif scores:
                self.bin_thresholds[bin_idx] = max(float(max(scores)), self.quantile_threshold)
            else:
                self.bin_thresholds[bin_idx] = self.quantile_threshold

    def calibrate(self, raw_ai_score: float, doc_length: int) -> Tuple[float, str, bool]:
        """Calibrates raw AI score, returning (calibrated_score, display_str, asterisk_suppressed)."""
        bin_idx = 0
        for idx, (min_l, max_l) in enumerate(self.length_bins):
            if min_l <= doc_length <= max_l:
                bin_idx = idx
                break

        threshold = max(0.05, self.bin_thresholds.get(bin_idx, self.quantile_threshold))
        # Soft piecewise-linear conformal mapping: human ceiling stays inside 1%-19%, true AI rises smoothly
        if raw_ai_score <= threshold:
            calibrated = round(min(0.18, max(0.0, (raw_ai_score / threshold) * 0.16)), 4)
        else:
            excess = (raw_ai_score - threshold) / max(1e-4, 1.0 - threshold)
            calibrated = round(min(0.99, 0.22 + excess * 0.77), 4)
        percent = int(round(calibrated * 100))

        # Mandatory Asterisk Rule: 1% - 19%
        if 1 <= percent <= 19:
            return calibrated, "*%", True
        elif percent == 0:
            return 0.0, "0%", False
        else:
            return calibrated, f"{percent}%", False

    def save(self, path: str, extra_metadata: Optional[Dict] = None) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "conformal-mcp-v2",
            "target_fpr": self.target_fpr,
            "quantile_threshold": round(self.quantile_threshold, 6),
            "length_bins": [list(b) for b in self.length_bins],
            "bin_thresholds": {str(k): round(v, 6) for k, v in self.bin_thresholds.items()},
            "metadata": extra_metadata or {},
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "ConformalMCPCalibrator":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cal = cls(target_fpr=float(payload.get("target_fpr", 0.01)))
        cal.quantile_threshold = float(payload.get("quantile_threshold", 0.50))
        cal.length_bins = [tuple(b) for b in payload.get("length_bins", cal.length_bins)]
        cal.bin_thresholds = {int(k): float(v) for k, v in payload.get("bin_thresholds", {}).items()}
        return cal
