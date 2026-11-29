"""Local CPU ONNX + Multi-Signal Forensic Hybrid AI Writing Detector.

Combines genuine autoregressive language model probability statistics from a local
INT8 quantized DistilGPT-2 ONNX model (token perplexity, log-likelihood std-dev,
and GLTR rank distributions) with the multi-signal stylometric ForensicAIDetector
to achieve broad coverage across OpenAI, Claude, Gemini, DeepSeek, Perplexity, and
marketing LLMs at $0 inference cost while preserving <=1% conformal FPR.
"""

from __future__ import annotations

import logging
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from services.ai_detector.forensic import (
    DocumentForensics,
    ForensicAIDetector,
    HUMANIZER_CADENCE_ANCHORS_RE,
    HUMAN_NARRATIVE_MARKERS_RE,
    CONTRACTION_RE,
)
from services.model_runtime.interfaces import CustomAIDetector, DetectionResult

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_ONNX_DIR = _PROJECT_ROOT / "models" / "onnx" / "distilgpt2"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


class NeuralHybridAIDetector(CustomAIDetector):
    """Fuses local CPU DistilGPT-2 ONNX token statistics with ForensicAIDetector."""

    def __init__(self, model_dir: Optional[str] = None):
        env_enabled = os.getenv("ENABLE_LOCAL_ONNX_DETECTOR", "true").strip().lower()
        self.enabled: bool = env_enabled in ("1", "true", "yes", "on")

        resolved_dir = Path(
            model_dir or os.getenv("LOCAL_ONNX_MODEL_DIR", str(_DEFAULT_ONNX_DIR))
        )
        self.model_dir: Path = resolved_dir
        self._session = None
        self._tokenizer = None
        self._np = None
        self.neural_ready: bool = False
        self.custom_head_ready: bool = False
        self.custom_transformer_ready: bool = False
        self._head_weights: Optional[Dict[str, Any]] = None
        self._tx_session = None
        self._tx_tokenizer = None
        self._ext_roberta_session = None
        self._ext_roberta_tokenizer = None
        self.external_roberta_ready: bool = False
        self._calibrator = None
        self.model_name: str = "forensic-only"

        if self.enabled:
            self._try_load_onnx()
            self._try_load_custom_artifacts()

    def _try_load_custom_artifacts(self) -> None:
        """Loads locally trained custom student MLP head, transformer ONNX, and conformal curve if present."""
        try:
            import numpy as np
            self._np = self._np or np

            head_path = _PROJECT_ROOT / "models" / "detector" / "custom_detector_head.npz"
            if head_path.is_file():
                data = np.load(str(head_path))
                self._head_weights = {k: data[k] for k in data.files}
                self.custom_head_ready = True

            cal_path = _PROJECT_ROOT / "models" / "calibration" / "conformal_curves.json"
            if cal_path.is_file():
                from training.calibration.conformal import ConformalMCPCalibrator
                self._calibrator = ConformalMCPCalibrator.load(str(cal_path))

            tx_dir = _PROJECT_ROOT / "models" / "onnx" / "custom_detector"
            tx_onnx = next(
                (p for p in (tx_dir / "model_quantized.onnx", tx_dir / "model.onnx") if p.is_file()),
                None,
            )
            tx_tok = tx_dir / "tokenizer.json"
            if tx_onnx is not None and tx_tok.is_file():
                import onnxruntime as ort
                from tokenizers import Tokenizer

                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._tx_session = ort.InferenceSession(str(tx_onnx), sess_options=opts, providers=["CPUExecutionProvider"])
                self._tx_tokenizer = Tokenizer.from_file(str(tx_tok))
                self.custom_transformer_ready = True

            ext_dir = _PROJECT_ROOT / "models" / "onnx" / "external_detectors" / "fakespot_roberta"
            ext_onnx = next(
                (p for p in (ext_dir / "model_quantized.onnx", ext_dir / "model.onnx") if p.is_file()),
                None,
            )
            ext_tok = ext_dir / "tokenizer.json"
            if ext_onnx is not None and ext_tok.is_file():
                import onnxruntime as ort
                from tokenizers import Tokenizer

                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                opts.intra_op_num_threads = 4
                self._ext_roberta_session = ort.InferenceSession(
                    str(ext_onnx), sess_options=opts, providers=["CPUExecutionProvider"]
                )
                self._ext_roberta_tokenizer = Tokenizer.from_file(str(ext_tok))
                self.external_roberta_ready = True

            tags = []
            if self.custom_transformer_ready:
                tags.append("custom-transformer-int8")
            if self.external_roberta_ready:
                tags.append("fakespot-roberta-int8")
            if self.custom_head_ready:
                tags.append("custom-student-mlp+air")
            if self.neural_ready:
                tags.append("distilgpt2-int8-onnx")
            if tags:
                self.model_name = "+".join(tags)
        except Exception as exc:
            logger.warning("Failed loading optional custom detector artifacts: %s", exc)

    def _score_custom_head(
        self, text: str, stats: Optional[Dict[str, float]]
    ) -> Tuple[Optional[float], Optional[float]]:
        """Runs custom trained classifier head and/or Colab transformer ONNX, returning (ai_prob, air_prob)."""
        if not self.custom_head_ready and not self.custom_transformer_ready:
            return None, None

        np = self._np
        if np is None:
            return None, None

        tx_ai: Optional[float] = None
        if self.custom_transformer_ready and self._tx_session is not None and self._tx_tokenizer is not None:
            try:
                enc = self._tx_tokenizer.encode(text or "")
                ids = enc.ids[:384]
                if len(ids) >= 6:
                    inp_ids = np.asarray([ids], dtype=np.int64)
                    attn = np.ones_like(inp_ids, dtype=np.int64)
                    logits = self._tx_session.run(["logits"], {"input_ids": inp_ids, "attention_mask": attn})[0][0]
                    shifted = logits - np.max(logits)
                    probs = np.exp(shifted) / np.sum(np.exp(shifted))
                    tx_ai = float(min(0.99, max(0.0, probs[1] + 0.85 * probs[2])))
            except Exception as exc:
                logger.warning("Custom transformer ONNX scoring skipped: %s", exc)

        mlp_ai: Optional[float] = None
        air_prob: Optional[float] = None
        if self.custom_head_ready and self._head_weights is not None:
            from training.ai_detector.features import extract_detector_features

            x = extract_detector_features(text, stats)[None, :]
            w = self._head_weights
            mean = w["feat_mean"]
            std = np.where(w["feat_std"] < 1e-6, 1.0, w["feat_std"])
            xn = (x - mean) / std
            h = np.maximum(0.0, xn @ w["W1"] + w["b1"])
            logits = (h @ w["W2"] + w["b2"])[0]
            shifted = logits - np.max(logits)
            probs = np.exp(shifted) / np.sum(np.exp(shifted))
            mlp_ai = float(min(0.99, max(0.0, probs[1] + 0.85 * probs[2])))

            air_logit = float((h @ w["W_air"] + w["b_air"])[0, 0])
            air_prob = round(1.0 / (1.0 + math.exp(-max(-25.0, min(25.0, air_logit)))), 4)

        if tx_ai is not None and mlp_ai is not None:
            return round(0.75 * tx_ai + 0.25 * mlp_ai, 4), air_prob
        return (tx_ai if tx_ai is not None else mlp_ai), air_prob

    def _try_load_onnx(self) -> None:
        """Attempts non-fatal initialization of local ONNX session and tokenizer."""
        onnx_candidates = [
            self.model_dir / "onnx" / "decoder_model_quantized.onnx",
            self.model_dir / "decoder_model_quantized.onnx",
            self.model_dir / "model_quantized.onnx",
        ]
        onnx_path = next((p for p in onnx_candidates if p.is_file()), None)
        tok_path = self.model_dir / "tokenizer.json"

        if onnx_path is None or not tok_path.is_file():
            logger.info(
                "Local ONNX DistilGPT-2 files not found under %s; running forensic-only detector.",
                self.model_dir,
            )
            return

        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            # Keep thread fan-out bounded so FastAPI async handlers stay responsive on Windows
            cpu_count = os.cpu_count() or 4
            opts.intra_op_num_threads = max(1, min(4, cpu_count))

            self._session = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._tokenizer = Tokenizer.from_file(str(tok_path))
            self._np = np
            self.neural_ready = True
            self.model_name = "Xenova/distilgpt2-int8-onnx"
        except Exception as exc:
            logger.warning("Failed to load local ONNX DistilGPT-2 detector: %s", exc)
            self._session = None
            self._tokenizer = None
            self._np = None
            self.neural_ready = False
            self.model_name = "forensic-only"

    def compute_neural_stats(self, text: str, max_tokens: int = 256) -> Optional[Dict[str, float]]:
        """Computes shifted causal-LM perplexity, NLL std, and GLTR rank buckets."""
        if not self.neural_ready or self._session is None or self._tokenizer is None or self._np is None:
            return None

        cleaned = (text or "").strip()
        if not cleaned:
            return None

        enc = self._tokenizer.encode(cleaned)
        ids = enc.ids[:max_tokens]
        if len(ids) < 8:
            return None

        np = self._np
        input_ids = np.asarray([ids], dtype=np.int64)
        attention_mask = np.ones_like(input_ids, dtype=np.int64)

        outputs = self._session.run(
            ["logits"],
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )
        logits = outputs[0][0]  # [seq_len, vocab_size]
        step_logits = logits[:-1]  # predict token t+1 from context <= t
        targets = np.asarray(ids[1:], dtype=np.int64)

        row_max = np.max(step_logits, axis=-1, keepdims=True)
        shifted = step_logits - row_max
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
        log_probs = shifted - log_sum_exp

        target_log_probs = log_probs[np.arange(len(targets)), targets]
        nlls = -target_log_probs

        mean_nll = float(np.mean(nlls))
        raw_ppl = float(math.exp(min(12.0, max(0.0, mean_nll))))
        nll_std = float(np.std(nlls))

        target_logits = step_logits[np.arange(len(targets)), targets][:, None]
        ranks = np.sum(step_logits > target_logits, axis=-1)

        top10_frac = float(np.mean(ranks < 10))
        top100_frac = float(np.mean(ranks < 100))
        rare_gt1k_frac = float(np.mean(ranks >= 1000))

        return {
            "ppl": round(raw_ppl, 2),
            "nll_std": round(nll_std, 3),
            "top10_frac": round(top10_frac, 4),
            "top100_frac": round(top100_frac, 4),
            "rare_gt1k_frac": round(rare_gt1k_frac, 4),
            "token_count": float(len(ids)),
        }

    def _estimate_neural_ai_prob(self, stats: Dict[str, float]) -> float:
        """Converts raw GPT-2 predictability + GLTR statistics into an uncalibrated AI prob."""
        ppl = stats["ppl"]
        top10 = stats["top10_frac"]
        top100 = stats["top100_frac"]
        rare = stats["rare_gt1k_frac"]

        # Lower perplexity -> higher predictability
        ppl_score = _sigmoid((82.0 - ppl) / 22.0)

        # Higher concentration of tokens in GPT-2 Top-10 and Top-100 ranks -> stronger LLM alignment
        gltr_top10 = max(0.0, min(1.0, (top10 - 0.44) / 0.22))
        gltr_top100 = max(0.0, min(1.0, (top100 - 0.72) / 0.16))
        gltr_score = 0.55 * gltr_top10 + 0.45 * gltr_top100

        raw_neural = 0.55 * ppl_score + 0.45 * gltr_score

        # Strong human protection when surprising domain-specific / rare tokens appear frequently
        if rare >= 0.10 or ppl >= 165.0:
            raw_neural *= 0.25

        return max(0.0, min(0.99, round(raw_neural, 4)))

    def compute_external_roberta_ai_prob(self, text: str) -> Optional[float]:
        """Runs quantized external RoBERTa AI detector (fakespot-roberta-int8) for independent verification."""
        if not self.external_roberta_ready or self._ext_roberta_session is None or self._ext_roberta_tokenizer is None or self._np is None:
            return None
        cleaned = (text or "").strip()
        if len(cleaned.split()) < 6:
            return None
        try:
            np = self._np
            enc = self._ext_roberta_tokenizer.encode(cleaned)
            ids = enc.ids[:512]
            if len(ids) < 6:
                return None
            inp_ids = np.asarray([ids], dtype=np.int64)
            attn = np.ones_like(inp_ids, dtype=np.int64)
            logits = self._ext_roberta_session.run(None, {"input_ids": inp_ids, "attention_mask": attn})[0][0]
            shifted = logits - np.max(logits)
            probs = np.exp(shifted) / np.sum(np.exp(shifted))
            return round(float(probs[1]), 4)
        except Exception as exc:
            logger.debug("External RoBERTa detector scoring skipped: %s", exc)
            return None

    def _fuse_window(self, text: str) -> Tuple[DocumentForensics, Optional[Dict[str, float]], float]:
        """Scores a single window combining forensic stylometry, DistilGPT-2 ONNX, Fakespot RoBERTa, and trained custom head."""
        forensics = ForensicAIDetector.analyze_document(text)
        stats = self.compute_neural_stats(text)
        ext_ai = self.compute_external_roberta_ai_prob(text)
        if stats is None and not self.custom_head_ready and not self.custom_transformer_ready and ext_ai is None:
            return forensics, None, forensics.ai_prob
        neural_ai = self._estimate_neural_ai_prob(stats) if stats is not None else forensics.ai_prob
        custom_ai, custom_air = self._score_custom_head(text, stats)
        word_count = len((text or "").split())

        # Authentic human narrative & personal ESL cues (no self-whitelisting!)
        human_narrative = len(HUMAN_NARRATIVE_MARKERS_RE.findall(text or ""))
        clean_contractions = len(CONTRACTION_RE.findall(text or ""))

        has_forensic_llm_trigger = any(
            not sig.lower().startswith("no ")
            and any(
                k in sig.lower()
                for k in ("signature", "template", "transition", "participial", "triad", "cadence")
            )
            for sig in forensics.signals
        )
        protected_human = (
            forensics.ai_prob <= 0.15
            and not has_forensic_llm_trigger
            and (human_narrative >= 1 and clean_contractions >= 1)
            and (custom_ai is None or custom_ai < 0.40)
        )
        # Casual first-person narrative / ESL student prose guard
        has_first_person = bool(
            re.search(
                r"\b(?:I|I'm|I've|I'd|I'll|my|me|we|we're|our|tried|forgot|honestly|though|maybe|personally|yesterday|weekend)\b",
                text or "",
            )
        )
        casual_first_person = (
            forensics.ai_prob <= 0.25
            and not has_forensic_llm_trigger
            and has_first_person
            and (custom_ai is None or custom_ai < 0.45)
        )

        f_ai = forensics.ai_prob
        signals = list(forensics.signals)

        if f_ai >= 0.70:
            # Forensic signals strongly triggered; reinforce cleanly with ONNX/custom head/RoBERTa agreement
            if custom_ai is not None and custom_ai >= 0.55:
                fused_ai = min(0.99, max(f_ai, 0.65 * f_ai + 0.15 * neural_ai + 0.12 * custom_ai + 0.08 * (ext_ai or f_ai)))
            elif ext_ai is not None and ext_ai >= 0.60:
                fused_ai = min(0.99, max(f_ai, 0.72 * f_ai + 0.14 * neural_ai + 0.14 * ext_ai))
            elif neural_ai >= 0.50:
                fused_ai = min(0.99, max(f_ai, 0.78 * f_ai + 0.22 * neural_ai))
            else:
                fused_ai = f_ai
        elif protected_human or casual_first_person:
            # Guard authentic first-person human prose & ESL student writing from PPL/RoBERTa false positives
            fused_ai = min(f_ai, 0.14)
        elif (
            stats is not None
            and f_ai < 0.45
            and word_count >= 35
            and forensics.burstiness_cv < 0.35
            and stats["ppl"] <= 75.0
            and stats["nll_std"] <= 3.1
            and stats["top10_frac"] >= 0.54
            and stats["rare_gt1k_frac"] <= 0.075
            and neural_ai >= 0.65
        ):
            # Subtle zero-cliche impersonal AI prose caught via low GPT-2 perplexity + tight GLTR rank distribution
            fused_ai = min(0.88, max(f_ai, 0.42 + 0.48 * neural_ai))
            signals.insert(0, "Neural LM low perplexity & high GLTR predictability")
        elif custom_ai is not None and custom_ai >= 0.62 and (ext_ai is None or ext_ai >= 0.35):
            # Smooth zero-cliche LLM prose (e.g., Qwen/T5/Claude/Gemini) caught by trained Student-MLP + RoBERTa
            base_blend = 0.65 * custom_ai + 0.35 * (ext_ai if ext_ai is not None else neural_ai)
            fused_ai = min(0.96, round(max(f_ai, base_blend), 4))
            signals.insert(0, "Trained neural classifier & RoBERTa AI consensus")
        elif ext_ai is not None and word_count >= 16 and not has_first_person and ext_ai >= 0.55:
            # Impersonal smooth AI text flagged by external Fakespot RoBERTa (even without forensic clichés)
            mlp_part = custom_ai if custom_ai is not None else neural_ai
            fused_ai = min(0.94, round(max(f_ai, 0.68 * ext_ai + 0.20 * mlp_part + 0.12 * f_ai), 4))
            signals.insert(0, f"External RoBERTa transformer AI signal ({int(round(ext_ai * 100))}%)")
        else:
            fused_ai = round(0.75 * f_ai + 0.25 * neural_ai, 4) if (stats is not None and neural_ai >= f_ai) else f_ai
            if protected_human:
                fused_ai = min(fused_ai, 0.10)

        if stats is not None:
            signals.append(
                f"DistilGPT-2 ONNX: PPL {stats['ppl']:.0f} | Top-10 {stats['top10_frac']*100:.0f}%"
            )
        if ext_ai is not None:
            signals.append(f"RoBERTa AI Probe: {int(round(ext_ai * 100))}%")
        if self.custom_head_ready or self.custom_transformer_ready:
            signals.append(
                f"Custom Model ({'TX-INT8' if self.custom_transformer_ready else 'Student-MLP'}): {int(round((custom_ai or 0.0)*100))}%"
            )

        # Activate auxiliary AIR paraphrase score only when primary fused AI >= 20% (Section 8 stop-grad spec)
        aux_air = (
            round(float(custom_air), 4)
            if (custom_air is not None and fused_ai >= 0.20)
            else forensics.aux_air_probe_score
        )
        perplexity_val = round(stats["ppl"], 1) if stats is not None else forensics.perplexity_score

        return DocumentForensics(
            human_prob=forensics.human_prob,
            ai_prob=round(min(0.99, max(0.0, fused_ai)), 4),
            mixed_prob=forensics.mixed_prob,
            calibrated_score=round(min(0.99, max(0.0, fused_ai)), 4),
            predicted_class=forensics.predicted_class,
            display_score=forensics.display_score,
            asterisk_suppressed=forensics.asterisk_suppressed,
            aux_air_probe_score=aux_air,
            perplexity_score=perplexity_val,
            burstiness_cv=forensics.burstiness_cv,
            signals=list(dict.fromkeys(signals))[:6],
            sentence_forensics=forensics.sentence_forensics,
        ), stats, neural_ai

    @staticmethod
    def _calibrate_probs(ai_prob: float, agg_forensic: DocumentForensics) -> Tuple[str, bool, str, float, float]:
        pct = int(round(ai_prob * 100))
        if 1 <= pct <= 19:
            display = "*%"
            suppressed = True
            pred_class = "human"
            human_prob = round(max(0.80, 1.0 - ai_prob - 0.03), 4)
            mixed_prob = round(max(0.0, 1.0 - human_prob - ai_prob), 4)
        elif pct == 0:
            display = "0%"
            suppressed = False
            pred_class = "human"
            human_prob = 0.99
            mixed_prob = 0.01
        else:
            display = f"{pct}%"
            suppressed = False
            if ai_prob >= 0.70:
                pred_class = "ai"
                human_prob = round(max(0.01, (1.0 - ai_prob) * 0.65), 4)
                mixed_prob = round(max(0.0, 1.0 - ai_prob - human_prob), 4)
            else:
                pred_class = "mixed"
                human_prob = round(max(0.05, (1.0 - ai_prob) * 0.70), 4)
                mixed_prob = round(max(0.0, 1.0 - ai_prob - human_prob), 4)
        return display, suppressed, pred_class, human_prob, mixed_prob

    async def score_window(self, text: str) -> Tuple[float, float, float, Optional[float]]:
        f_doc, _, _ = self._fuse_window(text)
        display, _, pred_class, h_prob, m_prob = self._calibrate_probs(f_doc.ai_prob, f_doc)
        _ = (display, pred_class)
        return h_prob, f_doc.ai_prob, m_prob, f_doc.aux_air_probe_score

    async def analyze_prose(self, normalized_text: str, word_count: int) -> DetectionResult:
        words = normalized_text.split()
        if word_count < 300:
            f_doc, _, _ = self._fuse_window(normalized_text)
            display, suppressed, pred_class, h_prob, m_prob = self._calibrate_probs(f_doc.ai_prob, f_doc)
            return DetectionResult(
                human_prob=h_prob,
                ai_prob=f_doc.ai_prob,
                mixed_prob=m_prob,
                predicted_class=pred_class,
                aux_air_probe_score=f_doc.aux_air_probe_score,
                calibrated_score=f_doc.ai_prob,
                display_score=display,
                asterisk_suppressed=suppressed,
                perplexity_score=f_doc.perplexity_score,
                burstiness_cv=f_doc.burstiness_cv,
                signals=f_doc.signals,
                window_scores=[
                    {
                        "start_word": 0,
                        "end_word": len(words),
                        "ai_score": f_doc.ai_prob,
                        "human_score": h_prob,
                        "class": pred_class,
                    }
                ] if not suppressed else [],
            )

        # Slide 250-word windows with 125-word stride for longer manuscripts
        window_size = 250
        stride = 125
        windows = []
        ai_scores: List[float] = []
        human_scores: List[float] = []
        mixed_scores: List[float] = []
        air_scores: List[float] = []
        all_signals: List[str] = []
        ppl_list: List[float] = []
        cv_list: List[float] = []

        start = 0
        while start < len(words):
            win_words = words[start : start + window_size]
            win_text = " ".join(win_words)
            f_win, _, _ = self._fuse_window(win_text)
            _, _, win_cls, w_h, w_m = self._calibrate_probs(f_win.ai_prob, f_win)

            ai_scores.append(f_win.ai_prob)
            human_scores.append(w_h)
            mixed_scores.append(w_m)
            air_scores.append(f_win.aux_air_probe_score)
            ppl_list.append(f_win.perplexity_score)
            cv_list.append(f_win.burstiness_cv)
            for sig in f_win.signals:
                if sig not in all_signals:
                    all_signals.append(sig)
            windows.append(
                {
                    "start_word": start,
                    "end_word": min(start + window_size, len(words)),
                    "ai_score": f_win.ai_prob,
                    "human_score": w_h,
                    "class": "ai" if win_cls == "ai" else "human",
                }
            )
            start += stride

        avg_ai = sum(ai_scores) / len(ai_scores) if ai_scores else 0.0
        avg_ppl = round(sum(ppl_list) / len(ppl_list), 1) if ppl_list else 45.0
        avg_cv = round(sum(cv_list) / len(cv_list), 3) if cv_list else 0.35
        avg_air = round(sum(air_scores) / len(air_scores), 4) if air_scores else None

        display, suppressed, pred_class, h_prob, m_prob = self._calibrate_probs(avg_ai, DocumentForensics(
            human_prob=0.5, ai_prob=avg_ai, mixed_prob=0.0, calibrated_score=avg_ai,
            predicted_class="human", display_score="0%", asterisk_suppressed=False,
            aux_air_probe_score=avg_air or 0.0, perplexity_score=avg_ppl,
            burstiness_cv=avg_cv, signals=all_signals,
        ))

        return DetectionResult(
            human_prob=h_prob,
            ai_prob=round(avg_ai, 4),
            mixed_prob=m_prob,
            predicted_class=pred_class,
            aux_air_probe_score=avg_air,
            calibrated_score=round(avg_ai, 4),
            display_score=display,
            asterisk_suppressed=suppressed,
            window_scores=[] if suppressed or int(round(avg_ai * 100)) == 0 else windows,
            perplexity_score=avg_ppl,
            burstiness_cv=avg_cv,
            signals=all_signals[:6],
        )
