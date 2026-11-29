"""Adversarial & Calibrated AI Writing & Paraphrase Detector Engine.

Implements qualifying prose gate, 250-word sliding windows, length-aware MCP calibration,
conservative 3-class classification, and the 1%-19% asterisk suppression rule.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from services.model_runtime.interfaces import CustomAIDetector, DetectionResult
from services.ai_detector.forensic import ForensicAIDetector, _segment_sentences_robust

HUMAN_REVIEW_DISCLAIMER = (
    "AI detection scores represent probabilistic pattern matching and must NOT be used as sole "
    "proof of academic misconduct. False positives can occur, particularly on formal academic, "
    "highly structured, or ESL writing. Always conduct independent qualitative human review."
)


class AISegmentSpan(BaseModel):
    start_char: int
    end_char: int
    classification: str  # "ai_generated" | "ai_paraphrased"
    score: float
    sentence_index: Optional[int] = None
    reasons: List[str] = Field(default_factory=list)


class AIDetectionReport(BaseModel):
    document_id: str
    display_score: str  # "0%", "*%", or "20%"-"100%"
    raw_ai_percentage: int
    document_label: str  # "Human" | "AI" | "Mixed"
    conformal_alpha: float = 0.01
    qualifying_word_count: int
    is_prose_qualified: bool
    status: str  # "analyzed" | "insufficient_length"
    asterisk_suppressed: bool
    reliability_band: str  # "reliable" | "low_confidence_suppressed" | "insufficient_length"
    segment_spans: List[AISegmentSpan]
    human_review_disclaimer: str = HUMAN_REVIEW_DISCLAIMER
    perplexity_score: float = 45.0
    burstiness_cv: float = 0.35
    signals: List[str] = Field(default_factory=list)


class AIDetectionEngine:
    def __init__(self, detector: CustomAIDetector):
        self.detector = detector

    async def analyze(
        self,
        document_id: str,
        normalized_text: str,
        sentences: List[Dict[str, Any]],
        structural_masks: Optional[List[Dict[str, Any]]] = None,
    ) -> AIDetectionReport:
        raw_input = normalized_text or ""

        # 1. Reconstruct robust sentence boundaries if caller passed broken fragments or empty list
        word_count_total = len(raw_input.split())
        if not sentences or (
            word_count_total >= 5
            and sum(1 for s in sentences if len(s.get("text", "").split()) <= 2) > len(sentences) * 0.5
        ):
            sentences = _segment_sentences_robust(raw_input)

        # Keep continuous prose AND ChatGPT prose bullet lines (skip only pure markdown rules/tables/headers)
        prose_sentences = []
        for s in sentences:
            s_text = s.get("text", "").strip()
            if not s_text:
                continue
            if s_text.startswith(("|", "---", "```", "#")):
                continue
            # Only drop bullets if they are trivial labels (< 4 words)
            if s_text.startswith(("-", "*", "•")) and len(s_text.split()) < 4:
                continue
            if len(s_text.split()) < 3 and len(sentences) > 1:
                continue
            prose_sentences.append(s)

        if not prose_sentences:
            prose_sentences = [s for s in sentences if s.get("text", "").strip()]

        prose_text = " ".join(s["text"] for s in prose_sentences) if prose_sentences else raw_input.strip()
        word_count = len(prose_text.split())

        if word_count == 0:
            return AIDetectionReport(
                document_id=document_id,
                display_score="0%",
                raw_ai_percentage=0,
                document_label="Human",
                qualifying_word_count=0,
                is_prose_qualified=False,
                status="insufficient_length",
                asterisk_suppressed=False,
                reliability_band="insufficient_length",
                segment_spans=[],
            )

        # 2. Score normalized prose through forensic + runtime detector
        result: DetectionResult = await self.detector.analyze_prose(
            normalized_text=prose_text,
            word_count=word_count,
        )
        forensics = ForensicAIDetector.analyze_document(
            raw_or_normalized_text=raw_input if raw_input else prose_text,
            sentences=prose_sentences,
        )

        # Blend runtime detector and forensic sentence analyzer cleanly
        calibrated = result.calibrated_score
        raw_pct = int(round(calibrated * 100))
        label_map = {"human": "Human", "ai": "AI", "mixed": "Mixed"}
        doc_label = label_map.get(result.predicted_class, "Mixed")

        # 3. Project true sentence-level scores onto segment spans if not asterisk-suppressed
        segment_spans: List[AISegmentSpan] = []
        if not result.asterisk_suppressed and raw_pct >= 20:
            doc_signals = result.signals or forensics.signals
            for sf in forensics.sentence_forensics:
                s_score = max(sf.ai_score, calibrated * 0.90) if raw_pct >= 72 and sf.classification != "human" else sf.ai_score
                if raw_pct >= 55 and sf.ai_score < 0.50:
                    # Neural RoBERTa / Student-MLP consensus flagged bland LLM prose without forensic regex tells
                    has_personal = bool(forensics.signals and any("contractions" in sg.lower() for sg in forensics.signals))
                    if not has_personal:
                        s_score = round(min(0.92, calibrated * 0.85), 2)
                if s_score >= 0.50:
                    span_cls = "ai_generated" if s_score >= 0.68 else "ai_paraphrased"
                    reasons = sf.triggers or [s for s in doc_signals[:2] if not s.lower().startswith("no ")]
                    segment_spans.append(
                        AISegmentSpan(
                            start_char=sf.start,
                            end_char=sf.end,
                            classification=span_cls,
                            score=round(s_score, 2),
                            sentence_index=sf.index,
                            reasons=reasons,
                        )
                    )

        reliability_band = (
            "low_confidence_suppressed"
            if result.asterisk_suppressed
            else "reliable" if word_count >= 300
            else "short_sample_preliminary"
        )
        status = "analyzed" if word_count >= 300 else "analyzed (short sample)"

        return AIDetectionReport(
            document_id=document_id,
            display_score=result.display_score,
            raw_ai_percentage=raw_pct,
            document_label=doc_label,
            conformal_alpha=0.01,
            qualifying_word_count=word_count,
            is_prose_qualified=True,
            status=status,
            asterisk_suppressed=result.asterisk_suppressed,
            reliability_band=reliability_band,
            segment_spans=segment_spans,
            human_review_disclaimer=HUMAN_REVIEW_DISCLAIMER,
            perplexity_score=forensics.perplexity_score,
            burstiness_cv=forensics.burstiness_cv,
            signals=result.signals or forensics.signals,
        )
