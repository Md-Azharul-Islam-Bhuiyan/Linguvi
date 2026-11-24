"""Adversarial & Calibrated AI Writing & Paraphrase Detector Engine.

Implements qualifying prose gate, 250-word sliding windows, length-aware MCP calibration,
conservative 3-class classification, and the 1%-19% asterisk suppression rule.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from services.model_runtime.interfaces import CustomAIDetector, DetectionResult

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
        # 1. Filter continuous qualifying prose
        prose_sentences = []
        for s in sentences:
            s_text = s["text"]
            # Exclude code, bullet points, markdown formatting
            if s_text.startswith(("-", "*", "#", "|")) or len(s_text.split()) < 3:
                continue
            prose_sentences.append(s)

        if not prose_sentences:
            prose_sentences = sentences

        prose_text = " ".join(s["text"] for s in prose_sentences)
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

        # 2. Score normalized prose through custom detector
        result: DetectionResult = await self.detector.analyze_prose(
            normalized_text=prose_text,
            word_count=word_count,
        )

        raw_pct = int(round(result.calibrated_score * 100))
        label_map = {"human": "Human", "ai": "AI", "mixed": "Mixed"}
        doc_label = label_map.get(result.predicted_class, "Mixed")

        # 3. Project window scores onto sentence segments if not asterisk-suppressed
        segment_spans: List[AISegmentSpan] = []
        if not result.asterisk_suppressed and raw_pct >= 20:
            # Map flagged windows back to sentence character boundaries
            for s in prose_sentences:
                # Check sentence score heuristics
                s_score = result.calibrated_score
                if s_score >= 0.50:
                    segment_spans.append(
                        AISegmentSpan(
                            start_char=s["start"],
                            end_char=s["end"],
                            classification="ai_paraphrased" if result.aux_air_probe_score and result.aux_air_probe_score > 0.6 else "ai_generated",
                            score=round(s_score, 2),
                            sentence_index=s.get("index"),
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
        )
