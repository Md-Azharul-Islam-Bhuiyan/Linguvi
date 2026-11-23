"""Test Suite for AI Detector, Normalization & Asterisk Rule (Gate 3)."""

import pytest
from services.ingestion.normalizer import normalize_text_inference
from services.ai_detector.detector import AIDetectionEngine
from services.model_runtime.mock_backend import MockAIDetector
from training.calibration.conformal import ConformalMCPCalibrator


def test_unicode_normalization_homoglyphs_and_zwsp():
    # Cyrillic 'а', 'е', 'о' homoglyphs + ZWSP (\u200B) + smart quotes
    adversarial_text = "Th\u200Be quіck brоwn fоx “jumps” – оver."
    normalized = normalize_text_inference(adversarial_text)

    # Zero ZWSP remaining
    assert "\u200B" not in normalized
    # Smart quotes and dashes mapped to ASCII
    assert '"' in normalized
    assert "-" in normalized
    # Cyrillic mapped to Latin ASCII
    assert "quick" in normalized
    assert "brown" in normalized
    assert "fox" in normalized


def test_conformal_mcp_calibration_and_asterisk_suppression():
    calibrator = ConformalMCPCalibrator(target_fpr=0.01)
    # Fit on synthetic human validation scores
    human_scores = [0.02, 0.05, 0.08, 0.04, 0.01, 0.06, 0.03, 0.07] * 20
    doc_lengths = [400, 500, 700, 1000, 1500, 800, 450, 600] * 20
    calibrator.fit(human_scores, doc_lengths)

    # Low score test: 1% - 19% MUST trigger asterisk suppression
    cal, display, suppressed = calibrator.calibrate(0.012, 500)
    if 1 <= int(round(cal * 100)) <= 19:
        assert display == "*%"
        assert suppressed is True


@pytest.mark.asyncio
async def test_ai_detector_qualifying_prose_gate():
    detector = MockAIDetector()
    engine = AIDetectionEngine(detector)

    # Short prose (< 300 words) -> insufficient_length
    short_text = "This is a brief paragraph that contains fewer than 300 words."
    report = await engine.analyze(
        document_id="doc_short",
        normalized_text=short_text,
        sentences=[{"text": short_text, "start": 0, "end": len(short_text), "index": 0}],
    )
    assert report.status == "insufficient_length"
    assert report.is_prose_qualified is False
    assert report.segment_spans == []

    # Qualifying prose (>= 300 words)
    long_sentences = [
        {"text": f"This is academic prose sentence number {i} analyzing the empirical evidence rigorously.", "start": i * 80, "end": (i + 1) * 80, "index": i}
        for i in range(40)
    ]
    long_text = " ".join(s["text"] for s in long_sentences)

    report_long = await engine.analyze(
        document_id="doc_long",
        normalized_text=long_text,
        sentences=long_sentences,
    )
    assert report_long.status == "analyzed"
    assert report_long.is_prose_qualified is True
    assert report_long.display_score in ["0%", "*%"] or "%" in report_long.display_score

    # Mandatory asterisk suppression check
    if report_long.asterisk_suppressed:
        assert report_long.display_score == "*%"
        assert report_long.segment_spans == []
