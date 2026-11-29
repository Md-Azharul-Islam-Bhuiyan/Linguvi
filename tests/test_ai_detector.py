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

    # Empty prose (0 words) -> insufficient_length
    report_empty = await engine.analyze(
        document_id="doc_empty",
        normalized_text="   ",
        sentences=[],
    )
    assert report_empty.status == "insufficient_length"
    assert report_empty.is_prose_qualified is False
    assert report_empty.segment_spans == []

    # Short paragraph (< 300 words) -> preliminary analysis enabled for pasted paragraphs
    short_text = "This is a brief paragraph that contains fewer than 300 words."
    report = await engine.analyze(
        document_id="doc_short",
        normalized_text=short_text,
        sentences=[{"text": short_text, "start": 0, "end": len(short_text), "index": 0}],
    )
    assert report.status == "analyzed (short sample)"
    assert report.reliability_band in ("short_sample_preliminary", "low_confidence_suppressed")
    assert report.is_prose_qualified is True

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


@pytest.mark.asyncio
async def test_forensic_openai_vs_human_detection():
    detector = MockAIDetector()
    engine = AIDetectionEngine(detector)

    openai_text = (
        "Artificial intelligence is reshaping how students learn—and how educators design classrooms for the future. "
        "Modern adaptive platforms analyze performance in real time, tailoring lessons to each learner's strengths while helping humans focus on deeper mentorship. "
        "Rather than replacing teachers, technology serves as a powerful partner that fosters critical thinking, creativity, and lifelong curiosity."
    )
    ai_rep = await engine.analyze("doc_openai", openai_text, [])
    assert ai_rep.raw_ai_percentage >= 75
    assert ai_rep.document_label == "AI"
    assert ai_rep.asterisk_suppressed is False
    assert len(ai_rep.segment_spans) == 3

    human_text = (
        "I spent three hours trying to debug that memory leak before realizing we never closed the file handle in the worker thread. "
        "Honestly, it felt embarrassing—everyone assumed the C++ binding was corrupt, yet a single missing finally block brought down the whole cluster. "
        "Once we patched it on staging, throughput jumped back up."
    )
    hum_rep = await engine.analyze("doc_human", human_text, [])
    assert hum_rep.raw_ai_percentage < 20
    assert hum_rep.document_label == "Human"
    assert len(hum_rep.segment_spans) == 0


@pytest.mark.asyncio
async def test_neural_hybrid_detector_multi_llm_and_human_safety():
    from services.custom_inference.neural_detector import NeuralHybridAIDetector

    detector = NeuralHybridAIDetector()
    engine = AIDetectionEngine(detector)

    ai_samples = {
        "claude": (
            "When evaluating automated content pipelines, it's important to recognize that efficiency isn't merely about "
            "speed—it's about balancing precision, context, and human oversight. While language models excel at synthesizing "
            "vast repositories of documentation, nuanced edge cases still merit careful scrutiny. Taken together, a thoughtful "
            "architecture bridges the gap between rapid iteration and long-term reliability."
        ),
        "gemini": (
            "Edge computing represents a transformative shift in how real-time data is managed across distributed networks. "
            "By processing information locally rather than relying exclusively on centralized cloud servers, latency drops "
            "substantially while bandwidth overhead is minimized. Key advantages include enhanced data privacy, faster response "
            "times, and improved resilience for mission-critical industrial applications."
        ),
        "perplexity": (
            "Recent benchmarks indicate that hybrid retrieval-augmented pipelines markedly outperform standalone parametric models "
            "on domain-specific verification tasks. According to multiple enterprise evaluations, grounding generation in indexed "
            "source chunks reduces factual hallucinations while maintaining conversational fluency. However, latency overhead from "
            "reranking stages remains an important consideration for production deployments."
        ),
    }

    for name, prose in ai_samples.items():
        rep = await engine.analyze(f"doc_{name}", prose, [])
        assert rep.raw_ai_percentage >= 70, f"{name} scored too low: {rep.raw_ai_percentage}"
        assert rep.document_label in ("AI", "Mixed")
        assert len(rep.segment_spans) >= 2

    casual_human = (
        "I tried baking sourdough on Sunday morning and honestly forgot to turn the oven down after taking the lid off the "
        "dutch oven. The crust turned out darker than I wanted, though the crumb inside tasted great with salted butter. "
        "Next weekend I might fold in some roasted garlic if I remember to buy a bulb on Friday."
    )
    hum_casual = await engine.analyze("doc_casual_human", casual_human, [])
    assert hum_casual.raw_ai_percentage < 20
    assert hum_casual.document_label == "Human"
    assert len(hum_casual.segment_spans) == 0

    # Student / ESL formal writing guard (zero false positives)
    esl_student = (
        "First of all, learning English technical vocabulary requires daily reading habits, not only memorizing word "
        "lists before exams. When I started writing lab summaries for chemistry class in 2023, my sentences were very "
        "short and sometimes had grammar mistakes. Gradually my advisor corrected my passive verbs and showed me clearer transitions."
    )
    hum_esl = await engine.analyze("doc_esl_student", esl_student, [])
    assert hum_esl.raw_ai_percentage < 20
    assert hum_esl.document_label == "Human"
    assert len(hum_esl.segment_spans) == 0

    # Smooth cliché-free Qwen2.5 rewrite must NOT silently report as 6% human
    smooth_qwen_ai = (
        "AI dramatically changes the way companies handle data-intensive processes. Simplifying tasks is now quicker "
        "without many manual steps involved. Advanced models enhance product development globally. That shift gives "
        "better decisions for a more competitive world."
    )
    qwen_rep = await engine.analyze("doc_smooth_qwen", smooth_qwen_ai, [])
    assert qwen_rep.raw_ai_percentage >= 50, f"Smooth Qwen prose bypassed detector: {qwen_rep.raw_ai_percentage}%"
    assert qwen_rep.document_label in ("AI", "Mixed")


def test_custom_student_trainer_and_conformal_curve_roundtrip(tmp_path):
    from training.ai_detector.build_dataset import build_splits
    from training.ai_detector.features import extract_detector_features
    from training.ai_detector.train import CustomStudentMLPTrainer
    from training.calibration.conformal import ConformalMCPCalibrator
    import numpy as np
    import json

    counts = build_splits(seed=7, multiplier=6, out_dir=tmp_path)
    assert counts["train"] > 0 and counts["esl_val"] > 0

    rows = [json.loads(line) for line in (tmp_path / "detector_train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    X = np.stack([extract_detector_features(r["text"]) for r in rows])
    y = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    air_y = np.asarray([float(r["air_label"]) for r in rows], dtype=np.float32)

    trainer = CustomStudentMLPTrainer(seed=7)
    metrics = trainer.fit(X, y, air_y, epochs=120)
    assert metrics["train_acc"] >= 0.90

    cal = ConformalMCPCalibrator(target_fpr=0.01)
    cal.fit([0.05, 0.08, 0.12, 0.09, 0.11, 0.07], [40, 120, 350, 500, 700, 900])
    cal_path = tmp_path / "conformal_curves.json"
    cal.save(str(cal_path))
    reloaded = ConformalMCPCalibrator.load(str(cal_path))
    score, disp, supp = reloaded.calibrate(0.08, 450)
    assert score < 0.20 and (disp == "*%" or disp == "0%")
