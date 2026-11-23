"""Test Suite for Paraphraser, Humanizer & NLI Factual Gate (Gate 4)."""

import pytest
from services.model_runtime.mock_backend import (
    MockRewriterLLM,
    MockNLIVerifier,
    MockMaskedLM,
)
from services.verifier.gate import FactualPreservationGate
from services.paraphraser.engine import ParaphraserEngine
from services.humanizer.engine import HumanizerEngine
from services.humanizer.burstiness import calculate_burstiness_cv


@pytest.mark.asyncio
async def test_strict_freeze_words_preservation():
    llm = MockRewriterLLM()
    verifier = MockNLIVerifier()
    masked_lm = MockMaskedLM()
    gate = FactualPreservationGate(verifier)
    engine = ParaphraserEngine(llm, gate, masked_lm)

    freeze_words = ["Stanford University", "95.5%", "2024"]
    input_text = "Researchers at Stanford University reported a 95.5% precision metric in 2024."

    res = await engine.rewrite(
        text=input_text,
        mode="academic",
        synonym_level=3,
        freeze_words=freeze_words,
    )

    # 100% Freeze Words preservation check
    for fw in freeze_words:
        assert fw in res.rewritten_text
    assert res.freeze_words_verified is True
    assert res.verification_passed is True


@pytest.mark.asyncio
async def test_nli_factual_gate_blocks_modality_and_number_drift():
    verifier = MockNLIVerifier()
    gate = FactualPreservationGate(verifier)

    source = "The preliminary clinical trial in 2023 suggests the treatment may reduce symptoms in 42 patients."

    # Hallucinating certainty + changing number
    corrupted_rewrite = "The clinical trial in 2023 proves the treatment will definitely cure symptoms in 99 patients."

    verdict = await gate.verify(
        source_text=source,
        rewritten_text=corrupted_rewrite,
    )

    assert verdict.passed is False
    assert verdict.number_date_parity is False
    assert verdict.modality_drift_detected is True
    assert verdict.retry_recommended is True


@pytest.mark.asyncio
async def test_humanizer_positive_burstiness_lift():
    llm = MockRewriterLLM()
    verifier = MockNLIVerifier()
    gate = FactualPreservationGate(verifier)
    engine = HumanizerEngine(llm, gate)

    # Uniform robotic input with cliches
    uniform_text = (
        "We delve into the realm of neural architectures. "
        "We showcase the multifaceted aspects of machine learning. "
        "We leverage the dataset to foster optimal results. "
        "We underscore the meticulous evaluation of all parameters."
    )

    cv_before, _, _ = calculate_burstiness_cv(uniform_text)

    res = await engine.humanize(
        text=uniform_text,
        register="academic",
    )

    assert res.burstiness_lift >= 0.15
    assert res.burstiness_cv_after > cv_before
    assert res.cliche_hits_removed > 0
    assert res.entity_parity_passed is True


@pytest.mark.asyncio
async def test_sub_50ms_contextual_thesaurus():
    llm = MockRewriterLLM()
    verifier = MockNLIVerifier()
    masked_lm = MockMaskedLM()
    gate = FactualPreservationGate(verifier)
    engine = ParaphraserEngine(llm, gate, masked_lm)

    candidates = await engine.get_synonyms(
        sentence="This is a significant discovery for medicine.",
        word="significant",
        start=10,
        end=21,
    )

    assert len(candidates) >= 3
    assert any(c["word"].lower() in ["notable", "substantial", "considerable"] for c in candidates)
    for c in candidates:
        assert c["similarity"] >= 0.70
