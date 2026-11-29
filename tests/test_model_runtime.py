"""Test Suite for Model Runtime and Swappability (Gate 1)."""

import pytest
import os
from services.model_runtime.registry import ModelRuntimeRegistry
from services.model_runtime.mock_backend import (
    MockEmbedder,
    MockReranker,
    MockAIDetector,
    MockRewriterLLM,
    MockNLIVerifier,
    MockMaskedLM,
)


@pytest.mark.asyncio
async def test_runtime_registry_initialization_and_warmup():
    registry = ModelRuntimeRegistry.get_instance()
    assert registry.backend_type in ["mock_dev", "custom_pytorch", "vllm_plugin"]

    # Verify SHA-256 artifact verification
    hashes = registry.verify_artifacts()
    assert "weights" in hashes
    assert "calibration" in hashes

    # Warmup
    await registry.warmup()
    assert registry.is_warmed_up is True

    # Telemetry
    telemetry = registry.get_health_telemetry()
    assert telemetry["status"] == "healthy"
    assert telemetry["warmed_up"] is True
    assert "calibration_version" in telemetry


@pytest.mark.asyncio
async def test_mock_backend_interfaces():
    embedder = MockEmbedder(embed_dim=384)
    res = await embedder.embed_passage("Testing custom embedder interface.")
    assert len(res.dense_vector) == 384
    assert res.sparse_vector is not None

    reranker = MockReranker()
    score = await reranker.rerank("Query sentence", "Candidate passage")
    assert 0.0 <= score <= 1.0

    masked_lm = MockMaskedLM()
    synonyms = await masked_lm.suggest_synonyms(
        full_sentence="This is an important result.",
        target_word="important",
        target_offset_start=11,
        target_offset_end=20,
    )
    assert len(synonyms) > 0
    assert any(s.word.lower() == "crucial" for s in synonyms)


@pytest.mark.asyncio
async def test_neural_rewriter_provider_resolution_and_freeze_parity(monkeypatch):
    from services.custom_inference.neural_rewriter import NeuralGenerativeRewriter

    for key in (
        "OPENAI_COMPAT_BASE_URL",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "OLLAMA_BASE_URL",
        "ENABLE_OLLAMA",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("ENABLE_LOCAL_GGUF", "false")

    rewriter = NeuralGenerativeRewriter()
    assert rewriter.get_provider_status()["provider"] == "offline_grammar_engine"

    monkeypatch.setenv("ENABLE_LOCAL_GGUF", "true")
    from services.custom_inference.local_llama_server import LocalLlamaServerManager
    if LocalLlamaServerManager.get_instance().is_available():
        assert rewriter.resolve_provider()["provider"] == "local_gguf"

    monkeypatch.setenv("GROQ_API_KEY", "test_key_placeholder")
    assert rewriter.resolve_provider()["provider"] == "groq"

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test_gemini_placeholder")
    assert rewriter.resolve_provider()["provider"] == "gemini"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("ENABLE_LOCAL_GGUF", "false")
    res = await rewriter.generate_rewrite(
        text="Artificial intelligence transforms workflows while preserving FHIR-2024 compliance.",
        task_type="humanize",
        mode="humanizer",
        synonym_level=3,
        freeze_words=["FHIR-2024"],
    )
    assert res.freeze_words_verified is True
    assert "FHIR-2024" in res.rewritten_text


def test_registry_telemetry_surfaces_onnx_and_rewriter_provider():
    registry = ModelRuntimeRegistry.get_instance()
    hashes = registry.verify_artifacts()
    assert not hashes["calibration"].startswith("simulated_mock_")
    assert not hashes["custom_detector_head"].startswith("simulated_mock_")
    telemetry = registry.get_health_telemetry()
    caps = telemetry["capabilities"]
    assert "local_onnx_detector" in caps
    assert "custom_detector_head_active" in caps
    assert "rewriter_provider" in caps
    assert caps["rewriter_provider"]["fallback_ready"] is True


def test_rewriter_dataset_and_composite_reward(tmp_path):
    from training.paraphraser.build_rewriter_dataset import build_rewriter_datasets, TRIPLETS
    from training.paraphraser.train import evaluate_sample_reward

    counts = build_rewriter_datasets(out_dir=tmp_path, repeat=2)
    assert counts["sft"] == len(TRIPLETS) * 2
    assert counts["dpo"] == len(TRIPLETS) * 2

    chosen_r = evaluate_sample_reward(
        TRIPLETS[0]["source"], TRIPLETS[0]["chosen"], TRIPLETS[0]["freeze_words"], "humanize"
    )
    rejected_r = evaluate_sample_reward(
        TRIPLETS[3]["source"], TRIPLETS[3]["rejected"], TRIPLETS[3]["freeze_words"], "paraphrase"
    )
    assert chosen_r["freeze_word_ratio"] == 1.0
    assert chosen_r["reward_total"] > rejected_r["reward_total"]
