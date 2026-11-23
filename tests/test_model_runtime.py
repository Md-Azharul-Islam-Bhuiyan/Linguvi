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
