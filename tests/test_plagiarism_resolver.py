"""Test Suite for Turnitin-Defeating Deep Restructuring & Plagiarism Resolver."""

import pytest
from httpx import AsyncClient, ASGITransport

from services.model_runtime.registry import ModelRuntimeRegistry
from services.verifier.gate import FactualPreservationGate
from services.plagiarism.engine import PlagiarismEngine
from services.plagiarism.resolver import PlagiarismResolver
from services.humanizer.engine import HumanizerEngine
from services.gateway.main import app


def test_citation_and_empirical_anchor_extraction():
    registry = ModelRuntimeRegistry.get_instance()
    verifier_gate = FactualPreservationGate(registry.nli_verifier)
    plagiarism_engine = PlagiarismEngine(registry.embedder, registry.reranker)
    resolver = PlagiarismResolver(
        plagiarism_engine=plagiarism_engine,
        rewriter_llm=registry.rewriter_llm,
        verifier_gate=verifier_gate,
    )

    sample_text = (
        "According to recent findings (Smith et al., 2024), the proposed neural architecture demonstrated "
        "a significant acceleration [1] with an error reduction of 34.5% across N = 1200 participants (p < 0.05). "
        "Previous studies [2, 5] reported similar observations."
    )

    cites, stats = resolver.extract_academic_anchors(sample_text)

    # Validate citations
    assert any("[1]" in c for c in cites)
    assert any("[2, 5]" in c or "[2" in c for c in cites)
    assert any("Smith et al., 2024" in c for c in cites)

    # Validate empirical figures
    assert any("p < 0.05" in s or "p<0.05" in s for s in stats)
    assert any("34.5%" in s for s in stats)
    assert any("N = 1200" in s or "N=1200" in s for s in stats)


@pytest.mark.asyncio
async def test_plagiarism_resolver_deplagiarizes_verbatim_text():
    registry = ModelRuntimeRegistry.get_instance()
    await registry.warmup()
    
    verifier_gate = FactualPreservationGate(registry.nli_verifier)
    plagiarism_engine = PlagiarismEngine(registry.embedder, registry.reranker)
    humanizer_engine = HumanizerEngine(registry.rewriter_llm, verifier_gate)
    
    resolver = PlagiarismResolver(
        plagiarism_engine=plagiarism_engine,
        rewriter_llm=registry.rewriter_llm,
        verifier_gate=verifier_gate,
        humanizer_engine=humanizer_engine,
    )

    # 1. Index reference publication text
    source_corpus = (
        "Transformer models leverage multi-head self-attention mechanisms to capture complex contextual "
        "dependencies across sequence tokens efficiently. The computational cost scales quadratically with sequence length."
    )
    plagiarism_engine.index_reference_document("ref_academic_paper_01", source_corpus)

    # 2. Text containing verbatim plagiarism and citations
    plagiarized_query = (
        "Transformer models leverage multi-head self-attention mechanisms to capture complex contextual "
        "dependencies across sequence tokens efficiently [1]. The computational cost scales quadratically with sequence length."
    )

    # 3. Resolve plagiarism
    report = await resolver.resolve(
        text=plagiarized_query,
        document_id="test_plagiarized_thesis_section",
        mode="academic",
        target_register="academic",
    )

    # 4. Assertions
    assert report.original_similarity_score > 0.0
    # Resolved score must drop to clean Turnitin band (<= 5.0%)
    assert report.resolved_similarity_score <= 5.0
    assert report.is_turnitin_clean is True
    assert report.ai_detection_safe is True
    # Citations must be preserved
    assert any("[1]" in c for c in report.preserved_citations)
    assert "[1]" in report.resolved_text
    # Factual parity check
    assert report.factual_parity_passed is True
    assert report.nli_factual_score >= 0.70


@pytest.mark.asyncio
async def test_gateway_plagiarism_resolve_endpoint():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        req_payload = {
            "text": (
                "Deep learning models exhibit remarkable performance in representation learning [1], "
                "achieving an accuracy improvement of 12.8% on standard benchmarks (p < 0.01)."
            ),
            "document_id": "test_endpoint_doc",
            "mode": "academic",
            "target_register": "academic",
            "freeze_words": ["representation learning"],
        }

        resp = await client.post("/v1/plagiarism/resolve?user_id=default_user", json=req_payload)
        assert resp.status_code == 200
        data = resp.json()
        assert "resolved_text" in data
        assert "original_similarity_score" in data
        assert "resolved_similarity_score" in data
        assert data["is_turnitin_clean"] is True
        assert "[1]" in data["resolved_text"]
        assert "representation learning" in data["resolved_text"]
