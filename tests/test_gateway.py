"""Test Suite for FastAPI Gateway Endpoints & GDPR Deletion."""

import pytest
from httpx import AsyncClient, ASGITransport
from services.gateway.main import app


@pytest.mark.asyncio
async def test_gateway_health_and_models_endpoints():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

        resp_models = await client.get("/health/models")
        assert resp_models.status_code == 200
        data = resp_models.json()
        assert data["status"] == "healthy"
        assert "calibration_version" in data


@pytest.mark.asyncio
async def test_gateway_ingest_document():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        files = {"file": ("test.txt", b"Testing document ingestion with academic citations [1].", "text/plain")}
        resp = await client.post("/v1/documents/ingest", files=files)
        assert resp.status_code == 200
        data = resp.json()
        assert "document_id" in data
        assert data["word_count"] > 0
        assert "tiptap_doc" in data


@pytest.mark.asyncio
async def test_gateway_paraphrase_and_humanize():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Paraphrase RPC
        p_resp = await client.post(
            "/v1/paraphrase/rewrite",
            json={
                "text": "The experimental result confirms our hypothesis in 2024.",
                "mode": "academic",
                "synonym_level": 2,
                "freeze_words": ["2024"],
            },
        )
        assert p_resp.status_code == 200
        p_data = p_resp.json()
        assert "2024" in p_data["rewritten_text"]
        assert len(p_data["diffs"]) > 0

        # Humanize RPC
        h_resp = await client.post(
            "/v1/humanize/rewrite",
            json={
                "text": "We delve into the intricate methodology.",
                "target_register": "academic",
            },
        )
        assert h_resp.status_code == 200
        h_data = h_resp.json()
        assert h_data["burstiness_lift"] >= 0.15


@pytest.mark.asyncio
async def test_gateway_gdpr_cascading_deletion():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        doc_id = "test-doc-to-delete-123"
        resp = await client.delete(f"/v1/documents/{doc_id}")
        assert resp.status_code == 200
        data = resp.json()
        assert data["deleted"] is True
        assert "postgresql.documents" in data["cascaded_stores"]
        assert "qdrant.document_vectors" in data["cascaded_stores"]
        assert "winnowing.sharded_index" in data["cascaded_stores"]
