"""Custom PyTorch / ONNX / TensorRT Remote Client.

Connects to the async microservice (services/custom_inference/) over HTTP/SSE
when MODEL_BACKEND=custom_pytorch.
"""

from typing import AsyncGenerator, Dict, List, Optional, Tuple, Any
import httpx

from .interfaces import (
    CustomEmbedder,
    CustomReranker,
    CustomAIDetector,
    CustomRewriterLLM,
    CustomNLIVerifier,
    CustomMaskedLM,
    EmbeddingResult,
    DetectionResult,
    RewriteResult,
    NLIVerificationResult,
    SynonymCandidate,
    SparseVector,
)


class RemoteCustomClient(
    CustomEmbedder,
    CustomReranker,
    CustomAIDetector,
    CustomRewriterLLM,
    CustomNLIVerifier,
    CustomMaskedLM,
):
    """Unified client routing neural requests to the custom inference microservice."""

    def __init__(self, base_url: str = "http://localhost:8001", timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._embed_dim = 384

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    async def embed_passage(self, text: str) -> EmbeddingResult:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/v1/embed", json={"texts": [text]})
            resp.raise_for_status()
            data = resp.json()["results"][0]
            sparse = (
                SparseVector(**data["sparse_vector"])
                if data.get("sparse_vector")
                else None
            )
            return EmbeddingResult(
                dense_vector=data["dense_vector"],
                sparse_vector=sparse,
                embedding_dim=data.get("embedding_dim", self._embed_dim),
            )

    async def embed_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/v1/embed", json={"texts": texts})
            resp.raise_for_status()
            results = []
            for item in resp.json()["results"]:
                sparse = (
                    SparseVector(**item["sparse_vector"])
                    if item.get("sparse_vector")
                    else None
                )
                results.append(
                    EmbeddingResult(
                        dense_vector=item["dense_vector"],
                        sparse_vector=sparse,
                        embedding_dim=item.get("embedding_dim", self._embed_dim),
                    )
                )
            return results

    async def rerank(self, query: str, candidate: str) -> float:
        scores = await self.rerank_batch(query, [candidate])
        return scores[0] if scores else 0.0

    async def rerank_batch(self, query: str, candidates: List[str]) -> List[float]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/v1/rerank",
                json={"query": query, "candidates": candidates},
            )
            resp.raise_for_status()
            return resp.json()["scores"]

    async def score_window(self, text: str) -> Tuple[float, float, float, Optional[float]]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/v1/detect/window", json={"text": text})
            resp.raise_for_status()
            d = resp.json()
            return (d["human_prob"], d["ai_prob"], d["mixed_prob"], d.get("aux_air_probe_score"))

    async def analyze_prose(self, normalized_text: str, word_count: int) -> DetectionResult:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/v1/detect",
                json={"normalized_text": normalized_text, "word_count": word_count},
            )
            resp.raise_for_status()
            return DetectionResult(**resp.json())

    async def generate_rewrite(
        self,
        text: str,
        task_type: str,
        mode: str,
        synonym_level: int,
        register: Optional[str] = None,
        freeze_words: Optional[List[str]] = None,
        paraphrase_quotations: bool = False,
        use_contractions: bool = True,
        prefer_active_voice: bool = True,
        dialect: str = "US",
        decoding_params: Optional[Dict[str, Any]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> RewriteResult:
        payload = {
            "text": text,
            "task_type": task_type,
            "mode": mode,
            "synonym_level": synonym_level,
            "register": register,
            "freeze_words": freeze_words or [],
            "paraphrase_quotations": paraphrase_quotations,
            "use_contractions": use_contractions,
            "prefer_active_voice": prefer_active_voice,
            "dialect": dialect,
            "decoding_params": decoding_params or {},
            "json_schema": json_schema,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/v1/rewrite", json=payload)
            resp.raise_for_status()
            return RewriteResult(**resp.json())

    async def stream_rewrite(
        self,
        text: str,
        task_type: str,
        mode: str,
        synonym_level: int,
        register: Optional[str] = None,
        freeze_words: Optional[List[str]] = None,
        paraphrase_quotations: bool = False,
        use_contractions: bool = True,
        prefer_active_voice: bool = True,
        dialect: str = "US",
        decoding_params: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        payload = {
            "text": text,
            "task_type": task_type,
            "mode": mode,
            "synonym_level": synonym_level,
            "register": register,
            "freeze_words": freeze_words or [],
            "paraphrase_quotations": paraphrase_quotations,
            "use_contractions": use_contractions,
            "prefer_active_voice": prefer_active_voice,
            "dialect": dialect,
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", f"{self.base_url}/v1/rewrite/stream", json=payload) as response:
                response.raise_for_status()
                buffer = ""
                async for text_part in response.aiter_text():
                    if not text_part:
                        continue
                    buffer += text_part
                    while "\n\n" in buffer:
                        event, buffer = buffer.split("\n\n", 1)
                        for line in event.splitlines():
                            if line.startswith("data:"):
                                raw_data = line[5:].strip()
                                if raw_data == "[DONE]":
                                    return
                                try:
                                    import json as _json
                                    parsed = _json.loads(raw_data)
                                    if "delta" in parsed:
                                        yield parsed["delta"]
                                except Exception:
                                    if raw_data:
                                        yield raw_data

    async def verify_faithfulness(
        self,
        source_context: str,
        rewritten_claim: str,
        freeze_words: Optional[List[str]] = None,
    ) -> NLIVerificationResult:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/v1/verify",
                json={
                    "source_context": source_context,
                    "rewritten_claim": rewritten_claim,
                    "freeze_words": freeze_words or [],
                },
            )
            resp.raise_for_status()
            return NLIVerificationResult(**resp.json())

    async def suggest_synonyms(
        self,
        full_sentence: str,
        target_word: str,
        target_offset_start: int,
        target_offset_end: int,
        limit: int = 8,
    ) -> List[SynonymCandidate]:
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/v1/thesaurus",
                json={
                    "full_sentence": full_sentence,
                    "target_word": target_word,
                    "target_offset_start": target_offset_start,
                    "target_offset_end": target_offset_end,
                    "limit": limit,
                },
            )
            resp.raise_for_status()
            return [SynonymCandidate(**c) for c in resp.json()["candidates"]]
