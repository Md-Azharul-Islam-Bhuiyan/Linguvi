"""Async Custom PyTorch / ONNX / TensorRT Microservice.

Exposes OpenAI-compatible /v1/chat/completions SSE endpoint plus batched
RPC endpoints for /embed, /rerank, /detect, /verify, and /thesaurus.
"""

from typing import List, Optional, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
import json
import asyncio

from services.model_runtime.mock_backend import (
    MockEmbedder,
    MockReranker,
    MockNLIVerifier,
    MockMaskedLM,
)
from services.custom_inference.neural_detector import NeuralHybridAIDetector
from services.custom_inference.neural_rewriter import NeuralGenerativeRewriter

app = FastAPI(title="Custom Model Inference Server", version="2.0.0")

# Default engine backends: local CPU ONNX + Forensic AI Detector and adaptive Neural Rewriter
embedder = MockEmbedder()
reranker = MockReranker()
ai_detector = NeuralHybridAIDetector()
rewriter_llm = NeuralGenerativeRewriter()
nli_verifier = MockNLIVerifier()
masked_lm = MockMaskedLM()


class EmbedRequest(BaseModel):
    texts: List[str]


class RerankRequest(BaseModel):
    query: str
    candidates: List[str]


class DetectRequest(BaseModel):
    normalized_text: str
    word_count: int


class RewriteRequest(BaseModel):
    text: str
    task_type: str
    mode: str = "standard"
    synonym_level: int = 2
    register: Optional[str] = None
    freeze_words: List[str] = Field(default_factory=list)
    paraphrase_quotations: bool = False
    use_contractions: bool = True
    prefer_active_voice: bool = True
    dialect: str = "US"
    decoding_params: Dict[str, Any] = Field(default_factory=dict)
    json_schema: Optional[Dict[str, Any]] = None
    stream: bool = False


class VerifyRequest(BaseModel):
    source_context: str
    rewritten_claim: str
    freeze_words: List[str] = Field(default_factory=list)


class ThesaurusRequest(BaseModel):
    full_sentence: str
    target_word: str
    target_offset_start: int
    target_offset_end: int
    limit: int = 8


# OpenAI-compatible Chat Completion Models
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "custom-rewriter"
    messages: List[ChatMessage]
    stream: bool = False
    temperature: float = 0.7
    max_tokens: Optional[int] = 1024


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "service": "custom_inference",
        "detector": ai_detector.model_name,
        "rewriter": rewriter_llm.get_provider_status(),
    }


@app.get("/health/providers")
async def health_providers():
    return {
        "local_onnx_detector": {
            "active": ai_detector.neural_ready,
            "model": ai_detector.model_name,
        },
        "generative_rewriter": rewriter_llm.get_provider_status(),
    }


@app.post("/v1/embed")
async def embed(req: EmbedRequest):
    results = await embedder.embed_batch(req.texts)
    return {"results": [r.model_dump() for r in results]}


@app.post("/v1/rerank")
async def rerank_ep(req: RerankRequest):
    scores = await reranker.rerank_batch(req.query, req.candidates)
    return {"scores": scores}


@app.post("/v1/detect")
async def detect(req: DetectRequest):
    res = await ai_detector.analyze_prose(req.normalized_text, req.word_count)
    return res.model_dump()


@app.post("/v1/detect/window")
async def detect_window(req: Dict[str, str]):
    text = req.get("text", "")
    h, a, m, air = await ai_detector.score_window(text)
    return {
        "human_prob": h,
        "ai_prob": a,
        "mixed_prob": m,
        "aux_air_probe_score": air,
    }


@app.post("/v1/rewrite")
async def rewrite(req: RewriteRequest):
    res = await rewriter_llm.generate_rewrite(
        text=req.text,
        task_type=req.task_type,
        mode=req.mode,
        synonym_level=req.synonym_level,
        register=req.register,
        freeze_words=req.freeze_words,
        paraphrase_quotations=req.paraphrase_quotations,
        use_contractions=req.use_contractions,
        prefer_active_voice=req.prefer_active_voice,
        dialect=req.dialect,
        decoding_params=req.decoding_params,
        json_schema=req.json_schema,
    )
    return res.model_dump()


@app.post("/v1/rewrite/stream")
async def rewrite_stream(req: RewriteRequest):
    async def event_generator():
        async for chunk in rewriter_llm.stream_rewrite(
            text=req.text,
            task_type=req.task_type,
            mode=req.mode,
            synonym_level=req.synonym_level,
            register=req.register,
            freeze_words=req.freeze_words,
            paraphrase_quotations=req.paraphrase_quotations,
            use_contractions=req.use_contractions,
            prefer_active_voice=req.prefer_active_voice,
            dialect=req.dialect,
            decoding_params=req.decoding_params,
        ):
            yield f"data: {json.dumps({'delta': chunk})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/v1/verify")
async def verify(req: VerifyRequest):
    res = await nli_verifier.verify_faithfulness(
        source_context=req.source_context,
        rewritten_claim=req.rewritten_claim,
        freeze_words=req.freeze_words,
    )
    return res.model_dump()


@app.post("/v1/thesaurus")
async def thesaurus(req: ThesaurusRequest):
    candidates = await masked_lm.suggest_synonyms(
        full_sentence=req.full_sentence,
        target_word=req.target_word,
        target_offset_start=req.target_offset_start,
        target_offset_end=req.target_offset_end,
        limit=req.limit,
    )
    return {"candidates": [c.model_dump() for c in candidates]}


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint with SSE streaming."""
    user_prompt = ""
    for msg in req.messages:
        if msg.role == "user":
            user_prompt = msg.content

    if req.stream:
        async def sse_stream():
            words = user_prompt.split()
            for idx, word in enumerate(words):
                chunk_data = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": (" " if idx > 0 else "") + word},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk_data)}\n\n"
                await asyncio.sleep(0.01)
            final_data = {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(final_data)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse_stream(), media_type="text/event-stream")
    else:
        return {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": user_prompt},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
        }
