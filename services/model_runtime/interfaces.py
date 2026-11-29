"""Standardized Model Runtime Interfaces for Custom AI Models.

All neural components route through these interfaces, supporting mock_dev,
custom_pytorch (RPC/SSE), and vllm_plugin backends.
"""

from abc import ABC, abstractmethod
from typing import AsyncGenerator, Dict, List, Optional, Tuple, Any
from pydantic import BaseModel, Field


class SparseVector(BaseModel):
    indices: List[int]
    values: List[float]


class EmbeddingResult(BaseModel):
    dense_vector: List[float]
    sparse_vector: Optional[SparseVector] = None
    embedding_dim: int


class DetectionResult(BaseModel):
    human_prob: float
    ai_prob: float
    mixed_prob: float
    predicted_class: str  # "human" | "ai" | "mixed"
    aux_air_probe_score: Optional[float] = None  # AI-paraphrase probe score
    calibrated_score: float  # [0.0, 1.0] MCP conformal calibrated
    display_score: str  # "0%", "*%", or "20%"-"100%"
    asterisk_suppressed: bool = False
    window_scores: List[Dict[str, Any]] = Field(default_factory=list)
    perplexity_score: float = 45.0
    burstiness_cv: float = 0.35
    signals: List[str] = Field(default_factory=list)


class RewriteResult(BaseModel):
    task_type: str  # "paraphrase" | "humanize"
    rewritten_text: str
    preserved_entities_checked: bool
    semantic_risk_warnings: List[str] = Field(default_factory=list)
    style_notes: Optional[str] = None
    burstiness_cv_before: Optional[float] = None
    burstiness_cv_after: Optional[float] = None
    cliche_hits_removed: Optional[int] = None
    freeze_words_verified: bool = True
    token_usage: Dict[str, int] = Field(default_factory=dict)


class NLIVerificationResult(BaseModel):
    entailment_forward: float  # P(rewritten |= source)
    entailment_backward: float  # P(source |= rewritten)
    bidirectional_score: float  # min or geometric mean
    factual_parity: bool
    entity_drift_detected: bool
    modality_qualifier_drift: bool
    risk_warnings: List[str] = Field(default_factory=list)


class SynonymCandidate(BaseModel):
    word: str
    pos: str
    similarity: float
    context_fit_score: float


class CustomEmbedder(ABC):
    @property
    @abstractmethod
    def embed_dim(self) -> int:
        """Returns dense vector dimension for Qdrant initialization."""
        pass

    @abstractmethod
    async def embed_passage(self, text: str) -> EmbeddingResult:
        """Encodes passage chunk into dense + optional sparse lexical vector."""
        pass

    @abstractmethod
    async def embed_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        """Encodes multiple passage chunks efficiently."""
        pass


class CustomReranker(ABC):
    @abstractmethod
    async def rerank(self, query: str, candidate: str) -> float:
        """Scores (query_sentence, candidate_passage) -> relevance logit/prob [0, 1]."""
        pass

    @abstractmethod
    async def rerank_batch(self, query: str, candidates: List[str]) -> List[float]:
        """Batched cross-encoder reranking."""
        pass


class CustomAIDetector(ABC):
    @abstractmethod
    async def score_window(self, text: str) -> Tuple[float, float, float, Optional[float]]:
        """Scores ~250-word sliding window -> (human_prob, ai_prob, mixed_prob, aux_air_score)."""
        pass

    @abstractmethod
    async def analyze_prose(self, normalized_text: str, word_count: int) -> DetectionResult:
        """Scores normalized continuous prose windows with conformal calibration & asterisk rule."""
        pass


class CustomRewriterLLM(ABC):
    @abstractmethod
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
        seed: int = 0,
        decoding_params: Optional[Dict[str, Any]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> RewriteResult:
        """Executes full rewrite returning validated structured output."""
        pass

    @abstractmethod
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
        seed: int = 0,
        decoding_params: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        """Streams incremental SSE token deltas."""
        yield ""


class CustomNLIVerifier(ABC):
    @abstractmethod
    async def verify_faithfulness(
        self,
        source_context: str,
        rewritten_claim: str,
        freeze_words: Optional[List[str]] = None,
    ) -> NLIVerificationResult:
        """Verifies bidirectional factual entailment and detects entity/qualifier drift."""
        pass


class CustomMaskedLM(ABC):
    @abstractmethod
    async def suggest_synonyms(
        self,
        full_sentence: str,
        target_word: str,
        target_offset_start: int,
        target_offset_end: int,
        limit: int = 8,
    ) -> List[SynonymCandidate]:
        """Provides sub-50ms contextual POS-valid thesaurus suggestions."""
        pass
