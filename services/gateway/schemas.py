"""Pydantic Schemas for FastAPI Gateway API Contracts."""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


# Ingestion Schemas
class DocumentIngestResponse(BaseModel):
    document_id: str = Field(..., description="Unique document ID")
    file_name: str
    file_type: str
    word_count: int
    raw_text: str
    normalized_text: str
    sentences: List[Dict[str, Any]]
    structural_masks: List[Dict[str, Any]]
    tei_zones: List[Dict[str, Any]] = Field(default_factory=list)
    tiptap_doc: Dict[str, Any] = Field(..., description="Tiptap 3 document JSON node tree")


# Plagiarism Schemas
class PlagiarismCheckRequest(BaseModel):
    document_id: str
    raw_text: str
    normalized_text: str
    sentences: List[Dict[str, Any]] = Field(default_factory=list)
    exclude_quotes: bool = False
    exclude_bibliography: bool = True
    exclude_small_matches_words: int = 10
    exclude_templates: bool = False
    repository_mode: str = Field("none", description="'none' | 'institution' | 'global'")


class PlagiarismSpanDTO(BaseModel):
    query_start: int
    query_end: int
    source_id: str
    source_title: str
    source_url: Optional[str] = None
    source_start: int
    source_end: int
    match_type: str
    score: float
    pdf_boxes: List[Dict[str, Any]] = Field(default_factory=list)


class PlagiarismReportResponse(BaseModel):
    document_id: str
    similarity_score: float
    band: str
    total_eligible_words: int
    deduplicated_matched_words: int
    matched_word_indices: List[int]
    sources: List[Dict[str, Any]]
    spans: List[PlagiarismSpanDTO]
    exclusion_filters: Dict[str, Any]


class JobStatusResponse(BaseModel):
    job_id: str
    status: str  # "queued" | "processing" | "completed" | "failed"
    progress: int  # 0 to 100
    result: Optional[PlagiarismReportResponse] = None
    error: Optional[str] = None


# AI Detection Schemas
class AIDetectRequest(BaseModel):
    document_id: str
    normalized_text: str
    sentences: List[Dict[str, Any]] = Field(default_factory=list)


class AISegmentDTO(BaseModel):
    start_char: int
    end_char: int
    classification: str
    score: float
    sentence_index: Optional[int] = None
    reasons: List[str] = Field(default_factory=list)


class AIDetectResponse(BaseModel):
    document_id: str
    display_score: str
    raw_ai_percentage: int
    document_label: str
    conformal_alpha: float = 0.01
    qualifying_word_count: int
    is_prose_qualified: bool
    status: str
    asterisk_suppressed: bool
    reliability_band: str
    segment_spans: List[AISegmentDTO]
    human_review_disclaimer: str
    perplexity_score: float = 45.0
    burstiness_cv: float = 0.35
    signals: List[str] = Field(default_factory=list)


# Paraphrase Schemas
class ParaphraseRequest(BaseModel):
    text: str
    mode: str = "standard"  # 10 modes
    synonym_level: int = Field(2, ge=1, le=4)
    freeze_words: List[str] = Field(default_factory=list)
    paraphrase_quotations: bool = False
    use_contractions: bool = True
    prefer_active_voice: bool = True
    dialect: str = "US"


class DiffDTO(BaseModel):
    tag: str
    start: int
    end: int
    text: str


class ParaphraseResponseDTO(BaseModel):
    task_type: str = "paraphrase"
    mode: str
    synonym_level: int
    rewritten_text: str
    freeze_words_verified: bool
    nli_score: float
    verification_passed: bool
    diffs: List[DiffDTO]
    semantic_risk_warnings: List[str] = Field(default_factory=list)
    style_notes: Optional[str] = None


# Humanizer Schemas
class HumanizeRequest(BaseModel):
    text: str
    target_register: str = Field("academic", description="'academic' | 'professional' | 'editorial' | 'conversational' | 'aggressive_bypass'")
    level: int = Field(2, ge=1, le=4, description="Intensity level from 1 to 4")
    seed: int = Field(0, description="Cycle seed / variation attempt index")
    freeze_words: List[str] = Field(default_factory=list)


class HumanizeResponseDTO(BaseModel):
    task_type: str = "humanize"
    target_register: str
    rewritten_text: str
    burstiness_cv_before: float
    burstiness_cv_after: float
    burstiness_lift: float
    target_burstiness_achieved: bool
    cliche_hits_removed: int
    freeze_words_verified: bool
    nli_score: float
    entity_parity_passed: bool
    diffs: List[DiffDTO]
    semantic_risk_warnings: List[str] = Field(default_factory=list)
    style_notes: Optional[str] = None


# Thesaurus Schemas
class ThesaurusRequest(BaseModel):
    full_sentence: str
    target_word: str
    target_offset_start: int
    target_offset_end: int
    limit: int = 8


class SynonymCandidateDTO(BaseModel):
    word: str
    pos: str
    similarity: float
    context_fit_score: float


class ThesaurusResponseDTO(BaseModel):
    target_word: str
    candidates: List[SynonymCandidateDTO]


# GDPR & Health
class GDPRDeleteResponse(BaseModel):
    document_id: str
    deleted: bool
    cascaded_stores: List[str]
    compliance: str = "GDPR Article 17 Hard Deletion Completed"


class HealthModelsResponse(BaseModel):
    status: str
    backend: str
    warmed_up: bool
    artifact_hashes: Dict[str, str]
    calibration_version: str
    capabilities: Dict[str, Any]


# Billing & Token Quota Schemas
class PlanDetailsDTO(BaseModel):
    id: str
    name: str
    price_monthly: float
    billing_period: str
    annual_cost: float
    token_limit_monthly: int
    cost_per_operation_tokens: int
    is_unlimited: bool
    features: List[str]
    badge: Optional[str] = None


class UserSubscriptionDTO(BaseModel):
    user_id: str
    plan_tier: str
    tokens_remaining: int
    tokens_limit: int
    total_operations_used: int
    is_unlimited: bool
    status: str
    renews_at_epoch: int


class SubscribePlanRequest(BaseModel):
    plan_tier: str = Field(..., description="'free' | 'monthly' | 'yearly_unlimited'")


class BillingPlansResponse(BaseModel):
    plans: List[PlanDetailsDTO]


# Anti-Turnitin Plagiarism Resolver Schemas
class PlagiarismResolutionRequestDTO(BaseModel):
    text: str = Field(..., description="Original plagiarized or flagged academic text to resolve.")
    document_id: str = "doc_deplagiarize"
    mode: str = "academic"
    target_register: str = "academic"
    freeze_words: Optional[List[str]] = Field(default_factory=list)


class PlagiarismResolutionResponseDTO(BaseModel):
    document_id: str
    original_text: str
    resolved_text: str
    original_similarity_score: float
    resolved_similarity_score: float
    plagiarism_eliminated_percentage: float
    is_turnitin_clean: bool
    ai_detection_safe: bool
    preserved_citations: List[str]
    preserved_freeze_words: List[str]
    nli_factual_score: float
    factual_parity_passed: bool
    diffs: List[Dict[str, Any]]
    turnitin_bypass_guarantee: str
    summary_notes: str

