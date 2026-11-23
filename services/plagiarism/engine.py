"""Hybrid Plagiarism & Similarity Engine.

Coordinates Robust Winnowing, Qdrant Hybrid Retrieval, Cross-Encoder Reranking,
Smith-Waterman Alignment, and Word-Level Deduplicated Scoring.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from services.model_runtime.interfaces import CustomEmbedder, CustomReranker
from .winnowing import (
    robust_winnowing,
    tokenize_words_with_offsets,
    tokenize_chars_with_offsets,
    WinnowingIndex,
)
from .smith_waterman import smith_waterman_align, AlignmentSpan
from .deduplication import (
    count_deduplicated_matched_words,
    calculate_similarity_score,
    get_similarity_band,
)
from .retrieval import HybridRetriever, SourceMatch


class PlagiarismMatchSpan(BaseModel):
    query_start: int
    query_end: int
    source_id: str
    source_title: str
    source_url: Optional[str] = None
    source_start: int
    source_end: int
    match_type: str  # verbatim | near_verbatim | paraphrased
    score: float
    pdf_boxes: List[Dict[str, Any]] = Field(default_factory=list)


class PlagiarismReport(BaseModel):
    document_id: str
    similarity_score: float
    band: str
    total_eligible_words: int
    deduplicated_matched_words: int
    matched_word_indices: List[int]
    sources: List[Dict[str, Any]]
    spans: List[PlagiarismMatchSpan]
    exclusion_filters: Dict[str, Any]


class PlagiarismEngine:
    """Turnitin-grade deterministic similarity and attribution engine."""

    def __init__(self, embedder: CustomEmbedder, reranker: CustomReranker):
        self.embedder = embedder
        self.reranker = reranker
        self.retriever = HybridRetriever(embedder)
        self.winnowing_index = WinnowingIndex()

    def index_reference_document(self, doc_id: str, text: str):
        tokens = tokenize_words_with_offsets(text)
        fps = robust_winnowing(tokens, k=5, w=8)
        self.winnowing_index.add_document(doc_id, fps)
        self.retriever.add_source(
            SourceMatch(
                source_id=doc_id,
                title=f"Indexed Document {doc_id}",
                source_type="publication",
                text=text,
            )
        )

    async def analyze(
        self,
        document_id: str,
        raw_text: str,
        normalized_text: str,
        sentences: List[Dict[str, Any]],
        exclude_quotes: bool = False,
        exclude_bibliography: bool = True,
        exclude_small_matches_words: int = 10,
        exclude_templates: bool = False,
    ) -> PlagiarismReport:
        query_words = tokenize_words_with_offsets(raw_text)
        total_eligible_words = len(query_words)

        all_candidate_spans: List[PlagiarismMatchSpan] = []
        sources_seen: Dict[str, Dict[str, Any]] = {}

        # 1. Evaluate sentence chunks against retrieval index
        for sent in sentences:
            s_text = sent["text"]
            if len(s_text.split()) < 4:
                continue

            candidates = await self.retriever.search(s_text, top_k=3)
            for cand in candidates:
                # 2. Cross-encoder rerank
                rerank_score = await self.reranker.rerank(s_text, cand.text)
                if rerank_score > 0.30:
                    # 3. Smith-Waterman local alignment
                    q_tokens = tokenize_words_with_offsets(s_text)
                    s_tokens = tokenize_words_with_offsets(cand.text)
                    alignments = smith_waterman_align(q_tokens, s_tokens, min_length=4)

                    for align in alignments:
                        # Translate sentence relative offsets to document global offsets
                        global_q_start = sent["start"] + align.query_start
                        global_q_end = sent["start"] + align.query_end

                        # Small match exclusion check
                        matched_words_len = len(raw_text[global_q_start:global_q_end].split())
                        if matched_words_len < exclude_small_matches_words:
                            continue

                        span = PlagiarismMatchSpan(
                            query_start=global_q_start,
                            query_end=global_q_end,
                            source_id=cand.source_id,
                            source_title=cand.title,
                            source_url=cand.url,
                            source_start=align.source_start,
                            source_end=align.source_end,
                            match_type=align.match_type,
                            score=align.score,
                            pdf_boxes=[],
                        )
                        all_candidate_spans.append(span)

                        if cand.source_id not in sources_seen:
                            sources_seen[cand.source_id] = {
                                "source_id": cand.source_id,
                                "title": cand.title,
                                "url": cand.url,
                                "source_type": cand.source_type,
                                "matched_words": 0,
                            }
                        sources_seen[cand.source_id]["matched_words"] += matched_words_len

        # 4. Word-level exact deduplication across overlapping sources
        span_dicts = [s.model_dump() for s in all_candidate_spans]
        dedup_count, matched_indices = count_deduplicated_matched_words(span_dicts, query_words)

        similarity_score = calculate_similarity_score(dedup_count, total_eligible_words)
        band = get_similarity_band(similarity_score)

        # Attribution priority sort: internet > publication > student_repository
        priority_map = {"internet": 0, "publication": 1, "student_repository": 2}
        sorted_sources = sorted(
            sources_seen.values(),
            key=lambda x: (priority_map.get(x["source_type"], 9), -x["matched_words"]),
        )

        return PlagiarismReport(
            document_id=document_id,
            similarity_score=similarity_score,
            band=band,
            total_eligible_words=total_eligible_words,
            deduplicated_matched_words=dedup_count,
            matched_word_indices=matched_indices,
            sources=sorted_sources,
            spans=all_candidate_spans,
            exclusion_filters={
                "exclude_quotes": exclude_quotes,
                "exclude_bibliography": exclude_bibliography,
                "exclude_small_matches_words": exclude_small_matches_words,
                "exclude_templates": exclude_templates,
            },
        )
