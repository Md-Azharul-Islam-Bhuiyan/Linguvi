"""Test Suite for Plagiarism & Similarity Engine (Gate 2)."""

import pytest
from services.plagiarism.winnowing import (
    robust_winnowing,
    tokenize_words_with_offsets,
    WinnowingIndex,
)
from services.plagiarism.smith_waterman import smith_waterman_align
from services.plagiarism.deduplication import (
    count_deduplicated_matched_words,
    calculate_similarity_score,
    get_similarity_band,
)
from services.plagiarism.engine import PlagiarismEngine
from services.model_runtime.mock_backend import MockEmbedder, MockReranker


def test_robust_winnowing_fingerprinting():
    text = "The quick brown fox jumps over the lazy dog in the sunny meadow."
    tokens = tokenize_words_with_offsets(text)
    # k=5, w=8
    fps = robust_winnowing(tokens, k=5, w=8)
    assert len(fps) > 0
    for fp in fps:
        assert isinstance(fp.hash_value, int)
        assert fp.pos >= 0
        assert fp.length > 0

    # Inverted index query
    index = WinnowingIndex()
    index.add_document("doc1", fps)
    matches = index.query(fps)
    assert "doc1" in matches
    assert len(matches["doc1"]) == len(fps)


def test_smith_waterman_local_alignment():
    query = "Conformal prediction provides finite sample validity."
    source = "The method of Conformal prediction provides finite sample validity under exchangeability."

    q_toks = tokenize_words_with_offsets(query)
    s_toks = tokenize_words_with_offsets(source)

    alignments = smith_waterman_align(q_toks, s_toks, min_length=3)
    assert len(alignments) >= 1
    best = alignments[0]
    assert best.score > 0
    assert best.match_type in ["verbatim", "near_verbatim"]


def test_deterministic_word_deduplication():
    # 3 overlapping source spans
    spans = [
        {"query_start": 0, "query_end": 20},
        {"query_start": 10, "query_end": 30},
        {"query_start": 5, "query_end": 15},
    ]
    query_text = "word1 word2 word3 word4 word5 word6 word7 word8"
    query_words = tokenize_words_with_offsets(query_text)

    count, indices = count_deduplicated_matched_words(spans, query_words)
    # Ensure every word counted strictly ONCE
    assert len(indices) == len(set(indices))
    assert count == len(indices)

    score = calculate_similarity_score(count, len(query_words))
    band = get_similarity_band(score)
    assert band in ["0%", "1-24%", "25-49%", "50-74%", "75-100%"]


@pytest.mark.asyncio
async def test_plagiarism_engine_full_scan():
    embedder = MockEmbedder()
    reranker = MockReranker()
    engine = PlagiarismEngine(embedder, reranker)

    # Reference doc in corpus
    engine.index_reference_document(
        "ref_1",
        "Conformal prediction provides distribution-free finite-sample guarantees for predictive inference.",
    )

    query = "Conformal prediction provides distribution-free finite-sample guarantees for predictive inference."
    report = await engine.analyze(
        document_id="query_1",
        raw_text=query,
        normalized_text=query,
        sentences=[{"text": query, "start": 0, "end": len(query), "index": 0}],
        exclude_small_matches_words=5,
    )

    assert report.similarity_score > 50.0
    assert report.total_eligible_words > 0
    assert report.deduplicated_matched_words > 0
