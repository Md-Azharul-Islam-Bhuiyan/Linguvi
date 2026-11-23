"""Plagiarism & Similarity Package."""

from .winnowing import (
    robust_winnowing,
    tokenize_words_with_offsets,
    tokenize_chars_with_offsets,
    WinnowingIndex,
    Fingerprint,
)
from .smith_waterman import smith_waterman_align, AlignmentSpan
from .deduplication import (
    count_deduplicated_matched_words,
    calculate_similarity_score,
    get_similarity_band,
    merge_word_intervals,
)
from .retrieval import HybridRetriever, SourceMatch, reciprocal_rank_fusion
from .engine import PlagiarismEngine, PlagiarismReport, PlagiarismMatchSpan
from .resolver import PlagiarismResolver, PlagiarismResolutionReport

__all__ = [
    "robust_winnowing",
    "tokenize_words_with_offsets",
    "tokenize_chars_with_offsets",
    "WinnowingIndex",
    "Fingerprint",
    "smith_waterman_align",
    "AlignmentSpan",
    "count_deduplicated_matched_words",
    "calculate_similarity_score",
    "get_similarity_band",
    "merge_word_intervals",
    "HybridRetriever",
    "SourceMatch",
    "reciprocal_rank_fusion",
    "PlagiarismEngine",
    "PlagiarismReport",
    "PlagiarismMatchSpan",
    "PlagiarismResolver",
    "PlagiarismResolutionReport",
]
