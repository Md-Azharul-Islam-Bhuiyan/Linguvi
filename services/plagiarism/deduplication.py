"""Word-Level Deduplication and 5-Band Plagiarism Score Calculation."""

from typing import List, Tuple, Dict, Any


def merge_word_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merges overlapping or contiguous [start_word, end_word] intervals."""
    if not intervals:
        return []
    sorted_intervals = sorted(intervals, key=lambda x: x[0])
    merged = [sorted_intervals[0]]

    for current in sorted_intervals[1:]:
        prev_start, prev_end = merged[-1]
        if current[0] <= prev_end:  # overlap or contiguous
            merged[-1] = (prev_start, max(prev_end, current[1]))
        else:
            merged.append(current)

    return merged


def count_deduplicated_matched_words(
    spans: List[Dict[str, Any]],
    query_words_with_offsets: List[Tuple[str, int, int]],
) -> Tuple[int, List[int]]:
    """Calculates deduplicated matched word count. Every word counts strictly once.

    Returns:
    (deduplicated_word_count, list_of_matched_word_indices)
    """
    matched_word_indices = set()

    for span in spans:
        q_start = span["query_start"]
        q_end = span["query_end"]

        for w_idx, (w, w_start, w_end) in enumerate(query_words_with_offsets):
            # Check if word falls inside the matching character span
            if not (w_end <= q_start or w_start >= q_end):
                matched_word_indices.add(w_idx)

    return len(matched_word_indices), sorted(list(matched_word_indices))


def calculate_similarity_score(
    deduplicated_matched_words: int,
    total_eligible_words: int,
) -> float:
    """similarity_score = (deduplicated_matched_words / total_eligible_words) * 100"""
    if total_eligible_words <= 0:
        return 0.0
    score = (deduplicated_matched_words / total_eligible_words) * 100.0
    return round(min(100.0, max(0.0, score)), 2)


def get_similarity_band(score: float) -> str:
    """Turnitin-style 5-band classification:

    0%: Blue / None
    1-24%: Green
    25-49%: Yellow
    50-74%: Orange
    75-100%: Red
    """
    if score == 0.0:
        return "0%"
    elif score < 25.0:
        return "1-24%"
    elif score < 50.0:
        return "25-49%"
    elif score < 75.0:
        return "50-74%"
    else:
        return "75-100%"
