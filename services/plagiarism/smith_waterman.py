"""Token-Level Smith-Waterman Local Sequence Alignment."""

from typing import List, Tuple, Dict, Any


class AlignmentSpan:
    def __init__(
        self,
        query_start: int,
        query_end: int,
        source_start: int,
        source_end: int,
        match_type: str,  # verbatim | near_verbatim | paraphrased
        score: float,
    ):
        self.query_start = query_start
        self.query_end = query_end
        self.source_start = source_start
        self.source_end = source_end
        self.match_type = match_type
        self.score = score

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_start": self.query_start,
            "query_end": self.query_end,
            "source_start": self.source_start,
            "source_end": self.source_end,
            "match_type": self.match_type,
            "score": self.score,
        }


def smith_waterman_align(
    query_tokens: List[Tuple[str, int, int]],
    source_tokens: List[Tuple[str, int, int]],
    match_score: int = 3,
    mismatch_penalty: int = -2,
    gap_penalty: int = -2,
    min_length: int = 4,
) -> List[AlignmentSpan]:
    """Performs token-level Smith-Waterman local alignment to discover optimal matching spans."""
    m = len(query_tokens)
    n = len(source_tokens)
    if m == 0 or n == 0:
        return []

    # Initialize scoring matrix
    H = [[0] * (n + 1) for _ in range(m + 1)]
    max_score = 0
    max_pos = (0, 0)

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            q_token = query_tokens[i - 1][0]
            s_token = source_tokens[j - 1][0]
            sim = match_score if q_token == s_token else mismatch_penalty

            diag = H[i - 1][j - 1] + sim
            up = H[i - 1][j] + gap_penalty
            left = H[i][j - 1] + gap_penalty

            score = max(0, diag, up, left)
            H[i][j] = score

            if score > max_score:
                max_score = score
                max_pos = (i, j)

    if max_score <= match_score * min_length:
        return []

    # Traceback from highest scoring cell
    curr_i, curr_j = max_pos
    matched_q_indices = []
    matched_s_indices = []

    while curr_i > 0 and curr_j > 0 and H[curr_i][curr_j] > 0:
        score = H[curr_i][curr_j]
        diag = H[curr_i - 1][curr_j - 1]
        up = H[curr_i - 1][curr_j]
        left = H[curr_i][curr_j - 1]

        q_token = query_tokens[curr_i - 1][0]
        s_token = source_tokens[curr_j - 1][0]
        sim = match_score if q_token == s_token else mismatch_penalty

        if score == diag + sim:
            matched_q_indices.append(curr_i - 1)
            matched_s_indices.append(curr_j - 1)
            curr_i -= 1
            curr_j -= 1
        elif score == up + gap_penalty:
            curr_i -= 1
        elif score == left + gap_penalty:
            curr_j -= 1
        else:
            break

    if not matched_q_indices:
        return []

    q_start_idx = min(matched_q_indices)
    q_end_idx = max(matched_q_indices)
    s_start_idx = min(matched_s_indices)
    s_end_idx = max(matched_s_indices)

    q_start_char = query_tokens[q_start_idx][1]
    q_end_char = query_tokens[q_end_idx][2]
    s_start_char = source_tokens[s_start_idx][1]
    s_end_char = source_tokens[s_end_idx][2]

    # Calculate match ratio
    matched_count = len(matched_q_indices)
    total_span_q = q_end_idx - q_start_idx + 1
    match_ratio = matched_count / (total_span_q or 1)

    if match_ratio >= 0.95:
        match_type = "verbatim"
    elif match_ratio >= 0.70:
        match_type = "near_verbatim"
    else:
        match_type = "paraphrased"

    return [
        AlignmentSpan(
            query_start=q_start_char,
            query_end=q_end_char,
            source_start=s_start_char,
            source_end=s_end_char,
            match_type=match_type,
            score=round(float(max_score), 2),
        )
    ]
