"""Sentence Segmentation with Offset Tracking and Academic Abbreviation Protection."""

from typing import List, Tuple
try:
    import regex as re
except ImportError:
    import re

ACADEMIC_ABBREVIATIONS = {
    "al.", "e.g.", "i.e.", "etc.", "vs.", "cf.", "fig.", "figs.", "tab.",
    "eq.", "eqs.", "ref.", "refs.", "dr.", "prof.", "mr.", "ms.", "mrs.",
    "dept.", "univ.", "vol.", "no.", "pp.", "ed.", "eds.", "approx.",
}


class SentenceSpan:
    def __init__(self, text: str, start: int, end: int, index: int):
        self.text = text
        self.start = start
        self.end = end
        self.index = index

    def to_dict(self):
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "index": self.index,
        }


def segment_sentences_with_offsets(text: str) -> List[SentenceSpan]:
    """Splits text into sentences preserving exact (start_char, end_char) offsets

    with academic abbreviation protection.
    """
    if not text:
        return []

    spans: List[SentenceSpan] = []
    # Pattern matching candidate boundaries: period, exclamation, question mark followed by whitespace or quote
    boundary_regex = re.compile(r"([.!?]+)(?:\s+|$)")

    current_start = 0
    text_len = len(text)

    for match in boundary_regex.finditer(text):
        punct = match.group(1)
        punct_end = match.end(1)
        segment_candidate = text[current_start:punct_end].strip()

        # Check if preceding token is an abbreviation (e.g. 'et al.')
        tokens = segment_candidate.lower().split()
        if tokens:
            last_word = tokens[-1]
            if last_word in ACADEMIC_ABBREVIATIONS:
                continue
            if len(tokens) >= 2 and f"{tokens[-2]} {tokens[-1]}" == "et al.":
                continue

        # Found valid sentence boundary
        end_idx = match.end()
        candidate_text = text[current_start:end_idx].strip()
        if candidate_text:
            spans.append(
                SentenceSpan(
                    text=candidate_text,
                    start=current_start,
                    end=end_idx,
                    index=len(spans),
                )
            )
        current_start = end_idx

    # Trailing sentence if any
    if current_start < text_len:
        trailing = text[current_start:].strip()
        if trailing:
            spans.append(
                SentenceSpan(
                    text=trailing,
                    start=current_start,
                    end=text_len,
                    index=len(spans),
                )
            )

    return spans
