"""Structural Exclusion Masking for Academic Documents."""

from typing import List, Dict, Any
from pydantic import BaseModel
try:
    import regex as re
except ImportError:
    import re


class CharacterMask(BaseModel):
    start: int
    end: int
    is_prose: bool = True
    is_quote: bool = False
    is_bibliography: bool = False
    is_table_or_code: bool = False
    is_template_header: bool = False


def extract_structural_masks(text: str) -> List[CharacterMask]:
    """Tags text spans with structural masks for downstream plagiarism / AI filtering."""
    masks: List[CharacterMask] = []

    # Detect bibliography / references section
    bib_match = re.search(r"(?i)\n(?:references|bibliography|works cited)\s*\n", text)
    bib_start = bib_match.start() if bib_match else len(text)

    # Detect quotations ("..." or “...”)
    quote_matches = list(re.finditer(r'(?:["“][^"”]{5,}["”])', text))
    quote_intervals = [(m.start(), m.end()) for m in quote_matches]

    # Detect code blocks or tabular rows (e.g. ```...``` or lines with repeated tabs/pipes)
    table_code_matches = list(re.finditer(r"(?:```[\s\S]*?```|\|[^\n]+\|)", text))
    table_intervals = [(m.start(), m.end()) for m in table_code_matches]

    # Detect template headers (e.g. "Assignment 1: ...", "Course Name:")
    header_matches = list(re.finditer(r"(?i)^(?:assignment|course|student id|instructor):[^\n]+", text, re.MULTILINE))
    header_intervals = [(m.start(), m.end()) for m in header_matches]

    pos = 0
    text_len = len(text)
    step = 500  # chunk granularity for character masks

    while pos < text_len:
        chunk_end = min(pos + step, text_len)
        is_bib = pos >= bib_start
        is_quote = any(s <= pos < e for s, e in quote_intervals)
        is_table = any(s <= pos < e for s, e in table_intervals)
        is_header = any(s <= pos < e for s, e in header_intervals)
        is_prose = not (is_bib or is_quote or is_table or is_header)

        masks.append(
            CharacterMask(
                start=pos,
                end=chunk_end,
                is_prose=is_prose,
                is_quote=is_quote,
                is_bibliography=is_bib,
                is_table_or_code=is_table,
                is_template_header=is_header,
            )
        )
        pos = chunk_end

    return masks
