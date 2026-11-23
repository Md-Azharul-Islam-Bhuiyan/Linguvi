"""Deterministic Robust Winnowing Fingerprinting Algorithm.

Implements word 5-grams (k=5, t=12, w=8) and character 25-grams (k=25, t=75, w=51)
with rightmost-minimum tiebreaking for Turnitin-style verbatim & near-verbatim matching.
"""

from typing import List, Tuple, Dict, Set
import hashlib
try:
    import regex as re
except ImportError:
    import re


class Fingerprint:
    def __init__(self, hash_value: int, pos: int, length: int):
        self.hash_value = hash_value
        self.pos = pos
        self.length = length

    def __repr__(self):
        return f"FP(h={self.hash_value}, pos={self.pos}, len={self.length})"


def hash_kgram(kgram: str) -> int:
    """Computes 64-bit integer hash for k-gram string."""
    return int(hashlib.md5(kgram.encode("utf-8")).hexdigest()[:16], 16)


def robust_winnowing(
    tokens: List[Tuple[str, int, int]],
    k: int = 5,
    w: int = 8,
) -> List[Fingerprint]:
    """Computes Robust Winnowing fingerprints over token list with offsets.

    tokens: list of (token_str, start_char, end_char)
    k: k-gram length
    w: window size (w = t - k + 1)
    """
    if len(tokens) < k:
        return []

    # 1. Generate k-gram hashes and positions
    kgrams: List[Tuple[int, int, int]] = []  # (hash, start_char, end_char)
    for i in range(len(tokens) - k + 1):
        kgram_tokens = tokens[i : i + k]
        kgram_str = " ".join(t[0] for t in kgram_tokens)
        h = hash_kgram(kgram_str)
        start_char = kgram_tokens[0][1]
        end_char = kgram_tokens[-1][2]
        kgrams.append((h, start_char, end_char))

    if len(kgrams) < w:
        # Fewer k-grams than window: pick minimum k-gram
        min_kg = min(kgrams, key=lambda x: x[0])
        return [Fingerprint(min_kg[0], min_kg[1], min_kg[2] - min_kg[1])]

    # 2. Slide window of size w, selecting minimum with rightmost tie-breaking
    fingerprints: List[Fingerprint] = []
    last_selected_idx = -1

    for i in range(len(kgrams) - w + 1):
        window = kgrams[i : i + w]
        # Find minimum hash with rightmost tie-breaking (prefer higher index if hash equal)
        min_idx_in_window = 0
        min_hash = window[0][0]

        for j in range(1, len(window)):
            if window[j][0] <= min_hash:  # <= gives rightmost preference
                min_hash = window[j][0]
                min_idx_in_window = j

        selected_global_idx = i + min_idx_in_window
        if selected_global_idx != last_selected_idx:
            sel = kgrams[selected_global_idx]
            fingerprints.append(Fingerprint(sel[0], sel[1], sel[2] - sel[1]))
            last_selected_idx = selected_global_idx

    return fingerprints


def tokenize_words_with_offsets(text: str) -> List[Tuple[str, int, int]]:
    """Tokenizes text into words preserving character start/end offsets."""
    tokens = []
    for m in re.finditer(r"\b[\w'-]+\b", text):
        tokens.append((m.group(0).lower(), m.start(), m.end()))
    return tokens


def tokenize_chars_with_offsets(text: str) -> List[Tuple[str, int, int]]:
    """Tokenizes normalized text into characters with offsets."""
    return [(text[i], i, i + 1) for i in range(len(text))]


class WinnowingIndex:
    """Inverted index of Winnowing fingerprints for fast local matching and cohort checks."""

    def __init__(self):
        # hash_value -> list of (doc_id, pos, length)
        self.index: Dict[int, List[Tuple[str, int, int]]] = {}

    def add_document(self, doc_id: str, fingerprints: List[Fingerprint]):
        for fp in fingerprints:
            if fp.hash_value not in self.index:
                self.index[fp.hash_value] = []
            self.index[fp.hash_value].append((doc_id, fp.pos, fp.length))

    def query(self, fingerprints: List[Fingerprint]) -> Dict[str, List[Tuple[int, int]]]:
        """Returns matches per document: doc_id -> list of (query_pos, length)."""
        matches_by_doc: Dict[str, List[Tuple[int, int]]] = {}
        for fp in fingerprints:
            if fp.hash_value in self.index:
                for doc_id, src_pos, length in self.index[fp.hash_value]:
                    if doc_id not in matches_by_doc:
                        matches_by_doc[doc_id] = []
                    matches_by_doc[doc_id].append((fp.pos, fp.length))
        return matches_by_doc
