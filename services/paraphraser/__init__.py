"""Paraphraser Package."""

from .engine import ParaphraserEngine, ParaphraseResponse
from .diff import compute_word_diffs
from .prompts import PARAPHRASER_SYSTEM_PROMPT

__all__ = [
    "ParaphraserEngine",
    "ParaphraseResponse",
    "compute_word_diffs",
    "PARAPHRASER_SYSTEM_PROMPT",
]
