"""Document Ingestion Package."""

from .normalizer import normalize_text_inference
from .segmenter import segment_sentences_with_offsets, SentenceSpan
from .masking import extract_structural_masks, CharacterMask
from .grobid import GrobidClient, TEIZone, PDFBoundingBox
from .pipeline import DocumentIngestionPipeline, IngestedDocument

__all__ = [
    "normalize_text_inference",
    "segment_sentences_with_offsets",
    "SentenceSpan",
    "extract_structural_masks",
    "CharacterMask",
    "GrobidClient",
    "TEIZone",
    "PDFBoundingBox",
    "DocumentIngestionPipeline",
    "IngestedDocument",
]
