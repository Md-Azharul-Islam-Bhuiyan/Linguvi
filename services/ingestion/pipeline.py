"""Unified Document Ingestion Pipeline."""

import os
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field

from .normalizer import normalize_text_inference
from .segmenter import segment_sentences_with_offsets, SentenceSpan
from .masking import extract_structural_masks, CharacterMask
from .grobid import GrobidClient, TEIZone, PDFBoundingBox


class IngestedDocument(BaseModel):
    document_id: str
    file_name: str
    file_type: str
    raw_text: str
    normalized_text: str
    word_count: int
    sentences: List[Dict[str, Any]]
    structural_masks: List[Dict[str, Any]]
    tei_zones: List[Dict[str, Any]] = Field(default_factory=list)
    tiptap_doc: Dict[str, Any]


class DocumentIngestionPipeline:
    def __init__(self):
        grobid_host = os.getenv("GROBID_HOST", "localhost")
        grobid_port = int(os.getenv("GROBID_PORT", "8070"))
        self.grobid_client = GrobidClient(host=grobid_host, port=grobid_port)

    async def ingest(
        self,
        document_id: str,
        file_name: str,
        content: bytes,
        mime_type: str = "text/plain",
    ) -> IngestedDocument:
        raw_text = ""
        tei_zones: List[TEIZone] = []

        if "pdf" in mime_type.lower() or file_name.endswith(".pdf"):
            tei_zones = await self.grobid_client.parse_pdf(content)
            raw_text = "\n\n".join(z.text for z in tei_zones if z.text)
            if not raw_text:
                raw_text = content.decode("utf-8", errors="ignore")
        elif "docx" in mime_type.lower() or file_name.endswith(".docx"):
            # docx text extraction fallback
            raw_text = content.decode("utf-8", errors="ignore")
        else:
            raw_text = content.decode("utf-8", errors="ignore")

        # Deterministic inference-time normalization
        normalized_text = normalize_text_inference(raw_text)

        # Sentence segmentation with offset tracking
        sentence_spans = segment_sentences_with_offsets(raw_text)

        # Structural masks
        masks = extract_structural_masks(raw_text)

        # Build initial Tiptap document JSON node tree
        paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
        if not paragraphs:
            paragraphs = [raw_text] if raw_text else [""]

        tiptap_content = []
        for p in paragraphs:
            tiptap_content.append(
                {
                    "type": "paragraph",
                    "content": [{"type": "text", "text": p}] if p else [],
                }
            )

        tiptap_doc = {"type": "document", "content": tiptap_content}

        return IngestedDocument(
            document_id=document_id,
            file_name=file_name,
            file_type=mime_type,
            raw_text=raw_text,
            normalized_text=normalized_text,
            word_count=len(normalized_text.split()),
            sentences=[s.to_dict() for s in sentence_spans],
            structural_masks=[m.model_dump() for m in masks],
            tei_zones=[z.model_dump() for z in tei_zones],
            tiptap_doc=tiptap_doc,
        )
