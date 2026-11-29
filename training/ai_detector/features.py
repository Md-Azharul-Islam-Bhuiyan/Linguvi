"""Shared Feature Extractor for Custom AI Detector Training & Local CPU Inference.

Extracts bounded neural predictability signals (from DistilGPT-2 INT8 ONNX when
present) together with adversarial-normalized stylometric, lexical, syntactic,
and burstiness cues used across training and student-safe inference.
"""

from __future__ import annotations

import math
import re
from typing import Dict, List, Optional
import numpy as np

from services.ai_detector.forensic import (
    CONTRACTION_RE,
    FORMAL_UNCONTRACTED_RE,
    GPT_TAIL_PARTICIPLES,
    HUMANIZER_CADENCE_ANCHORS_RE,
    HUMAN_NARRATIVE_MARKERS_RE,
    LLM_BUZZWORDS,
    LLM_DISCOURSE_STARTERS,
    LLM_SYNTACTIC_TEMPLATES,
    NON_PARTICIPLE_ING,
    PARTICIPIAL_TAIL_RE,
    RLHF_SCAFFOLDING_WORDS,
    TRIAD_RE,
    _compute_token_entropy,
    _segment_sentences_robust,
)
from services.ingestion.normalizer import normalize_text_inference

FEATURE_NAMES: List[str] = [
    "log_ppl",
    "nll_std",
    "top10_frac",
    "top100_frac",
    "rare_gt1k_frac",
    "cliche_density",
    "template_density",
    "connector_ratio",
    "participial_ratio",
    "triad_density",
    "rlhf_density",
    "contraction_human_signal",
    "human_narrative_signal",
    "burstiness_cv",
    "entropy",
    "impersonal_uniform_flag",
]


def extract_detector_features(
    text: str,
    onnx_stats: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Returns a fixed-length float32 feature vector [16] for the classifier head."""
    norm = normalize_text_inference(text or "")
    words = norm.split()
    if not words:
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

    segs = _segment_sentences_robust(norm)
    n_sents = max(1, len(segs))
    n_words = max(1, len(words))

    cliches = 0
    templates = 0
    connectors = 0
    part_tails = 0
    triads = 0
    rlhf_hits = 0
    contractions = 0
    human_markers = 0
    humanizer_anchors = 0
    sent_lengths: List[int] = []

    for seg in segs:
        s_txt = seg.get("text", "").strip()
        if not s_txt:
            continue
        clean_line = re.sub(r"^(?:[-*•]+|\d+[.)]|#+)\s+", "", s_txt).strip()
        s_words = clean_line.split()
        if not s_words:
            continue
        sent_lengths.append(len(s_words))

        if LLM_DISCOURSE_STARTERS.match(clean_line):
            connectors += 1
        for pat, _, _ in LLM_BUZZWORDS:
            if re.search(pat, clean_line, re.IGNORECASE):
                cliches += 1
        for pat, _, _ in LLM_SYNTACTIC_TEMPLATES:
            if re.search(pat, clean_line, re.IGNORECASE):
                templates += 1

        stripped = re.sub(r"[.!?]+$", "", clean_line).strip()
        part_m = PARTICIPIAL_TAIL_RE.search(stripped)
        if part_m and len(stripped[:part_m.start()].split()) >= 6:
            pw = part_m.group(1).lower()
            if pw not in NON_PARTICIPLE_ING:
                part_tails += 1 if pw in GPT_TAIL_PARTICIPLES else 0

        if TRIAD_RE.search(clean_line):
            triads += 1

        clean_toks = [re.sub(r"[^\w-]", "", w.lower()) for w in s_words]
        rlhf_hits += sum(1 for tok in clean_toks if tok in RLHF_SCAFFOLDING_WORDS)

        c_hits = len(CONTRACTION_RE.findall(clean_line))
        contractions += c_hits
        human_markers += len(HUMAN_NARRATIVE_MARKERS_RE.findall(clean_line))
        humanizer_anchors += len(HUMANIZER_CADENCE_ANCHORS_RE.findall(clean_line))

    mean_len = sum(sent_lengths) / max(1, len(sent_lengths))
    var = sum((l - mean_len) ** 2 for l in sent_lengths) / max(1, len(sent_lengths))
    burstiness_cv = math.sqrt(var) / (mean_len or 1.0)
    entropy, _ = _compute_token_entropy(words)

    has_first_person = bool(re.search(r"\b(?:I|I'm|I've|I'd|my|me|we|we're|our)\b", norm))
    has_digits = bool(re.search(r"\d", norm))
    total_llm_hits = cliches + templates + connectors + part_tails + triads

    impersonal_uniform = 1.0 if (
        len(sent_lengths) >= 3
        and burstiness_cv <= 0.16
        and contractions == 0
        and human_markers == 0
        and not has_first_person
        and not has_digits
    ) else 0.0

    # Neural ONNX stats (neutral defaults if ONNX unavailable on a short <8 tok string)
    if onnx_stats:
        log_ppl = min(8.0, math.log(max(1.1, onnx_stats["ppl"]))) / 8.0
        nll_std = min(6.0, onnx_stats["nll_std"]) / 6.0
        top10 = onnx_stats["top10_frac"]
        top100 = onnx_stats["top100_frac"]
        rare = onnx_stats["rare_gt1k_frac"]
    else:
        log_ppl = 0.55
        nll_std = 0.50
        top10 = 0.45
        top100 = 0.72
        rare = 0.08

    # Contraction human credit only if not rhetorical contrastive LLM copy
    contr_signal = min(1.0, contractions / 3.0) if total_llm_hits == 0 else 0.0
    human_signal = min(1.0, (human_markers + (1 if has_first_person else 0) + humanizer_anchors) / 3.0)

    return np.asarray(
        [
            log_ppl,
            nll_std,
            top10,
            top100,
            rare,
            min(1.0, cliches / max(1.0, n_sents)),
            min(1.0, templates / max(1.0, n_sents)),
            min(1.0, connectors / max(1.0, n_sents)),
            min(1.0, part_tails / max(1.0, n_sents)),
            min(1.0, triads / max(1.0, n_sents)),
            min(1.0, rlhf_hits / (n_words * 0.15)),
            contr_signal,
            human_signal,
            min(1.0, burstiness_cv),
            min(1.0, entropy / 7.0),
            impersonal_uniform,
        ],
        dtype=np.float32,
    )
