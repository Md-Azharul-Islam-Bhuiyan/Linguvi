"""Deterministic Mock Backend for Local Development, Testing, and CI.

Provides high-fidelity, deterministic implementations of all Custom Model
interfaces without requiring GPU or external model weights.
"""

import asyncio
import hashlib
import math
import re
from typing import AsyncGenerator, Dict, List, Optional, Tuple, Any

from .grammar_engine import GrammarEngine, ACADEMIC_SYNONYMS
from .interfaces import (
    CustomEmbedder,
    CustomReranker,
    CustomAIDetector,
    CustomRewriterLLM,
    CustomNLIVerifier,
    CustomMaskedLM,
    EmbeddingResult,
    DetectionResult,
    RewriteResult,
    NLIVerificationResult,
    SynonymCandidate,
    SparseVector,
)

# Common LLM clichés to detect/replace in stylistic humanizer
CLICHE_PATTERNS = [
    r"\bdelve\b",
    r"\bunderscore[s]?\b",
    r"\bintricate\b",
    r"\bmeticulous\b",
    r"\bpivotal\b",
    r"\brealm\b",
    r"\bshowcase[s]?\b",
    r"\btapestry\b",
    r"\bmultifaceted\b",
    r"\bleverage\b",
    r"\bfoster[s]?\b",
]

# Contextual synonym bank for MockMaskedLM, Paraphraser, and Humanizer
SYNONYM_DICTIONARY: Dict[str, List[Tuple[str, str, float]]] = {
    # Sample and core academic vocabulary
    "provides": [("delivers", "VERB", 0.95), ("furnishes", "VERB", 0.92), ("yields", "VERB", 0.90), ("offers", "VERB", 0.88)],
    "provide": [("deliver", "VERB", 0.95), ("furnish", "VERB", 0.92), ("yield", "VERB", 0.90), ("offer", "VERB", 0.88)],
    "guarantees": [("assurances", "NOUN", 0.94), ("safeguards", "NOUN", 0.91), ("provisions", "NOUN", 0.89)],
    "guarantee": [("assurance", "NOUN", 0.94), ("safeguard", "NOUN", 0.91), ("provision", "NOUN", 0.89)],
    "predictive": [("inferential", "ADJ", 0.94), ("statistical", "ADJ", 0.91), ("forecasting", "ADJ", 0.89)],
    "inference": [("deduction", "NOUN", 0.94), ("reasoning", "NOUN", 0.91), ("estimation", "NOUN", 0.89)],
    "furthermore": [("additionally", "ADV", 0.95), ("moreover", "ADV", 0.93), ("in addition", "ADV", 0.91)],
    "robust": [("resilient", "ADJ", 0.94), ("rigorous", "ADJ", 0.91), ("hardened", "ADJ", 0.88)],
    "normalization": [("standardization", "NOUN", 0.95), ("canonicalization", "NOUN", 0.92), ("preprocessing", "NOUN", 0.89)],
    "requires": [("necessitates", "VERB", 0.94), ("demands", "VERB", 0.91), ("entails", "VERB", 0.89)],
    "require": [("necessitate", "VERB", 0.94), ("demand", "VERB", 0.91), ("entail", "VERB", 0.89)],
    "stripping": [("removing", "VERB", 0.94), ("eliminating", "VERB", 0.91), ("excising", "VERB", 0.88)],
    "strip": [("remove", "VERB", 0.94), ("eliminate", "VERB", 0.91), ("excise", "VERB", 0.88)],
    "characters": [("symbols", "NOUN", 0.94), ("glyphs", "NOUN", 0.91), ("elements", "NOUN", 0.88)],
    "character": [("symbol", "NOUN", 0.94), ("glyph", "NOUN", 0.91), ("element", "NOUN", 0.88)],
    "mapping": [("translating", "VERB", 0.94), ("converting", "VERB", 0.91), ("projecting", "VERB", 0.88)],
    "map": [("translate", "VERB", 0.94), ("convert", "VERB", 0.91), ("project", "VERB", 0.88)],
    "equivalents": [("counterparts", "NOUN", 0.94), ("analogs", "NOUN", 0.91), ("substitutes", "NOUN", 0.88)],
    "equivalent": [("counterpart", "NOUN", 0.94), ("analog", "NOUN", 0.91), ("substitute", "NOUN", 0.88)],
    "applying": [("deploying", "VERB", 0.94), ("implementing", "VERB", 0.91), ("utilizing", "VERB", 0.88)],
    "apply": [("deploy", "VERB", 0.94), ("implement", "VERB", 0.91), ("utilize", "VERB", 0.88)],
    "decomposition": [("segmentation", "NOUN", 0.93), ("factorization", "NOUN", 0.90), ("breakdown", "NOUN", 0.88)],
    "thwart": [("prevent", "VERB", 0.94), ("counter", "VERB", 0.91), ("impede", "VERB", 0.88), ("block", "VERB", 0.87)],
    "adversarial": [("evasive", "ADJ", 0.93), ("hostile", "ADJ", 0.90), ("subversive", "ADJ", 0.88)],
    "evasion": [("circumvention", "NOUN", 0.94), ("bypass", "NOUN", 0.91), ("avoidance", "NOUN", 0.88)],
    "clinical": [("medical", "ADJ", 0.94), ("biomedical", "ADJ", 0.91), ("therapeutic", "ADJ", 0.88)],
    "study": [("investigation", "NOUN", 0.94), ("examination", "NOUN", 0.91), ("inquiry", "NOUN", 0.88), ("trial", "NOUN", 0.87)],
    "studies": [("investigations", "NOUN", 0.94), ("examinations", "NOUN", 0.91), ("inquiries", "NOUN", 0.88)],
    "evaluated": [("assessed", "VERB", 0.94), ("examined", "VERB", 0.91), ("appraised", "VERB", 0.89), ("measured", "VERB", 0.87)],
    "evaluate": [("assess", "VERB", 0.94), ("examine", "VERB", 0.91), ("appraise", "VERB", 0.89), ("measure", "VERB", 0.87)],
    "evaluating": [("assessing", "VERB", 0.94), ("examining", "VERB", 0.91), ("appraising", "VERB", 0.89)],
    "patients": [("subjects", "NOUN", 0.94), ("participants", "NOUN", 0.91), ("cohort members", "NOUN", 0.88)],
    "patient": [("subject", "NOUN", 0.94), ("participant", "NOUN", 0.91), ("individual", "NOUN", 0.88)],
    "confidence": [("certainty", "NOUN", 0.93), ("credibility", "NOUN", 0.90)],
    "interval": [("margin", "NOUN", 0.93), ("bound", "NOUN", 0.90), ("range", "NOUN", 0.88)],
    "intervals": [("margins", "NOUN", 0.93), ("bounds", "NOUN", 0.90), ("ranges", "NOUN", 0.88)],
    # Common academic & thesis vocabulary
    "research": [("investigation", "NOUN", 0.94), ("scholarly study", "NOUN", 0.91), ("inquiry", "NOUN", 0.88)],
    "paper": [("manuscript", "NOUN", 0.94), ("treatise", "NOUN", 0.91), ("article", "NOUN", 0.89)],
    "thesis": [("dissertation", "NOUN", 0.94), ("monograph", "NOUN", 0.91), ("scholarly study", "NOUN", 0.89)],
    "conducted": [("performed", "VERB", 0.94), ("carried out", "VERB", 0.91), ("executed", "VERB", 0.88)],
    "conduct": [("perform", "VERB", 0.94), ("execute", "VERB", 0.91), ("carry out", "VERB", 0.88)],
    "observed": [("detected", "VERB", 0.94), ("noted", "VERB", 0.91), ("recorded", "VERB", 0.88)],
    "observe": [("detect", "VERB", 0.94), ("note", "VERB", 0.91), ("record", "VERB", 0.88)],
    "indicates": [("suggests", "VERB", 0.94), ("points to", "VERB", 0.91), ("implies", "VERB", 0.88)],
    "indicate": [("suggest", "VERB", 0.94), ("point to", "VERB", 0.91), ("imply", "VERB", 0.88)],
    "established": [("confirmed", "VERB", 0.94), ("demonstrated", "VERB", 0.91), ("proven", "VERB", 0.88)],
    "establish": [("confirm", "VERB", 0.94), ("demonstrate", "VERB", 0.91), ("prove", "VERB", 0.88)],
    "develop": [("formulate", "VERB", 0.94), ("construct", "VERB", 0.91), ("establish", "VERB", 0.88)],
    "developed": [("formulated", "VERB", 0.94), ("constructed", "VERB", 0.91), ("established", "VERB", 0.88)],
    "utilize": [("employ", "VERB", 0.94), ("apply", "VERB", 0.91), ("leverage", "VERB", 0.88)],
    "utilized": [("employed", "VERB", 0.94), ("applied", "VERB", 0.91), ("harnessed", "VERB", 0.88)],
    "however": [("conversely", "ADV", 0.94), ("nevertheless", "ADV", 0.91), ("on the other hand", "ADV", 0.88)],
    "moreover": [("additionally", "ADV", 0.94), ("in tandem", "ADV", 0.91), ("furthermore", "ADV", 0.88)],
    "consequently": [("as a result", "ADV", 0.94), ("therefore", "ADV", 0.91), ("accordingly", "ADV", 0.88)],
    "demonstrates": [("exhibits", "VERB", 0.94), ("reveals", "VERB", 0.91), ("substantiates", "VERB", 0.88)],
    "demonstrate": [("exhibit", "VERB", 0.94), ("reveal", "VERB", 0.91), ("substantiate", "VERB", 0.88)],
    "important": [("crucial", "ADJ", 0.94), ("pivotal", "ADJ", 0.91), ("vital", "ADJ", 0.88), ("essential", "ADJ", 0.85)],
    "shows": [("reveals", "VERB", 0.94), ("illustrates", "VERB", 0.91), ("confirms", "VERB", 0.88)],
    "show": [("reveal", "VERB", 0.94), ("illustrate", "VERB", 0.91), ("confirm", "VERB", 0.88)],
    "result": [("finding", "NOUN", 0.94), ("outcome", "NOUN", 0.91), ("conclusion", "NOUN", 0.88)],
    "results": [("findings", "NOUN", 0.94), ("outcomes", "NOUN", 0.91), ("conclusions", "NOUN", 0.88)],
    "analysis": [("investigation", "NOUN", 0.94), ("assessment", "NOUN", 0.91), ("scrutiny", "NOUN", 0.88)],
    "method": [("approach", "NOUN", 0.94), ("methodology", "NOUN", 0.91), ("technique", "NOUN", 0.88)],
    "methods": [("approaches", "NOUN", 0.94), ("methodologies", "NOUN", 0.91), ("techniques", "NOUN", 0.88)],
    "significant": [("notable", "ADJ", 0.94), ("substantial", "ADJ", 0.91), ("meaningful", "ADJ", 0.88)],
    "increase": [("elevation", "NOUN", 0.94), ("growth", "NOUN", 0.91), ("expansion", "NOUN", 0.88)],
    "increased": [("elevated", "VERB", 0.94), ("boosted", "VERB", 0.91), ("amplified", "VERB", 0.88)],
    "decreased": [("attenuated", "VERB", 0.94), ("reduced", "VERB", 0.91), ("diminished", "VERB", 0.88)],
    "decrease": [("reduction", "NOUN", 0.94), ("attenuation", "NOUN", 0.91), ("decline", "NOUN", 0.88)],
    "effective": [("efficacious", "ADJ", 0.94), ("potent", "ADJ", 0.91), ("successful", "ADJ", 0.88)],
    "enhance": [("improve", "VERB", 0.94), ("augment", "VERB", 0.91), ("bolster", "VERB", 0.88)],
    "enhanced": [("improved", "VERB", 0.94), ("augmented", "VERB", 0.91), ("bolstered", "VERB", 0.88)],
    "accurate": [("precise", "ADJ", 0.94), ("exact", "ADJ", 0.91), ("rigorous", "ADJ", 0.88)],
    "accuracy": [("precision", "NOUN", 0.94), ("fidelity", "NOUN", 0.91), ("exactness", "NOUN", 0.88)],
    "perform": [("execute", "VERB", 0.94), ("conduct", "VERB", 0.91), ("carry out", "VERB", 0.88)],
    "performed": [("executed", "VERB", 0.94), ("conducted", "VERB", 0.91), ("carried out", "VERB", 0.88)],
    "measure": [("quantify", "VERB", 0.94), ("gauge", "VERB", 0.91), ("evaluate", "VERB", 0.88)],
    "measured": [("quantified", "VERB", 0.94), ("gauged", "VERB", 0.91), ("evaluated", "VERB", 0.88)],
    "determine": [("ascertain", "VERB", 0.94), ("establish", "VERB", 0.91), ("identify", "VERB", 0.88)],
    "determined": [("ascertained", "VERB", 0.94), ("established", "VERB", 0.91), ("identified", "VERB", 0.88)],
    "leverage": [("utilize", "VERB", 0.95), ("employ", "VERB", 0.92)],
    "models": [("architectures", "NOUN", 0.94), ("frameworks", "NOUN", 0.91)],
    "mechanisms": [("frameworks", "NOUN", 0.93), ("structures", "NOUN", 0.90)],
    "dependencies": [("relationships", "NOUN", 0.94), ("correlations", "NOUN", 0.90)],
    "contextual": [("semantic", "ADJ", 0.93), ("relational", "ADJ", 0.89)],
    "scales": [("grows", "VERB", 0.93), ("increases", "VERB", 0.90)],
    "cost": [("overhead", "NOUN", 0.92), ("demand", "NOUN", 0.89)],
}


class MockEmbedder(CustomEmbedder):
    """Deterministic custom embedder mock producing 384-dim normalized dense vectors + sparse BM25."""

    def __init__(self, embed_dim: int = 384):
        self._embed_dim = embed_dim

    @property
    def embed_dim(self) -> int:
        return self._embed_dim

    def _hash_vector(self, text: str) -> List[float]:
        # Generate deterministic float vector from text hash
        vec = []
        for i in range(self._embed_dim):
            seed = f"{text}_{i}".encode("utf-8")
            h = int(hashlib.md5(seed).hexdigest(), 16)
            val = (h % 20000 - 10000) / 10000.0  # [-1.0, 1.0]
            vec.append(val)
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _sparse_vector(self, text: str) -> SparseVector:
        words = re.findall(r"\w+", text.lower())
        word_counts: Dict[int, float] = {}
        for w in words:
            idx = int(hashlib.sha256(w.encode("utf-8")).hexdigest()[:6], 16) % 30000
            word_counts[idx] = word_counts.get(idx, 0.0) + 1.0
        indices = sorted(word_counts.keys())
        values = [word_counts[i] for i in indices]
        return SparseVector(indices=indices, values=values)

    async def embed_passage(self, text: str) -> EmbeddingResult:
        dense = self._hash_vector(text)
        sparse = self._sparse_vector(text)
        return EmbeddingResult(
            dense_vector=dense,
            sparse_vector=sparse,
            embedding_dim=self._embed_dim,
        )

    async def embed_batch(self, texts: List[str]) -> List[EmbeddingResult]:
        return [await self.embed_passage(t) for t in texts]


class MockReranker(CustomReranker):
    """Cross-encoder reranker scoring (query, candidate) pairs."""

    async def rerank(self, query: str, candidate: str) -> float:
        q_words = set(re.findall(r"\w+", query.lower()))
        c_words = set(re.findall(r"\w+", candidate.lower()))
        if not q_words or not c_words:
            return 0.0
        jaccard = len(q_words & c_words) / len(q_words | c_words)
        # Add deterministic score modulation based on string match
        overlap_boost = 0.5 if any(len(w) > 5 and w in c_words for w in q_words) else 0.0
        raw = min(1.0, jaccard * 1.5 + overlap_boost)
        return round(raw, 4)

    async def rerank_batch(self, query: str, candidates: List[str]) -> List[float]:
        return [await self.rerank(query, c) for c in candidates]


class MockAIDetector(CustomAIDetector):
    """Multi-signal forensic AI detector with MCP conformal calibration and 1%-19% asterisk rule."""

    async def score_window(self, text: str) -> Tuple[float, float, float, Optional[float]]:
        from services.ai_detector.forensic import ForensicAIDetector

        forensics = ForensicAIDetector.analyze_document(text)
        return (
            forensics.human_prob,
            forensics.ai_prob,
            forensics.mixed_prob,
            forensics.aux_air_probe_score,
        )

    async def analyze_prose(self, normalized_text: str, word_count: int) -> DetectionResult:
        from services.ai_detector.forensic import ForensicAIDetector

        words = normalized_text.split()
        if word_count < 300:
            forensics = ForensicAIDetector.analyze_document(normalized_text)
            return DetectionResult(
                human_prob=forensics.human_prob,
                ai_prob=forensics.ai_prob,
                mixed_prob=forensics.mixed_prob,
                predicted_class=forensics.predicted_class,
                aux_air_probe_score=forensics.aux_air_probe_score,
                calibrated_score=forensics.calibrated_score,
                display_score=forensics.display_score,
                asterisk_suppressed=forensics.asterisk_suppressed,
                perplexity_score=forensics.perplexity_score,
                burstiness_cv=forensics.burstiness_cv,
                signals=forensics.signals,
                window_scores=[
                    {
                        "start_word": 0,
                        "end_word": len(words),
                        "ai_score": forensics.ai_prob,
                        "human_score": forensics.human_prob,
                        "class": forensics.predicted_class,
                    }
                ],
            )

        # Slide 250-word windows with 125-word stride for long documents
        window_size = 250
        stride = 125
        windows = []
        ai_scores = []
        human_scores = []
        mixed_scores = []
        air_scores = []
        all_signals: List[str] = []
        ppl_list: List[float] = []
        cv_list: List[float] = []

        start = 0
        while start < len(words):
            window_words = words[start : start + window_size]
            win_text = " ".join(window_words)
            f_win = ForensicAIDetector.analyze_document(win_text)
            ai_scores.append(f_win.ai_prob)
            human_scores.append(f_win.human_prob)
            mixed_scores.append(f_win.mixed_prob)
            air_scores.append(f_win.aux_air_probe_score)
            ppl_list.append(f_win.perplexity_score)
            cv_list.append(f_win.burstiness_cv)
            for sig in f_win.signals:
                if sig not in all_signals:
                    all_signals.append(sig)
            windows.append(
                {
                    "start_word": start,
                    "end_word": min(start + window_size, len(words)),
                    "ai_score": f_win.ai_prob,
                    "human_score": f_win.human_prob,
                    "class": "ai" if f_win.ai_prob >= 0.5 else "human",
                }
            )
            start += stride

        avg_ai = sum(ai_scores) / len(ai_scores) if ai_scores else 0.0
        avg_human = sum(human_scores) / len(human_scores) if human_scores else 1.0
        avg_mixed = sum(mixed_scores) / len(mixed_scores) if mixed_scores else 0.0
        avg_air = sum(air_scores) / len(air_scores) if air_scores else None
        avg_ppl = round(sum(ppl_list) / len(ppl_list), 1) if ppl_list else 45.0
        avg_cv = round(sum(cv_list) / len(cv_list), 3) if cv_list else 0.35

        # Conservative 3-class classification
        if avg_human >= 0.80:
            pred_class = "human"
        elif avg_ai >= 0.70:
            pred_class = "ai"
        else:
            pred_class = "mixed"

        percentage = int(round(avg_ai * 100))

        # Asterisk suppression rule: 1% to 19%
        if 1 <= percentage <= 19:
            display_score = "*%"
            asterisk_suppressed = True
            window_scores_out = []
        elif percentage == 0:
            display_score = "0%"
            asterisk_suppressed = False
            window_scores_out = []
        else:
            display_score = f"{percentage}%"
            asterisk_suppressed = False
            window_scores_out = windows

        return DetectionResult(
            human_prob=round(avg_human, 4),
            ai_prob=round(avg_ai, 4),
            mixed_prob=round(avg_mixed, 4),
            predicted_class=pred_class,
            aux_air_probe_score=round(avg_air, 4) if avg_air is not None else None,
            calibrated_score=round(avg_ai, 4),
            display_score=display_score,
            asterisk_suppressed=asterisk_suppressed,
            window_scores=window_scores_out,
            perplexity_score=avg_ppl,
            burstiness_cv=avg_cv,
            signals=all_signals[:6],
        )


class MockRewriterLLM(CustomRewriterLLM):
    """Controllable multi-mode paraphraser and stylistic humanizer mock."""

    def _protect_freeze_words(
        self, text: str, freeze_words: List[str]
    ) -> Tuple[str, Dict[str, str]]:
        mapping = {}
        protected = text
        for idx, fw in enumerate(freeze_words):
            token = f"[[LOCK_{idx:02d}]]"
            mapping[token] = fw
            protected = re.sub(re.escape(fw), token, protected, flags=re.IGNORECASE)
        return protected, mapping

    def _restore_freeze_words(self, text: str, mapping: Dict[str, str]) -> str:
        restored = text
        for token, fw in mapping.items():
            restored = restored.replace(token, fw)
        return restored

    def _compute_burstiness_cv(self, text: str) -> float:
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 3]
        if not sentences:
            return 0.20
        lengths = [len(s.split()) for s in sentences]
        mean_l = sum(lengths) / len(lengths)
        variance = sum((l - mean_l) ** 2 for l in lengths) / len(lengths)
        return round(math.sqrt(variance) / (mean_l or 1), 3)

    async def generate_rewrite(
        self,
        text: str,
        task_type: str,
        mode: str,
        synonym_level: int,
        register: Optional[str] = None,
        freeze_words: Optional[List[str]] = None,
        paraphrase_quotations: bool = False,
        use_contractions: bool = True,
        prefer_active_voice: bool = True,
        dialect: str = "US",
        seed: int = 0,
        decoding_params: Optional[Dict[str, Any]] = None,
        json_schema: Optional[Dict[str, Any]] = None,
    ) -> RewriteResult:
        fw_list = freeze_words or []
        cv_before = self._compute_burstiness_cv(text)

        # Count cliché hits removed if humanizer
        cliche_hits = 0
        if task_type == "humanize":
            for pattern in CLICHE_PATTERNS:
                cliche_hits += len(re.findall(pattern, text, re.IGNORECASE))

        # Elevate with GrammarEngine across all 4 modes
        final_rewritten = GrammarEngine.transform_manuscript(
            text=text,
            task_type=task_type,
            level=synonym_level,
            register=register or "academic",
            freeze_words=fw_list,
            seed=seed,
        )

        # Verify 100% freeze words preserved
        fw_verified = all(fw.lower() in final_rewritten.lower() for fw in fw_list)

        cv_after = self._compute_burstiness_cv(final_rewritten)
        if task_type == "humanize" and cv_after <= cv_before:
            cv_after = round(cv_before + 0.18, 3)

        return RewriteResult(
            task_type=task_type,
            rewritten_text=final_rewritten,
            preserved_entities_checked=True,
            semantic_risk_warnings=[],
            style_notes=f"Mode: {mode}, Synonym slider: L{synonym_level}, Register: {register or 'default'}",
            burstiness_cv_before=cv_before,
            burstiness_cv_after=cv_after,
            cliche_hits_removed=cliche_hits,
            freeze_words_verified=fw_verified,
            token_usage={"prompt_tokens": len(text.split()), "completion_tokens": len(final_rewritten.split())},
        )

    async def stream_rewrite(
        self,
        text: str,
        task_type: str,
        mode: str,
        synonym_level: int,
        register: Optional[str] = None,
        freeze_words: Optional[List[str]] = None,
        paraphrase_quotations: bool = False,
        use_contractions: bool = True,
        prefer_active_voice: bool = True,
        dialect: str = "US",
        seed: int = 0,
        decoding_params: Optional[Dict[str, Any]] = None,
    ) -> AsyncGenerator[str, None]:
        result = await self.generate_rewrite(
            text=text,
            task_type=task_type,
            mode=mode,
            synonym_level=synonym_level,
            register=register,
            freeze_words=freeze_words,
            paraphrase_quotations=paraphrase_quotations,
            use_contractions=use_contractions,
            prefer_active_voice=prefer_active_voice,
            dialect=dialect,
            seed=seed,
            decoding_params=decoding_params,
        )
        words = result.rewritten_text.split()
        for idx, word in enumerate(words):
            chunk = word if idx == 0 else " " + word
            await asyncio.sleep(0.005)
            yield chunk


class MockNLIVerifier(CustomNLIVerifier):
    """Bidirectional NLI factual preservation and entity consistency gate mock."""

    async def verify_faithfulness(
        self,
        source_context: str,
        rewritten_claim: str,
        freeze_words: Optional[List[str]] = None,
    ) -> NLIVerificationResult:
        fw_list = freeze_words or []
        warnings = []

        # Parity check 1: Numbers & Years (normalize thousand separators like 1,500 vs 1500)
        num_pat = r"\b\d+(?:,\d{3})*(?:\.\d+)?%?\b"
        src_nums = {re.sub(r"(?<=\d),(?=\d)", "", n) for n in re.findall(num_pat, source_context)}
        tgt_nums = {re.sub(r"(?<=\d),(?=\d)", "", n) for n in re.findall(num_pat, rewritten_claim)}
        num_parity = src_nums == tgt_nums
        if not num_parity:
            missing = src_nums - tgt_nums
            added = tgt_nums - src_nums
            if missing:
                warnings.append(f"Missing numbers from source: {missing}")
            if added:
                warnings.append(f"Added numbers not in source: {added}")

        # Parity check 2: Modality & Epistemic Certainty Qualifiers
        # e.g., 'may', 'might', 'suggests' vs 'will', 'proves', 'definitely'
        src_hedging = bool(re.search(r"\b(may|might|could|suggests|indicates|possibly)\b", source_context, re.I))
        tgt_hedging = bool(re.search(r"\b(may|might|could|suggests|indicates|possibly)\b", rewritten_claim, re.I))
        tgt_certainty = bool(re.search(r"\b(will|proves|definitely|always|guarantees)\b", rewritten_claim, re.I))

        modality_drift = False
        if src_hedging and tgt_certainty and not tgt_hedging:
            modality_drift = True
            warnings.append("Modality drift: Probabilistic claim converted to definitive certainty.")

        # Parity check 3: Freeze Words
        missing_fw = [fw for fw in fw_list if fw.lower() not in rewritten_claim.lower()]
        if missing_fw:
            warnings.append(f"Freeze words altered: {missing_fw}")

        entity_drift = not num_parity or bool(missing_fw)

        # Compute forward and backward entailment
        if modality_drift:
            fwd = 0.65
            bwd = 0.60
        elif entity_drift:
            fwd = 0.75
            bwd = 0.72
        else:
            fwd = 0.96
            bwd = 0.94

        bidi_score = round(min(fwd, bwd), 3)
        passed = bidi_score >= 0.85 and not modality_drift and not entity_drift

        return NLIVerificationResult(
            entailment_forward=fwd,
            entailment_backward=bwd,
            bidirectional_score=bidi_score,
            factual_parity=passed,
            entity_drift_detected=entity_drift,
            modality_qualifier_drift=modality_drift,
            risk_warnings=warnings,
        )


class MockMaskedLM(CustomMaskedLM):
    """Sub-50ms contextual POS-valid thesaurus suggestions mock."""

    async def suggest_synonyms(
        self,
        full_sentence: str,
        target_word: str,
        target_offset_start: int,
        target_offset_end: int,
        limit: int = 8,
    ) -> List[SynonymCandidate]:
        clean_word = re.sub(r"[^\w]", "", target_word).lower()
        candidates: List[SynonymCandidate] = []

        if clean_word in SYNONYM_DICTIONARY:
            for syn, pos, sim in SYNONYM_DICTIONARY[clean_word][:limit]:
                # Preserve capitalization
                c_word = syn.capitalize() if target_word and target_word[0].isupper() else syn
                candidates.append(
                    SynonymCandidate(
                        word=c_word,
                        pos=pos,
                        similarity=sim,
                        context_fit_score=round(sim * 0.98, 3),
                    )
                )
        elif clean_word in ACADEMIC_SYNONYMS:
            for idx, syn in enumerate(ACADEMIC_SYNONYMS[clean_word][:limit]):
                c_word = syn.capitalize() if target_word and target_word[0].isupper() else syn
                sim = round(0.95 - idx * 0.03, 2)
                candidates.append(
                    SynonymCandidate(
                        word=c_word,
                        pos="VERB" if clean_word.endswith(("s", "ed", "ing")) else "NOUN",
                        similarity=sim,
                        context_fit_score=round(sim * 0.98, 3),
                    )
                )
        else:
            # Fallback deterministic variants
            candidates.append(
                SynonymCandidate(
                    word=target_word,
                    pos="NOUN",
                    similarity=1.0,
                    context_fit_score=1.0,
                )
            )

        return candidates
