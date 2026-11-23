"""Controllable Multi-Mode Paraphraser Engine."""

from typing import List, Dict, Any, Optional, AsyncGenerator
from pydantic import BaseModel, Field

from services.model_runtime.interfaces import CustomRewriterLLM, CustomMaskedLM, RewriteResult
from services.verifier.gate import FactualPreservationGate, VerificationVerdict
from .diff import compute_word_diffs


class ParaphraseResponse(BaseModel):
    task_type: str = "paraphrase"
    mode: str
    synonym_level: int
    rewritten_text: str
    freeze_words_verified: bool
    nli_score: float
    verification_passed: bool
    diffs: List[Dict[str, Any]]
    semantic_risk_warnings: List[str] = Field(default_factory=list)
    style_notes: Optional[str] = None


class ParaphraserEngine:
    def __init__(
        self,
        rewriter_llm: CustomRewriterLLM,
        verifier_gate: FactualPreservationGate,
        masked_lm: CustomMaskedLM,
    ):
        self.rewriter_llm = rewriter_llm
        self.verifier_gate = verifier_gate
        self.masked_lm = masked_lm

    async def rewrite(
        self,
        text: str,
        mode: str = "standard",
        synonym_level: int = 2,
        freeze_words: Optional[List[str]] = None,
        paraphrase_quotations: bool = False,
        use_contractions: bool = True,
        prefer_active_voice: bool = True,
        dialect: str = "US",
        max_retries: int = 2,
    ) -> ParaphraseResponse:
        current_synonym_level = synonym_level
        last_result: Optional[RewriteResult] = None
        last_verdict: Optional[VerificationVerdict] = None

        # Resample up to max_retries, stepping down diversity if NLI gate fails
        for attempt in range(max_retries + 1):
            last_result = await self.rewriter_llm.generate_rewrite(
                text=text,
                task_type="paraphrase",
                mode=mode,
                synonym_level=current_synonym_level,
                freeze_words=freeze_words,
                paraphrase_quotations=paraphrase_quotations,
                use_contractions=use_contractions,
                prefer_active_voice=prefer_active_voice,
                dialect=dialect,
            )

            last_verdict = await self.verifier_gate.verify(
                source_text=text,
                rewritten_text=last_result.rewritten_text,
                freeze_words=freeze_words,
            )

            if last_verdict.passed:
                break
            # Step down slider level for conservative retry
            if current_synonym_level > 1:
                current_synonym_level -= 1

        # Calculate diffs
        diffs = compute_word_diffs(text, last_result.rewritten_text)

        all_warnings = list(
            dict.fromkeys(last_result.semantic_risk_warnings + (last_verdict.risk_warnings if last_verdict else []))
        )

        return ParaphraseResponse(
            mode=mode,
            synonym_level=current_synonym_level,
            rewritten_text=last_result.rewritten_text,
            freeze_words_verified=last_verdict.freeze_words_passed if last_verdict else True,
            nli_score=last_verdict.bidirectional_nli if last_verdict else 1.0,
            verification_passed=last_verdict.passed if last_verdict else True,
            diffs=diffs,
            semantic_risk_warnings=all_warnings,
            style_notes=last_result.style_notes,
        )

    async def stream(
        self,
        text: str,
        mode: str = "standard",
        synonym_level: int = 2,
        freeze_words: Optional[List[str]] = None,
        paraphrase_quotations: bool = False,
        use_contractions: bool = True,
        prefer_active_voice: bool = True,
        dialect: str = "US",
    ) -> AsyncGenerator[str, None]:
        async for chunk in self.rewriter_llm.stream_rewrite(
            text=text,
            task_type="paraphrase",
            mode=mode,
            synonym_level=synonym_level,
            freeze_words=freeze_words,
            paraphrase_quotations=paraphrase_quotations,
            use_contractions=use_contractions,
            prefer_active_voice=prefer_active_voice,
            dialect=dialect,
        ):
            yield chunk

    async def get_synonyms(
        self,
        sentence: str,
        word: str,
        start: int,
        end: int,
    ) -> List[Dict[str, Any]]:
        candidates = await self.masked_lm.suggest_synonyms(sentence, word, start, end)
        return [c.model_dump() for c in candidates]
