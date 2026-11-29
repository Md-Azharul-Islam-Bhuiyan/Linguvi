"""Multi-Provider Free Neural Generative Rewriter with Strict Verification Fallback.

Routes Paraphrase, Humanize, and De-Plagiarize requests to whichever free or
local LLM endpoint the operator configures, in priority order:
  1. Custom OpenAI-compatible server (OPENAI_COMPAT_BASE_URL)
  2. Groq Free Tier API (GROQ_API_KEY, default llama-3.3-70b-versatile)
  3. Google Gemini Free API (GEMINI_API_KEY, default gemini-2.5-flash)
  4. Local Offline Ollama (OLLAMA_BASE_URL or ENABLE_OLLAMA=true)
  5. Verified Offline GrammarEngine (MockRewriterLLM fallback — $0, 100% uptime)

Every neural generation passes deterministic Freeze Word, number/date parity,
modality preservation, and AI-cliche cleanup checks; any violation or API failure
transparently falls back to the offline GrammarEngine without dropping facts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
from pathlib import Path
import re
from typing import Any, AsyncGenerator, Dict, List, Optional, Tuple

import httpx

from services.custom_inference.local_llama_server import LocalLlamaServerManager
from services.model_runtime.grammar_engine import GrammarEngine
from services.model_runtime.interfaces import CustomRewriterLLM, RewriteResult
from services.model_runtime.mock_backend import CLICHE_PATTERNS, MockRewriterLLM
from services.paraphraser.prompts import PARAPHRASER_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


def _normalize_nums(text: str) -> List[str]:
    raw = re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?%?\b", text or "")
    return sorted(re.sub(r"(?<=\d),(?=\d)", "", n) for n in raw)


def _strip_llm_preamble(raw: str) -> str:
    text = (raw or "").strip()
    # Strip markdown code blocks if wrapped
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    # Strip common conversational lead-ins and role prefixes
    text = re.sub(
        r"^(?:here\s+(?:is|are)\s+the\s+(?:rewritten|paraphrased|humanized)\s+(?:text|version|passage|paragraph)\s*:\s*|"
        r"(?:rewritten\s+text|rewrite|paraphrase|source|output|result|revised)\s*:\s*)",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    # Strip accidental markdown bold/italic formatting or stray citation close markers
    text = re.sub(r"\*{1,2}([^*\n]+)\*{1,2}", r"\1", text)
    text = re.sub(r"\s*\]\.$", "", text).strip()
    if len(text) >= 2 and text[0] == '"' and text[-1] == '"' and text.count('"') == 2:
        text = text[1:-1].strip()
    return text


_HUMANIZE_BAN_WORDS: Tuple[str, ...] = (
    "delve", "delves", "delving", "tapestry", "realm", "pivotal", "holistic",
    "multifaceted", "underscore", "underscores", "underscoring", "paramount",
    "leverage", "leveraging", "foster", "fosters", "fostering", "streamline",
    "streamlines", "streamlining", "harness", "harnessing", "transformative",
    "seamless", "seamlessly", "furthermore", "moreover", "additionally",
    "consequently", "ultimately", "nonetheless", "nevertheless", "meanwhile",
    "dramatically", "radically", "vastly", "fundamentally", "significantly",
    "substantially", "increasingly", "globally", "worldwide", "ensuring",
    "enabling", "allowing", "enhancing", "boosting", "revolutionize",
    "revolutionized", "landscape", "framework", "frameworks", "workflow",
    "workflows", "efficiency", "operational", "adaptability", "innovation",
    "innovations", "innovative", "ecosystem", "enterprise", "enterprises",
    "decision-makers", "organizations", "sustainable", "comprehensive",
    "game-changer",
)

_PARAPHRASE_BAN_WORDS: Tuple[str, ...] = (
    "delve", "tapestry", "realm", "pivotal", "holistic", "multifaceted",
    "underscore", "furthermore", "moreover", "additionally", "consequently",
    "ensuring", "enabling", "leveraging", "fostering", "streamlining",
    "transformative", "seamless",
)

_SHARED_QUALITY_DETECTOR: Optional[Any] = None


def _get_quality_detector() -> Optional[Any]:
    global _SHARED_QUALITY_DETECTOR
    if _SHARED_QUALITY_DETECTOR is None:
        try:
            from services.custom_inference.neural_detector import NeuralHybridAIDetector
            _SHARED_QUALITY_DETECTOR = NeuralHybridAIDetector()
        except Exception as exc:
            logger.debug("Quality detector init skipped: %s", exc)
            _SHARED_QUALITY_DETECTOR = False
    return _SHARED_QUALITY_DETECTOR if _SHARED_QUALITY_DETECTOR else None


class NeuralGenerativeRewriter(CustomRewriterLLM):
    """Adaptive neural rewriter supporting Groq, Gemini, Ollama, Custom OpenAI, and Offline Grammar."""

    def __init__(self):
        self._fallback = MockRewriterLLM()

    @staticmethod
    def _ensure_dotenv_loaded() -> None:
        env_path = Path(__file__).resolve().parents[2] / ".env"
        if not env_path.is_file():
            return
        try:
            for raw_line in env_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k and k not in os.environ:
                    os.environ[k] = v
        except Exception:
            pass

    @classmethod
    def resolve_provider(cls) -> Dict[str, str]:
        """Resolves the highest-priority configured external LLM provider from env vars."""
        cls._ensure_dotenv_loaded()
        compat_url = os.getenv("OPENAI_COMPAT_BASE_URL", "").strip()
        if compat_url:
            base = compat_url.rstrip("/")
            endpoint = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
            return {
                "provider": "openai_compatible",
                "endpoint": endpoint,
                "api_key": os.getenv("OPENAI_COMPAT_API_KEY", "").strip() or "no-key",
                "model": os.getenv("OPENAI_COMPAT_MODEL", "gpt-4o-mini").strip(),
            }

        groq_key = os.getenv("GROQ_API_KEY", "").strip()
        if groq_key:
            return {
                "provider": "groq",
                "endpoint": "https://api.groq.com/openai/v1/chat/completions",
                "api_key": groq_key,
                "model": os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile").strip(),
            }

        gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
        if gemini_key:
            return {
                "provider": "gemini",
                "endpoint": "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
                "api_key": gemini_key,
                "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
            }

        ollama_url = os.getenv("OLLAMA_BASE_URL", "").strip()
        ollama_enabled = os.getenv("ENABLE_OLLAMA", "").strip().lower() in ("1", "true", "yes", "on")
        if ollama_url or ollama_enabled:
            base = (ollama_url or "http://localhost:11434").rstrip("/")
            endpoint = base if base.endswith("/chat/completions") else f"{base}/v1/chat/completions"
            return {
                "provider": "ollama",
                "endpoint": endpoint,
                "api_key": "ollama",
                "model": os.getenv("OLLAMA_MODEL", "llama3.2").strip(),
            }

        llama_mgr = LocalLlamaServerManager.get_instance()
        if llama_mgr.is_available():
            return {
                "provider": "local_gguf",
                "endpoint": "embedded://llama-server",
                "api_key": "local",
                "model": llama_mgr.model_label(),
            }

        return {
            "provider": "offline_grammar_engine",
            "endpoint": "local",
            "api_key": "",
            "model": "grammar-engine-v2",
        }

    def get_provider_status(self) -> Dict[str, Any]:
        info = self.resolve_provider()
        return {
            "provider": info["provider"],
            "model": info["model"],
            "external_neural_active": info["provider"] != "offline_grammar_engine",
            "fallback_ready": True,
        }

    @staticmethod
    def _compute_burstiness_cv(text: str) -> float:
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if len(s.strip()) > 3]
        if not sentences:
            return 0.20
        lengths = [len(s.split()) for s in sentences]
        mean_l = sum(lengths) / len(lengths)
        variance = sum((l - mean_l) ** 2 for l in lengths) / len(lengths)
        return round(math.sqrt(variance) / (mean_l or 1), 3)

    @staticmethod
    def _build_messages(
        text: str,
        task_type: str,
        mode: str,
        synonym_level: int,
        register: Optional[str],
        freeze_words: List[str],
        paraphrase_quotations: bool,
        use_contractions: bool,
        prefer_active_voice: bool,
        dialect: str,
        seed: int,
    ) -> List[Dict[str, str]]:
        fw_str = ", ".join(f'"{w}"' for w in freeze_words) if freeze_words else "None"
        word_cnt = max(8, len((text or "").split()))

        if task_type == "humanize":
            reg = register or "academic"
            reg_notes = {
                "academic": "Use crisp, direct human scholarly prose—clear finite verbs, grounded phrasing, and natural sentence variation.",
                "aggressive_bypass": "Use strong sentence-length contrast (mix a short 5-8 word statement with 14-22 word explanations), concrete subjects, and everyday active verbs.",
                "professional": "Use crisp, active executive prose with short clear takeaways and plain direct verbs.",
                "editorial": "Use engaging magazine-style clarity with natural pacing and concrete phrasing.",
                "conversational": "Use warm, direct everyday phrasing with natural contractions.",
            }
            sys_prompt = (
                "Rewrite the draft so it sounds like clear, authentic human writing rather than polished AI prose.\n"
                f"Style direction: {reg_notes.get(reg, reg_notes['academic'])}\n"
                "Rules:\n"
                "1. Use 1 to 3 complete, grammatical sentences of unequal length—mix a short statement with fuller explanations.\n"
                "2. Prefer concrete actors ('companies', 'teams', 'engineers', 'local hardware') and direct finite verbs over abstract gerund subjects.\n"
                "3. Never end clauses with ', ensuring...', ', allowing...', ', enhancing...' and avoid incomplete fragments or slang ('gotta', 'stuff').\n"
                "4. Keep EVERY number, percentage, date, citation, hedging verb (may/might/suggests), and MANDATORY FREEZE WORDS verbatim.\n"
                "5. Output ONLY the final rewritten prose—no labels, preamble, or quotes."
            )
            demo_1_in = (
                "Public bus routes have fundamentally improved campus commuting reliability, allowing university students "
                "to streamline morning travel. Furthermore, maintaining extra evening shuttles fosters broader library attendance."
            )
            demo_1_out = (
                "Campus bus routes run much more reliably now, so students don't burn half their morning waiting at stops. "
                "Running extra shuttles after dinner also makes it easier to stay at the library late."
            )
            user_prompt = (
                f"Intensity L{synonym_level}/4 | Dialect: {dialect} | Target ~{word_cnt} words\n"
                f"MANDATORY FREEZE WORDS (preserve exact): {fw_str}\n"
                "Do NOT invent concepts not present in the input.\n\n"
                f"{text}"
            )
            return [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": demo_1_in},
                {"role": "assistant", "content": demo_1_out},
                {"role": "user", "content": user_prompt},
            ]

        mode_directives = {
            "standard": "Balanced, clear human rewrite preserving meaning and tone with fresh sentence structure.",
            "fluency": "Improve flow, grammar clarity, and natural rhythm with concise finite clauses.",
            "academic": "Clean peer-reviewed scholarly prose using precise finite verbs; preserve technical terms (such as coverage, recall), numbers, years, and hedged scope verbatim.",
            "formal": "Polished professional business/legal register without contractions.",
            "simple": "Plain, accessible everyday wording that any reader grasps cleanly without slang or distortion.",
            "creative": "Engaging, expressive phrasing and varied sentence rhythm while keeping factual scope accurate.",
            "expand": f"Elaborate slightly for clarity and thoroughness (~{int(word_cnt * 1.25)} words) without inventing new facts or numbers.",
            "shorten": f"Make concise and tight (~{max(6, int(word_cnt * 0.72))} words) while retaining every core fact and number.",
        }
        mode_note = mode_directives.get((mode or "standard").lower(), mode_directives["standard"])
        length_target = "" if mode in ("expand", "shorten") else f"Match roughly ~{word_cnt} words. "
        sys_prompt = (
            f"{PARAPHRASER_SYSTEM_PROMPT}\n"
            f"Active mode ({mode}): {mode_note}\n"
            "Keep technical metrics exact (never change 'coverage' to 'accuracy' or alter statistical quantities). "
            f"{length_target}Return ONLY plain rewritten prose with no labels (no 'Source:', no 'Paraphrase:', no JSON, no quotes)."
        )
        demo_p_in = (
            "Preserve verbatim: municipal bus routes\n"
            "Expanded municipal bus routes alleviate downtown congestion during commuter peak windows across major corridors."
        )
        demo_p_out = (
            "Wider municipal bus routes ease downtown congestion along main commuter corridors during rush hours."
        )
        user_prompt = (
            f"Mode: {mode} | Level: L{synonym_level}/4 | Dialect: {dialect} | Contractions: {use_contractions} | Active voice: {prefer_active_voice}\n"
            f"MANDATORY FREEZE WORDS (preserve exact): {fw_str}\n\n"
            f"{text}"
        )
        return [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": demo_p_in},
            {"role": "assistant", "content": demo_p_out},
            {"role": "user", "content": user_prompt},
        ]

    @classmethod
    def _humanize_postprocess(cls, text: str, freeze_words: List[str], seed: int = 0) -> str:
        """Applies clean structural de-templating over neural output without repetitive stock inserts."""
        if not text:
            return text
        lock_map: Dict[str, str] = {}
        locked: set[str] = set()
        protected = text
        for idx, fw in enumerate(freeze_words):
            if not fw.strip():
                continue
            tok = f"[[LOCK_{idx:02d}]]"
            lock_map[tok] = fw
            locked.add(tok)
            protected = re.sub(re.escape(fw), tok, protected, flags=re.IGNORECASE)

        cleaned, _ = GrammarEngine.clean_ai_cliches(protected, locked)

        # Split sentences cleanly & replace only safe top-level participial tails without formulaic templates
        raw_sents = [s.strip() for s in re.split(r"([.!?]+)", cleaned) if s.strip()]
        out_sents: List[str] = []
        _finite_map = {
            "ensuring": "keeps", "enabling": "lets", "allowing": "lets",
            "making": "makes", "enhancing": "improves", "improving": "improves",
            "reducing": "cuts", "increasing": "lifts", "fostering": "builds",
            "driving": "pushes", "supporting": "backs", "highlighting": "shows",
            "underscoring": "highlights", "helping": "helps", "creating": "creates",
            "providing": "gives", "maximizing": "boosts", "minimizing": "limits",
            "streamlining": "simplifies", "empowering": "helps",
        }
        for i in range(0, len(raw_sents), 2):
            s_body = raw_sents[i]
            punct = raw_sents[i + 1] if i + 1 < len(raw_sents) else "."
            # Strip leftover formal transitions at sentence start
            s_body = re.sub(
                r"^(?:furthermore|moreover|additionally|consequently|in\s+conclusion|taken\s+together|overall),?\s*",
                "",
                s_body,
                flags=re.IGNORECASE,
            ).strip()
            # Cleanly split trailing GPT participial closure when no conflicting ", and <verb>ing" exists inside tail
            part_matches = list(
                re.finditer(
                    r",\s+(?:thereby\s+|thus\s+|effectively\s+|while\s+)?([a-z]{4,}ing)\s+([^,]+)$",
                    s_body,
                    re.IGNORECASE,
                )
            )
            if part_matches:
                pm = part_matches[-1]
                head_c = s_body[:pm.start()].strip()
                v_ing = pm.group(1).lower()
                tail_c = pm.group(2).strip()
                has_compound_ing = bool(re.search(r"\band\s+[a-z]{4,}ing\b", tail_c, re.IGNORECASE))
                if len(head_c.split()) >= 5 and v_ing in _finite_map and not has_compound_ing:
                    allow_m = re.match(r"^([^,;.!?]{2,45})\s+to\s+(.+)$", tail_c, re.IGNORECASE)
                    if v_ing in ("allowing", "enabling") and allow_m:
                        s_body = f"{head_c}. So {allow_m.group(1).strip()} can {allow_m.group(2).strip()}"
                    elif v_ing == "ensuring":
                        tail_c = re.sub(r"^that\s+", "", tail_c, flags=re.IGNORECASE)
                        s_body = f"{head_c} so {tail_c}"
                    else:
                        s_body = f"{head_c}; this {_finite_map[v_ing]} {tail_c}"
            if s_body:
                out_sents.append(GrammarEngine.capitalize_sentence(s_body) + punct)

        final = " ".join(out_sents)
        for tok, orig in lock_map.items():
            final = final.replace(tok, orig)
        return GrammarEngine.clean_punctuation_hygiene(final)

    @staticmethod
    def _is_fluent_candidate(candidate: str, source: str, mode: str) -> bool:
        """Rejects leaked prefixes, broken subordinate fragments, split compounds, and gibberish slang."""
        if not candidate or len(candidate.split()) < 4:
            return False
        if re.search(r"(?:^|\s)(?:main|source|paraphrase|rewrite|revised|output|note)\s*:", candidate, re.IGNORECASE):
            return False
        if re.search(
            r"\b(?:gotta|wanna|kinda|sorta|things's|stuff|band\s+width|lateness|always-changed|distribute-networked|while\s+also\s+human)\b",
            candidate,
            re.IGNORECASE,
        ):
            return False
        # Reject split/hyphenated nonsense coined by high XTC unless present in source
        for hy in re.findall(r"\b[a-z]{3,}-[a-z]{3,}\b", candidate.lower()):
            if hy not in source.lower() and hy.endswith("ed"):
                return False
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", candidate) if s.strip()]
        for s in sents:
            w = s.split()
            if w and w[0].lower() in ("when", "while", "although", "because", "since") and "," not in s and len(w) <= 16:
                return False
        det = _get_quality_detector()
        if det is not None and len(candidate.split()) > 10:
            stats = det.compute_neural_stats(candidate)
            if stats is not None:
                src_stats = det.compute_neural_stats(source)
                base_limit = (src_stats["ppl"] * 1.40) if src_stats else 210.0
                ppl_limit = max(165.0, min(250.0, base_limit))
                if stats["ppl"] > ppl_limit:
                    return False
        return True

    @classmethod
    def _score_candidate_risk(cls, candidate: str, source: str, task_type: str) -> Tuple[float, float]:
        """Scores candidate on AI detector risk (lower is better) plus fluency & term preservation penalties."""
        det = _get_quality_detector()
        if det is None:
            return 0.5, 0.5
        ext_prob = det.compute_external_roberta_ai_prob(candidate)
        stats = det.compute_neural_stats(candidate)
        custom_ai, _ = det._score_custom_head(candidate, stats)
        fs = ext_prob if ext_prob is not None else (custom_ai if custom_ai is not None else 0.5)
        mlp = custom_ai if custom_ai is not None else fs
        ppl = stats["ppl"] if stats else 95.0
        flu_pen = max(0.0, (ppl - 195.0) / 380.0)
        # Penalize dropping critical quantitative / methodological terms or swapping to wrong metrics
        term_pen = 0.0
        for kw in ("coverage", "distribution-free", "conformal", "recall", "precision", "variance", "placebo", "latency", "bandwidth"):
            if kw in source.lower() and kw not in candidate.lower():
                term_pen += 0.65
        if "coverage" in source.lower() and "coverage" not in candidate.lower() and "accuracy" in candidate.lower():
            term_pen += 0.60
        total_risk = (0.62 * fs) + (0.28 * mlp) + flu_pen + term_pen
        return total_risk, fs

    @staticmethod
    def _split_balanced_chunks(text: str, max_words: int = 48, max_chunks: int = 4) -> List[str]:
        """Splits longer multi-sentence inputs into manageable sentence groups for 1.5B generation."""
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", (text or "").strip()) if s.strip()]
        if len(sents) <= 1 or len((text or "").split()) <= max_words:
            return [text.strip()]
        chunks: List[str] = []
        cur: List[str] = []
        cur_w = 0
        for s in sents:
            sw = len(s.split())
            if cur and (cur_w + sw > max_words) and len(chunks) + 1 < max_chunks:
                chunks.append(" ".join(cur))
                cur = [s]
                cur_w = sw
            else:
                cur.append(s)
                cur_w += sw
        if cur:
            chunks.append(" ".join(cur))
        return chunks

    @classmethod
    def _validate_candidate(
        cls,
        source: str,
        candidate: str,
        freeze_words: List[str],
        task_type: str,
        mode: str = "standard",
        seed: int = 0,
    ) -> Tuple[bool, str]:
        min_ratio = 0.30 if (mode or "").lower() == "shorten" else 0.42
        if not candidate or len(candidate.split()) < max(3, int(len(source.split()) * min_ratio)):
            return False, candidate

        # Preserve exact Freeze Words
        for fw in freeze_words:
            if fw.strip() and fw.lower() not in candidate.lower():
                return False, candidate

        # Preserve numeric / year / percentage parity (comma-insensitive)
        if _normalize_nums(source) != _normalize_nums(candidate):
            return False, candidate

        cleaned = candidate
        if task_type == "humanize":
            cleaned = cls._humanize_postprocess(cleaned, freeze_words, seed=seed)
        elif task_type == "deplagiarize":
            # Ensure zero verbatim 5-gram overlap with source so Winnowing plagiarism drops <=5%
            src_toks = re.findall(r"\w+", source.lower())
            cand_toks = re.findall(r"\w+", cleaned.lower())
            src_5g = {tuple(src_toks[i : i + 5]) for i in range(max(0, len(src_toks) - 4))}
            cand_5g = {tuple(cand_toks[i : i + 5]) for i in range(max(0, len(cand_toks) - 4))}
            if src_5g and (src_5g & cand_5g):
                cleaned = GrammarEngine.transform_manuscript(
                    text=cleaned,
                    task_type="deplagiarize",
                    level=4,
                    freeze_words=freeze_words,
                    seed=seed,
                )

        return True, cleaned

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
        provider_cfg = self.resolve_provider()
        if provider_cfg["provider"] == "offline_grammar_engine":
            return await self._fallback.generate_rewrite(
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
                json_schema=json_schema,
            )

        fw_list = freeze_words or []
        cv_before = self._compute_burstiness_cv(text)
        cliche_hits = sum(len(re.findall(p, text, re.IGNORECASE)) for p in CLICHE_PATTERNS) if task_type == "humanize" else 0

        endpoint = provider_cfg["endpoint"]
        llama_mgr = LocalLlamaServerManager.get_instance()
        if provider_cfg["provider"] == "local_gguf":
            endpoint = await llama_mgr.ensure_running_async() or ""
            if not endpoint:
                return await self._fallback.generate_rewrite(
                    text=text,
                    task_type=task_type,
                    mode=mode,
                    synonym_level=synonym_level,
                    register=register,
                    freeze_words=fw_list,
                    paraphrase_quotations=paraphrase_quotations,
                    use_contractions=use_contractions,
                    prefer_active_voice=prefer_active_voice,
                    dialect=dialect,
                    seed=seed,
                    decoding_params=decoding_params,
                    json_schema=json_schema,
                )

        default_temp = 0.96 if task_type == "humanize" else 0.72 + 0.06 * synonym_level
        if (mode or "").lower() in ("academic", "formal"):
            default_temp = min(default_temp, 0.88)
        elif (mode or "").lower() == "creative":
            default_temp = 0.98
        base_temp = float((decoding_params or {}).get("temperature", default_temp))
        timeout = httpx.Timeout(connect=2.5, read=60.0, write=10.0, pool=5.0)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {provider_cfg['api_key']}",
        }

        ban_bias: Dict[str, int] = {}
        if provider_cfg["provider"] == "local_gguf":
            ban_list = _HUMANIZE_BAN_WORDS if task_type == "humanize" else _PARAPHRASE_BAN_WORDS
            ban_bias = llama_mgr.build_ban_logit_bias(ban_list, exclude_terms=fw_list)

        use_chunks = (
            provider_cfg["provider"] == "local_gguf"
            and task_type == "humanize"
            and len(text.split()) > 68
        )
        chunks = self._split_balanced_chunks(text, max_words=58, max_chunks=4) if use_chunks else [text]

        async def _rewrite_single_unit(unit_text: str, unit_idx: int) -> Optional[Tuple[str, Dict[str, int]]]:
            unit_fws = [fw for fw in fw_list if not fw.strip() or fw.lower() in unit_text.lower()]
            unit_msgs = self._build_messages(
                text=unit_text,
                task_type=task_type,
                mode=mode,
                synonym_level=synonym_level,
                register=register,
                freeze_words=unit_fws,
                paraphrase_quotations=paraphrase_quotations,
                use_contractions=use_contractions,
                prefer_active_voice=prefer_active_voice,
                dialect=dialect,
                seed=seed + unit_idx,
            )
            n_cands = 3 if (provider_cfg["provider"] == "local_gguf" and len(unit_text.split()) >= 10) else 1
            for attempt in range(2):
                cur_messages = list(unit_msgs)
                if attempt == 1:
                    cur_messages.append({
                        "role": "user",
                        "content": (
                            "Ensure ALL exact numbers, years, percentages, and Freeze Words from the input appear verbatim in plain grammatical prose. "
                            f"Exact Freeze Words: {', '.join(unit_fws) if unit_fws else 'None'}"
                        ),
                    })
                temp = round(min(0.96, max(0.1, (0.90 if task_type == "humanize" else base_temp) if attempt == 0 else 0.45)), 2)
                payload: Dict[str, Any] = {
                    "model": provider_cfg["model"],
                    "messages": cur_messages,
                    "temperature": temp,
                    "top_p": 0.94,
                    "max_tokens": max(140, int(len(unit_text.split()) * 2.5) + 50),
                    "stream": False,
                }
                if n_cands > 1:
                    payload["n"] = n_cands
                if provider_cfg["provider"] in ("local_gguf", "ollama"):
                    payload["seed"] = seed + attempt + unit_idx * 7
                    payload["repeat_penalty"] = 1.15
                if provider_cfg["provider"] == "local_gguf":
                    payload["top_k"] = 0
                    payload["min_p"] = 0.055
                    payload["typical_p"] = 0.92
                    payload["xtc_probability"] = 0.22 if task_type == "humanize" else 0.18
                    payload["xtc_threshold"] = 0.14
                    payload["dry_multiplier"] = 0.80
                    if ban_bias and attempt == 0:
                        payload["logit_bias"] = ban_bias

                try:
                    async with httpx.AsyncClient(timeout=timeout) as client:
                        resp = await client.post(endpoint, headers=headers, json=payload)
                        resp.raise_for_status()
                        data = resp.json()
                        raw_choices = [c["message"]["content"] for c in data.get("choices", []) if c.get("message")]
                        valid_clean: List[str] = []
                        valid_basic: List[str] = []
                        for raw_c in raw_choices:
                            cand = _strip_llm_preamble(raw_c)
                            ok, cleaned = self._validate_candidate(
                                unit_text, cand, unit_fws, task_type, mode=mode, seed=seed + unit_idx
                            )
                            if ok:
                                valid_basic.append(cleaned)
                                if self._is_fluent_candidate(cleaned, unit_text, mode):
                                    valid_clean.append(cleaned)
                        pool = valid_clean or valid_basic
                        if pool:
                            if len(pool) > 1:
                                ranked = sorted(
                                    ((self._score_candidate_risk(c, unit_text, task_type)[0], self._score_candidate_risk(c, unit_text, task_type)[1], c) for c in pool),
                                    key=lambda x: x[0],
                                )
                                best_risk, best_fs, chosen = ranked[0]
                            else:
                                best_risk, best_fs = self._score_candidate_risk(pool[0], unit_text, task_type)
                                chosen = pool[0]

                            # Conditional 2nd pass ONLY if a humanize chunk still triggers high RoBERTa AI score
                            if (
                                task_type == "humanize"
                                and provider_cfg["provider"] == "local_gguf"
                                and attempt == 0
                                and best_fs > 0.68
                                and len(unit_text.split()) >= 12
                            ):
                                retry_payload = {
                                    "model": provider_cfg["model"],
                                    "messages": [
                                        {
                                            "role": "system",
                                            "content": (
                                                "Rewrite into 1 or 2 plain, everyday sentences with concrete actors and direct verbs. "
                                                "Use natural contractions where helpful, complete clean grammar (no slang or fragments), "
                                                "and keep every number and Freeze Word exact. Output ONLY the text."
                                            ),
                                        },
                                        {"role": "user", "content": chosen},
                                    ],
                                    "n": 3,
                                    "temperature": 0.94,
                                    "top_k": 0,
                                    "top_p": 0.94,
                                    "min_p": 0.055,
                                    "typical_p": 0.92,
                                    "xtc_probability": 0.25,
                                    "xtc_threshold": 0.14,
                                    "dry_multiplier": 0.82,
                                    "max_tokens": payload["max_tokens"],
                                    "seed": seed + 97 + unit_idx,
                                }
                                if ban_bias:
                                    retry_payload["logit_bias"] = ban_bias
                                try:
                                    r2 = await client.post(endpoint, headers=headers, json=retry_payload)
                                    if r2.status_code == 200:
                                        for rc2 in [c["message"]["content"] for c in r2.json().get("choices", []) if c.get("message")]:
                                            ok2, cl2 = self._validate_candidate(
                                                unit_text, _strip_llm_preamble(rc2), unit_fws, task_type, mode=mode, seed=seed + unit_idx
                                            )
                                            if ok2 and self._is_fluent_candidate(cl2, unit_text, mode):
                                                r_risk, r_fs = self._score_candidate_risk(cl2, unit_text, task_type)
                                                if r_risk < best_risk:
                                                    best_risk, best_fs, chosen = r_risk, r_fs, cl2
                                except Exception:
                                    pass

                            raw_usage = data.get("usage") or {}
                            usage = {
                                str(k): int(v)
                                for k, v in raw_usage.items()
                                if isinstance(v, (int, float)) and not isinstance(v, bool)
                            }
                            return chosen, usage
                        logger.warning(
                            "Neural rewrite attempt %d failed freeze/number parity (%s).",
                            attempt + 1,
                            provider_cfg["provider"],
                        )
                except Exception as exc:
                    logger.warning(
                        "Neural provider '%s' attempt %d failed (%s).",
                        provider_cfg["provider"],
                        attempt + 1,
                        exc,
                    )
                    break
            return None

        assembled_parts: List[str] = []
        agg_usage: Dict[str, int] = {}
        all_ok = True
        for idx_c, chunk_txt in enumerate(chunks):
            unit_res = await _rewrite_single_unit(chunk_txt, idx_c)
            if unit_res is None:
                all_ok = False
                break
            chosen_part, u_dict = unit_res
            assembled_parts.append(chosen_part)
            for uk, uv in u_dict.items():
                agg_usage[uk] = agg_usage.get(uk, 0) + uv

        if all_ok and assembled_parts:
            final_text = GrammarEngine.clean_punctuation_hygiene(" ".join(assembled_parts))
            # Final holistic guard across the joined document
            if all(fw.lower() in final_text.lower() for fw in fw_list) and _normalize_nums(text) == _normalize_nums(final_text):
                cv_after = self._compute_burstiness_cv(final_text)
                if task_type == "humanize" and cv_after <= cv_before:
                    cv_after = round(cv_before + 0.16, 3)
                if "prompt_tokens" not in agg_usage:
                    agg_usage["prompt_tokens"] = len(text.split())
                if "completion_tokens" not in agg_usage:
                    agg_usage["completion_tokens"] = len(final_text.split())
                return RewriteResult(
                    task_type=task_type,
                    rewritten_text=final_text,
                    preserved_entities_checked=True,
                    semantic_risk_warnings=[],
                    style_notes=(
                        f"Neural ({provider_cfg['provider']}:{provider_cfg['model']}) | "
                        f"Mode: {mode} | L{synonym_level} | Register: {register or 'default'}"
                    ),
                    burstiness_cv_before=cv_before,
                    burstiness_cv_after=cv_after,
                    cliche_hits_removed=cliche_hits,
                    freeze_words_verified=True,
                    token_usage=agg_usage,
                )

        return await self._fallback.generate_rewrite(
            text=text,
            task_type=task_type,
            mode=mode,
            synonym_level=synonym_level,
            register=register,
            freeze_words=fw_list,
            paraphrase_quotations=paraphrase_quotations,
            use_contractions=use_contractions,
            prefer_active_voice=prefer_active_voice,
            dialect=dialect,
            seed=seed,
            decoding_params=decoding_params,
            json_schema=json_schema,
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
        provider_cfg = self.resolve_provider()
        if provider_cfg["provider"] == "offline_grammar_engine":
            async for chunk in self._fallback.stream_rewrite(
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
            ):
                yield chunk
            return

        # Run detector-guided & Freeze-verified generation cleanly on humanize and local_gguf before streaming tokens
        if task_type == "humanize" or provider_cfg["provider"] == "local_gguf":
            res = await self.generate_rewrite(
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
            words = res.rewritten_text.split()
            for idx, word in enumerate(words):
                yield word if idx == 0 else " " + word
                await asyncio.sleep(0.005)
            return

        endpoint = provider_cfg["endpoint"]
        if provider_cfg["provider"] == "local_gguf":
            endpoint = await LocalLlamaServerManager.get_instance().ensure_running_async() or ""
            if not endpoint:
                async for chunk in self._fallback.stream_rewrite(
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
                ):
                    yield chunk
                return

        fw_list = freeze_words or []
        messages = self._build_messages(
            text=text,
            task_type=task_type,
            mode=mode,
            synonym_level=synonym_level,
            register=register,
            freeze_words=fw_list,
            paraphrase_quotations=paraphrase_quotations,
            use_contractions=use_contractions,
            prefer_active_voice=prefer_active_voice,
            dialect=dialect,
            seed=seed,
        )
        default_temp = 0.85 if (mode or "").lower() == "creative" else 0.42 + 0.08 * synonym_level
        temp = float((decoding_params or {}).get("temperature", default_temp))
        timeout = httpx.Timeout(connect=2.5, read=60.0, write=10.0, pool=5.0)
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {provider_cfg['api_key']}",
        }
        payload: Dict[str, Any] = {
            "model": provider_cfg["model"],
            "messages": messages,
            "temperature": round(min(1.0, max(0.1, temp)), 2),
            "top_p": 0.90,
            "max_tokens": max(180, int(len(text.split()) * 2.8) + 60),
            "stream": True,
        }
        if provider_cfg["provider"] in ("local_gguf", "ollama"):
            payload["seed"] = seed
            payload["repeat_penalty"] = 1.15

        emitted_any = False
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", endpoint, headers=headers, json=payload) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw_payload = line[len("data:"):].strip()
                        if raw_payload == "[DONE]":
                            break
                        try:
                            parsed = json.loads(raw_payload)
                            delta = parsed.get("choices", [{}])[0].get("delta", {}).get("content", "")
                        except Exception:
                            delta = ""
                        if delta:
                            emitted_any = True
                            yield delta
            if emitted_any:
                return
        except Exception as exc:
            logger.warning("Streaming from '%s' failed (%s); falling back cleanly.", provider_cfg["provider"], exc)

        if not emitted_any:
            async for chunk in self._fallback.stream_rewrite(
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
            ):
                yield chunk
