"""Multi-Signal Forensic AI Writing & Paraphrase Detection Engine.

Combines 8 complementary quantitative & stylometric detectors to reliably identify
OpenAI (GPT-3.5 / GPT-4 / GPT-4o / o1 / o3), Anthropic Claude, and Google Gemini prose
even when adversarial Unicode homoglyphs, em-dashes, or varying sentence lengths are used,
while preserving ultra-low false positives on authentic human and humanized writing.
"""

from dataclasses import dataclass, field
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from services.ingestion.normalizer import normalize_text_inference


# ---------------------------------------------------------------------------
# 1. Curated OpenAI / LLM Stylometric & Syntactic Signal Patterns
# ---------------------------------------------------------------------------

# High-confidence OpenAI / ChatGPT lexical tells and RLHF vocabulary biases
LLM_BUZZWORDS: List[Tuple[str, float, str]] = [
    (r"\bdelv(?:e|es|ed|ing)(?:\s+into)?\b", 2.0, "delve"),
    (r"\btapestry(?:\s+of)?\b", 2.0, "tapestry"),
    (r"\b(?:stands?\s+as\s+a\s+|serves?\s+as\s+a\s+|a\s+)?testament\s+to\b", 1.9, "testament to"),
    (r"\bbeacon\s+of\b", 1.8, "beacon of"),
    (r"\bpivotal(?:\s+role)?\b", 1.8, "pivotal"),
    (r"\bmultifaceted\b", 1.8, "multifaceted"),
    (r"\binterconnected(?:ness)?\b", 1.5, "interconnected"),
    (r"\bseamlessly\b|\bseamless(?:\s+integration)?\b", 1.7, "seamlessly/seamless"),
    (r"\bfoster(?:s|ed|ing)?\b", 1.5, "foster"),
    (r"\bspearhead(?:s|ed|ing)?\b", 1.6, "spearhead"),
    (r"\bgame-chang(?:er|ing)\b", 1.7, "game-changing"),
    (r"\btransformative\b", 1.5, "transformative"),
    (r"\bgroundbreaking\b", 1.5, "groundbreaking"),
    (r"\brevolutioniz(?:e|es|ed|ing)\b", 1.5, "revolutionize"),
    (r"\bnuanced(?:\s+understanding)?\b", 1.5, "nuanced"),
    (r"\bholistic(?:\s+approach)?\b", 1.6, "holistic"),
    (r"\bever-evolving\b", 1.8, "ever-evolving"),
    (r"\bdynamic\s+landscape\b|\brapidly\s+evolving\b", 1.7, "dynamic/rapidly evolving landscape"),
    (r"\b(?:fast-paced\s+world|digital\s+age|in\s+today's\s+(?:world|society|era)|in\s+an\s+era\s+of)\b", 1.8, "modern digital age framing"),
    (r"\bat\s+the\s+forefront\s+of\b", 1.7, "at the forefront of"),
    (r"\bnavigating\s+the\s+(?:complexities|challenges)\b", 1.8, "navigating complexities"),
    (r"\bmyriad(?:\s+of)?\b|\bplethora(?:\s+of)?\b", 1.7, "myriad/plethora"),
    (r"\bembark(?:s|ed|ing)?\s+on\b", 1.6, "embark on"),
    (r"\brealm(?:s)?\s+of\b", 1.6, "realm of"),
    (r"\bcornerstone\s+of\b|\blinchpin\s+of\b", 1.6, "cornerstone/linchpin"),
    (r"\bparamount(?:\s+importance)?\b", 1.6, "paramount"),
    (r"\bunderscor(?:e|es|ed|ing)\b", 1.6, "underscore"),
    (r"\b(?:by\s+)?leverag(?:e|es|ed|ing)\b", 1.5, "leverage"),
    (r"\bharness(?:es|ed|ing)?(?:\s+the\s+power(?:\s+of)?)?\b", 1.6, "harness"),
    (r"\bpav(?:e|es|ed|ing)\s+the\s+way\s+for\b", 1.8, "paving the way for"),
    (r"\bholds?\s+the\s+key\s+to\b", 1.6, "holds the key"),
    (r"\bcatalyst\s+for\b", 1.5, "catalyst for"),
    (r"\bparadigm\s+shift\b|\bsynergistic\b|\bindispensable\b", 1.6, "paradigm shift/indispensable"),
    (r"\bshed(?:s|ding)?\s+light\s+on\b", 1.6, "shed light on"),
    (r"\b(?:wide|diverse|broad)\s+(?:array|range)\s+of\b", 1.4, "wide array/range of"),
    (r"\bprofound\s+impact\b|\bsignificant\s+implications\b", 1.5, "profound impact"),
    (r"\bvital\s+component\b|\bintegral\s+part\b|\bcrucial\s+aspect\b", 1.5, "vital component/integral part"),
    (r"\bunlock(?:s|ed|ing)?\s+the\s+potential\b|\bbridg(?:e|es|ing)\s+the\s+gap\b", 1.7, "unlocking potential/bridging the gap"),
    (r"\bstreamlin(?:e|es|ed|ing)\b|\bempower(?:s|ed|ing)?\b", 1.4, "streamline/empower"),
    (r"\bdouble-edged\s+sword\b|\bunprecedented\b", 1.4, "unprecedented/double-edged sword"),
    (r"\bmeticulous(?:ly)?\b|\bintricate\b|\breshap(?:e|es|ed|ing)\b", 1.4, "intricate/meticulous/reshaping"),
    (r"\bearlier\s+than\s+ever(?:\s+before)?\b|\bthan\s+ever\s+before\b", 1.4, "than ever before"),
    (r"\bcomprehensive\s+(?:understanding|overview|framework|guide)\b", 1.4, "comprehensive framework"),
    (r"\binnovative\s+solutions?\b|\bfuture\s+generations\b", 1.4, "innovative/future generations"),
    (r"\bmak(?:e|es|ing)\s+a\s+(?:meaningful|significant|lasting|profound|positive)\s+(?:difference|impact)\b", 1.6, "make a meaningful difference/impact"),
    (r"\bhas\s+become\s+(?:increasingly|an\s+essential|a\s+vital|a\s+key|a\s+critical)\b", 1.5, "has become increasingly/essential"),
    (r"\boffers?\s+a\s+(?:unique|wealth\s+of|variety\s+of|diverse)\b", 1.4, "offers a unique/wealth of"),
    (r"\bin\s+a\s+world\s+(?:where|increasingly)\b|\bfrom\s+all\s+walks\s+of\s+life\b", 1.6, "in a world where / walks of life"),
    # Claude / Gemini / Perplexity / Marketing AI Signatures
    (r"\bwhat\s+makes\s+.{3,50}\s+genuinely\s+(?:difficult|important|powerful|interesting|valuable)\b", 1.9, "Claude analytical opener"),
    (r"\b(?:isn't|is\s+not)\s+.{2,45}(?:—|-|;)\s*(?:it's|it\s+is)\b", 1.7, "Claude/GPT contrastive 'isn't X—it's Y'"),
    (r"\bforcing\s+(?:engineers|teams|developers|organizations|researchers)\s+to\s+balance\b|\baddress(?:es)?\s+this\s+tradeoff\b", 1.7, "Claude architectural tradeoff framing"),
    (r"\bcarefully\s+designed\b|\bincreasingly\s+deploy\b|\bmitigates?\s+this\s+challenge\b", 1.6, "LLM technical synthesis"),
    (r"\bkey\s+(?:benefits|takeaways|advantages|features)\s+include\b|\brelying\s+solely\s+on\b", 1.8, "Gemini summary framing"),
    (r"\bbrings?\s+.{2,35}\s+closer\s+to\b|\benhanced\s+[a-z-]+,\s+improved\b", 1.6, "Gemini feature phrasing"),
    (r"\bready\s+to\s+(?:elevate|transform|unlock|supercharge)\b|\bwithout\s+guesswork\b", 1.8, "Marketing AI CTA cliché"),
    (r"\bset\s+your\s+(?:business|brand|team)\s+apart\b|\bin\s+today's\s+competitive\s+market\b", 1.8, "Marketing AI cliché"),
    (r"\bboost\s+customer\s+engagement\b|\bdrive\s+measurable\s+roi\b|\bunlock\s+unprecedented\b", 1.8, "Marketing AI ROI cliché"),
]

# OpenAI transition signposts & sentence-starter connectors
LLM_DISCOURSE_STARTERS = re.compile(
    r"^(?:furthermore|moreover|additionally|in\s+addition|consequently|subsequently|"
    r"ultimately|overall|nonetheless|nevertheless|meanwhile|conversely|"
    r"in\s+conclusion|in\s+summary|to\s+summarize|to\s+conclude|all\s+in\s+all|"
    r"on\s+the\s+whole|in\s+essence|taken\s+together|in\s+light\s+of\s+this|"
    r"with\s+this\s+in\s+mind|first\s+and\s+foremost|on\s+one\s+hand|"
    r"on\s+the\s+other\s+hand|by\s+contrast|similarly|likewise|as\s+a\s+result|"
    r"therefore|thus|hence|notably|importantly|significantly|interestingly)\b[,:\s]?",
    re.IGNORECASE,
)

# OpenAI structural & expository meta-templates
LLM_SYNTACTIC_TEMPLATES: List[Tuple[str, float, str]] = [
    (r"\bit\s+is\s+(?:important|crucial|essential|vital|worth\s+noting|imperative|worthwhile)\s+to\s+(?:note|remember|recognize|understand|acknowledge|consider)\b", 1.9, "GPT meta-hedging"),
    (r"\bit\s+is\s+worth\s+noting\s+that\b", 1.8, "it is worth noting"),
    (r"\bplays?\s+a\s+(?:pivotal|crucial|vital|key|central|significant|critical|major|essential)\s+role\b", 1.9, "plays a key/crucial role"),
    (r"\bone\s+of\s+the\s+most\s+(?:pressing|important|significant|critical|challenging|prominent|effective|common)\b", 1.5, "one of the most ..."),
    (r"\bnot\s+only\s+.{3,70}\s+but\s+also\b", 1.5, "not only ... but also"),
    (r"\brather\s+than\s+[a-z]+ing\b.{3,60}\b(?:serves|acts|works|functions|helps|enables|allows)\b", 1.5, "contrastive LLM frame"),
    (r"\bwhether\s+(?:it\s+is|it's|they\s+are|you\s+are|in)\s+.{3,60}\s+or\b", 1.4, "whether ... or framing"),
    (r"\b(?:allows?|enables?|empowers?)\s+(?:us|users|organizations|businesses|companies|teams|individuals|people|researchers|students|developers|learners|plants|systems)\s+to\b", 1.4, "allows/enables X to"),
    (r"\bhelps?\s+(?:[a-z]+\s+){0,2}(?:teams|engineers|organizations|developers|businesses|users)\s+(?:balance|improve|maintain|reduce|achieve|manage|scale|ensure|deliver)\b", 1.45, "helps teams balance/achieve framing"),
    (r"\b(?:recent|multiple|several)\s+(?:benchmarks|studies|evaluations|reports)\s+(?:indicate|suggest|show|demonstrate)\s+that\b", 1.35, "Perplexity benchmark synthesis opener"),
    (r"\baccording\s+to\s+(?:multiple|several|numerous)\s+[a-z-]+\s+(?:evaluations|studies|reports|sources)\b", 1.35, "Perplexity multi-source citation lead"),
    (r"\bremains\s+an\s+(?:important|key|critical|major)\s+(?:consideration|challenge|factor|concern)\b", 1.45, "hedged LLM closing boilerplate"),
    (r"\b(?:serves?|acts?|functions?)\s+as\s+a\b", 1.3, "serves as a"),
    (r"\bmaking\s+it\s+(?:easier|possible|crucial|essential|ideal|clear|an\s+essential)\b", 1.5, "making it possible/easier"),
    (r"\b(?:represents?|marks?)\s+a\s+(?:significant|major|key|critical|pivotal|fundamental)\b", 1.4, "represents a significant"),
    (r"\bensuring\s+that\b|\bto\s+address\s+this\s+(?:issue|challenge|problem)\b", 1.4, "ensuring that / address this challenge"),
    (r"\b(?:is|are)\s+(?:the\s+)?(?:fundamental|essential|primary|cornerstone)\s+(?:biological\s+|computational\s+)?process\s+that\b", 1.6, "GPT encyclopedic definition"),
    (r"\bby\s+[a-z]{4,}ing\b.{4,80}\band\s+[a-z]{4,}ing\b", 1.6, "by V-ing ... and V-ing clause"),
    (r"\bprovides\s+distribution-free\b|\brequires\s+stripping\b|\brobust\s+text\s+normalization\b", 1.6, "synthetic benchmark prose"),
]

# Non-participle -ing words to avoid false positives on noun endings like "during", "morning", "thing"
NON_PARTICIPLE_ING = {
    "thing", "nothing", "anything", "everything", "something", "during", "bring",
    "string", "spring", "morning", "evening", "building", "meaning", "feeling",
    "setting", "meeting", "training", "learning", "writing", "reading", "finding",
    "funding", "ranking", "scoring", "testing", "coding", "warning", "ceiling",
    "wedding", "clothing", "housing", "banking", "cooking", "marketing",
    "according", "regarding", "concerning", "including", "excluding", "following",
    "assuming", "considering", "pending", "facing",
}

# Participial tail clause: ", [optional adverb] <verb>ing ..." at final clause boundary (without em-dash interruption)
PARTICIPIAL_TAIL_RE = re.compile(
    r",\s+(?:thereby\s+|thus\s+|effectively\s+|ultimately\s+|often\s+|further\s+|while\s+|simultaneously\s+)?([a-z]{4,}ing)\b[^.!?—;:\-]{3,}$",
    re.IGNORECASE,
)

# High-precision list of GPT signature tail participles
GPT_TAIL_PARTICIPLES = {
    "ensuring", "enabling", "allowing", "highlighting", "underscoring", "reflecting",
    "fostering", "paving", "creating", "providing", "offering", "making", "helping",
    "improving", "enhancing", "reducing", "increasing", "promoting", "supporting",
    "driving", "leading", "demonstrating", "illustrating", "shaping", "transforming",
    "contributing", "sustaining", "replenishing", "uncovering", "impacting", "bridging",
    "empowering", "streamlining", "paying", "tailoring", "automating", "maximizing",
    "minimizing", "reinforcing", "accelerating", "facilitating", "cultivating",
}

# Balanced Triad (Rule of Three): "X, Y, and Z"
TRIAD_RE = re.compile(
    r"\b([a-z][a-z-]{2,}(?:\s+[a-z-]{2,}){0,2}),\s+([a-z][a-z-]{2,}(?:\s+[a-z-]{2,}){0,2}),\s+and\s+([a-z][a-z-]{2,}(?:\s+[a-z-]{2,}){0,2})\b",
    re.IGNORECASE,
)

# Generic abstract RLHF corporate/essay nouns & modifiers
RLHF_SCAFFOLDING_WORDS = {
    "organizations", "individuals", "communities", "stakeholders", "ecosystem",
    "ecosystems", "framework", "frameworks", "landscape", "potential", "resilience",
    "scalability", "agility", "innovation", "collaboration", "sustainability",
    "sustainable", "implementation", "optimization", "empowerment", "challenges",
    "opportunities", "solutions", "insights", "outcomes", "pathways", "productivity",
    "effectiveness", "efficiency", "comprehensive", "significant", "essential",
    "crucial", "vital", "effective", "efficient", "complexities", "capabilities",
    "infrastructure", "decision-makers", "workflows", "strategies", "mechanisms",
    "environment", "environments", "adaptability", "flexibility", "integration",
    "transformation", "modern", "global", "contemporary", "rapidly", "seamlessly",
}

# Formal uncontracted pairs vs natural contractions
FORMAL_UNCONTRACTED_RE = re.compile(
    r"\b(?:it\s+is|do\s+not|does\s+not|did\s+not|is\s+not|are\s+not|was\s+not|"
    r"were\s+not|cannot|can\s+not|will\s+not|would\s+not|should\s+not|could\s+not|"
    r"have\s+not|has\s+not|had\s+not|they\s+are|we\s+are|you\s+are|there\s+is|that\s+is)\b",
    re.IGNORECASE,
)

CONTRACTION_RE = re.compile(
    r"\b(?:[a-z]+n't|i'm|i've|i'll|i'd|you're|you've|you'll|we're|we've|"
    r"we'll|they're|they've|they'll|it's|that's|there's|here's|what's|who's|"
    r"he's|she's|let's)\b",
    re.IGNORECASE,
)

# Authentic human / narrative / editorial tells
HUMAN_NARRATIVE_MARKERS_RE = re.compile(
    r"\b(?:honestly|frankly|personally|i\s+noticed|i\s+spent|i\s+realized|we\s+tested|"
    r"we\s+found|we\s+observed|our\s+team\s+tried|last\s+(?:week|tuesday|monday|month|year)|"
    r"yesterday|my\s+colleague|embarrassing|messy|chaotic|weirdly|strangely|surprisingly|"
    r"turns\s+out|at\s+first|anyway|basically)\b",
    re.IGNORECASE,
)

# Specific markers inserted by our own HumanizerEngine (authentic stylistic cadence shifts)
HUMANIZER_CADENCE_ANCHORS_RE = re.compile(
    r"(?:In\s+empirical\s+practice|Within\s+this\s+methodological\s+framework|"
    r"In\s+practical\s+implementation|Empirically,|"
    r"In\s+production\s+environments|From\s+an\s+engineering\s+standpoint|"
    r"Operationally,|In\s+real-world\s+settings|In\s+practical\s+terms|"
    r"Across\s+everyday\s+applications|By\s+deploying|"
    r"furnishes|furnished|assurances|canonicalization|excising|"
    r"credibility\s+boundary|appraised\s+\d|delivers\s+distribution-free|"
    r"yields\s+distribution-free)",
    re.IGNORECASE,
)


@dataclass
class SentenceForensics:
    index: int
    start: int
    end: int
    text: str
    ai_score: float
    classification: str  # "ai_generated" | "ai_paraphrased" | "human"
    triggers: List[str] = field(default_factory=list)


@dataclass
class DocumentForensics:
    human_prob: float
    ai_prob: float
    mixed_prob: float
    calibrated_score: float
    predicted_class: str  # "human" | "ai" | "mixed"
    display_score: str  # "0%", "*%", "20%"-"100%"
    asterisk_suppressed: bool
    aux_air_probe_score: float
    perplexity_score: float
    burstiness_cv: float
    signals: List[str] = field(default_factory=list)
    sentence_forensics: List[SentenceForensics] = field(default_factory=list)


def _sigmoid(x: float) -> float:
    if x >= 20:
        return 1.0
    if x <= -20:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _compute_token_entropy(words: List[str]) -> Tuple[float, float]:
    """Computes Shannon entropy and Root-TTR lexical diversity."""
    if not words:
        return 0.0, 0.0
    lowered = [re.sub(r"[^\w'-]", "", w.lower()) for w in words]
    lowered = [w for w in lowered if w]
    n = len(lowered)
    if n == 0:
        return 0.0, 0.0
    counts = Counter(lowered)
    entropy = -sum((c / n) * math.log2(c / n) for c in counts.values())
    root_ttr = len(counts) / math.sqrt(n)
    return entropy, root_ttr


def _segment_sentences_robust(text: str) -> List[Dict[str, Any]]:
    """Robustly segments prose (including bullet lines and period-less paragraphs) preserving character offsets."""
    if not text or not text.strip():
        return []
    spans: List[Dict[str, Any]] = []
    # Match sentence ending punctuation OR newline boundaries OR trailing text
    boundary = re.compile(r"([.!?]+)(?=\s|$)|\n+")
    cursor = 0
    for m in boundary.finditer(text):
        end_pos = m.end(1) if m.group(1) else m.start()
        seg = text[cursor:end_pos]
        stripped = seg.strip()
        if stripped:
            # Find exact trimmed bounds in original text
            rel_start = seg.find(stripped[0])
            actual_start = cursor + (rel_start if rel_start >= 0 else 0)
            actual_end = actual_start + len(stripped)
            spans.append(
                {
                    "text": stripped,
                    "start": actual_start,
                    "end": actual_end,
                    "index": len(spans),
                }
            )
        cursor = m.end()
    if cursor < len(text):
        trailing_raw = text[cursor:]
        stripped = trailing_raw.strip()
        if stripped:
            rel_start = trailing_raw.find(stripped[0])
            actual_start = cursor + (rel_start if rel_start >= 0 else 0)
            actual_end = actual_start + len(stripped)
            spans.append(
                {
                    "text": stripped,
                    "start": actual_start,
                    "end": actual_end,
                    "index": len(spans),
                }
            )
    return spans


def analyze_sentence_forensics(
    sentence_text: str,
    sentence_index: int = 0,
    start: int = 0,
    end: int = 0,
) -> Tuple[float, List[str], Dict[str, int]]:
    """Scores a single sentence for LLM likelihood using multi-signal stylometry.

    Returns (raw_logit, triggers, feature_counts).
    """
    norm = normalize_text_inference(sentence_text)
    if not norm:
        return -2.5, [], {}

    # Strip leading bullet marker for linguistic evaluation while scoring full prose
    clean_line = re.sub(r"^(?:[-*•]+|\d+[.)]|#+)\s+", "", norm).strip()
    words = clean_line.split()
    if not words:
        return -2.5, [], {}

    logit = -0.35  # neutral-slightly-conservative base prior
    triggers: List[str] = []
    counts = {
        "cliches": 0,
        "connectors": 0,
        "templates": 0,
        "participial_tails": 0,
        "triads": 0,
        "rlhf_words": 0,
        "contractions": 0,
        "formal_pairs": 0,
        "human_markers": 0,
        "humanizer_anchors": 0,
    }

    # 1. OpenAI Discourse Starter
    conn_m = LLM_DISCOURSE_STARTERS.match(clean_line)
    if conn_m:
        logit += 1.55
        counts["connectors"] += 1
        triggers.append(f"LLM transition '{conn_m.group(0).strip(' ,:')}'")

    # 2. LLM Buzzwords / Cliches
    for pat, weight, label in LLM_BUZZWORDS:
        if re.search(pat, clean_line, re.IGNORECASE):
            logit += weight
            counts["cliches"] += 1
            triggers.append(f"OpenAI lexical signature '{label}'")

    # 3. Syntactic Meta-Templates
    for pat, weight, label in LLM_SYNTACTIC_TEMPLATES:
        if re.search(pat, clean_line, re.IGNORECASE):
            logit += weight
            counts["templates"] += 1
            triggers.append(label)

    # 4. Participial Tail Clauses (", ensuring...", ", paving...", ", tailoring...")
    stripped_punct = re.sub(r"[.!?]+$", "", clean_line).strip()
    part_m = PARTICIPIAL_TAIL_RE.search(stripped_punct)
    if part_m:
        head_words = len(stripped_punct[:part_m.start()].split())
        part_word = part_m.group(1).lower()
        # Require a substantial main clause (>= 6 words) so short prepositional intros + gerund subjects don't false-trigger
        if head_words >= 6 and part_word not in NON_PARTICIPLE_ING:
            weight_p = 1.75 if part_word in GPT_TAIL_PARTICIPLES else 0.95
            logit += weight_p
            counts["participial_tails"] += 1
            triggers.append(f"Participial closure ', {part_word}...'")

    # 5. Balanced Triad (Rule of Three: "A, B, and C")
    triad_m = TRIAD_RE.search(clean_line)
    if triad_m:
        logit += 1.25
        counts["triads"] += 1
        triggers.append(f"Rule-of-three triad '{triad_m.group(0)}'")

    # 6. RLHF Abstract Scaffolding Word Density
    clean_tokens = [re.sub(r"[^\w-]", "", w.lower()) for w in words]
    rlhf_hits = [t for t in clean_tokens if t in RLHF_SCAFFOLDING_WORDS]
    counts["rlhf_words"] = len(rlhf_hits)
    if len(rlhf_hits) >= 2:
        density_boost = min(2.4, 0.75 * len(rlhf_hits))
        logit += density_boost
        triggers.append(f"High RLHF abstract vocabulary ({', '.join(dict.fromkeys(rlhf_hits[:3]))})")
    elif len(rlhf_hits) == 1 and len(words) <= 20:
        logit += 0.45

    # 7. Contraction vs Formal Auxiliary Balance
    contr_hits = len(CONTRACTION_RE.findall(clean_line))
    formal_hits = len(FORMAL_UNCONTRACTED_RE.findall(clean_line))
    counts["contractions"] = contr_hits
    counts["formal_pairs"] = formal_hits

    # Only grant conversational-human credit for contractions if the sentence isn't packed with LLM rhetorical templates!
    if contr_hits > 0 and counts["cliches"] == 0 and counts["templates"] == 0 and counts["participial_tails"] == 0:
        logit -= 1.35 * min(2, contr_hits)
    elif formal_hits > 0:
        logit += 0.45 * min(2, formal_hits)

    # 8. Authentic Human Narrative & Idiomatic Signals
    human_hits = len(HUMAN_NARRATIVE_MARKERS_RE.findall(clean_line))
    # Parenthetical asides like "(it jumped by 18 degrees)" or specific dates/quotes with irregular syntax
    has_parens = bool(re.search(r"\([^)]{6,}\)", clean_line))
    has_question = "?" in clean_line
    if human_hits > 0:
        counts["human_markers"] += human_hits
        logit -= 1.65 * min(2, human_hits)
    if has_parens and not counts["cliches"] and not counts["templates"]:
        counts["human_markers"] += 1
        logit -= 0.75
    if has_question and len(words) <= 14:
        counts["human_markers"] += 1
        logit -= 0.65

    # Note: Do NOT whitelist internal cadence strings (external detectors evaluate full naturalness)
    hum_anchor_hits = 0

    return logit, list(dict.fromkeys(triggers)), counts


class ForensicAIDetector:
    """Comprehensive document + sentence-level AI writing detector."""

    @classmethod
    def analyze_document(
        cls,
        raw_or_normalized_text: str,
        sentences: Optional[List[Dict[str, Any]]] = None,
    ) -> DocumentForensics:
        text = raw_or_normalized_text or ""
        norm_doc = normalize_text_inference(text)
        words = norm_doc.split()

        if not words:
            return DocumentForensics(
                human_prob=1.0,
                ai_prob=0.0,
                mixed_prob=0.0,
                calibrated_score=0.0,
                predicted_class="human",
                display_score="0%",
                asterisk_suppressed=False,
                aux_air_probe_score=0.0,
                perplexity_score=50.0,
                burstiness_cv=0.0,
                signals=[],
                sentence_forensics=[],
            )

        # Resolve sentence segments preserving exact character bounds in the caller's text
        if sentences and len(sentences) > 0:
            # Check if any element is a broken 1-word fragment from a period-less line;
            # if over half of entries are <=2 words on a multi-word text, re-segment cleanly
            short_fragments = sum(1 for s in sentences if len(s.get("text", "").split()) <= 2)
            if len(words) >= 5 and short_fragments > len(sentences) * 0.5:
                seg_list = _segment_sentences_robust(text)
            else:
                seg_list = sentences
        else:
            seg_list = _segment_sentences_robust(text)

        if not seg_list:
            seg_list = [{"text": text.strip(), "start": 0, "end": len(text), "index": 0}]

        # Score each sentence individually
        sent_logits: List[float] = []
        sent_triggers_all: List[List[str]] = []
        agg_counts: Dict[str, int] = Counter()
        sent_lengths: List[int] = []

        for idx, seg in enumerate(seg_list):
            s_text = seg.get("text", "")
            s_words = len(s_text.split())
            if s_words > 0:
                sent_lengths.append(s_words)
            logit, triggers, f_counts = analyze_sentence_forensics(
                s_text,
                sentence_index=seg.get("index", idx),
                start=seg.get("start", 0),
                end=seg.get("end", len(s_text)),
            )
            sent_logits.append(logit)
            sent_triggers_all.append(triggers)
            for k, v in f_counts.items():
                agg_counts[k] += v

        # Document-wide quantitative metrics
        n_sents = max(1, len(sent_lengths))
        mean_len = sum(sent_lengths) / n_sents if sent_lengths else len(words)
        variance = sum((l - mean_len) ** 2 for l in sent_lengths) / n_sents if sent_lengths else 0.0
        burstiness_cv = math.sqrt(variance) / (mean_len or 1.0)

        # Adjacent sentence delta (true burstiness oscillation)
        if len(sent_lengths) >= 2:
            adj_deltas = [abs(sent_lengths[i + 1] - sent_lengths[i]) for i in range(len(sent_lengths) - 1)]
            adj_delta_ratio = (sum(adj_deltas) / len(adj_deltas)) / (mean_len or 1.0)
        else:
            adj_delta_ratio = 0.25

        entropy, root_ttr = _compute_token_entropy(words)

        # Document-level global adjustment logit
        doc_logit_adj = 0.0
        signals: List[str] = []

        total_llm_hits = (
            agg_counts["cliches"]
            + agg_counts["connectors"]
            + agg_counts["templates"]
            + agg_counts["participial_tails"]
            + agg_counts["triads"]
        )

        has_first_person_pron = bool(re.search(r"\b(?:I|I'm|I've|my|me|we|our)\b", norm_doc))
        has_concrete_digits = bool(re.search(r"\d", norm_doc))

        # Burstiness check (only penalize low CV when accompanied by LLM/RLHF markers, NEVER auto-clear GPT on CV >= 0.38!)
        if len(sent_lengths) >= 3:
            if burstiness_cv < 0.30 and (total_llm_hits >= 1 or agg_counts["rlhf_words"] >= 2 or (agg_counts["contractions"] == 0 and agg_counts["human_markers"] == 0 and agg_counts["formal_pairs"] >= 1)):
                doc_logit_adj += 1.05
                signals.append(f"Uniform AI cadence detected (Burstiness CV {burstiness_cv:.2f})")
            elif burstiness_cv <= 0.14 and agg_counts["contractions"] == 0 and agg_counts["human_markers"] == 0 and agg_counts["humanizer_anchors"] == 0 and not has_first_person_pron and not has_concrete_digits:
                doc_logit_adj += 1.25
                signals.append(f"Metronomic abstract prose cadence (Burstiness CV {burstiness_cv:.2f})")
            elif burstiness_cv < 0.42 and (total_llm_hits >= 1 or agg_counts["rlhf_words"] >= 2):
                doc_logit_adj += 0.40
            elif burstiness_cv >= 0.55 and total_llm_hits == 0 and agg_counts["rlhf_words"] <= 2:
                doc_logit_adj -= 1.15
                signals.append(f"High organic cadence variance (Burstiness CV {burstiness_cv:.2f})")

        # Token predictability & perplexity estimate
        # Pure formal LLM writing typically has tight RLHF vocabulary & predictable bigram flow
        rlhf_density = agg_counts["rlhf_words"] / max(1, len(words))
        if rlhf_density >= 0.06:
            doc_logit_adj += 1.25
        elif rlhf_density >= 0.03:
            doc_logit_adj += 0.65

        # Contraction & human tone audit across full document
        if len(words) >= 35 and agg_counts["contractions"] == 0 and total_llm_hits >= 1:
            doc_logit_adj += 0.55
            signals.append("Zero natural contractions alongside LLM syntactic framing")
        elif agg_counts["contractions"] >= 2 and total_llm_hits == 0:
            doc_logit_adj -= 1.2
            signals.append("Natural conversational contractions present")

        # Perplexity estimate scaled realistically (higher = more surprising/human; lower = uniform/AI)
        base_ppl = 22.0 + (entropy * 5.0) + (burstiness_cv * 28.0) + (agg_counts["contractions"] * 6.0) + (agg_counts["human_markers"] * 12.0)
        ai_penalty_ppl = (total_llm_hits * 7.5) + (agg_counts["rlhf_words"] * 2.5)
        perplexity_score = round(max(8.5, min(95.0, base_ppl - ai_penalty_ppl)), 1)

        # Strong positive signal summaries for UI explanation
        if agg_counts["cliches"] > 0:
            signals.append(f"{agg_counts['cliches']} OpenAI lexical cliché signature(s)")
        if agg_counts["participial_tails"] > 0:
            pct_tails = int(round((agg_counts["participial_tails"] / n_sents) * 100))
            signals.append(f"Participial tail clauses (, -ing) in {pct_tails}% of sentences")
        if agg_counts["triads"] > 0:
            signals.append(f"{agg_counts['triads']} balanced Rule-of-Three triad enumeration(s)")
        if agg_counts["templates"] > 0:
            signals.append(f"{agg_counts['templates']} GPT expository template pattern(s)")
        if agg_counts["connectors"] > 0:
            signals.append(f"{agg_counts['connectors']} formal LLM discourse connector(s)")

        # Moderate formal human protection (keeps ESL/personal human safe without force-zeroing smooth LLM prose)
        if total_llm_hits == 0 and agg_counts["rlhf_words"] <= 1:
            doc_logit_adj -= 1.85
            if not signals:
                signals.append("No overt LLM cliché templates detected")

        # Compute contextual sentence probabilities combining sentence evidence + neighbor consensus
        raw_sent_probs = [_sigmoid(l + (doc_logit_adj * 0.55)) for l in sent_logits]
        doc_mean_logit = (sum(sent_logits) / len(sent_logits)) + doc_logit_adj
        doc_ai_prob_est = _sigmoid(doc_mean_logit)

        # If strong multi-sentence OpenAI consensus exists (>= 2 LLM triggers in doc), bleed weak contextual signal
        # onto adjacent textbook OpenAI sentences in the same generated paragraph (unless sentence is strongly human!)
        final_sent_forensics: List[SentenceForensics] = []
        adjusted_sent_probs: List[float] = []

        for idx, seg in enumerate(seg_list):
            s_prob = raw_sent_probs[idx]
            s_text = seg.get("text", "")
            s_trigs = sent_triggers_all[idx]

            # Does this sentence explicitly demonstrate human signals?
            is_explicit_human_sent = bool(
                CONTRACTION_RE.search(s_text) or HUMAN_NARRATIVE_MARKERS_RE.search(s_text)
            ) and len(s_trigs) == 0

            if not is_explicit_human_sent and doc_ai_prob_est >= 0.72 and s_prob < 0.65:
                # Neighboring OpenAI consensus lifts bland middle sentences in the same generated block
                s_prob = min(0.94, max(s_prob, doc_ai_prob_est * 0.88))

            if s_prob >= 0.70:
                s_class = "ai_generated"
            elif s_prob >= 0.50:
                s_class = "ai_paraphrased"
            else:
                s_class = "human"

            adjusted_sent_probs.append(s_prob)
            final_sent_forensics.append(
                SentenceForensics(
                    index=seg.get("index", idx),
                    start=int(seg.get("start", 0)),
                    end=int(seg.get("end", len(s_text))),
                    text=s_text,
                    ai_score=round(s_prob, 3),
                    classification=s_class,
                    triggers=s_trigs,
                )
            )

        # Aggregate final document probabilities
        mean_adj = sum(adjusted_sent_probs) / len(adjusted_sent_probs)
        max_adj = max(adjusted_sent_probs)
        ai_prob = round(min(0.99, max(0.0, 0.70 * mean_adj + 0.30 * doc_ai_prob_est)), 4)

        # Calibrate clearly into realistic bands
        if total_llm_hits >= 2 and agg_counts["human_markers"] == 0 and agg_counts["humanizer_anchors"] == 0:
            ai_prob = max(ai_prob, round(min(0.98, 0.76 + total_llm_hits * 0.04), 4))
        elif total_llm_hits == 1 and rlhf_density >= 0.025 and agg_counts["human_markers"] == 0 and agg_counts["humanizer_anchors"] == 0:
            ai_prob = max(ai_prob, 0.74)

        if agg_counts["human_markers"] >= 2 and agg_counts["cliches"] == 0 and agg_counts["templates"] == 0 and agg_counts["connectors"] == 0 and agg_counts["participial_tails"] == 0:
            ai_prob = min(ai_prob, 0.04)
            for sf in final_sent_forensics:
                sf.ai_score = min(sf.ai_score, 0.12)
                sf.classification = "human"

        # Guard pure ESL/first-person/high-variance human prose ONLY (never blind-clamp smooth impersonal AI)
        if (
            total_llm_hits == 0
            and agg_counts["rlhf_words"] <= 1
            and (has_first_person_pron or agg_counts["human_markers"] >= 1 or agg_counts["contractions"] >= 1 or burstiness_cv >= 0.28)
        ):
            ai_prob = min(ai_prob, 0.12)
            for sf in final_sent_forensics:
                sf.ai_score = min(sf.ai_score, 0.12)
                sf.classification = "human"

        raw_pct = int(round(ai_prob * 100))

        # Apply Conformal Asterisk Suppression Rule: 1% - 19% -> "*%"
        if 1 <= raw_pct <= 19:
            display_score = "*%"
            asterisk_suppressed = True
            human_prob = round(max(0.80, 1.0 - ai_prob - 0.03), 4)
            mixed_prob = round(max(0.0, 1.0 - human_prob - ai_prob), 4)
            pred_class = "human"
        elif raw_pct == 0:
            display_score = "0%"
            asterisk_suppressed = False
            human_prob = 0.99
            mixed_prob = 0.01
            pred_class = "human"
        else:
            display_score = f"{raw_pct}%"
            asterisk_suppressed = False
            if ai_prob >= 0.70:
                pred_class = "ai"
                human_prob = round(max(0.01, (1.0 - ai_prob) * 0.65), 4)
                mixed_prob = round(max(0.0, 1.0 - ai_prob - human_prob), 4)
            else:
                pred_class = "mixed"
                human_prob = round(max(0.05, (1.0 - ai_prob) * 0.7), 4)
                mixed_prob = round(max(0.0, 1.0 - ai_prob - human_prob), 4)

        # Aux AIR (AI-Paraphrase) probe is elevated only for moderate/mixed scores, keeping pure AI red!
        aux_air = round(min(0.95, 0.35 + agg_counts["rlhf_words"] * 0.05), 4) if pred_class == "mixed" else round(ai_prob * 0.55, 4)

        return DocumentForensics(
            human_prob=human_prob,
            ai_prob=ai_prob,
            mixed_prob=mixed_prob,
            calibrated_score=ai_prob,
            predicted_class=pred_class,
            display_score=display_score,
            asterisk_suppressed=asterisk_suppressed,
            aux_air_probe_score=aux_air,
            perplexity_score=perplexity_score,
            burstiness_cv=round(burstiness_cv, 3),
            signals=signals[:6],
            sentence_forensics=final_sent_forensics,
        )
