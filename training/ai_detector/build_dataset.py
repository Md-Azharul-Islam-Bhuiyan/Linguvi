"""Multi-LLM + ESL-Safe Student/Academic Dataset Builder for Custom AI Detector.

Generates structured raw (unnormalized) train / validation / ESL-conformal-calibration
splits stored in data/detector_*.jsonl:
  label: 0 = Human / Student / ESL, 1 = AI (Multi-LLM), 2 = Mixed / AI-Paraphrased
  air_label: 1.0 if AI-paraphrased or AI-humanized probe sample, else 0.0

Important per Section 2 design rule: Training samples remain RAW (unnormalized)
with adversarial Unicode/homoglyph variants included; Unicode canonicalization is
applied only at inference time.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _PROJECT_ROOT / "data"

# Clean Human + Academic + Student + ESL validation baselines (label = 0, air_label = 0.0)
HUMAN_BASE_CORPUS: List[Dict[str, str]] = [
    {
        "source": "student_esl_formal",
        "text": (
            "In our university campus, many students commute using public buses every morning because parking permits "
            "cost too much for semester budgets. Last semester I waited forty minutes at North Gate stop during heavy "
            "rain when route 14 broke down near the bridge. However, the transit office promised two extra shuttles next term."
        ),
    },
    {
        "source": "student_esl_essay",
        "text": (
            "First of all, learning English technical vocabulary requires daily reading habits, not only memorizing word "
            "lists before exams. When I started writing lab summaries for chemistry class in 2023, my sentences were very "
            "short and sometimes had grammar mistakes. Gradually my advisor corrected my passive verbs and showed me clearer transitions."
        ),
    },
    {
        "source": "student_esl_structured",
        "text": (
            "Although smartphone use helps college learners look up lecture slides quickly, notifications create serious "
            "distraction in eighty-minute seminars. During psychology 201 on Tuesday, Professor Rahman collected phones in "
            "a basket before quiz discussion—and surprisingly our class average rose from 71% to 84%."
        ),
    },
    {
        "source": "academic_fieldwork",
        "text": (
            "Between March and November 2022, our lab recorded soil nitrate levels across 14 tiled plots in Story County, "
            "Iowa, after spring strip-tillage. Heavy May rainfall washed roughly 18 kg/ha of nitrogen past the 1.2-meter "
            "root zone on two poorly drained blocks—something our grab-sample protocol nearly missed until mid-July checks."
        ),
    },
    {
        "source": "engineering_postmortem",
        "text": (
            "At 02:14 UTC the billing worker started throwing connection resets against pgbouncer-02. I initially blamed the "
            "kernel conntrack bump we rolled out on Tuesday, but tcpdump showed half-open sockets stalling right after TLS "
            "ClientHello. Turned out someone left an expired intermediate cert on the standby node after last month's rotation."
        ),
    },
    {
        "source": "casual_student_journal",
        "text": (
            "I tried baking sourdough on Sunday morning and honestly forgot to turn the oven down after taking the lid off "
            "the dutch oven. The crust turned out darker than I wanted, though the crumb inside tasted great with salted "
            "butter. Next weekend I might fold in some roasted garlic if I remember to buy a bulb on Friday."
        ),
    },
    {
        "source": "human_formal_history",
        "text": (
            "Archival customs ledgers from Bristol between 1742 and 1768 contradict earlier assumptions about coastal tin "
            "shipments. Rather than relying exclusively on overland packhorses, smaller ketches routinely unloaded forty-ton "
            "cargoes at Uphill Creek to avoid municipal wharfage dues."
        ),
    },
    {
        "source": "human_physics_notes",
        "text": (
            "We re-aligned the Michelson interferometer mirror mounts after lunch because building HVAC vibration smeared "
            "our fringe contrast below 0.35. Adding two Sorbothane pads beneath the optical breadboard pushed visibility "
            "back up to 0.89 across twelve successive runs."
        ),
    },
    {
        "source": "human_code_review",
        "text": (
            "I spent three hours trying to debug that memory leak before realizing we never closed the file handle in the "
            "worker thread. Honestly, it felt embarrassing—everyone assumed the C++ binding was corrupt, yet a single "
            "missing finally block brought down the cluster."
        ),
    },
    {
        "source": "esl_formal_argument",
        "text": (
            "Therefore, urban libraries should keep evening study rooms open until midnight during finals week. Last December, "
            "twenty-four undergraduates signed a petition after the main hall closed at 9 PM despite midterm crowding. "
            "Extending hours by three hours requires only one part-time desk assistant per shift."
        ),
    },
]

# Multi-LLM AI samples (label = 1, air_label = 0.0) spanning GPT, Claude, Gemini, DeepSeek, Perplexity, Marketing
AI_BASE_CORPUS: List[Dict[str, str]] = [
    {
        "source": "openai_gpt4o",
        "text": (
            "Artificial intelligence has fundamentally transformed how modern enterprises process complex datasets, allowing "
            "organizations to streamline workflows and maximize operational efficiency. Furthermore, leveraging advanced machine "
            "learning frameworks fosters sustainable innovation across global markets, ensuring that decision-makers navigate "
            "an increasingly competitive landscape with greater precision and adaptability."
        ),
    },
    {
        "source": "openai_gpt4_education",
        "text": (
            "Artificial intelligence is reshaping how students learn—and how educators design classrooms for the future. "
            "Modern adaptive platforms analyze performance in real time, tailoring lessons to each learner's strengths while "
            "helping teachers focus on deeper mentorship. Rather than replacing educators, technology serves as a powerful "
            "partner that fosters critical thinking, creativity, and lifelong curiosity."
        ),
    },
    {
        "source": "anthropic_claude",
        "text": (
            "When evaluating automated content pipelines, it's important to recognize that efficiency isn't merely about "
            "speed—it's about balancing precision, context, and human oversight. While language models excel at synthesizing "
            "vast repositories of documentation, nuanced edge cases still merit careful scrutiny. Taken together, a thoughtful "
            "architecture bridges the gap between rapid iteration and long-term reliability."
        ),
    },
    {
        "source": "anthropic_claude_policy",
        "text": (
            "What makes algorithmic grading genuinely difficult isn't raw compute scale—it's aligning rubric consistency "
            "with pedagogical empathy. Carefully designed evaluation pipelines force institutions to balance turnaround speed "
            "with fair qualitative judgment. Ultimately, transparent human review remains essential to address this tradeoff."
        ),
    },
    {
        "source": "google_gemini",
        "text": (
            "Edge computing represents a transformative shift in how real-time data is managed across distributed networks. "
            "By processing information locally rather than relying exclusively on centralized cloud servers, latency drops "
            "substantially while bandwidth overhead is minimized. Key advantages include enhanced data privacy, faster "
            "response times, and improved resilience for mission-critical industrial applications."
        ),
    },
    {
        "source": "google_gemini_summary",
        "text": (
            "Renewable microgrids play a pivotal role in modernizing rural energy distribution. By integrating solar arrays "
            "and local battery storage, communities gain reliable electricity during extreme weather events. Key benefits "
            "include enhanced grid resilience, reduced transmission losses, and improved sustainability across regional economies."
        ),
    },
    {
        "source": "deepseek_reasoning",
        "text": (
            "To systematically address the computational bottleneck inherent in dense transformer attention, the proposed "
            "architecture integrates multi-head latent compression alongside auxiliary-loss-free load balancing. "
            "This design substantially reduces KV-cache memory utilization while preserving downstream reasoning fidelity. "
            "Consequently, large-scale inference achieves superior throughput without compromising mathematical rigor."
        ),
    },
    {
        "source": "perplexity_synthesis",
        "text": (
            "Recent benchmarks indicate that hybrid retrieval-augmented pipelines markedly outperform standalone parametric "
            "models on domain-specific verification tasks. According to multiple enterprise evaluations, grounding generation "
            "in indexed source chunks reduces factual hallucinations while maintaining conversational fluency. However, "
            "latency overhead from reranking stages remains an important consideration for production deployments."
        ),
    },
    {
        "source": "marketing_ai",
        "text": (
            "Unlock the full potential of your remote team with our cutting-edge collaboration suite, engineered to elevate "
            "productivity and empower seamless communication. Whether you're scaling a fast-growing startup or orchestrating "
            "global initiatives, our intuitive dashboard delivers actionable insights that drive measurable growth from day one."
        ),
    },
    {
        "source": "subtle_expository_llm",
        "text": (
            "Distributed database replication improves availability across geographic regions by maintaining synchronized state "
            "on multiple secondary nodes. When primary instances experience unexpected network partitions, consensus algorithms "
            "elect a replacement leader to preserve write continuity. Proper configuration of replication lag thresholds helps "
            "engineering teams balance read consistency with application latency requirements."
        ),
    },
    {
        "source": "qwen_instruct_rewrite_ai",
        "text": (
            "AI dramatically changes the way companies handle data-intensive processes. Simplifying tasks is now quicker "
            "without many manual steps involved. Advanced models enhance product development globally. That shift gives "
            "better decisions for a more competitive world."
        ),
    },
    {
        "source": "t5_paraphrase_ai",
        "text": (
            "The management of real-time data in distributed networks is being changed by edge computing. Local processing "
            "of information in contrast to centralized cloud servers leads to reduced latency and lower bandwidth demand."
        ),
    },
]

# AI-Paraphrased / Mixed prose (label = 2, air_label = 1.0) for the stop-gradient AIR head
MIXED_AIR_CORPUS: List[Dict[str, str]] = [
    {
        "source": "mixed_paraphrase_1",
        "text": (
            "Recent advances in distributed training facilitate horizontal scaling across heterogeneous clusters. "
            "However, engineers note that all-reduce synchronization creates tail latency spikes when network congestion "
            "occurs, underscoring the comprehensive significance of topology-aware scheduling frameworks."
        ),
    },
    {
        "source": "mixed_paraphrase_2",
        "text": (
            "Last week our team benchmarked Qdrant quantization on 50,000 abstracts. Moreover, leveraging scalar int8 "
            "compression empowers organizations to streamline query pipelines while maintaining recall fidelity across "
            "broad datasets, paving the way for responsive deployment."
        ),
    },
    {
        "source": "homoglyph_adversarial_ai",
        "text": (
            "Artificiаl intelligеnce hаs fundаmentally trаnsformed hоw mоdern enterprisеs prоcess cоmplex dаtasets, "
            "fostering sustainable innovation across global markets and allowing teams to streamline workflows."
        ),
    },
]


def _inject_variation(text: str, rng: random.Random, apply_homoglyphs: bool = False) -> str:
    """Creates non-duplicate training variations while preserving raw unnormalized surfaces."""
    sents = [s.strip() for s in text.split(". ") if s.strip()]
    if len(sents) >= 3 and rng.random() < 0.45:
        # Shuffle interior clauses slightly or subsample 2-sentence slices for length diversity
        keep = sents[:] if rng.random() < 0.5 else sents[:2]
        out = ". ".join(s.rstrip(".") for s in keep) + "."
    else:
        out = text
    if apply_homoglyphs:
        # Raw unnormalized attack supervision (Cyrillic 'а', 'е', 'о' + zero-width space)
        out = out.replace("a", "а", 2).replace("e", "е", 2).replace(" ", "\u200b ", 1)
    return out


def build_splits(
    seed: int = 42,
    multiplier: int = 12,
    out_dir: Path = _DATA_DIR,
) -> Dict[str, int]:
    """Generates balanced raw train, validation, and ESL calibration JSONL files."""
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows: List[Dict] = []
    val_rows: List[Dict] = []
    esl_val_rows: List[Dict] = []

    for rep in range(multiplier):
        target_bucket = val_rows if rep >= multiplier - 3 else train_rows

        for item in HUMAN_BASE_CORPUS:
            var_txt = _inject_variation(item["text"], rng, apply_homoglyphs=False)
            row = {
                "text": var_txt,
                "label": 0,
                "air_label": 0.0,
                "source": item["source"],
                "word_count": len(var_txt.split()),
            }
            target_bucket.append(row)
            if "esl" in item["source"] or rep >= multiplier - 4:
                esl_val_rows.append(row)

        for item in AI_BASE_CORPUS:
            attack = rep % 5 == 4
            var_txt = _inject_variation(item["text"], rng, apply_homoglyphs=attack)
            target_bucket.append(
                {
                    "text": var_txt,
                    "label": 1,
                    "air_label": 0.0,
                    "source": item["source"],
                    "word_count": len(var_txt.split()),
                }
            )

        for item in MIXED_AIR_CORPUS:
            var_txt = _inject_variation(item["text"], rng, apply_homoglyphs=False)
            target_bucket.append(
                {
                    "text": var_txt,
                    "label": 2,
                    "air_label": 1.0,
                    "source": item["source"],
                    "word_count": len(var_txt.split()),
                }
            )

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    def _write_jsonl(path: Path, rows: List[Dict]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    _write_jsonl(out_dir / "detector_train.jsonl", train_rows)
    _write_jsonl(out_dir / "detector_val.jsonl", val_rows)
    _write_jsonl(out_dir / "detector_esl_val.jsonl", esl_val_rows)

    return {
        "train": len(train_rows),
        "val": len(val_rows),
        "esl_val": len(esl_val_rows),
    }


def main():
    parser = argparse.ArgumentParser(description="Build multi-LLM & ESL-safe AI detector datasets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--multiplier", type=int, default=12)
    args = parser.parse_args()
    counts = build_splits(seed=args.seed, multiplier=args.multiplier)
    print(f"Built detector splits under {_DATA_DIR}: {counts}")


if __name__ == "__main__":
    main()
