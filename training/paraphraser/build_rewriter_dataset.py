"""SFT & DPO Dataset Builder for Custom Classroom Paraphraser & Humanizer (Qwen2.5 LoRA).

Generates ChatML preference triplets (prompt, chosen, rejected) grounded in
NLI factual parity, Freeze Words lock preservation, citation retention, and
anti-AI cadence diversity across registers (academic, professional, editorial).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DATA_DIR = _PROJECT_ROOT / "data"

TRIPLETS: List[Dict] = [
    {
        "task_type": "humanize",
        "register": "academic",
        "level": 3,
        "freeze_words": ["Conformal prediction", "2024", "95%"],
        "source": (
            "Conformal prediction provides distribution-free finite-sample guarantees for predictive inference in 2024. "
            "Furthermore, leveraging rigorous validation achieves 95% empirical coverage, ensuring reliable decision-making "
            "across global healthcare institutions."
        ),
        "chosen": (
            "Conformal prediction gives statistical workflows finite-sample error bounds without strong distributional assumptions in 2024. "
            "With careful validation splits, teams hit 95% empirical coverage. That reliability helps hospital analytics groups make "
            "safer deployment calls."
        ),
        "rejected": (
            "In empirical practice, Conformal prediction provides distribution-free finite-sample assurances for inferential deduction in 2024. "
            "Moreover, harnessing meticulous evaluation fosters 95% coverage, underscoring the intricate tapestry of healthcare."
        ),
    },
    {
        "task_type": "humanize",
        "register": "professional",
        "level": 3,
        "freeze_words": ["GDPR", "PostgreSQL"],
        "source": (
            "Artificial intelligence has fundamentally transformed how modern enterprises process complex datasets, allowing "
            "organizations to streamline workflows while maintaining strict GDPR compliance across PostgreSQL clusters."
        ),
        "chosen": (
            "Enterprise teams handle large data pipelines far differently today thanks to modern automation. "
            "Engineers can simplify day-to-day workflows while still enforcing strict GDPR deletion rules across their PostgreSQL clusters."
        ),
        "rejected": (
            "Artificial intelligence seamlessly revolutionizes enterprise data ecosystems, empowering stakeholders to leverage "
            "PostgreSQL frameworks while meticulously safeguarding GDPR governance across dynamic landscapes."
        ),
    },
    {
        "task_type": "humanize",
        "register": "editorial",
        "level": 3,
        "freeze_words": [],
        "source": (
            "When evaluating automated content pipelines, it's important to recognize that efficiency isn't merely about "
            "speed—it's about balancing precision, context, and human oversight. Taken together, a thoughtful architecture "
            "bridges the gap between rapid iteration and long-term reliability."
        ),
        "chosen": (
            "Automated writing tools are tempting purely for speed, yet speed alone creates cleanup work later. "
            "Real teams still have to pair fast generation with fact checks and editorial judgment. "
            "Good pipelines are built around that review loop from day one."
        ),
        "rejected": (
            "When assessing automated pipelines, it is pivotal to note that efficiency isn't merely velocity—it underscores precision, "
            "context, and oversight, showcasing a multifaceted approach that fosters seamless reliability."
        ),
    },
    {
        "task_type": "paraphrase",
        "register": "academic",
        "level": 2,
        "freeze_words": ["Smith et al., 2024", "34.5%", "1,200"],
        "source": (
            "According to recent findings (Smith et al., 2024), the proposed sparse encoder demonstrated a 34.5% error "
            "reduction across 1,200 student essays while preserving topic alignment."
        ),
        "chosen": (
            "Experiments reported by Smith et al., 2024 showed that the sparse encoder lowered error rates by 34.5% "
            "across a cohort of 1,200 student essays without distorting topical focus."
        ),
        "rejected": (
            "According to Smith et al., 2024, the encoder eliminated nearly half of all mistakes across over 1,000 papers "
            "while revolutionizing writing assessment."
        ),
    },
    {
        "task_type": "paraphrase",
        "register": "academic",
        "level": 3,
        "freeze_words": ["may", "p < 0.05"],
        "source": (
            "Preliminary clinical results suggest that structured peer review may improve draft clarity in undergraduate "
            "lab reports (p < 0.05)."
        ),
        "chosen": (
            "Early trial data indicate structured peer feedback may raise writing clarity across undergraduate lab submissions (p < 0.05)."
        ),
        "rejected": (
            "Clinical research definitely proves that peer review will always guarantee clear lab writing without statistical doubt."
        ),
    },
]


def _format_prompt(item: Dict) -> str:
    fw = ", ".join(item["freeze_words"]) if item["freeze_words"] else "None"
    return (
        f"Task: {item['task_type']} | Register: {item['register']} | Level: L{item['level']}\n"
        f"Mandatory Freeze Words (keep exact): {fw}\n"
        f"Preserve every number, percentage, date, citation, and uncertainty qualifier verbatim. Output ONLY the rewritten prose.\n\n"
        f"Input:\n{item['source']}"
    )


def _try_load_hf_humanizer_pairs(max_rows: int = 250) -> List[Dict]:
    """Optionally fetches open redistributable (AI draft -> human original) pairs when datasets is installed."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError:
        return []

    extra_rows: List[Dict] = []
    for ds_name, cfg, split, in_col, out_col in [
        ("jialinyyzz/humanizer-data", "rewrite_sft", "redistributable", "draft", "original"),
        ("gohumanize/gohumanize-open-humanizer-dataset", "default", "train", "input", "output"),
    ]:
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            taken = 0
            for row in ds:
                src = str(row.get(in_col, "")).strip()
                tgt = str(row.get(out_col, "")).strip()
                if 20 <= len(src.split()) <= 260 and 20 <= len(tgt.split()) <= 260:
                    extra_rows.append(
                        {
                            "task_type": "humanize",
                            "register": "editorial",
                            "level": 3,
                            "freeze_words": [],
                            "source": src,
                            "chosen": tgt,
                            "rejected": src,
                        }
                    )
                    taken += 1
                if taken >= max_rows:
                    break
        except Exception:
            continue
    return extra_rows


def build_rewriter_datasets(
    out_dir: Path = _DATA_DIR,
    repeat: int = 8,
    include_hf_humanizer: bool = False,
    hf_max_rows: int = 250,
) -> Dict[str, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_rows: List[Dict] = []
    dpo_rows: List[Dict] = []

    all_triplets = list(TRIPLETS)
    if include_hf_humanizer:
        all_triplets.extend(_try_load_hf_humanizer_pairs(max_rows=hf_max_rows))

    for rep_idx in range(repeat):
        for idx, item in enumerate(all_triplets):
            if rep_idx > 0 and idx >= len(TRIPLETS):
                continue
            prompt = _format_prompt(item)
            sft_rows.append(
                {
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a natural humanizing editor and precise paraphraser preserving all facts and Freeze Words.",
                        },
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": item["chosen"]},
                    ]
                }
            )
            dpo_rows.append(
                {
                    "prompt": prompt,
                    "chosen": item["chosen"],
                    "rejected": item["rejected"],
                    "freeze_words": item["freeze_words"],
                    "source": item["source"],
                    "task_type": item["task_type"],
                }
            )

    def _dump(p: Path, rows: List[Dict]) -> None:
        with p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    _dump(out_dir / "rewriter_sft.jsonl", sft_rows)
    _dump(out_dir / "rewriter_dpo.jsonl", dpo_rows)
    return {"sft": len(sft_rows), "dpo": len(dpo_rows)}


def main():
    parser = argparse.ArgumentParser(description="Build SFT and DPO datasets for custom Qwen2.5 rewriter.")
    parser.add_argument("--repeat", type=int, default=8)
    parser.add_argument("--include_hf_humanizer", action="store_true")
    parser.add_argument("--hf_max_rows", type=int, default=250)
    args = parser.parse_args()
    counts = build_rewriter_datasets(
        repeat=args.repeat,
        include_hf_humanizer=args.include_hf_humanizer,
        hf_max_rows=args.hf_max_rows,
    )
    print(f"Built rewriter datasets under {_DATA_DIR}: {counts}")


if __name__ == "__main__":
    main()
