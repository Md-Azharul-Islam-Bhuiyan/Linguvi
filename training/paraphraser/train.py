"""Paraphraser Composite Reward Training Scaffold.

Implements verifiable composite rewards:
R = 0.35 * R_nli + 0.25 * R_bertscore + 0.20 * R_diversity + 0.10 * R_mode + 0.10 * R_freeze
"""

from typing import List, Dict, Any
import torch


def compute_composite_reward(
    nli_score: float,
    bertscore_f1: float,
    diversity_jaccard_distance: float,
    mode_classifier_prob: float,
    freeze_word_match_ratio: float,
) -> float:
    """Calculates weighted composite RL reward."""
    r = (
        0.35 * nli_score
        + 0.25 * bertscore_f1
        + 0.20 * diversity_jaccard_distance
        + 0.10 * mode_classifier_prob
        + 0.10 * freeze_word_match_ratio
    )
    return round(r, 4)


def evaluate_sample_reward(
    source: str,
    rewritten: str,
    freeze_words: List[str],
    target_mode: str,
) -> Dict[str, float]:
    """Helper computing reward components for a sample pair."""
    # Freeze words exact match
    fw_matches = sum(1 for fw in freeze_words if fw in rewritten)
    fw_ratio = fw_matches / len(freeze_words) if freeze_words else 1.0

    # Lexical diversity: 1 - Jaccard overlap
    src_set = set(source.lower().split())
    tgt_set = set(rewritten.lower().split())
    jaccard = len(src_set & tgt_set) / len(src_set | tgt_set) if (src_set | tgt_set) else 0.0
    diversity = 1.0 - jaccard

    # Mock NLI and BertScore proxies
    nli = 0.95 if fw_ratio == 1.0 else 0.70
    bertscore = 0.88
    mode_prob = 0.92

    total_reward = compute_composite_reward(
        nli_score=nli,
        bertscore_f1=bertscore,
        diversity_jaccard_distance=diversity,
        mode_classifier_prob=mode_prob,
        freeze_word_match_ratio=fw_ratio,
    )

    return {
        "reward_total": total_reward,
        "nli": nli,
        "bertscore": bertscore,
        "diversity": diversity,
        "mode_prob": mode_prob,
        "freeze_word_ratio": fw_ratio,
    }
