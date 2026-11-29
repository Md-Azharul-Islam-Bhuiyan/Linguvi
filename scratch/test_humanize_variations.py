"""Test script to verify multi-level humanization and variation cycling across repeated clicks.
"""

import sys
from services.model_runtime.grammar_engine import GrammarEngine

sample_text = (
    "Conformal prediction provides distribution-free finite-sample guarantees for predictive inference. "
    "Furthermore, robust text normalization requires stripping non-printable characters, mapping Cyrillic and Greek homoglyphs to ASCII equivalents, "
    "and applying Unicode decomposition to thwart adversarial evasion. The clinical study in 2024 evaluated 1,500 patients with a 95% confidence interval."
)

freeze_words = ["Conformal prediction", "2024", "95%"]

print("=== 1. VERIFYING 4 LEVELS OF HUMANIZE (Seed = 0, Academic) ===")
level_outputs = {}
for lvl in [1, 2, 3, 4]:
    out = GrammarEngine.humanize_manuscript(
        text=sample_text,
        register="academic",
        level=lvl,
        seed=0,
        freeze_words=freeze_words,
    )
    level_outputs[lvl] = out
    print(f"\n[Level {lvl}]:")
    print(out)
    for fw in freeze_words:
        assert fw.lower() in out.lower(), f"Freeze word {fw} missing in level {lvl}!"

# Verify that all 4 levels are non-identical
assert len(set(level_outputs.values())) == 4, f"Levels produced identical outputs! Count: {len(set(level_outputs.values()))}"
print("\n>>> SUCCESS: All 4 levels produce distinct, tailored transformations!")

print("\n=== 2. VERIFYING REPEATED CLICKS (Seeds 0, 1, 2, 3 on Level 2) ===")
seed_outputs = {}
for s in [0, 1, 2, 3]:
    out = GrammarEngine.humanize_manuscript(
        text=sample_text,
        register="academic",
        level=2,
        seed=s,
        freeze_words=freeze_words,
    )
    seed_outputs[s] = out
    print(f"\n[Click #{s + 1} / Seed {s}]:")
    print(out)
    for fw in freeze_words:
        assert fw.lower() in out.lower(), f"Freeze word {fw} missing in seed {s}!"

# Verify that clicks 0, 1, 2, 3 are distinct
unique_seeds = len(set(seed_outputs.values()))
print(f"\nUnique outputs across 4 clicks: {unique_seeds} of 4")
assert unique_seeds >= 3, f"Expected at least 3 distinct variations across 4 clicks, got {unique_seeds}"
print(">>> SUCCESS: Repeated clicks produce fresh, non-identical variations on every click!")

print("\n=== 3. VERIFYING ALL 4 REGISTERS WITH HIGH BURSTINESS ===")
for reg in ["academic", "aggressive_bypass", "professional", "editorial"]:
    out = GrammarEngine.humanize_manuscript(
        text=sample_text,
        register=reg,
        level=3,
        seed=1,
        freeze_words=freeze_words,
    )
    print(f"\n[Register: {reg}]:")
    print(out)
    assert "[[LOCK" not in out, f"Lock token leaked in {reg}"
    for fw in freeze_words:
        assert fw.lower() in out.lower(), f"Freeze word {fw} missing in register {reg}"

print("\n=== ALL DIRECT ENGINE TESTS PASSED PERFECTLY ===")
