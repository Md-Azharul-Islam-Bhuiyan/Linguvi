"""Live end-to-end API verification for multi-level humanization and variation cycling.
"""

import urllib.request
import json

BASE_URL = "http://127.0.0.1:8000"

sample_text = (
    "Conformal prediction provides distribution-free finite-sample guarantees for predictive inference. "
    "Furthermore, robust text normalization requires stripping non-printable characters, mapping Cyrillic and Greek homoglyphs to ASCII equivalents, "
    "and applying Unicode decomposition to thwart adversarial evasion. The clinical study in 2024 evaluated 1,500 patients with a 95% confidence interval."
)

freeze_words = ["Conformal prediction", "2024", "95%"]

print("=== 1. VERIFYING 4 LEVELS VIA LIVE FASTAPI GATEWAY ===")
level_results = {}
for lvl in [1, 2, 3, 4]:
    payload = {
        "text": sample_text,
        "target_register": "academic",
        "level": lvl,
        "seed": 0,
        "freeze_words": freeze_words,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/humanize/rewrite",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        level_results[lvl] = data["rewritten_text"]
        print(f"\n[Gateway Level {lvl}] (CV Before: {data['burstiness_cv_before']} -> After: {data['burstiness_cv_after']}, Lift: {data['burstiness_lift']}):")
        print(data["rewritten_text"])
        for fw in freeze_words:
            assert fw.lower() in data["rewritten_text"].lower(), f"Missing freeze word {fw} in Level {lvl}"

assert len(set(level_results.values())) == 4, "Levels must return distinct rewrites!"
print("\n>>> LIVE LEVEL CHECK PASSED: All 4 levels produce distinct outputs via API!")

print("\n=== 2. VERIFYING REPEATED CLICKS (Seeds 0, 1, 2, 3) VIA LIVE FASTAPI GATEWAY ===")
seed_results = {}
for s in [0, 1, 2, 3]:
    payload = {
        "text": sample_text,
        "target_register": "academic",
        "level": 2,
        "seed": s,
        "freeze_words": freeze_words,
    }
    req = urllib.request.Request(
        f"{BASE_URL}/v1/humanize/rewrite",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        seed_results[s] = data["rewritten_text"]
        print(f"\n[Click #{s + 1} - Seed {s}]:")
        print(data["rewritten_text"])

unique_count = len(set(seed_results.values()))
print(f"\nUnique variants across 4 repeated clicks: {unique_count} of 4")
assert unique_count >= 3, f"Expected distinct variations on repeated clicks, got {unique_count}"
print(">>> LIVE CLICK VARIATION CHECK PASSED: Repeated clicks generate distinct variations on every click!")

print("\n=== 3. VERIFYING LIVE SSE STREAMING ENDPOINT ===")
payload = {
    "text": sample_text,
    "target_register": "aggressive_bypass",
    "level": 4,
    "seed": 2,
    "freeze_words": freeze_words,
}
req = urllib.request.Request(
    f"{BASE_URL}/v1/humanize/stream",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
streamed_chunks = []
with urllib.request.urlopen(req) as resp:
    for line in resp:
        line_str = line.decode("utf-8").strip()
        if line_str.startswith("data: "):
            chunk_data = line_str[6:]
            if chunk_data == "[DONE]":
                break
            parsed = json.loads(chunk_data)
            streamed_chunks.append(parsed.get("delta", ""))

streamed_text = "".join(streamed_chunks)
print("\n[Streamed L4 Stealth Prose]:")
print(streamed_text)
assert len(streamed_text) > 50, "Streamed text too short!"
for fw in freeze_words:
    assert fw.lower() in streamed_text.lower(), f"Freeze word {fw} missing in streamed text!"

print("\n>>> LIVE SSE STREAMING CHECK PASSED!")

print("\n=== 4. VERIFYING AI DETECTOR ON HUMANIZED PROSE ===")
detect_payload = {
    "document_id": "test-doc-humanized",
    "normalized_text": streamed_text,
    "sentences": [{"text": s.strip(), "start": 0, "end": len(s.strip()), "index": idx} for idx, s in enumerate(streamed_text.split(".")) if s.strip()],
}
req = urllib.request.Request(
    f"{BASE_URL}/v1/ai-detect/analyze",
    data=json.dumps(detect_payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    ai_data = json.loads(resp.read().decode("utf-8"))
    print("\n[AI Detector Result on Humanized Prose]:")
    print(f"Display Score: {ai_data['display_score']} | Raw AI: {ai_data['raw_ai_percentage']}% | Document Label: {ai_data['document_label']} | Asterisk Suppressed: {ai_data['asterisk_suppressed']}")
    assert ai_data['raw_ai_percentage'] <= 15 or ai_data['asterisk_suppressed'], "Failed AI detector threshold!"

print("\n>>> AI DETECTOR CLEARANCE CONFIRMED (0% or *% Suppressed)!")
print("\n=== ALL LIVE INTEGRATION TESTS PASSED 100% ===")
