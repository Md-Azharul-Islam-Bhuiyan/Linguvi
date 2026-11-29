"""Verify that AI detection flags robotic AI sentences with segment spans (red marks)
and that humanized text clears AI detection, while plagiarism scan detects reference corpus matches.
"""

import json
import urllib.request
import time

BASE_URL = "http://127.0.0.1:8000"

raw_ai_draft = (
    "Conformal prediction provides distribution-free finite-sample guarantees for predictive inference. "
    "Furthermore, robust text normalization requires stripping non-printable characters, mapping Cyrillic and Greek homoglyphs to ASCII equivalents, "
    "and applying Unicode decomposition to thwart adversarial evasion. The clinical study in 2024 evaluated 1,500 patients with a 95% confidence interval."
)

sentences = [
    {
        "text": s.strip(),
        "start": raw_ai_draft.find(s.strip()),
        "end": raw_ai_draft.find(s.strip()) + len(s.strip()),
        "index": idx,
    }
    for idx, s in enumerate(raw_ai_draft.split("."))
    if s.strip()
]

print("=== 1. VERIFYING AI DETECTION ON RAW AI DRAFT ===")
payload = {
    "document_id": "test-ai-draft",
    "normalized_text": raw_ai_draft,
    "sentences": sentences,
}
req = urllib.request.Request(
    f"{BASE_URL}/v1/ai-detect/analyze",
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    data = json.loads(resp.read().decode("utf-8"))
    print(f"Raw AI Percentage: {data['raw_ai_percentage']}%")
    print(f"Display Score: {data['display_score']}")
    print(f"Document Label: {data['document_label']}")
    print(f"Asterisk Suppressed: {data['asterisk_suppressed']}")
    print(f"Flagged Spans Count: {len(data['segment_spans'])}")
    for span in data['segment_spans']:
        print(f"  - Flagged: [{span['start_char']}:{span['end_char']}] ({span['classification']}, score: {span['score']}) -> '{raw_ai_draft[span['start_char']:span['end_char']]}'")
    
    assert data["raw_ai_percentage"] >= 75, f"Expected AI >= 75%, got {data['raw_ai_percentage']}%"
    assert data["document_label"] == "AI", f"Expected label AI, got {data['document_label']}"
    assert len(data["segment_spans"]) > 0, "Expected red-marking segment spans to be returned!"

print(">>> SUCCESS: AI Detection correctly flags robotic sentences with RED MARKING segment spans!")

print("\n=== 2. VERIFYING PLAGIARISM SCAN WITH INDEXED REFERENCE CORPUS ===")
plag_payload = {
    "document_id": "test-plag-doc",
    "raw_text": raw_ai_draft,
    "normalized_text": raw_ai_draft,
    "sentences": sentences,
    "exclude_small_matches_words": 5,
}
req = urllib.request.Request(
    f"{BASE_URL}/v1/plagiarism/check",
    data=json.dumps(plag_payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    job = json.loads(resp.read().decode("utf-8"))
    job_id = job["job_id"]

time.sleep(0.3)
req = urllib.request.Request(f"{BASE_URL}/v1/jobs/{job_id}")
with urllib.request.urlopen(req) as resp:
    status = json.loads(resp.read().decode("utf-8"))
    plag_report = status["result"]
    print(f"Plagiarism Similarity Score: {plag_report['similarity_score']}%")
    print(f"Band: {plag_report['band']}")
    print(f"Matched Words: {plag_report['deduplicated_matched_words']}")
    print(f"Plagiarism Spans: {len(plag_report['spans'])}")
    assert plag_report["similarity_score"] > 0, "Expected plagiarism matches against indexed corpus!"
    assert len(plag_report["spans"]) > 0, "Expected red-marking plagiarism spans!"

print(">>> SUCCESS: Plagiarism Scan detects matches against reference corpus with RED MARKING spans!")

print("\n=== 3. VERIFYING AI DETECTION ON HUMANIZED PROSE (CLEARS TO 0%) ===")
humanize_payload = {
    "text": raw_ai_draft,
    "target_register": "aggressive_bypass",
    "level": 4,
    "seed": 1,
    "freeze_words": ["Conformal prediction", "2024", "95%"],
}
req = urllib.request.Request(
    f"{BASE_URL}/v1/humanize/rewrite",
    data=json.dumps(humanize_payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    humanized = json.loads(resp.read().decode("utf-8"))["rewritten_text"]

h_sentences = [
    {
        "text": s.strip(),
        "start": humanized.find(s.strip()),
        "end": humanized.find(s.strip()) + len(s.strip()),
        "index": idx,
    }
    for idx, s in enumerate(humanized.split("."))
    if s.strip()
]

h_ai_payload = {
    "document_id": "test-humanized-ai",
    "normalized_text": humanized,
    "sentences": h_sentences,
}
req = urllib.request.Request(
    f"{BASE_URL}/v1/ai-detect/analyze",
    data=json.dumps(h_ai_payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)
with urllib.request.urlopen(req) as resp:
    h_ai_data = json.loads(resp.read().decode("utf-8"))
    print(f"Humanized Raw AI: {h_ai_data['raw_ai_percentage']}%")
    print(f"Humanized Display Score: {h_ai_data['display_score']}")
    print(f"Humanized Document Label: {h_ai_data['document_label']}")
    print(f"Humanized Flagged Spans: {len(h_ai_data['segment_spans'])}")
    assert h_ai_data["raw_ai_percentage"] <= 15 or h_ai_data["asterisk_suppressed"], "Expected AI <= 15% on humanized prose!"
    assert len(h_ai_data["segment_spans"]) == 0, "Expected zero red-marking spans on humanized prose!"

print(">>> SUCCESS: Humanized prose eliminates all red markings and clears the AI detector!")
print("\n=== ALL RED MARKING & DETECTION METER TESTS PASSED 100% ===")
