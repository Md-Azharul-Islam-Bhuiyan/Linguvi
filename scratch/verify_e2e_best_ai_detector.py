"""End-to-End Verification Suite against live Next.js (3000) and FastAPI (8000) servers."""

import json
import urllib.request

WEB_URL = "http://localhost:3000"
API_URL = "http://localhost:8000"


def http_json(method: str, path: str, payload: dict | None = None) -> dict:
    url = f"{API_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=10) as resp:
        assert resp.status == 200, f"Unexpected HTTP {resp.status} for {path}"
        return json.loads(resp.read().decode("utf-8"))


def split_sentences_like_frontend(text: str):
    import re
    spans = []
    boundary = re.compile(r"([.!?]+)(?=\s|$)|\n+")
    cursor = 0
    for m in boundary.finditer(text):
        end_cand = m.end(1) if m.group(1) else m.start()
        raw_slice = text[cursor:end_cand]
        trimmed = raw_slice.strip()
        if trimmed:
            lead = raw_slice.find(trimmed[0])
            start = cursor + (lead if lead >= 0 else 0)
            spans.append({"text": trimmed, "start": start, "end": start + len(trimmed), "index": len(spans)})
        cursor = m.end()
    if cursor < len(text):
        tr = text[cursor:].strip()
        if tr:
            lead = text[cursor:].find(tr[0])
            start = cursor + (lead if lead >= 0 else 0)
            spans.append({"text": tr, "start": start, "end": start + len(tr), "index": len(spans)})
    return spans or [{"text": text.strip(), "start": 0, "end": len(text), "index": 0}]


# 1. Verify Web & API Health
with urllib.request.urlopen(WEB_URL, timeout=10) as r:
    assert r.status == 200
    print("[PASS] Web server http://localhost:3000 responding 200 OK")

health = http_json("GET", "/health")
assert health["status"] == "ok"
print("[PASS] FastAPI gateway http://localhost:8000 responding 200 OK")

# Refill / switch default_user to unlimited yearly for unlimited test iterations
http_json("POST", "/v1/billing/subscribe?user_id=default_user", {"plan_tier": "yearly_unlimited"})

# 2. OpenAI Detection Benchmarks (Must all flag >= 70% AI with Red Segment Spans!)
openai_cases = [
    (
        "OpenAI ChatGPT-4o (em-dash + students + humans)",
        "Artificial intelligence is reshaping how students learn—and how educators design classrooms for the future. "
        "Modern adaptive platforms analyze performance in real time, tailoring lessons to each learner's strengths while helping humans focus on deeper mentorship. "
        "Rather than replacing teachers, technology serves as a powerful partner that fosters critical thinking, creativity, and lifelong curiosity.",
    ),
    (
        "OpenAI Subtle Technical (No 'furthermore', no trailing period)",
        "Cloud computing enables businesses to scale infrastructure rapidly without heavy upfront hardware investments. "
        "Companies can access storage, databases, and processing power on demand, paying only for the resources they consume. "
        "This flexibility improves operational agility and helps teams deploy applications faster across global markets",
    ),
    (
        "OpenAI Academic Science (Photosynthesis)",
        "Photosynthesis is the fundamental biological process that allows plants to convert solar energy into chemical energy. "
        "It takes place primarily in the chloroplasts, where chlorophyll pigments absorb sunlight and initiate the light-dependent reactions. "
        "During this phase, water molecules are split to release oxygen, while ATP and NADPH are synthesized to power the Calvin cycle. "
        "Ultimately, this intricate biochemical pathway sustains terrestrial life by producing organic compounds and replenishing the atmospheric oxygen supply.",
    ),
    (
        "OpenAI Homoglyph & ZWSP Evasion",
        "Artificial intellig\u200bence pl\u0430ys a piv\u043et\u0430l r\u043ele in m\u043edern industries, f\u043estering inn\u043evation and str\u0435amlining w\u043erkflows.",
    ),
]

for label, text in openai_cases:
    sents = split_sentences_like_frontend(text)
    res = http_json("POST", "/v1/ai-detect/analyze", {
        "document_id": "doc-e2e-openai",
        "normalized_text": text,
        "sentences": sents,
    })
    print(f"[AI] {label:48s} -> {res['display_score']} (raw={res['raw_ai_percentage']}%, ppl={res.get('perplexity_score')}, cv={res.get('burstiness_cv')}, spans={len(res['segment_spans'])})")
    assert res["raw_ai_percentage"] >= 70, f"Expected >=70% AI for {label}, got {res['raw_ai_percentage']}%"
    assert res["document_label"] == "AI"
    assert len(res["segment_spans"]) > 0, f"Expected red segment spans for {label}"
    assert res["asterisk_suppressed"] is False

# 3. Authentic Human Writing Benchmarks (Must stay < 20% with 0 false red spans!)
human_cases = [
    (
        "Human Engineering Postmortem",
        "I spent three hours trying to debug that memory leak before realizing we never closed the file handle in the worker thread. "
        "Honestly, it felt embarrassing—everyone assumed the C++ binding was corrupt, yet a single missing finally block brought down the whole cluster. "
        "Once we patched it on staging, throughput jumped back up.",
    ),
    (
        "Human Research Lab Notes",
        "We trained three ResNet-50 checkpoints using SGD with momentum 0.9 on CIFAR-100. "
        "Across five random seeds, validation accuracy plateaued at 76.4% around epoch 140. "
        "Adjusting weight decay below 1e-4 caused noticeable overfitting in later epochs (see Table 2), though cosine annealing recovered 0.8% on average.",
    ),
]

for label, text in human_cases:
    sents = split_sentences_like_frontend(text)
    res = http_json("POST", "/v1/ai-detect/analyze", {
        "document_id": "doc-e2e-human",
        "normalized_text": text,
        "sentences": sents,
    })
    print(f"[HUMAN] {label:45s} -> {res['display_score']} (raw={res['raw_ai_percentage']}%, spans={len(res['segment_spans'])})")
    assert res["raw_ai_percentage"] < 20, f"Expected <20% AI for {label}, got {res['raw_ai_percentage']}%"
    assert res["document_label"] == "Human"
    assert len(res["segment_spans"]) == 0

# 4. End-to-End Humanize Round-Trip: OpenAI text -> Humanize -> Re-detect drops to Human (<20%, 0 spans)!
src_ai = openai_cases[0][1]
hum_res = http_json("POST", "/v1/humanize/rewrite", {
    "text": src_ai,
    "target_register": "academic",
    "level": 3,
    "seed": 1,
})
rewritten = hum_res["rewritten_text"]
recheck = http_json("POST", "/v1/ai-detect/analyze", {
    "document_id": "doc-e2e-hum",
    "normalized_text": rewritten,
    "sentences": split_sentences_like_frontend(rewritten),
})
print(f"[ROUND-TRIP] OpenAI (98%) -> Humanize -> Re-Detect: {recheck['display_score']} (raw={recheck['raw_ai_percentage']}%, spans={len(recheck['segment_spans'])})")
assert recheck["raw_ai_percentage"] < 20, f"Humanized output still detected as {recheck['raw_ai_percentage']}%"
assert len(recheck["segment_spans"]) == 0

# 5. Mixed Human + OpenAI Paragraph Check (Must isolate AI sentence!)
mixed_text = (
    "I spent two hours debugging our Postgres connection pool yesterday because we didn't handle idle timeouts properly. "
    "Furthermore, artificial intelligence plays a pivotal role in transforming modern organizations, seamlessly fostering innovation and efficiency."
)
mixed_res = http_json("POST", "/v1/ai-detect/analyze", {
    "document_id": "doc-e2e-mixed",
    "normalized_text": mixed_text,
    "sentences": split_sentences_like_frontend(mixed_text),
})
print(f"[MIXED] Mixed Doc -> {mixed_res['display_score']} ({mixed_res['document_label']}), spans={len(mixed_res['segment_spans'])}: {mixed_res['segment_spans']}")
assert len(mixed_res["segment_spans"]) == 1, f"Expected only the 1 OpenAI sentence flagged, got {len(mixed_res['segment_spans'])}"
assert mixed_res["segment_spans"][0]["sentence_index"] == 1

print("\nALL LIVE E2E VERIFICATION GATES PASSED 100%!")
