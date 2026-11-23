# SYSTEM SPECIFICATION: CROSS-PLATFORM (WEB + MOBILE + DESKTOP) AI ACADEMIC INTEGRITY & CONTROLLABLE REWRITING PLATFORM (CUSTOM-MODEL ARCHITECTURE)

## 1. ROLE & OBJECTIVE
Act as a Principal Full-Stack Cross-Platform Architect and Production ML Systems Engineer. Design, scaffold, and implement a unified, production-grade application spanning **Web (Next.js 16.4 LTS)**, **Desktop (Tauri v2: Windows, macOS, Linux)**, and **Mobile (Expo SDK 58 / React Native 0.88: iOS & Android)** powered by my **own custom-built AI models** behind a decoupled four-engine FastAPI platform:
1. **Plagiarism & Similarity Engine (Turnitin-grade):** Deterministic Robust Winnowing fingerprinting + hybrid dense/sparse semantic source retrieval (Qdrant + my custom embedder) + cross-encoder reranking + Smith-Waterman local alignment + auditable Similarity Report with PDF bounding-box highlights.
2. **AI Writing & Paraphrase Detector (Turnitin / Pangram-grade):** My custom attack-aware supervised classifier + deterministic inference-time Unicode normalization + length-aware conformal calibration + overlapping segment highlighting with mandatory 1%–19% asterisk suppression.
3. **Controllable Multi-Mode Paraphraser (QuillBot-grade):** My custom generative LLM serving 10 style modes (via Multi-LoRA adapters or mode-conditioned checkpoints) + 4-level Synonym Slider + strict Freeze Words preservation + interactive sub-50ms contextual drop-down thesaurus + word-level diff highlights + live SSE streaming.
4. **Stylistic Humanizer & Factual Preservation Gate:** Register-aware cadence, syntactic diversity, and burstiness rewriter paired with deterministic numeric/date/entity parity checks and my custom bidirectional discriminative NLI faithfulness verifier that blocks hallucinations or certainty drift.

## 2. EXPLICIT NON-GOALS & HARD CONSTRAINTS
### AI, Custom Model & Academic Integrity Non-Goals
- **DO NOT** hardcode third-party hosted LLM APIs or fixed external Hugging Face model IDs into production engine services; route every neural component strictly through `services/model_runtime/` loading my custom weights, tokenizers, and adapters from configurable storage paths.
- **DO NOT** prompt a generative LLM to estimate plagiarism percentages or invent matched URLs. All similarity scores must be strictly deterministic, traceable to exact indexed source spans, and de-duplicated at the word level.
- **DO NOT** present AI detection scores as proof of misconduct. Every API payload and client screen (Web, Mobile, Desktop) must emit probabilistic confidence bands, calibration metadata, and a mandatory non-punitive human-review disclaimer.
- **DO NOT** use standalone zero-shot perplexity heuristics (e.g., raw perplexity cutoffs or standalone Binoculars) as the primary AI detector.
- **DO NOT** apply Unicode normalization to the AI detector's training corpus (it deletes adversarial supervision); apply Unicode normalization deterministically at inference time only.
- **DO NOT** concatenate handcrafted stylometric features directly into the AI detector's final classification head (ablations show severe out-of-distribution degradation).
- **DO NOT** retain user papers in a shared plagiarism index or train models on user uploads unless an explicit institutional `repository_mode` flag is enabled (default `"none"`).
- **DO NOT** allow the Paraphraser or Humanizer to mutate dates, numbers, named entities, citations, or certainty qualifiers ("may" vs. "will", "reduced" vs. "cured", "excludes" vs. "covers"). Reject and regenerate any output failing the NLI factual gate.

### Cross-Platform Engineering Non-Goals
- **DO NOT** use Electron for desktop (avoid bundled Chromium overhead); use **Tauri v2** with deny-by-default capability scopes.
- **DO NOT** use legacy React Native `XMLHttpRequest`-backed fetch for mobile SSE streaming; inject WinterTC-compliant **`expo/fetch`** in the mobile streaming transport adapter.
- **DO NOT** store highlight spans as permanent marks inside the editor's saved document JSON/HTML; use **Tiptap 3 Decorations** (`addDecorations()`) so plagiarism, AI, and diff highlights remain purely visual overlays.
- **DO NOT** place Expo Router layouts (`_layout.tsx`) or navigation chrome inside `'use dom'` WebView components; keep all navigation native and isolate `'use dom'` strictly to the rich-text editor and PDF viewer surfaces.
- **DO NOT** hand-write duplicate API types across Web, Mobile, and Desktop; auto-generate the TypeScript SDK, Zod validators, and TanStack Query hooks directly from FastAPI's `openapi.json`.

## 3. CUSTOM MODEL RUNTIME & TRAINING ARCHITECTURE (`services/model_runtime/` + `training/`)
Build a clean, pluggable model runtime so I can plug in my own custom-built models (whether fine-tuned checkpoints/LoRAs, custom lightweight PyTorch encoders, or custom pre-trained generative architectures) without touching API contracts or client apps:

1. **Standardized Engine Interfaces (`services/model_runtime/interfaces.py`):**
   - `CustomEmbedder`: Encodes passage chunks -> returns dense float vectors (configurable `EMBED_DIM` passed automatically to Qdrant collection init) + optional learned sparse lexical weights (auto-fallback to BM25 sparse vectors if my embedder is dense-only).
   - `CustomReranker`: Scores `(query_sentence, candidate_passage)` pairs returning relevance logits `[0, 1]` for Stage-2 plagiarism reranking.
   - `CustomAIDetector`: Scores normalized ~250-word sliding prose windows -> returns 3-class logits `[human, ai, mixed]` + optional stop-gradient auxiliary AI-paraphrase probe score.
   - `CustomRewriterLLM`: Powers Modules 3 (Paraphraser) and 4 (Humanizer), accepting `(text, task_type, mode, synonym_level, register, freeze_words, decoding_params, json_schema)` and yielding SSE token chunks plus final structured JSON.
   - `CustomNLIVerifier`: Scores `(source_context, rewritten_claim)` bidirectionally returning entailment/factual alignment scores `[0, 1]`.
   - `CustomMaskedLM`: Scores masked target spans inside full sentence context for sub-50ms contextual thesaurus suggestions.

2. **Configurable Serving Backends (`MODEL_BACKEND` env var):**
   - `MODEL_BACKEND=vllm_plugin` (for vLLM-compatible custom generative architectures): Scaffold an installable out-of-tree plugin package (`packages/custom_vllm_plugin/`) declaring a `vllm.general_plugins` entry point in `pyproject.toml` that registers my custom model class via `ModelRegistry.register_model("MyCustomArch", "custom_vllm_plugin.model:MyCustomForCausalLM")` using lazy string imports and a re-entrancy guard for multi-worker safety. Enable Punica/SGMV Multi-LoRA (`--enable-lora --max-loras 16 --max-lora-rank 32`) and structured JSON schema constrained decoding.
   - `MODEL_BACKEND=custom_pytorch` (for bespoke generative or encoder `nn.Module` architectures incompatible with vLLM): Serve via an async PyTorch / ONNX Runtime / TensorRT microservice (`services/custom_inference/`) exposing an internal OpenAI-compatible `/v1/chat/completions` SSE endpoint (dynamic batching + KV caching) plus batched `/embed`, `/rerank`, `/detect`, `/verify`, and `/thesaurus` RPC endpoints.
   - `MODEL_BACKEND=mock_dev` (local UI/CI scaffolding mode only): Deterministic lightweight stubs allowing full Web/Desktop/Mobile end-to-end development before custom checkpoints are mounted.
   - **Artifact Loading & Integrity:** Load all weights, custom tokenizers, and LoRA/style adapters exclusively from configurable paths (`MODEL_WEIGHTS_DIR`, `TOKENIZER_PATH`, `ADAPTER_REGISTRY_PATH`, `CALIBRATION_ARTIFACTS_PATH`) with startup SHA-256 checksum verification, warmup inference, and `/health/models` telemetry.

3. **Modular Training, Export & Calibration Suite (`training/`):**
   - Provide clean PyTorch training, custom tokenizer setup, checkpoint export (`safetensors`, `ONNX`, `TensorRT`), and conformal calibration scripts for each custom model class so every new checkpoint I train can be validated directly against all Section 12 CI/CD release gates.

## 4. MONOREPO WORKSPACE STRUCTURE (`pnpm` Workspaces + `Turborepo`)
- `apps/web/` — **Next.js 16.4 LTS** (App Router, Turbopack default, React 19.3, Tailwind CSS v4, shadcn/ui, Cache Components where safe—never caching private per-tenant documents across users).
- `apps/desktop/` — **Tauri v2** (Rust core + OS native WebView reusing shared React/Tiptap/PDF.js packages; Windows, macOS, Linux).
- `apps/mobile/` — **Expo SDK 58** (React Native 0.88, React 19.3, Expo Router, `@expo/ui` native SwiftUI/Jetpack Compose primitives, `@expo/dom-webview` for `'use dom'`, `expo/fetch`, offline SQLite/MMKV draft store).
- `packages/api-client/` — Auto-generated from `services/gateway/openapi.json` via `@hey-api/openapi-ts` (TypeScript SDK, Zod schemas, TanStack Query hooks) + platform-injectable SSE transport (`fetch` on Web/Desktop, `expo/fetch` on Mobile).
- `packages/editor/` — Shared **Tiptap 3.x** (`@tiptap/core`, `@tiptap/react`, `@tiptap/pm`) manuscript editor using ProseMirror Decorations (`addDecorations()`) and Floating UI contextual thesaurus popovers.
- `packages/pdf-viewer/` — Shared **PDF.js (`pdfjs-dist`)** document viewer rendering GROBID page + bounding-box coordinate overlays.
- `packages/ui/` — Shared design tokens, 5-band Similarity score gauges, asterisk-rule indicator badges, Semantic Risk Warning banners, and human-review disclaimers.
- `packages/domain/` — Pure TypeScript utilities (word counter, prose eligibility preview, Freeze-Word chip serializer, local SHA-256 draft-provenance hash chain).
- `packages/custom_vllm_plugin/` — Out-of-tree vLLM model registration plugin for my custom generative architecture.
- `services/` — Python microservices (`gateway/`, `model_runtime/`, `custom_inference/`, `ingestion/`, `plagiarism/`, `ai_detector/`, `paraphraser/`, `humanizer/`, `verifier/`) + `training/` + `infra/docker-compose.yml`.

## 5. CROSS-PLATFORM CLIENT SPECIFICATIONS

### 5.1 Shared Rich-Text Editor (`packages/editor` — Tiptap 3.x)
Consumed natively by Web and Desktop, and mounted inside an Expo `'use dom'` wrapper on Mobile:
- **View-Only Decoration Layer (`addDecorations()`):** Redraw explicitly when scan results or exclusion filters change so saved document JSON/HTML is never polluted with highlighting markup:
  - `Decoration.inline(from, to, attrs)`:
    - Plagiarism spans color-coded by source rank (`data-source-id`, clickable to jump to Source Card).
    - AI detection spans (`ai-generated`: cyan highlight; `ai-paraphrased`: purple highlight; **render zero inline highlights** whenever document score is in the `1%–19%` asterisk state).
    - Rewriter diffs (`diff-changed`: orange underline; `diff-structural`: yellow underline; `diff-unchanged`: blue highlight, each toggleable).
  - `Decoration.node(pos, to, attrs)`: Subtle margin accent on paragraphs containing matches or semantic-risk warnings.
  - `Decoration.widget(pos, render, { key })`: Keyed lock badges on active `freeze_words` and inline source pills (`[1]`, `[2]`).
- **Interactive Contextual Thesaurus Popover (Floating UI):** Clicking any word in Paraphrase/Humanize output queries `POST /v1/thesaurus/suggest` (`< 50ms`) with the word offset and surrounding sentence to swap POS-valid synonyms in one click/tap.
- **Interactive Submission Breakdown Bar:** Page-level visual map syncing clicks directly to flagged offsets in Tiptap or bounding boxes in PDF.js.
- **Optional Draft-Provenance Recorder (Clarity-Style):** Opt-in local/synced edit telemetry (timestamps, paste sizes, revision diffs, SHA-256 chain) giving writers verifiable authorship history.

### 5.2 Shared PDF Coordinate Overlay Viewer (`packages/pdf-viewer`)
- Render `.pdf` documents via `pdfjs-dist` canvas + selectable text layer.
- Project GROBID TEI XML `coords` (`page, x, y, w, h`) onto responsive SVG/HTML highlight boxes scaled to viewport DPI so clicking a Source Card or AI breakdown segment scrolls to and pulses the exact PDF span.

### 5.3 Web App (`apps/web` — Next.js 16.4 LTS)
- **3-Pane Studio:** Top toolbar (Mode tabs: `Plagiarism`, `AI Check`, `Paraphrase`, `Humanize`; 4-level Synonym Slider; Freeze Words chip input; dialect & exclusion toggles), center Tiptap/PDF.js canvas (single or split input/output view), right inspector rail (5-band Similarity gauge, clickable Source Cards, AI Breakdown Bar, Semantic Risk Warnings, Provenance Timeline).
- **Import/Export & Enterprise Hooks:** Drag-and-drop `.docx`, `.pdf`, `.txt`, `.rtf`, `.html` (up to 100 MB); clean or annotated export (`.docx`, `.pdf`, Markdown); RBAC (Student/Instructor/Admin), assignment `repository_mode` selector (`none | institution | global`), LTI 1.3 embed route, GDPR Art. 17 deletion console.

### 5.4 Desktop App (`apps/desktop` — Tauri v2)
- **Security & Typed IPC:** Enforce Tauri v2 deny-by-default capability scopes (allowing only user-selected file handles and configured API hosts). Expose strongly typed Rust IPC commands for local file streaming, native OS notifications on completed plagiarism jobs, and optional global quick-paraphrase shortcut.
- **Offline-First Local Vault:** Embed SQLite via Tauri plugin to persist local drafts, Freeze-Word glossaries, and offline Draft-Provenance history with encrypted sync on reconnect.
- **Desktop Ergonomics:** Multi-window support (detachable Source Comparison & Split-Pane Diff windows), native `.docx`/`.pdf`/`.txt` file associations, and Tauri v2 signed auto-updater.

### 5.5 Mobile App (`apps/mobile` — Expo SDK 58 / React Native 0.88)
- **Native Navigation & Controls:** Use Expo Router native tabs (`Write`, `Check`, `History`, `Settings`) and native bottom sheets for Mode selection, 4-level Synonym Slider, Freeze Words chips, and Source Cards.
- **Expo `'use dom'` Editor Bridge (`components/DomEditor.tsx`):**
  - Isolate `packages/editor` in its own `'use dom'` single-default-export file backed by `@expo/dom-webview`.
  - Mount inside an explicit `<View style={{ flex: 1 }}>` container with a single WebView scroll container (no nested virtualized lists).
  - Pass only serializable state props (`content`, `decorations`, `theme`, `dom`) and top-level async callback props (`onTextChange`, `onWordClick`, `onSourceTap`, `onFreezeToggle`). Preload/keep warm where practical to hide WebView cold init, and handle iOS/Android keyboard avoidance cleanly.
- **Mobile Networking & OS Integration:**
  - Inject `expo/fetch` into `packages/api-client` for incremental SSE token streaming via `response.body.getReader()`.
  - Route `.pdf`/`.docx` uploads via `expo-document-picker` to a dedicated multipart endpoint (`/v1/documents/ingest`).
  - Support OS Share Sheet / Share Intent ("Check or Paraphrase with App") and offline SQLite/MMKV draft persistence with automatic sync.

## 6. SHARED DOCUMENT INGESTION & NORMALIZATION PIPELINE (`services/ingestion/`)
- **Supported Formats:** `.docx`, `.pdf`, `.txt`, `.rtf`, `.html` (max 100 MB).
- **Academic PDF Parsing:** Containerized **GROBID** (`/api/processFulltextDocument` with `consolidateHeader=1`, `consolidateCitations=1`, `teiCoordinates=p,s,ref,biblStruct`) outputting TEI XML zones (`front`, `body`, `back/references`, `figures`, `tables`, `footnotes`) and PDF bounding boxes. Route image-only scanned PDFs through Tesseract OCR before GROBID.
- **Structural Exclusion Masking:** Tag every character span with `is_prose`, `is_quote`, `is_bibliography`, `is_table_or_code`, `is_template_header`.
- **Dual Text Views:**
  1. `raw_text`: Exact offsets mapped to Tiptap / PDF coordinates.
  2. `normalized_text` (deterministic inference-time pipeline, strict order):
     a. Map Cyrillic, Greek, fullwidth, and stylized Latin homoglyphs plus smart quotes, dashes, and fractions to ASCII equivalents.
     b. Apply Unicode NFKD decomposition, strip combining marks, and recompose with NFC.
     c. Strip all Unicode format characters (category `Cf`: ZWSP, ZWJ, ZWNJ, BOM, RLM/LRM).
     d. Collapse repeated whitespace into single spaces and trim edges.
- **Sentence Segmentation:** Split prose preserving exact `(start_char, end_char)` offsets with academic abbreviation protection.

## 7. MODULE 1: HYBRID PLAGIARISM & SIMILARITY ENGINE (`services/plagiarism/`)
- **Stage 1A — Exact/Near-Verbatim Fingerprinting (Robust Winnowing):**
  - Implement Robust Winnowing over normalized word 5-grams (`k=5, t=12, w=8`, density 22.22%) for Turnitin-style 8–12 word phrase matching and intra-assignment cohort collusion detection (supporting post-deadline batch re-checks across all submissions), plus character 25-grams (`k=25, t=75, w=51`, density 3.85%) in sharded inverted indices.
- **Stage 1B — Semantic & Paraphrase Source Retrieval (Qdrant Hybrid Index + `CustomEmbedder`):**
  - Ingest open-access scholarly dumps (OpenAlex CC0 bulk snapshot, peS2o/S2ORC, CORE dataset) and opt-in institutional repositories into **Qdrant** as paragraph chunks using my `CustomEmbedder` (dense vectors with INT8 scalar quantization + sparse lexical vectors with `Modifier.IDF`).
  - Query each single-sentence span of the submission independently against dense + sparse prefetch indices, fusing candidates via **Reciprocal Rank Fusion (RRF)** and **CombSUM** document aggregation (PAN 2026 winning strategy). Boost recall with exact numeric-anchor matching (decimals, percentages, sample sizes, years).
- **Stage 1C — Rate-Limited Live External Connectors (Async Workers + Redis Cache):**
  - **Brave Search API** (or **Exa 3.0 Lite**) for top high-IDF keyphrase/sentence clusters that miss local retrieval (budget cap: max 15 queries per 1,500-word essay; honor `robots.txt` EU DSM Art. 4 TDM opt-outs).
  - **OpenAlex API** (API key + daily budget telemetry) and **Crossref REST API** (`mailto` polite pool, <= 1 list req/s, Redis cache) for bibliographic consolidation.
- **Stage 2 — Reranking, Alignment & Deterministic Scoring:**
  - Rerank top-50 candidates using my `CustomReranker`, run token-level **Smith-Waterman** local alignment + semantic span verification, and emit exact `(query_start, query_end, source_id, source_start, source_end, match_type, pdf_boxes[])` (`verbatim | near_verbatim | paraphrased`).
  - De-duplicate overlapping matches across sources so every matched word counts **once**:
    `similarity_score = (deduplicated_matched_words / total_eligible_words) * 100`.
  - Support exclusion toggles (`exclude_quotes`, `exclude_bibliography`, `exclude_small_matches_words=10`, `exclude_templates`), duplicate-source attribution priority (`internet > publication > student_repository`), and 5-band triage (`0%`, `1–24%`, `25–49%`, `50–74%`, `75–100%`).

## 8. MODULE 2: ADVERSARIAL & CALIBRATED AI DETECTOR (`services/ai_detector/`)
- **Qualifying Prose Gate:** Evaluate only continuous long-form prose sentences (exclude tables, code, bullet lists, bibliographies, poetry). Enforce `>= 300` words minimum (`<= 30,000` words max; return `insufficient_length` below 300 words).
- **Custom Classifier Architecture & Training Scaffold (`training/ai_detector/`):**
  - Primary model (`CustomAIDetector`): Bidirectional encoder backbone (my custom PyTorch transformer class or fine-tuned encoder weights) with a clean 2-layer MLP head (`hidden_dim -> 512 -> GELU -> Dropout(0.1) -> 3 classes: Human, AI, Mixed/AI-Assisted`).
  - Auxiliary `AIR` AI-paraphrase / bypasser head: Isolate with **stop-gradient** so humanizer loss updates only the probe head and never shifts the shared backbone toward flagging formal academic or ESL prose; activate only when primary AI score >= 20%.
  - Data & Hard-Negative Pipeline: Train on **raw (unnormalized)** text using topic-invariant **Synthetic Mirroring** across academic + ESL human corpora (ELLIPSE, ICNALE, PELIC, TOEFL) paired with diverse frontier LLM mirrors, plus RAID, MAGE, M4GT, and Beemo. Run iterative **Hard Negative Mining** on false positives and apply CutOut-style random token masking (15%–75% tokens masked with 50% probability) to prevent surface-cliché overfitting.
- **Sliding-Window Scoring, Conformal Calibration & Asterisk Rule:**
  - Slice qualifying prose into overlapping ~250-word windows (stride 125 words) and pool logits onto sentence spans (`human`, `ai_generated`, `ai_paraphrased`).
  - Calibrate raw logits via **Length-Aware Multiscaled Conformal Prediction (MCP)** fitted on held-out human academic + ESL validation splits to guarantee document-level `FPR <= 1.0%` (`alpha = 0.01`).
  - Conservative 3-class document decoding: `Human` if `f_human >= 0.90`, `AI` if `f_ai >= 0.80`, else `Mixed`.
  - **Mandatory Low-Score Suppression (Asterisk Rule):** Whenever flagged qualifying prose falls between `1%` and `19%`, hide the exact number and inline highlights, returning `display_score: "*%"`, `reliability_band: "low_confidence_suppressed"`, and `segment_spans: []`.

## 9. MODULE 3: CONTROLLABLE MULTI-MODE PARAPHRASER (`services/paraphraser/`)
- **Runtime:** Powered by my `CustomRewriterLLM` (`vllm_plugin` Multi-LoRA or `custom_pytorch` SSE server) with one shared cache-stable JSON Schema (Section 10.3) and SSE streaming.
- **Controls:**
  - 10 Modes: `standard`, `fluency`, `humanizer`, `formal`, `academic`, `simple`, `creative`, `expand`, `shorten`, `custom` (accepts free-text directive).
  - 4-Level DIPPER-Style Synonym Slider (`synonym_level: 1 | 2 | 3 | 4`, default `2`) mapping to lexical/order diversity control codes (`L/O = 20, 40, 60, 80`) and decoding schedules over 3-sentence context windows.
  - Granular Toggles: `paraphrase_quotations` (default `false`), `use_contractions`, `prefer_active_voice`, `dialect` (`US | UK | CA | AU`), and multilingual support (20+ languages).
- **Strict Freeze Words Protection:** Lock citations, numbers, dates, protected quotes, and user `freeze_words` via deterministic placeholders (`[[LOCK_01]]`) before decoding (or alignment-guided constrained decoding) and enforce 100% exact substring verification post-generation (up to 2 constrained retries).
- **Interactive Contextual Thesaurus (`POST /v1/thesaurus/suggest`):** Run my `CustomMaskedLM` on the clicked word span in full sentence context, filtering predictions by matching POS tag, morphological inflection, and semantic similarity `>= 0.70` to return 5–8 ranked synonyms in `< 50ms`.
- **UI Diff Telemetry:** Compute exact character/word alignment diffs tagged `changed_word`, `structural_reorder`, or `longest_unchanged_span` for `packages/editor`.
- **Training Scaffold (`training/paraphraser/`):** SFT (full or `all-linear` LoRA `r=32, alpha=64`) on filtered ParaNMT-50M, PAWS, TaPaCo, ParaFusion, and mode-conditioned synthetic triples, followed by **GRPO / DAPO** (or **SimPO / DPO**) optimizing verifiable composite rewards: `0.35 * R_nli_verifier + 0.25 * R_bertscore + 0.20 * R_target_diversity + 0.10 * R_mode_classifier + 0.10 * R_freeze_word_exact_match`.

## 10. MODULE 4: STYLISTIC HUMANIZER, NLI FACTUAL GATE & RUNTIME PROMPTS (`services/humanizer/` + `services/verifier/`)
- **Stylistic Rewriting Targets:**
  - **Positive Burstiness:** Move sentence-length coefficient of variation (`CV = std / mean`) out of robotic LLM uniformity (`0.15–0.25`) into register-appropriate targets (`0.30–0.50` for formal academic prose; `0.40–0.70` for editorial/conversational registers). Vary paragraph lengths asymmetrically by idea weight.
  - **Syntactic De-Templating:** Break repeated 6-POS syntactic templates and repetitive participial tails; replace mechanical meta-signposting ("In conclusion,", "It is important to note that") with concrete contextual transitions.
  - **Dynamic Cliché Suppression:** Apply dynamic logit penalties (`-2.0` to `-4.0`) against clustered ornamental LLM clichés (`delve`, `underscore`, `intricate`, `meticulous`, `pivotal`, `realm`, `showcase`, `tapestry`, `multifaceted`, `foster`, `leverage`) while preserving standard academic connectors (`furthermore`, `consequently`, `however`) at natural frequencies.
- **Mandatory NLI Factual Preservation Gate (`services/verifier/`):**
  - Score `(source, rewritten)` bidirectionally using my `CustomNLIVerifier`.
  - Enforce hard thresholds on every Module 3 & Module 4 output: `nli_bidirectional >= 0.85`, `bertscore_f1 >= 0.85`, `number_date_citation_parity == 1.0`, and `modality_qualifier_drift == False`.
  - Auto-resample up to 3 attempts (stepping down diversity level on retry) and emit any residual nuance risk in `semantic_risk_warnings[]`.

### 10.1 Runtime System Prompt Template — Paraphraser (Module 3)
Wire into `services/paraphraser/prompts.py`:
> You are a precision semantic paraphrasing engine. Rewrite the input text strictly according to the control parameters (`mode`, `custom_style_directive`, `synonym_slider` 1–4, `target_dialect`, `paraphrase_quotations`, `use_contractions`, `prefer_active_voice`, `freeze_words`) while preserving 100% of factual claims, causal logic, citations, numbers, dates, and epistemic certainty.
> Rules: (1) Preserve every string in `freeze_words` verbatim and preserve quoted text verbatim when `paraphrase_quotations` is false. (2) Never convert uncertain claims ("may", "suggests") into definitive claims ("will", "proves") or alter quantities/exclusions. (3) Match rewrite intensity to `synonym_slider`: L1 <=20% lexical change keeping clause structure; L2 ~35–45% balanced change; L3 ~55–65% syntactic reordering and idiom shift; L4 ~70–80% structural transformation with zero invented facts. (4) Audit every sentence across 6 checks: entities, actions, numbers, dates, qualifiers, citations; record any residual nuance risk in `semantic_risk_warnings`. Return valid JSON conforming strictly to the shared output schema.

### 10.2 Runtime System Prompt Template — Humanizer (Module 4)
Wire into `services/humanizer/prompts.py`:
> You are an editorial voice and prose rhythm specialist. Transform rigid, uniform draft prose into natural, authentic human writing matched to `target_register` (`academic | professional | editorial | conversational`) and `target_burstiness_cv` while preserving 100% factual equivalence and every `freeze_words` item verbatim.
> Directives: (1) Pair crisp 6–11 word sentences with longer 25–38 word reasoned sentences to establish positive burstiness. (2) Vary paragraph lengths asymmetrically instead of uniform blocks. (3) Vary clause openings and replace participial tails with direct finite verbs. (4) Replace mechanical throat-clearing ("In conclusion,", "It is important to note that") with concrete callbacks. (5) Replace clustered ornamental clichés (`delve`, `underscore`, `intricate`, `meticulous`, `pivotal`, `realm`, `showcase`, `tapestry`, `multifaceted`, `leverage`, `foster`) with precise domain terms. (6) For `academic`, retain formal rigor, accurate hedging, and clean grammar—never inject slang or deliberate typos. Return valid JSON conforming strictly to the shared output schema.

### 10.3 Unified Cache-Stable JSON Output Schema (Modules 3 & 4)
Keep one flat, constant JSON Schema across both tasks to prevent prefix-cache invalidation and grammar-compilation latency spikes; always run downstream Pydantic validators to catch refusals or `max_tokens` truncation:
```json
{
  "type": "object",
  "additionalProperties": false,
  "required": [
    "task_type",
    "rewritten_text",
    "preserved_entities_checked",
    "semantic_risk_warnings",
    "style_notes"
  ],
  "properties": {
    "task_type": {
      "type": "string",
      "enum": ["paraphrase", "humanize"],
      "description": "Active rewriting engine executed for this response."
    },
    "rewritten_text": {
      "type": "string",
      "description": "Complete rewritten passage adhering to all control parameters and freeze_words."
    },
    "preserved_entities_checked": {
      "type": "boolean",
      "description": "Verification flag confirming all numbers, dates, citations, qualifiers, and freeze_words remain unchanged."
    },
    "semantic_risk_warnings": {
      "type": "array",
      "description": "Specific phrases with potential nuance or certainty shift; empty array if none.",
      "items": { "type": "string" }
    },
    "style_notes": {
      "type": "string",
      "nullable": true,
      "description": "Optional brief summary of structural rhythm or register adjustments; null when not requested."
    }
  }
}
```

## 11. UNIFIED API CONTRACTS & REGULATORY COMPLIANCE (`services/gateway/`)
- **Endpoints:**
  - `POST /v1/documents/ingest` -> Multipart upload -> `document_id`, Tiptap JSON, zone masks, GROBID PDF coordinates.
  - `POST /v1/plagiarism/check` (async job -> `GET /v1/jobs/{job_id}` + SSE progress) -> `similarity_score`, `band`, `deduplicated_matched_words`, `sources[]`, `spans[]`, `pdf_highlights[]`.
  - `POST /v1/ai-detect/analyze` -> `display_score` (`"0%"`, `"*%"`, `"20%"–"100%"`), `document_label`, `conformal_alpha`, `qualifying_word_count`, `segment_spans[]`, `human_review_disclaimer`.
  - `POST /v1/paraphrase/rewrite` & `POST /v1/paraphrase/stream` (SSE) -> streamed tokens + final verified `rewritten_text`, `diffs[]`, `freeze_words_verified`, `nli_score`, `semantic_risk_warnings[]`.
  - `POST /v1/humanize/rewrite` & `POST /v1/humanize/stream` (SSE) -> streamed tokens + `burstiness_cv_before/after`, `cliche_hits_removed`, `nli_score`, `entity_parity_passed`, `diffs[]`.
  - `POST /v1/thesaurus/suggest` -> 5–8 context-valid POS-matched synonyms.
  - `DELETE /v1/documents/{document_id}` -> GDPR Art. 17 cascading hard deletion across PostgreSQL, object storage, Qdrant vectors, and Winnowing shards.
  - `GET /health/models` -> loaded custom model artifact hashes, backend type, and calibration version.
- **Compliance Architecture:**
  - **FERPA:** Default `repository_mode: "none"`; institutional school-official contract flags; field-level RBAC; encryption in transit and at rest; zero secondary/training reuse of student records.
  - **GDPR Art. 22 & EU AI Act (Reg. (EU) 2024/1689 + Digital Omnibus Reg. (EU) 2026/1744):** Mandatory human-in-the-loop review banners across Web, Mobile, and Desktop; immutable >=6-month event audit logs (Art. 12 & Art. 26); bias/ESL test report export; Art. 50 transparency labeling; Annex III compliance readiness ahead of the December 2, 2027 deadline.

## 12. AUTOMATED CI/CD ACCEPTANCE GATES (BLOCK DEPLOYMENT IF FAILED)
### Custom Model & Backend Gates
1. **Runtime Swappability:** Integration suite passes cleanly across `MODEL_BACKEND=mock_dev`, `custom_pytorch`, and `vllm_plugin` with SHA-256 artifact verification.
2. **Plagiarism Engine:** `PlagDet >= 0.85` on PAN text-alignment test set; `nDCG@10 >= 0.75` on multi-source generative plagiarism eval; 100% deterministic word-deduplication test pass.
3. **AI Detector:** `TPR@5%FPR >= 95%` on RAID unattacked + homoglyph/ZWSP attacks; `FPR <= 1.0%` on held-out human academic & ESL (ELLIPSE/TOEFL) splits; 100% asterisk suppression for `1%–19%`; `< 500ms` P95 latency for 1,500 words.
4. **Paraphraser & Humanizer:** 100% Freeze-Word & quote-lock preservation; bidirectional NLI alignment `>= 0.85` on >=98% outputs; 0% numeric/date/citation/modality corruption; `+0.15` minimum Burstiness CV lift on uniform LLM test inputs; `< 50ms` thesaurus P95.

### Cross-Platform Client Gates
5. **Contract Integrity:** `@hey-api/openapi-ts` codegen check exits with zero TypeScript errors across `apps/web`, `apps/desktop`, and `apps/mobile`.
6. **Web E2E (Playwright):** Verify Tiptap 3 `addDecorations()` renders plagiarism, cyan/purple AI, and diff overlays without altering `editor.getJSON()`; verify `1%–19%` score renders `*` with zero inline highlights; verify PDF.js bounding-box click-to-scroll alignment.
7. **Desktop (Tauri v2):** Verify Rust IPC unit tests pass, capability permissions reject unauthorized file paths, and offline SQLite draft + provenance vault save/reload works cleanly.
8. **Mobile (Expo SDK 58):** Verify `'use dom'` editor mounts inside a `flex: 1` container on iOS & Android simulators, `expo/fetch` streams SSE chunks incrementally without buffering, and offline drafts survive app restart.

## 13. PHASED DELIVERABLE ORDER OF EXECUTION
1. Scaffold the `pnpm` + `Turborepo` monorepo tree, shared TypeScript configs, and `infra/docker-compose.yml` (FastAPI gateway, GROBID, Qdrant, Redis, PostgreSQL, custom model runtime container).
2. Implement `services/model_runtime/` interfaces, `packages/custom_vllm_plugin/` skeleton, `services/custom_inference/` async PyTorch/ONNX/TRT server, and `mock_dev` stubs.
3. Implement FastAPI OpenAPI contracts (`services/gateway/`) and wire `@hey-api/openapi-ts` to auto-generate `packages/api-client/` with dual Web/`expo/fetch` SSE transports.
4. Implement `services/ingestion/` (GROBID TEI XML + PDF coordinates + deterministic inference-time Unicode normalization) with homoglyph/ZWSP unit tests.
5. Implement Modules 1–4 (`services/plagiarism/`, `services/ai_detector/`, `services/paraphraser/`, `services/humanizer/`, `services/verifier/`) wired strictly to `services/model_runtime/`, plus training/calibration scripts in `training/`.
6. Build shared client cores: `packages/editor/` (Tiptap 3 Decorations + Floating UI thesaurus), `packages/pdf-viewer/` (PDF.js GROBID overlay), `packages/ui/`, and `packages/domain/`.
7. Build `apps/web/` (Next.js 16.4 LTS 3-pane studio) and `apps/desktop/` (Tauri v2 shell with local SQLite vault, multi-window diff, and signed updater).
8. Build `apps/mobile/` (Expo SDK 58 native navigation + bottom sheets + `'use dom'` Tiptap bridge + `expo/fetch` streaming + share intent).
9. Implement and run the full Section 12 custom-model benchmark harness and cross-platform E2E test suite.