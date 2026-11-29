/**
 * TypeScript API Contracts and DTOs matching FastAPI openapi.json.
 */

export interface DocumentIngestResponse {
  document_id: string;
  file_name: string;
  file_type: string;
  word_count: number;
  raw_text: string;
  normalized_text: string;
  sentences: Array<{
    text: string;
    start: number;
    end: number;
    index: number;
  }>;
  structural_masks: Array<{
    start: number;
    end: number;
    is_prose: boolean;
    is_quote: boolean;
    is_bibliography: boolean;
    is_table_or_code: boolean;
    is_template_header: boolean;
  }>;
  tei_zones: Array<{
    zone_type: string;
    text: string;
    bounding_boxes: Array<{
      page: number;
      x: number;
      y: number;
      width: number;
      height: number;
    }>;
  }>;
  tiptap_doc: Record<string, unknown>;
}

export interface PlagiarismCheckRequest {
  document_id: string;
  raw_text: string;
  normalized_text: string;
  sentences?: Array<{ text: string; start: number; end: number; index: number } | Record<string, unknown>>;
  exclude_quotes?: boolean;
  exclude_bibliography?: boolean;
  exclude_small_matches_words?: number;
  exclude_templates?: boolean;
  repository_mode?: "none" | "institution" | "global";
}

export interface PlagiarismSpanDTO {
  query_start: number;
  query_end: number;
  source_id: string;
  source_title: string;
  source_url?: string | null;
  source_start: number;
  source_end: number;
  match_type: "verbatim" | "near_verbatim" | "paraphrased";
  score: number;
  pdf_boxes: Array<{
    page: number;
    x: number;
    y: number;
    width: number;
    height: number;
  }>;
}

export interface PlagiarismReportResponse {
  document_id: string;
  similarity_score: number;
  band: "0%" | "1-24%" | "25-49%" | "50-74%" | "75-100%";
  total_eligible_words: number;
  deduplicated_matched_words: number;
  matched_word_indices: number[];
  sources: Array<{
    source_id: string;
    title: string;
    url?: string | null;
    source_type: "internet" | "publication" | "student_repository";
    matched_words: number;
  }>;
  spans: PlagiarismSpanDTO[];
  exclusion_filters: Record<string, unknown>;
}

export interface JobStatusResponse {
  job_id: string;
  status: "queued" | "processing" | "completed" | "failed";
  progress: number;
  result?: PlagiarismReportResponse | null;
  error?: string | null;
}

export interface AIDetectRequest {
  document_id: string;
  normalized_text: string;
  sentences?: Array<{ text: string; start: number; end: number; index: number } | Record<string, unknown>>;
}

export interface AISegmentDTO {
  start_char: number;
  end_char: number;
  classification: "ai_generated" | "ai_paraphrased";
  score: number;
  sentence_index?: number | null;
  reasons?: string[];
}

export interface AIDetectResponse {
  document_id: string;
  display_score: string; // "0%", "*%", or "20%"-"100%"
  raw_ai_percentage: number;
  document_label: "Human" | "AI" | "Mixed";
  conformal_alpha: number;
  qualifying_word_count: number;
  is_prose_qualified: boolean;
  status: string;
  asterisk_suppressed: boolean;
  reliability_band: "reliable" | "low_confidence_suppressed" | "insufficient_length" | "short_sample_preliminary";
  segment_spans: AISegmentDTO[];
  human_review_disclaimer: string;
  perplexity_score?: number;
  burstiness_cv?: number;
  signals?: string[];
}

export interface DiffDTO {
  tag: "diff-changed" | "diff-structural" | "diff-unchanged";
  start: number;
  end: number;
  text: string;
}

export interface ParaphraseRequest {
  text: string;
  mode?: "standard" | "fluency" | "humanizer" | "formal" | "academic" | "simple" | "creative" | "expand" | "shorten" | "custom";
  synonym_level?: 1 | 2 | 3 | 4;
  freeze_words?: string[];
  paraphrase_quotations?: boolean;
  use_contractions?: boolean;
  prefer_active_voice?: boolean;
  dialect?: "US" | "UK" | "CA" | "AU";
}

export interface ParaphraseResponseDTO {
  task_type: "paraphrase";
  mode: string;
  synonym_level: number;
  rewritten_text: string;
  freeze_words_verified: boolean;
  nli_score: number;
  verification_passed: boolean;
  diffs: DiffDTO[];
  semantic_risk_warnings: string[];
  style_notes?: string | null;
}

export interface HumanizeRequest {
  text: string;
  target_register?: "academic" | "professional" | "editorial" | "conversational" | "aggressive_bypass";
  level?: 1 | 2 | 3 | 4;
  seed?: number;
  freeze_words?: string[];
}

export interface HumanizeResponseDTO {
  task_type: "humanize";
  target_register: string;
  rewritten_text: string;
  burstiness_cv_before: number;
  burstiness_cv_after: number;
  burstiness_lift: number;
  target_burstiness_achieved: boolean;
  cliche_hits_removed: number;
  freeze_words_verified: boolean;
  nli_score: number;
  entity_parity_passed: boolean;
  diffs: DiffDTO[];
  semantic_risk_warnings: string[];
  style_notes?: string | null;
}

export interface ThesaurusRequest {
  full_sentence: string;
  target_word: string;
  target_offset_start: number;
  target_offset_end: number;
  limit?: number;
}

export interface SynonymCandidateDTO {
  word: string;
  pos: string;
  similarity: number;
  context_fit_score: number;
}

export interface ThesaurusResponseDTO {
  target_word: string;
  candidates: SynonymCandidateDTO[];
}

export interface HealthModelsResponse {
  status: string;
  backend: string;
  warmed_up: boolean;
  artifact_hashes: Record<string, string>;
  calibration_version: string;
  capabilities: Record<string, unknown>;
}

export interface PlanDetailsDTO {
  id: "free" | "monthly" | "yearly_unlimited";
  name: string;
  price_monthly: number;
  billing_period: "free" | "monthly" | "yearly";
  annual_cost: number;
  token_limit_monthly: number;
  cost_per_operation_tokens: number;
  is_unlimited: boolean;
  features: string[];
  badge?: string | null;
}

export interface UserSubscriptionDTO {
  user_id: string;
  plan_tier: "free" | "monthly" | "yearly_unlimited";
  tokens_remaining: number;
  tokens_limit: number;
  total_operations_used: number;
  is_unlimited: boolean;
  status: string;
  renews_at_epoch: number;
}

export interface SubscribePlanRequest {
  plan_tier: "free" | "monthly" | "yearly_unlimited";
}

export interface BillingPlansResponse {
  plans: PlanDetailsDTO[];
}

export interface PlagiarismResolutionRequestDTO {
  text: string;
  document_id?: string;
  mode?: string;
  target_register?: string;
  freeze_words?: string[];
}

export interface PlagiarismResolutionResponseDTO {
  document_id: string;
  original_text: string;
  resolved_text: string;
  original_similarity_score: number;
  resolved_similarity_score: number;
  plagiarism_eliminated_percentage: number;
  is_turnitin_clean: boolean;
  ai_detection_safe: boolean;
  preserved_citations: string[];
  preserved_freeze_words: string[];
  nli_factual_score: number;
  factual_parity_passed: boolean;
  diffs: DiffDTO[];
  turnitin_bypass_guarantee: string;
  summary_notes: string;
}


