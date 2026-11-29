/**
 * Unified API Client for Web, Desktop (Tauri), and Mobile (Expo).
 */

import {
  DocumentIngestResponse,
  PlagiarismCheckRequest,
  PlagiarismReportResponse,
  JobStatusResponse,
  AIDetectRequest,
  AIDetectResponse,
  ParaphraseRequest,
  ParaphraseResponseDTO,
  HumanizeRequest,
  HumanizeResponseDTO,
  ThesaurusRequest,
  ThesaurusResponseDTO,
  HealthModelsResponse,
  PlanDetailsDTO,
  UserSubscriptionDTO,
  BillingPlansResponse,
  PlagiarismResolutionRequestDTO,
  PlagiarismResolutionResponseDTO,
} from "./types";
import { streamSSEEvents, FetchFunction } from "./sse";

export interface ApiClientConfig {
  baseUrl: string;
  fetchFn?: FetchFunction;
}

export class ApiClient {
  private baseUrl: string;
  private fetchFn: FetchFunction;

  constructor(config: ApiClientConfig) {
    this.baseUrl = config.baseUrl.replace(/\/+$/, "");
    const customFetch = config.fetchFn;
    this.fetchFn = (url: string, init?: RequestInit) => {
      if (customFetch) {
        const targetThis = typeof window !== "undefined" ? window : globalThis;
        return customFetch.call(targetThis, url, init);
      }
      if (typeof window !== "undefined" && typeof window.fetch === "function") {
        return window.fetch.call(window, url, init);
      }
      return globalThis.fetch(url, init);
    };
  }

  private async request<T>(path: string, options: RequestInit = {}): Promise<T> {
    const url = `${this.baseUrl}${path}`;
    const headers = {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    };
    const execFetch = this.fetchFn;
    const response = await execFetch(url, { ...options, headers });
    if (!response.ok) {
      const errBody = await response.text();
      throw new Error(`API Error [${response.status}] ${response.statusText}: ${errBody}`);
    }
    return response.json();
  }

  // Ingestion
  async ingestDocument(formData: FormData): Promise<DocumentIngestResponse> {
    const url = `${this.baseUrl}/v1/documents/ingest`;
    const execFetch = this.fetchFn;
    const response = await execFetch(url, {
      method: "POST",
      body: formData,
    });
    if (!response.ok) {
      throw new Error(`Ingest failed: ${response.statusText}`);
    }
    return response.json();
  }

  // Plagiarism Engine
  async startPlagiarismCheck(req: PlagiarismCheckRequest): Promise<JobStatusResponse> {
    return this.request<JobStatusResponse>("/v1/plagiarism/check", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  async getJobStatus(jobId: string): Promise<JobStatusResponse> {
    return this.request<JobStatusResponse>(`/v1/jobs/${jobId}`);
  }

  // AI Detection Engine
  async analyzeAIDetection(req: AIDetectRequest): Promise<AIDetectResponse> {
    return this.request<AIDetectResponse>("/v1/ai-detect/analyze", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  // Paraphraser Engine
  async rewriteParaphrase(req: ParaphraseRequest): Promise<ParaphraseResponseDTO> {
    return this.request<ParaphraseResponseDTO>("/v1/paraphrase/rewrite", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  async *streamParaphrase(req: ParaphraseRequest): AsyncGenerator<string, void, unknown> {
    yield* streamSSEEvents(
      `${this.baseUrl}/v1/paraphrase/stream`,
      {
        method: "POST",
        body: JSON.stringify(req),
      },
      this.fetchFn
    );
  }

  // Humanizer Engine
  async rewriteHumanize(req: HumanizeRequest): Promise<HumanizeResponseDTO> {
    return this.request<HumanizeResponseDTO>("/v1/humanize/rewrite", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  async *streamHumanize(req: HumanizeRequest): AsyncGenerator<string, void, unknown> {
    yield* streamSSEEvents(
      `${this.baseUrl}/v1/humanize/stream`,
      {
        method: "POST",
        body: JSON.stringify(req),
      },
      this.fetchFn
    );
  }

  // Thesaurus
  async suggestThesaurus(req: ThesaurusRequest): Promise<ThesaurusResponseDTO> {
    return this.request<ThesaurusResponseDTO>("/v1/thesaurus/suggest", {
      method: "POST",
      body: JSON.stringify(req),
    });
  }

  // Telemetry
  async getHealthModels(): Promise<HealthModelsResponse> {
    return this.request<HealthModelsResponse>("/health/models");
  }

  // Billing & Token Quota
  async getBillingPlans(): Promise<BillingPlansResponse> {
    return this.request<BillingPlansResponse>("/v1/billing/plans");
  }

  async getBillingUsage(userId: string = "default_user"): Promise<UserSubscriptionDTO> {
    return this.request<UserSubscriptionDTO>(`/v1/billing/usage?user_id=${encodeURIComponent(userId)}`);
  }

  async subscribePlan(planTier: "free" | "monthly" | "yearly_unlimited", userId: string = "default_user"): Promise<UserSubscriptionDTO> {
    return this.request<UserSubscriptionDTO>(`/v1/billing/subscribe?user_id=${encodeURIComponent(userId)}`, {
      method: "POST",
      body: JSON.stringify({ plan_tier: planTier }),
    });
  }

  // Anti-Turnitin Plagiarism Resolver
  async resolvePlagiarism(req: PlagiarismResolutionRequestDTO, userId: string = "default_user"): Promise<PlagiarismResolutionResponseDTO> {
    return this.request<PlagiarismResolutionResponseDTO>(`/v1/plagiarism/resolve?user_id=${encodeURIComponent(userId)}`, {
      method: "POST",
      body: JSON.stringify(req),
    });
  }
}
