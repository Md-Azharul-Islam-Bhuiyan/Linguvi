/**
 * TanStack React Query hooks for unified state management.
 */

import { useMutation, useQuery } from "@tanstack/react-query";
import { ApiClient } from "./client";
import {
  PlagiarismCheckRequest,
  AIDetectRequest,
  ParaphraseRequest,
  HumanizeRequest,
  ThesaurusRequest,
  PlagiarismResolutionRequestDTO,
} from "./types";

export function createApiHooks(client: ApiClient) {
  return {
    useIngestDocument: () =>
      useMutation({
        mutationFn: (formData: FormData) => client.ingestDocument(formData),
      }),

    usePlagiarismCheck: () =>
      useMutation({
        mutationFn: (req: PlagiarismCheckRequest) => client.startPlagiarismCheck(req),
      }),

    useJobStatus: (jobId: string | null, enabled: boolean = true) =>
      useQuery({
        queryKey: ["jobStatus", jobId],
        queryFn: () => (jobId ? client.getJobStatus(jobId) : null),
        enabled: Boolean(jobId && enabled),
        refetchInterval: (query) => {
          const status = query.state.data?.status;
          return status === "completed" || status === "failed" ? false : 1000;
        },
      }),

    useAIDetect: () =>
      useMutation({
        mutationFn: (req: AIDetectRequest) => client.analyzeAIDetection(req),
      }),

    useParaphrase: () =>
      useMutation({
        mutationFn: (req: ParaphraseRequest) => client.rewriteParaphrase(req),
      }),

    useHumanize: () =>
      useMutation({
        mutationFn: (req: HumanizeRequest) => client.rewriteHumanize(req),
      }),

    useThesaurus: () =>
      useMutation({
        mutationFn: (req: ThesaurusRequest) => client.suggestThesaurus(req),
      }),

    useHealthModels: () =>
      useQuery({
        queryKey: ["healthModels"],
        queryFn: () => client.getHealthModels(),
      }),

    useBillingPlans: () =>
      useQuery({
        queryKey: ["billingPlans"],
        queryFn: () => client.getBillingPlans(),
      }),

    useBillingUsage: (userId: string = "default_user") =>
      useQuery({
        queryKey: ["billingUsage", userId],
        queryFn: () => client.getBillingUsage(userId),
        refetchInterval: 3000,
      }),

    useSubscribePlan: () =>
      useMutation({
        mutationFn: ({ planTier, userId = "default_user" }: { planTier: "free" | "monthly" | "yearly_unlimited"; userId?: string }) =>
          client.subscribePlan(planTier, userId),
      }),

    useResolvePlagiarism: () =>
      useMutation({
        mutationFn: ({ req, userId = "default_user" }: { req: PlagiarismResolutionRequestDTO; userId?: string }) =>
          client.resolvePlagiarism(req, userId),
      }),
  };
}
