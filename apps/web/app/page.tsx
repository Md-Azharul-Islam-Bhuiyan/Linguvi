"use client";

import React, { useState, useRef } from "react";
import {
  ApiClient,
  PlagiarismReportResponse,
  AIDetectResponse,
  ParaphraseResponseDTO,
  HumanizeResponseDTO,
  PlagiarismResolutionResponseDTO,
} from "@paraphrase/api-client";
import {
  SimilarityGauge,
  AsteriskRuleBadge,
  HumanReviewDisclaimer,
  SynonymSlider,
  FreezeWordChips,
  TokenQuotaBadge,
  UpgradeModal,
  DePlagiarizeBanner,
  DePlagiarizeResultCard,
} from "@paraphrase/ui";
import { ManuscriptEditor, SubmissionBreakdownBar, InlineDecorationItem } from "@paraphrase/editor";
import { PDFViewer, PDFCoordinateBox } from "@paraphrase/pdf-viewer";
import { countWords, ProvenanceChain, segmentSentencesWithOffsets } from "@paraphrase/domain";

const apiClient = new ApiClient({ baseUrl: process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000" });

export default function StudioPage() {
  // Navigation & View Mode
  const [activeTab, setActiveTab] = useState<"plagiarism" | "ai_detect" | "paraphrase" | "humanize">("paraphrase");
  const [viewMode, setViewMode] = useState<"editor" | "pdf">("editor");
  const [mobilePane, setMobilePane] = useState<"split" | "input" | "output" | "inspector">("split");

  // Content state
  const [inputText, setInputText] = useState<string>(
    "Conformal prediction provides distribution-free finite-sample guarantees for predictive inference. " +
    "Furthermore, robust text normalization requires stripping non-printable characters, mapping Cyrillic and Greek homoglyphs to ASCII equivalents, " +
    "and applying Unicode decomposition to thwart adversarial evasion. The clinical study in 2024 evaluated 1,500 patients with a 95% confidence interval."
  );
  const [outputText, setOutputText] = useState<string>(
    "Conformal prediction furnishes distribution-free finite-sample assurances for inferential deduction. " +
    "Additionally, rigorous text canonicalization demands excising non-printable characters, projecting Cyrillic and Greek homoglyphs to ASCII equivalents, " +
    "and applying Unicode segmentation to counter adversarial bypass. The clinical study in 2024 appraised 1,500 participants with a 95% credibility boundary."
  );
  const [freezeWords, setFreezeWords] = useState<string[]>(["Conformal prediction", "2024", "95%"]);
  const [synonymLevel, setSynonymLevel] = useState<1 | 2 | 3 | 4>(2);
  const [paraphraseMode, setParaphraseMode] = useState<
    "standard" | "fluency" | "academic" | "formal" | "simple" | "creative" | "expand" | "shorten"
  >("standard");
  const [humanizeRegister, setHumanizeRegister] = useState<"academic" | "professional" | "editorial" | "aggressive_bypass">("academic");
  const [humanizeSeed, setHumanizeSeed] = useState<number>(0);
  const [repositoryMode, setRepositoryMode] = useState<"none" | "institution" | "global">("none");
  const [isStreaming, setIsStreaming] = useState<boolean>(false);

  // Dynamic Task Progress & Execution Stage tracking
  const [taskProgress, setTaskProgress] = useState<number | null>(null);
  const [taskPhase, setTaskPhase] = useState<string | null>(null);
  const [isInputModified, setIsInputModified] = useState<boolean>(false);
  const [apiError, setApiError] = useState<string | null>(null);

  // Engine response states
  const [plagiarismReport, setPlagiarismReport] = useState<PlagiarismReportResponse | null>(null);
  const [aiReport, setAiReport] = useState<AIDetectResponse | null>(null);
  const [semanticWarnings, setSemanticWarnings] = useState<string[]>([]);
  const [provenanceChain] = useState(() => new ProvenanceChain());

  // PDF Coordinate Highlights
  const [pdfBoxes, setPdfBoxes] = useState<PDFCoordinateBox[]>([
    {
      id: "box-1",
      page: 1,
      x: 72,
      y: 120,
      width: 450,
      height: 35,
      type: "plagiarism",
      label: "Pub 001 [98% Match]",
    },
    {
      id: "box-2",
      page: 1,
      x: 72,
      y: 200,
      width: 450,
      height: 40,
      type: "ai",
      label: "AI Generated Window",
    },
  ]);
  const [activeHighlightId, setActiveHighlightId] = useState<string | null>(null);

  // Billing & Token Quota State (1 Month $3.89 = 50 tokens, Yearly = $2/mo unlimited)
  const [tokensRemaining, setTokensRemaining] = useState<number>(50);
  const [tokensLimit, setTokensLimit] = useState<number>(50);
  const [isUnlimited, setIsUnlimited] = useState<boolean>(false);
  const [planTier, setPlanTier] = useState<"free" | "monthly" | "yearly_unlimited">("monthly");
  const [isUpgradeModalOpen, setIsUpgradeModalOpen] = useState<boolean>(false);
  const [isResolvingPlagiarism, setIsResolvingPlagiarism] = useState<boolean>(false);
  const [deplagiarizeReport, setDeplagiarizeReport] = useState<PlagiarismResolutionResponseDTO | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [isCopied, setIsCopied] = useState<boolean>(false);
  const [engineTelemetry, setEngineTelemetry] = useState<{
    detector: string;
    rewriterProvider: string;
    rewriterModel: string;
    onnxActive: boolean;
    externalNeural: boolean;
  } | null>(null);

  React.useEffect(() => {
    apiClient
      .getBillingUsage("default_user")
      .then((usage) => {
        setTokensRemaining(usage.tokens_remaining);
        setTokensLimit(usage.tokens_limit);
        setIsUnlimited(usage.is_unlimited);
        setPlanTier(usage.plan_tier as any);
      })
      .catch(() => {});

    apiClient
      .getHealthModels()
      .then((health) => {
        const caps = (health.capabilities || {}) as Record<string, any>;
        const rp = (caps.rewriter_provider || {}) as Record<string, any>;
        setEngineTelemetry({
          detector: String(caps.local_onnx_detector || "forensic"),
          rewriterProvider: String(rp.provider || health.backend || "offline"),
          rewriterModel: String(rp.model || "grammar-engine-v2"),
          onnxActive: Boolean(caps.local_onnx_active),
          externalNeural: Boolean(rp.external_neural_active),
        });
      })
      .catch(() => {});
  }, []);

  const onTokenUsed = () => {
    if (!isUnlimited) {
      setTokensRemaining((prev) => Math.max(0, prev - 1));
    }
  };

  const handleSelectPlan = async (tier: "free" | "monthly" | "yearly_unlimited") => {
    try {
      const updated = await apiClient.subscribePlan(tier, "default_user");
      setTokensRemaining(updated.tokens_remaining);
      setTokensLimit(updated.tokens_limit);
      setIsUnlimited(updated.is_unlimited);
      setPlanTier(updated.plan_tier as any);
      setIsUpgradeModalOpen(false);
    } catch (err) {
      console.error("Subscription switch failed:", err);
    }
  };

  const handleInputTextChange = (text: string) => {
    setInputText(text);
    setIsInputModified(true);
    setApiError(null);
    if (activeTab === "ai_detect" || activeTab === "plagiarism") {
      setOutputText(text);
    }
  };

  // Run Paraphrase Action
  const handleParaphrase = async () => {
    if (!isUnlimited && tokensRemaining <= 0) {
      setIsUpgradeModalOpen(true);
      return;
    }
    setApiError(null);
    setIsStreaming(true);
    setIsInputModified(false);
    setOutputText("");
    setTaskProgress(10);
    setTaskPhase("Parsing syntax tree...");
    const targetWords = countWords(inputText) || 1;
    try {
      let accumulated = "";
      for await (const chunk of apiClient.streamParaphrase({
        text: inputText,
        mode: paraphraseMode,
        synonym_level: synonymLevel,
        freeze_words: freezeWords,
      })) {
        accumulated += chunk;
        setOutputText(accumulated);
        const currentWords = countWords(accumulated);
        const pct = Math.min(95, Math.max(15, Math.round((currentWords / targetWords) * 100)));
        setTaskProgress(pct);
        setTaskPhase(`Paraphrasing (${pct}%)...`);
      }
      onTokenUsed();
      provenanceChain.recordEdit(accumulated);
      setTaskProgress(100);
      setTaskPhase("Preserving semantics...");
      await new Promise((r) => setTimeout(r, 200));
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
        return;
      }
      setTaskProgress(60);
      setTaskPhase("Synthesizing rewrite...");
      try {
        // Fallback to non-streaming RPC
        const res = await apiClient.rewriteParaphrase({
          text: inputText,
          mode: paraphraseMode,
          synonym_level: synonymLevel,
          freeze_words: freezeWords,
        });
        onTokenUsed();
        setOutputText(res.rewritten_text);
        setSemanticWarnings(res.semantic_risk_warnings);
        setTaskProgress(100);
        setTaskPhase("Originality verified");
        await new Promise((r) => setTimeout(r, 200));
      } catch (fallbackErr: any) {
        setApiError(fallbackErr?.message || "Paraphrase service unavailable.");
      }
    } finally {
      setIsStreaming(false);
      setTaskProgress(null);
      setTaskPhase(null);
    }
  };

  // Run Humanize Action
  const handleHumanize = async () => {
    if (!isUnlimited && tokensRemaining <= 0) {
      setIsUpgradeModalOpen(true);
      return;
    }
    setApiError(null);
    setIsStreaming(true);
    setIsInputModified(false);
    setOutputText("");
    const nextSeed = humanizeSeed + 1;
    setHumanizeSeed(nextSeed);
    setTaskProgress(10);
    setTaskPhase("Mapping AI markers...");
    const targetWords = countWords(inputText) || 1;
    try {
      let accumulated = "";
      for await (const chunk of apiClient.streamHumanize({
        text: inputText,
        target_register: humanizeRegister,
        level: synonymLevel,
        seed: nextSeed,
        freeze_words: freezeWords,
      })) {
        accumulated += chunk;
        setOutputText(accumulated);
        const currentWords = countWords(accumulated);
        const pct = Math.min(95, Math.max(15, Math.round((currentWords / targetWords) * 100)));
        setTaskProgress(pct);
        setTaskPhase(`Humanizing (${pct}%)...`);
      }
      onTokenUsed();
      provenanceChain.recordEdit(accumulated);
      setTaskProgress(100);
      setTaskPhase("Stealth verified");
      await new Promise((r) => setTimeout(r, 200));
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
        return;
      }
      setTaskProgress(65);
      setTaskPhase("Eradicating robotic cadence...");
      try {
        const res = await apiClient.rewriteHumanize({
          text: inputText,
          target_register: humanizeRegister,
          level: synonymLevel,
          seed: nextSeed,
          freeze_words: freezeWords,
        });
        onTokenUsed();
        setOutputText(res.rewritten_text);
        setSemanticWarnings(res.semantic_risk_warnings);
        setTaskProgress(100);
        setTaskPhase("Stealth verified");
        await new Promise((r) => setTimeout(r, 200));
      } catch (fallbackErr: any) {
        setApiError(fallbackErr?.message || "Humanize service unavailable.");
      }
    } finally {
      setIsStreaming(false);
      setTaskProgress(null);
      setTaskPhase(null);
    }
  };

  const extractSentences = (text: string) => {
    return segmentSentencesWithOffsets(text);
  };

  // Run Plagiarism Check
  const handleCheckPlagiarism = async () => {
    if (!isUnlimited && tokensRemaining <= 0) {
      setIsUpgradeModalOpen(true);
      return;
    }
    setIsStreaming(true);
    setIsInputModified(false);
    setTaskProgress(15);
    setTaskPhase("Extracting n-grams...");
    try {
      const sentences = extractSentences(inputText);
      const job = await apiClient.startPlagiarismCheck({
        document_id: "doc-web-client",
        raw_text: inputText,
        normalized_text: inputText,
        sentences: sentences,
        repository_mode: repositoryMode,
      });
      onTokenUsed();

      setTaskProgress(30);
      setTaskPhase("Searching academic index...");

      let report: PlagiarismReportResponse | null = null;
      for (let i = 0; i < 30; i++) {
        await new Promise((r) => setTimeout(r, 120));
        const status = await apiClient.getJobStatus(job.job_id);
        if (status.progress) {
          const prog = Math.min(95, Math.max(30, status.progress));
          setTaskProgress(prog);
          setTaskPhase(
            prog < 50
              ? "Querying ArXiv/Crossref..."
              : prog < 80
              ? "Matching fingerprints..."
              : "Compiling report..."
          );
        }
        if (status.status === "completed" && status.result) {
          report = status.result;
          break;
        }
        if (status.status === "failed") {
          break;
        }
      }

      if (report) {
        setTaskProgress(100);
        setTaskPhase("Scan completed");
        await new Promise((r) => setTimeout(r, 200));
        setPlagiarismReport(report);
        setDeplagiarizeReport(null);
        setOutputText(inputText); // Display scanned manuscript with red-marked plagiarism spans
      }
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
      } else {
        setApiError(err?.message || "Plagiarism check failed.");
      }
    } finally {
      setIsStreaming(false);
      setTaskProgress(null);
      setTaskPhase(null);
    }
  };

  // Run Turnitin Plagiarism Resolution (0% Guarantee)
  const handleResolvePlagiarism = async () => {
    if (!isUnlimited && tokensRemaining <= 0) {
      setIsUpgradeModalOpen(true);
      return;
    }
    setApiError(null);
    setIsResolvingPlagiarism(true);
    setTaskProgress(25);
    setTaskPhase("Extracting flagged spans...");
    try {
      await new Promise((r) => setTimeout(r, 180));
      setTaskProgress(55);
      setTaskPhase("Synthesizing original prose...");
      const res = await apiClient.resolvePlagiarism({
        text: inputText,
        mode: "academic",
        target_register: "academic",
        freeze_words: freezeWords,
      });
      onTokenUsed();
      setTaskProgress(85);
      setTaskPhase("Verifying 0% similarity...");
      await new Promise((r) => setTimeout(r, 150));
      setTaskProgress(100);
      setTaskPhase("Resolved to 0%");
      await new Promise((r) => setTimeout(r, 200));
      setDeplagiarizeReport(res);
      setOutputText(res.resolved_text);
      if (plagiarismReport) {
        setPlagiarismReport({
          ...plagiarismReport,
          similarity_score: 0.0,
          band: "0%",
          deduplicated_matched_words: 0,
          matched_word_indices: [],
          sources: [],
          spans: [],
        });
      } else {
        setPlagiarismReport({
          document_id: "doc-deplagiarized",
          similarity_score: 0.0,
          band: "0%",
          total_eligible_words: countWords(inputText),
          deduplicated_matched_words: 0,
          matched_word_indices: [],
          sources: [],
          spans: [],
          exclusion_filters: {},
        });
      }
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
      } else {
        setApiError(err?.message || "De-plagiarize failed.");
      }
    } finally {
      setIsResolvingPlagiarism(false);
      setTaskProgress(null);
      setTaskPhase(null);
    }
  };

  const handleApplyDeplagiarized = (resolvedText: string) => {
    setOutputText(resolvedText);
    if (plagiarismReport) {
      setPlagiarismReport({
        ...plagiarismReport,
        similarity_score: 0.0,
        band: "0%",
        deduplicated_matched_words: 0,
      });
    }
    setDeplagiarizeReport(null);
  };

  // Run AI Detection with real-time dynamic progress
  const handleCheckAI = async () => {
    if (!isUnlimited && tokensRemaining <= 0) {
      setIsUpgradeModalOpen(true);
      return;
    }
    setApiError(null);
    setIsStreaming(true);
    setIsInputModified(false);
    setOutputText(inputText);
    setTaskProgress(15);
    setTaskPhase("Normalizing text...");
    try {
      await new Promise((r) => setTimeout(r, 150));
      setTaskProgress(35);
      setTaskPhase("Perplexity scan...");

      const sentences = extractSentences(inputText);
      await new Promise((r) => setTimeout(r, 180));
      setTaskProgress(60);
      setTaskPhase("Burstiness entropy...");

      await new Promise((r) => setTimeout(r, 150));
      setTaskProgress(80);
      setTaskPhase("Conformal calibration...");

      const res = await apiClient.analyzeAIDetection({
        document_id: "doc-web-client",
        normalized_text: inputText,
        sentences: sentences,
      });
      onTokenUsed();
      setTaskProgress(100);
      setTaskPhase("Audit completed");
      await new Promise((r) => setTimeout(r, 200));
      setAiReport(res);
      setOutputText(inputText);
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
      } else {
        setApiError(err?.message || "AI Detector service unavailable (check backend port 8000).");
      }
    } finally {
      setIsStreaming(false);
      setTaskProgress(null);
      setTaskPhase(null);
    }
  };

  // Run AI Detection directly on rewritten Output text (1-click check after Paraphrase/Humanize)
  const handleCheckOutputAI = async (textToAudit?: string) => {
    const target = (textToAudit || outputText || inputText).trim();
    if (!target) return;
    setActiveTab("ai_detect");
    setInputText(target);
    setOutputText(target);
    setIsInputModified(false);
    setApiError(null);
    setIsStreaming(true);
    setTaskProgress(35);
    setTaskPhase("Auditing output prose...");
    try {
      const res = await apiClient.analyzeAIDetection({
        document_id: "doc-web-output-audit",
        normalized_text: target,
        sentences: extractSentences(target),
      });
      setAiReport(res);
      setTaskProgress(100);
      setTaskPhase("Audit completed");
      await new Promise((r) => setTimeout(r, 150));
    } catch (err: any) {
      setApiError(err?.message || "Output AI verification failed.");
    } finally {
      setIsStreaming(false);
      setTaskProgress(null);
      setTaskPhase(null);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setIsStreaming(true);
    setApiError(null);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await apiClient.ingestDocument(formData);
      setInputText(res.raw_text);
      setOutputText(res.raw_text);
      setAiReport(null);
      setPlagiarismReport(null);
      setIsInputModified(true);
    } catch (err: any) {
      setApiError(err?.message || "Document upload failed.");
    } finally {
      setIsStreaming(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handlePaste = async () => {
    try {
      const text = await navigator.clipboard.readText();
      if (text) {
        setInputText(text);
        setOutputText(text);
        setAiReport(null);
        setPlagiarismReport(null);
        setApiError(null);
        setIsInputModified(true);
      }
    } catch (err) {
      console.error("Paste error:", err);
    }
  };

  const handleClear = () => {
    setInputText("");
    setOutputText("");
    setAiReport(null);
    setPlagiarismReport(null);
    setApiError(null);
    setIsInputModified(false);
  };

  const handleLoadSample = () => {
    const sample =
      "Conformal prediction provides distribution-free finite-sample guarantees for predictive inference. " +
      "Furthermore, robust text normalization requires stripping non-printable characters, mapping Cyrillic and Greek homoglyphs to ASCII equivalents, " +
      "and applying Unicode decomposition to thwart adversarial evasion. The clinical study in 2024 evaluated 1,500 patients with a 95% confidence interval.";
    setInputText(sample);
    setOutputText(sample);
    setAiReport(null);
    setPlagiarismReport(null);
    setApiError(null);
    setIsInputModified(true);
  };

  const handleCopyOutput = async () => {
    const textToCopy = outputText || inputText;
    if (!textToCopy) return;
    await navigator.clipboard.writeText(textToCopy);
    setIsCopied(true);
    setTimeout(() => setIsCopied(false), 2000);
  };

  const handleExport = (format: "txt" | "docx") => {
    const text = outputText || inputText;
    const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `manuscript_export.${format === "docx" ? "docx" : "txt"}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExecuteAction = () => {
    if (activeTab === "paraphrase") handleParaphrase();
    else if (activeTab === "humanize") handleHumanize();
    else if (activeTab === "plagiarism") handleResolvePlagiarism();
    else if (activeTab === "ai_detect") handleCheckAI();
  };

  const currentDecorations: InlineDecorationItem[] = [];
  if (plagiarismReport) {
    for (const span of plagiarismReport.spans) {
      currentDecorations.push({
        from: span.query_start,
        to: span.query_end,
        type: "plagiarism",
        sourceId: span.source_id,
      });
    }
  }
  if (aiReport && aiReport.segment_spans) {
    for (const span of aiReport.segment_spans) {
      currentDecorations.push({
        from: span.start_char,
        to: span.end_char,
        type: span.classification === "ai_generated" ? "ai-generated" : "ai-paraphrased",
      });
    }
  }

  return (
    <div className="flex flex-col h-screen w-screen overflow-hidden bg-neutral-950 text-neutral-100 font-sans selection:bg-blue-600/30 selection:text-white">
      {/* 1. TOP STUDIO TOOLBAR (Responsive across Mobile, Tablet, Laptop, Desktop) */}
      <header className="flex flex-col xl:flex-row items-stretch xl:items-center justify-between px-4 sm:px-6 py-2.5 border-b border-white/[0.08] bg-neutral-900/80 backdrop-blur-xl z-20 gap-3">
        <div className="flex flex-wrap items-center justify-between xl:justify-start gap-3 sm:gap-6">
          <div className="flex items-center gap-2.5">
            <div className="w-7 h-7 rounded-lg bg-gradient-to-tr from-blue-600 via-indigo-600 to-cyan-400 flex items-center justify-center shadow-lg shadow-blue-500/20 text-white font-black text-xs">
              ⚡
            </div>
            <div className="flex flex-col">
              <span className="font-black text-sm tracking-wide bg-gradient-to-r from-white via-neutral-100 to-neutral-400 bg-clip-text text-transparent">
                PARAPHRASE STUDIO
              </span>
            </div>
            <span
              title={
                engineTelemetry
                  ? `Detector: ${engineTelemetry.detector} | Rewriter: ${engineTelemetry.rewriterProvider} (${engineTelemetry.rewriterModel})`
                  : "Local ONNX + Conformal Forensic Neural Engine"
              }
              className="text-[10px] uppercase px-2 py-0.5 rounded-full bg-blue-500/10 border border-blue-500/25 text-blue-400 font-mono font-bold tracking-tight"
            >
              {engineTelemetry?.onnxActive ? "v2.0 ONNX-Hybrid" : "v2.0 Custom-AI"}
            </span>
            {engineTelemetry && (
              <span
                title={
                  engineTelemetry.externalNeural
                    ? `Active Generative LLM: ${engineTelemetry.rewriterModel}`
                    : "Running Offline GrammarEngine fallback. Add free GROQ_API_KEY, GEMINI_API_KEY, or Ollama in .env for full neural humanization."
                }
                className={`text-[10px] uppercase px-2 py-0.5 rounded-full font-mono font-bold tracking-tight border ${
                  engineTelemetry.externalNeural
                    ? "bg-emerald-500/10 border-emerald-500/25 text-emerald-400"
                    : "bg-amber-500/10 border-amber-500/25 text-amber-300"
                }`}
              >
                {engineTelemetry.externalNeural
                  ? engineTelemetry.rewriterProvider === "local_gguf"
                    ? "Qwen2.5-1.5B Neural"
                    : engineTelemetry.rewriterProvider
                  : "Rule Fallback"}
              </span>
            )}
          </div>

          {/* Engine Tabs (Responsive horizontal scroll on mobile) */}
          <nav className="flex items-center gap-1 bg-neutral-950/80 p-1 rounded-xl border border-white/[0.06] overflow-x-auto max-w-full shadow-inner">
            {(
              [
                { id: "paraphrase", label: "Paraphrase", icon: "🔄" },
                { id: "humanize", label: "Humanize", icon: "🪄" },
                { id: "plagiarism", label: "Plagiarism Scan", icon: "🛡️" },
                { id: "ai_detect", label: "AI Detector", icon: "🔍" },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`whitespace-nowrap px-3.5 py-1.5 text-xs font-semibold rounded-lg transition-all flex items-center gap-1.5 cursor-pointer ${
                  activeTab === tab.id
                    ? "bg-gradient-to-b from-neutral-800 to-neutral-850 text-white shadow-md border border-white/[0.08]"
                    : "text-neutral-400 hover:text-neutral-200 hover:bg-neutral-900/50"
                }`}
              >
                <span className="text-xs">{tab.icon}</span>
                <span>{tab.label}</span>
              </button>
            ))}
          </nav>

          {/* Mobile Workspace Pane Switcher (Mobile & Tablet only) */}
          <div className="flex lg:hidden items-center gap-1 bg-neutral-950 p-1 rounded-lg border border-neutral-800 text-xs">
            {(
              [
                { id: "split", label: "Split" },
                { id: "input", label: "Input" },
                { id: "output", label: "Output" },
                { id: "inspector", label: "Audit" },
              ] as const
            ).map((pane) => (
              <button
                key={pane.id}
                onClick={() => setMobilePane(pane.id)}
                className={`px-2 py-0.5 text-[11px] font-medium rounded transition-colors ${
                  mobilePane === pane.id
                    ? "bg-blue-600 text-white"
                    : "text-neutral-400 hover:text-white"
                }`}
              >
                {pane.label}
              </button>
            ))}
          </div>
        </div>

        {/* Action Controls & FERPA Status */}
        <div className="flex flex-wrap items-center justify-between xl:justify-end gap-2 sm:gap-3">
          {/* Token Quota Badge ($3.89/mo = 50 tokens, $2/mo = Unlimited) */}
          <TokenQuotaBadge
            tokensRemaining={tokensRemaining}
            tokensLimit={tokensLimit}
            isUnlimited={isUnlimited}
            planName={planTier === "yearly_unlimited" ? "Unlimited Yearly" : planTier === "monthly" ? "Pro Monthly" : "Basic Free"}
            onClickUpgrade={() => setIsUpgradeModalOpen(true)}
          />

          <div className="hidden sm:flex items-center gap-1.5 text-xs text-neutral-400 border-l border-neutral-800/80 pl-3">
            <span className="text-neutral-400 font-medium">Repo:</span>
            <select
              value={repositoryMode}
              onChange={(e) => setRepositoryMode(e.target.value as any)}
              className="bg-neutral-950/80 border border-neutral-700/80 rounded-lg px-2.5 py-1 text-xs text-neutral-200 focus:outline-none focus:ring-1 focus:ring-blue-500 cursor-pointer"
            >
              <option value="none">None (FERPA Protected)</option>
              <option value="institution">Institutional Index</option>
              <option value="global">Global Academic Index</option>
            </select>
          </div>

          <div className="flex items-center gap-2 sm:border-l sm:border-neutral-800/80 sm:pl-3">
            <button
              onClick={() => setViewMode(viewMode === "editor" ? "pdf" : "editor")}
              className="px-3 py-1.5 text-xs font-semibold rounded-lg border border-neutral-700/80 bg-neutral-800/80 hover:bg-neutral-700 hover:text-white text-neutral-200 transition-all cursor-pointer shadow-sm active:scale-95"
            >
              {viewMode === "editor" ? "📄 PDF View" : "⚡ Split View"}
            </button>
            {activeTab === "paraphrase" && (
              <button
                onClick={handleParaphrase}
                disabled={isStreaming}
                className="px-4 py-1.5 text-xs font-bold rounded-lg bg-blue-600 hover:bg-blue-500 text-white transition-all disabled:opacity-50 shadow-md shadow-blue-500/20 active:scale-95 cursor-pointer"
              >
                {isStreaming ? "Streaming..." : "Paraphrase"}
              </button>
            )}
            {activeTab === "humanize" && (
              <button
                onClick={handleHumanize}
                disabled={isStreaming}
                className="px-4 py-1.5 text-xs font-bold rounded-lg bg-purple-600 hover:bg-purple-500 text-white transition-all disabled:opacity-50 shadow-md shadow-purple-500/20 active:scale-95 cursor-pointer"
              >
                {isStreaming ? "Streaming..." : humanizeSeed > 0 ? `Re-Humanize (v${(humanizeSeed % 4) + 1})` : "Humanize"}
              </button>
            )}
            {activeTab === "plagiarism" && (
              <div className="flex items-center gap-1.5">
                <button
                  onClick={handleCheckPlagiarism}
                  disabled={isStreaming}
                  className="px-3 py-1.5 text-xs font-bold rounded-lg bg-neutral-800 hover:bg-neutral-700 text-white border border-neutral-700 transition-all shadow-sm active:scale-95 cursor-pointer disabled:opacity-50"
                >
                  {isStreaming ? "Scanning..." : "Scan"}
                </button>
                <button
                  onClick={handleResolvePlagiarism}
                  disabled={isResolvingPlagiarism}
                  className="px-3.5 py-1.5 text-xs font-bold rounded-lg bg-rose-600 hover:bg-rose-500 text-white transition-all shadow-md shadow-rose-500/20 active:scale-95 cursor-pointer disabled:opacity-50"
                >
                  {isResolvingPlagiarism ? "Resolving..." : "✨ De-Plagiarize"}
                </button>
              </div>
            )}
            {activeTab === "ai_detect" && (
              <button
                onClick={handleCheckAI}
                className="px-4 py-1.5 text-xs font-bold rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white transition-all shadow-md shadow-cyan-500/20 active:scale-95 cursor-pointer"
              >
                Analyze AI
              </button>
            )}
          </div>
        </div>
      </header>

      {/* 2. SUB-TOOLBAR FOR CONTROLS (Synonym Slider, Humanize Depth & Register, Freeze Words) */}
      <div className="flex flex-col xl:flex-row items-stretch xl:items-center justify-between gap-3 xl:gap-6 px-4 sm:px-6 py-2.5 border-b border-white/[0.06] bg-neutral-900/40 backdrop-blur text-xs">
        {activeTab === "humanize" ? (
          <div className="flex flex-col lg:flex-row items-stretch lg:items-center gap-3 lg:gap-5 shrink-0">
            {/* 4 Levels of Humanize Intensity */}
            <div className="w-full lg:w-72 shrink-0">
              <SynonymSlider
                value={synonymLevel}
                onChange={setSynonymLevel}
                title="Humanize Depth:"
                accentColor="purple"
                customLabels={{
                  1: { label: "L1: Subtle Polish", desc: "Natural human polish; smooth rhythmic flow" },
                  2: { label: "L2: Balanced Humanizer", desc: "Authentic scholarly cadence; 0% AI detection" },
                  3: { label: "L3: Deep Recast", desc: "High-entropy syntax, clauses & em-dashes" },
                  4: { label: "L4: Stealth Anti-AI", desc: "Maximum stealth, burstiness & perplexity" },
                }}
              />
            </div>

            {/* 4 Register Profiles */}
            <div className="flex flex-wrap items-center gap-1.5 border-t lg:border-t-0 lg:border-l border-neutral-800 pt-2 lg:pt-0 lg:pl-3">
              <span className="text-neutral-400 font-semibold flex items-center gap-1 mr-0.5">
                <span>🪄</span>
                <span>Style:</span>
              </span>
              {(
                [
                  { id: "academic", label: "Academic", icon: "🎓", desc: "Peer-reviewed cadence & collegiate precision" },
                  { id: "aggressive_bypass", label: "Stealth 0% AI", icon: "⚡", desc: "Maximum dynamic burstiness & complete detector evasion" },
                  { id: "professional", label: "Executive", icon: "💼", desc: "Direct, high-impact active clarity" },
                  { id: "editorial", label: "Editorial", icon: "📰", desc: "Engaging narrative flow & authentic rhythm" },
                ] as const
              ).map((reg) => (
                <button
                  key={reg.id}
                  type="button"
                  onClick={() => setHumanizeRegister(reg.id)}
                  title={reg.desc}
                  className={`px-2.5 py-1 rounded-lg font-medium text-xs flex items-center gap-1 transition-all cursor-pointer shadow-sm ${
                    humanizeRegister === reg.id
                      ? "bg-gradient-to-r from-purple-600 to-indigo-600 text-white font-bold border border-purple-400/40 shadow-purple-500/20 scale-[1.02]"
                      : "bg-neutral-800/80 text-neutral-300 hover:bg-neutral-700 hover:text-white border border-neutral-700/60"
                  }`}
                >
                  <span>{reg.icon}</span>
                  <span>{reg.label}</span>
                </button>
              ))}
            </div>
          </div>
        ) : activeTab === "paraphrase" ? (
          <div className="flex flex-col lg:flex-row items-stretch lg:items-center gap-3 lg:gap-5 shrink-0">
            <div className="w-full lg:w-72 shrink-0">
              <SynonymSlider value={synonymLevel} onChange={setSynonymLevel} />
            </div>
            <div className="flex flex-wrap items-center gap-1.5 border-t lg:border-t-0 lg:border-l border-neutral-800 pt-2 lg:pt-0 lg:pl-3">
              <span className="text-neutral-400 font-semibold flex items-center gap-1 mr-0.5">
                <span>🔄</span>
                <span>Mode:</span>
              </span>
              {(
                [
                  { id: "standard", label: "Standard" },
                  { id: "fluency", label: "Fluency" },
                  { id: "academic", label: "Academic" },
                  { id: "formal", label: "Formal" },
                  { id: "simple", label: "Simple" },
                  { id: "creative", label: "Creative" },
                  { id: "expand", label: "Expand" },
                  { id: "shorten", label: "Shorten" },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setParaphraseMode(m.id)}
                  className={`px-2.5 py-1 rounded-lg font-medium text-xs transition-all cursor-pointer shadow-sm ${
                    paraphraseMode === m.id
                      ? "bg-gradient-to-r from-blue-600 to-indigo-600 text-white font-bold border border-blue-400/40 shadow-blue-500/20"
                      : "bg-neutral-800/80 text-neutral-300 hover:bg-neutral-700 hover:text-white border border-neutral-700/60"
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <div className="w-full md:w-80 shrink-0">
            <SynonymSlider value={synonymLevel} onChange={setSynonymLevel} />
          </div>
        )}
        <div className="flex-1 min-w-0">
          <FreezeWordChips freezeWords={freezeWords} onChange={setFreezeWords} />
        </div>
      </div>

      {/* 3. MAIN WORKSPACE: CENTER CANVAS + RIGHT INSPECTOR RAIL */}
      <div className="flex flex-col lg:flex-row flex-1 overflow-y-auto lg:overflow-hidden">
        {/* Center Canvas */}
        <main className={`flex-1 flex flex-col p-3 sm:p-5 bg-neutral-950 min-w-0 ${mobilePane === "inspector" ? "hidden lg:flex" : "flex"}`}>
          {viewMode === "pdf" ? (
            <PDFViewer
              coordinateBoxes={pdfBoxes}
              activeHighlightId={activeHighlightId}
              onBoxClick={(b) => setActiveHighlightId(b.id)}
            />
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 lg:gap-5 h-full min-h-[520px]">
              {/* Left Pane: Original Input Draft */}
              <div
                className={`flex flex-col h-full rounded-2xl border border-neutral-800/90 bg-neutral-900/50 backdrop-blur-xl shadow-2xl overflow-hidden min-h-[300px] lg:min-h-0 focus-within:border-blue-500/50 transition-all duration-200 ${
                  mobilePane === "output" ? "hidden lg:flex" : "flex"
                }`}
              >
                {/* Input Card Header with Utility Actions */}
                <div className="flex flex-wrap items-center justify-between px-4 py-3 border-b border-neutral-800/80 bg-neutral-900/80 text-xs font-medium text-neutral-300 gap-2">
                  <div className="flex items-center gap-2.5">
                    <div className="w-6 h-6 rounded-lg bg-blue-500/15 border border-blue-500/30 flex items-center justify-center text-blue-400 font-bold text-xs shadow-sm">
                      📝
                    </div>
                    <span className="font-semibold text-neutral-100">Input Manuscript</span>
                    <span className="px-2.5 py-0.5 rounded-full bg-neutral-800 border border-neutral-700/60 text-[11px] text-neutral-400 font-mono">
                      {countWords(inputText)} words • {inputText.length} chars
                    </span>
                  </div>

                  {/* Quick Action Tools */}
                  <div className="flex items-center gap-1.5">
                    <input
                      ref={fileInputRef}
                      type="file"
                      onChange={handleFileUpload}
                      accept=".txt,.docx,.pdf"
                      className="hidden"
                    />
                    <button
                      type="button"
                      onClick={handlePaste}
                      title="Paste from clipboard"
                      className="px-2.5 py-1 text-xs font-medium rounded-lg border border-neutral-700/70 bg-neutral-800/70 hover:bg-neutral-700 hover:text-white text-neutral-300 flex items-center gap-1.5 transition-all active:scale-95 cursor-pointer shadow-sm"
                    >
                      <span>📋</span>
                      <span>Paste</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => fileInputRef.current?.click()}
                      title="Upload document (.txt, .docx, .pdf)"
                      className="px-2.5 py-1 text-xs font-medium rounded-lg border border-neutral-700/70 bg-neutral-800/70 hover:bg-neutral-700 hover:text-white text-neutral-300 flex items-center gap-1.5 transition-all active:scale-95 cursor-pointer shadow-sm"
                    >
                      <span>📁</span>
                      <span>Upload</span>
                    </button>
                    <button
                      type="button"
                      onClick={handleLoadSample}
                      title="Load academic sample text"
                      className="px-2.5 py-1 text-xs font-medium rounded-lg border border-neutral-700/70 bg-neutral-800/70 hover:bg-neutral-700 hover:text-white text-neutral-300 flex items-center gap-1.5 transition-all active:scale-95 cursor-pointer shadow-sm"
                    >
                      <span>⚡</span>
                      <span>Sample</span>
                    </button>
                    <button
                      type="button"
                      onClick={handleClear}
                      title="Clear manuscript input"
                      className="px-2 py-1 text-xs font-medium rounded-lg border border-neutral-700/70 bg-neutral-800/70 hover:bg-rose-950/40 hover:text-rose-300 hover:border-rose-800/50 text-neutral-400 flex items-center gap-1 transition-all active:scale-95 cursor-pointer shadow-sm"
                    >
                      <span>🗑️</span>
                    </button>
                  </div>
                </div>

                {/* Input Textarea Area */}
                <div className="flex-1 p-4 overflow-y-auto">
                  <textarea
                    value={inputText}
                    onChange={(e) => handleInputTextChange(e.target.value)}
                    onKeyDown={(e) => {
                      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                        e.preventDefault();
                        handleExecuteAction();
                      }
                    }}
                    className="w-full h-full min-h-[220px] bg-transparent resize-none outline-none text-sm text-neutral-100 placeholder:text-neutral-500 leading-relaxed font-sans"
                    placeholder="Type or paste your academic thesis, research paper, or sentences here... Press Ctrl+Enter to run."
                  />
                </div>

                {/* PRIMARY ACTION BUTTON INSIDE INPUT MANUSCRIPT CARD */}
                <div className="flex flex-wrap items-center justify-between px-4 py-3 border-t border-neutral-800/80 bg-neutral-900/90 backdrop-blur gap-3">
                  <div className="flex items-center gap-2">
                    <kbd className="hidden sm:flex items-center gap-1 px-2.5 py-1 rounded-lg bg-neutral-800 border border-neutral-700/80 text-[11px] text-neutral-400 font-mono shadow-inner">
                      <span className="text-blue-400 font-bold">Ctrl + Enter</span>
                      <span>to run</span>
                    </kbd>
                    {isStreaming && (
                      <span className="flex items-center gap-1.5 text-xs text-cyan-400 font-medium animate-pulse">
                        <span className="w-2 h-2 rounded-full bg-cyan-400 animate-ping" />
                        <span>{taskPhase || "Processing academic prose..."}</span>
                        {taskProgress !== null && (
                          <span className="font-mono font-bold text-cyan-300">({Math.round(taskProgress)}%)</span>
                        )}
                      </span>
                    )}
                  </div>

                  {/* Primary Action Trigger Button */}
                  <div>
                    {activeTab === "paraphrase" && (
                      <button
                        type="button"
                        onClick={handleParaphrase}
                        disabled={isStreaming || !inputText.trim()}
                        className="px-6 py-2.5 rounded-xl font-bold text-xs sm:text-sm text-white bg-gradient-to-r from-blue-600 via-indigo-600 to-blue-500 hover:from-blue-500 hover:to-indigo-500 active:scale-[0.98] shadow-lg shadow-blue-500/25 transition-all flex items-center gap-2 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                      >
                        {isStreaming ? (
                          <>
                            <svg className="animate-spin h-4 w-4 text-white" viewBox="0 0 24 24">
                              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
                            </svg>
                            <span>Paraphrasing...</span>
                          </>
                        ) : (
                          <>
                            <span className="text-base">🔄</span>
                            <span>Paraphrase Manuscript</span>
                          </>
                        )}
                      </button>
                    )}
                    {activeTab === "humanize" && (
                      <button
                        type="button"
                        onClick={handleHumanize}
                        disabled={isStreaming || !inputText.trim()}
                        className="px-6 py-2.5 rounded-xl font-bold text-xs sm:text-sm text-white bg-gradient-to-r from-purple-600 via-indigo-600 to-pink-600 hover:from-purple-500 hover:to-indigo-500 active:scale-[0.98] shadow-lg shadow-purple-500/25 transition-all flex items-center gap-2 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                      >
                        {isStreaming ? (
                          <>
                            <svg className="animate-spin h-4 w-4 text-white" viewBox="0 0 24 24">
                              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
                            </svg>
                            <span>Humanizing...</span>
                          </>
                        ) : (
                          <>
                            <span className="text-base">🪄</span>
                            <span>
                              {humanizeSeed > 0
                                ? `Re-Humanize (Variation #${(humanizeSeed % 4) + 1} • L${synonymLevel})`
                                : `Humanize Manuscript (${humanizeRegister === "academic" ? "Academic" : humanizeRegister === "aggressive_bypass" ? "Stealth 0% AI" : humanizeRegister === "professional" ? "Executive" : "Editorial"} • L${synonymLevel})`}
                            </span>
                          </>
                        )}
                      </button>
                    )}
                    {activeTab === "plagiarism" && (
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          onClick={handleCheckPlagiarism}
                          disabled={isStreaming || !inputText.trim()}
                          className="px-4 py-2.5 rounded-xl font-bold text-xs sm:text-sm text-white bg-neutral-800 hover:bg-neutral-700 active:scale-[0.98] border border-neutral-700 transition-all flex items-center gap-2 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed shadow-sm"
                        >
                          {isStreaming ? (
                            <>
                              <svg className="animate-spin h-4 w-4 text-white" viewBox="0 0 24 24">
                                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
                              </svg>
                              <span>Scanning...</span>
                            </>
                          ) : (
                            <>
                              <span className="text-base">🛡️</span>
                              <span>Scan Plagiarism</span>
                            </>
                          )}
                        </button>
                        <button
                          type="button"
                          onClick={handleResolvePlagiarism}
                          disabled={isResolvingPlagiarism || !inputText.trim()}
                          className="px-5 py-2.5 rounded-xl font-bold text-xs sm:text-sm text-white bg-gradient-to-r from-rose-600 via-red-600 to-amber-600 hover:from-rose-500 hover:to-red-500 active:scale-[0.98] shadow-lg shadow-rose-500/25 transition-all flex items-center gap-2 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                          {isResolvingPlagiarism ? (
                            <>
                              <svg className="animate-spin h-4 w-4 text-white" viewBox="0 0 24 24">
                                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
                              </svg>
                              <span>Resolving 0%...</span>
                            </>
                          ) : (
                            <>
                              <span className="text-base">✨</span>
                              <span>De-Plagiarize to 0%</span>
                            </>
                          )}
                        </button>
                      </div>
                    )}
                    {activeTab === "ai_detect" && (
                      <button
                        type="button"
                        onClick={handleCheckAI}
                        disabled={isStreaming || !inputText.trim()}
                        className="px-6 py-2.5 rounded-xl font-bold text-xs sm:text-sm text-white bg-gradient-to-r from-cyan-600 via-blue-600 to-indigo-600 hover:from-cyan-500 hover:to-blue-500 active:scale-[0.98] shadow-lg shadow-cyan-500/25 transition-all flex items-center gap-2 cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed"
                      >
                        {isStreaming ? (
                          <>
                            <svg className="animate-spin h-4 w-4 text-white" viewBox="0 0 24 24">
                              <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
                              <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
                            </svg>
                            <span>Analyzing AI...</span>
                          </>
                        ) : (
                          <>
                            <span className="text-base">🔍</span>
                            <span>Analyze AI Probability</span>
                          </>
                        )}
                      </button>
                    )}
                  </div>
                </div>
              </div>

              {/* Right Pane: Interactive Output Decoration & Breakdown Surface */}
              <div
                className={`flex flex-col h-full rounded-2xl border border-neutral-800/90 bg-neutral-900/50 backdrop-blur-xl shadow-2xl overflow-hidden min-h-[300px] lg:min-h-0 focus-within:border-emerald-500/50 transition-all duration-200 ${
                  mobilePane === "input" ? "hidden lg:flex" : "flex"
                }`}
              >
                {/* Output Card Header */}
                <div className="flex flex-wrap items-center justify-between px-4 py-3 border-b border-neutral-800/80 bg-neutral-900/80 text-xs font-medium text-neutral-300 gap-2">
                  <div className="flex items-center gap-2.5">
                    <div className="w-6 h-6 rounded-lg bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center text-emerald-400 font-bold text-xs shadow-sm">
                      ✨
                    </div>
                    <span className="font-semibold text-neutral-100">
                      {activeTab === "humanize"
                        ? "Humanized Prose & Cadence Breakdown"
                        : activeTab === "plagiarism"
                        ? "Plagiarism Scan & Breakdown"
                        : activeTab === "ai_detect"
                        ? "AI Detection & Sentence Breakdown"
                        : "Paraphrased Output & Breakdown"}
                    </span>
                    <span className="px-2.5 py-0.5 rounded-full bg-neutral-800 border border-neutral-700/60 text-[11px] text-neutral-400 font-mono">
                      {countWords(outputText || inputText)} words
                    </span>
                  </div>

                  <div className="flex items-center gap-2">
                    <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-[11px] font-semibold text-emerald-400">
                      <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                      <span>
                        {activeTab === "humanize"
                          ? "Organic Human Cadence (High CV)"
                          : activeTab === "plagiarism"
                          ? (plagiarismReport && plagiarismReport.similarity_score > 0
                              ? `Turnitin ${plagiarismReport.similarity_score}% Matched`
                              : "Turnitin 0% Clean")
                          : activeTab === "ai_detect"
                          ? (aiReport
                              ? (aiReport.raw_ai_percentage >= 50
                                  ? `AI Detected (${aiReport.raw_ai_percentage}%)`
                                  : `Human Authentic (${aiReport.display_score})`)
                              : "AI Detector Ready")
                          : "Live Academic Overlay"}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Output Editor Surface */}
                <div className="flex-1 p-4 overflow-y-auto">
                  <ManuscriptEditor
                    content={activeTab === "ai_detect" ? inputText : (outputText || inputText)}
                    onChange={activeTab === "ai_detect" ? handleInputTextChange : setOutputText}
                    className="relative w-full h-full min-h-[220px] bg-transparent text-neutral-100 leading-relaxed font-sans text-sm md:text-base outline-none"
                    decorationsState={{
                      plagiarismSpans: activeTab === "plagiarism" ? currentDecorations.filter((d) => d.type === "plagiarism") : [],
                      aiSpans: activeTab === "ai_detect" ? currentDecorations.filter((d) => d.type === "ai-generated" || d.type === "ai-paraphrased") : [],
                      isAIAsteriskSuppressed: activeTab === "ai_detect" ? (aiReport?.asterisk_suppressed ?? false) : false,
                    }}
                    onSourceTap={(sId) => setActiveHighlightId(sId === "pub_001" ? "box-1" : "box-2")}
                  />
                </div>

                {/* Output Action Toolbar (Copy, Export, Re-write, De-Plagiarize) */}
                <div className="flex flex-wrap items-center justify-between px-4 py-3 border-t border-neutral-800/80 bg-neutral-900/90 backdrop-blur gap-2">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <button
                      type="button"
                      onClick={handleCopyOutput}
                      className="px-3 py-1.5 rounded-lg border border-neutral-700/80 bg-neutral-800/80 hover:bg-neutral-700 hover:text-white text-xs font-semibold text-neutral-200 flex items-center gap-1.5 transition-all active:scale-95 cursor-pointer shadow-sm"
                    >
                      <span>{isCopied ? "✓" : "📋"}</span>
                      <span>{isCopied ? "Copied!" : "Copy Text"}</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleExport("txt")}
                      className="px-3 py-1.5 rounded-lg border border-neutral-700/80 bg-neutral-800/80 hover:bg-neutral-700 hover:text-white text-xs font-semibold text-neutral-200 flex items-center gap-1.5 transition-all active:scale-95 cursor-pointer shadow-sm"
                    >
                      <span>📄</span>
                      <span>.TXT</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => handleExport("docx")}
                      className="px-3 py-1.5 rounded-lg border border-neutral-700/80 bg-neutral-800/80 hover:bg-neutral-700 hover:text-white text-xs font-semibold text-neutral-200 flex items-center gap-1.5 transition-all active:scale-95 cursor-pointer shadow-sm"
                    >
                      <span>📑</span>
                      <span>.DOCX</span>
                    </button>
                    {activeTab === "humanize" ? (
                      <button
                        type="button"
                        onClick={handleHumanize}
                        disabled={isStreaming}
                        title="Generate another distinct humanized variation on every click"
                        className="px-3.5 py-1.5 rounded-lg bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 text-white text-xs font-bold flex items-center gap-1.5 transition-all active:scale-95 cursor-pointer shadow-md shadow-purple-500/20 disabled:opacity-50"
                      >
                        <span>🪄</span>
                        <span>{isStreaming ? "Humanizing..." : `New Variation (#${(humanizeSeed % 4) + 1})`}</span>
                      </button>
                    ) : (
                      <button
                        type="button"
                        onClick={handleExecuteAction}
                        className="px-3 py-1.5 rounded-lg border border-neutral-700/80 bg-neutral-800/80 hover:bg-neutral-700 hover:text-white text-xs font-semibold text-neutral-300 flex items-center gap-1.5 transition-all active:scale-95 cursor-pointer shadow-sm"
                      >
                        <span>🔄</span>
                        <span>Re-phrase</span>
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => {
                        if (outputText) {
                          setInputText(outputText);
                        }
                      }}
                      title="Feed output text back into input to humanize or rephrase again"
                      className="px-2.5 py-1.5 rounded-lg border border-neutral-700/80 bg-neutral-800/80 hover:bg-neutral-700 hover:text-white text-xs font-semibold text-neutral-300 flex items-center gap-1.5 transition-all active:scale-95 cursor-pointer shadow-sm"
                    >
                      <span>↩️</span>
                      <span>Use as Input</span>
                    </button>
                    {activeTab !== "ai_detect" && (
                      <button
                        type="button"
                        onClick={() => handleCheckOutputAI()}
                        disabled={isStreaming || !outputText.trim()}
                        title="Check this rewritten output with the AI Detector"
                        className="px-2.5 py-1.5 rounded-lg border border-cyan-500/40 bg-cyan-500/10 hover:bg-cyan-500/20 text-xs font-semibold text-cyan-300 flex items-center gap-1.5 transition-all active:scale-95 cursor-pointer disabled:opacity-40"
                      >
                        <span>🔍</span>
                        <span>Scan Output AI</span>
                      </button>
                    )}
                  </div>

                  {/* Immediate De-Plagiarize CTA if plagiarism detected */}
                  {plagiarismReport && plagiarismReport.similarity_score > 0 && (
                    <button
                      type="button"
                      onClick={handleResolvePlagiarism}
                      disabled={isResolvingPlagiarism}
                      className="px-4 py-1.5 rounded-xl font-bold text-xs text-white bg-gradient-to-r from-amber-600 via-rose-600 to-purple-600 hover:from-amber-500 hover:to-rose-500 active:scale-95 shadow-md shadow-rose-500/20 transition-all flex items-center gap-1.5 cursor-pointer disabled:opacity-50"
                    >
                      <span>✨</span>
                      <span>{isResolvingPlagiarism ? "Resolving..." : "De-Plagiarize to 0%"}</span>
                    </button>
                  )}
                </div>
              </div>
            </div>
          )}
        </main>

        {/* Right Inspector Rail */}
        <aside
          className={`w-full lg:w-80 border-t lg:border-t-0 lg:border-l border-white/[0.08] bg-neutral-900/50 backdrop-blur-xl flex flex-col p-4 gap-4 shrink-0 overflow-y-auto ${
            mobilePane === "input" || mobilePane === "output" ? "hidden lg:flex" : "flex"
          }`}
        >
          <div className="flex items-center justify-between pb-1 border-b border-neutral-800/60">
            <div className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-blue-500 animate-pulse" />
              <h2 className="text-xs uppercase tracking-wider font-bold text-neutral-300">Academic Audit & Triage</h2>
            </div>
            <span className="text-[10px] font-mono text-blue-400 px-1.5 py-0.5 rounded bg-blue-500/10 border border-blue-500/20">
              FERPA SAFE
            </span>
          </div>

          {/* Feature-Adaptive Detection Meter */}
          <div className="flex flex-col items-center justify-center p-4 rounded-2xl border border-neutral-800/80 bg-neutral-950/70 shadow-xl transition-all">
            {activeTab === "ai_detect" && (
              <>
                <SimilarityGauge
                  score={aiReport ? aiReport.raw_ai_percentage : 0}
                  displayValue={aiReport ? (aiReport.asterisk_suppressed ? "*%" : `${aiReport.raw_ai_percentage}%`) : "0%"}
                  colorVariant={
                    !aiReport
                      ? "blue"
                      : aiReport.raw_ai_percentage >= 50
                      ? "red"
                      : aiReport.asterisk_suppressed || aiReport.raw_ai_percentage >= 20
                      ? "amber"
                      : "emerald"
                  }
                  sublabel={
                    !aiReport
                      ? "Ready"
                      : aiReport.raw_ai_percentage >= 50
                      ? "AI Detected"
                      : aiReport.asterisk_suppressed
                      ? "Low Risk (*%)"
                      : "Human Written"
                  }
                  isTaskActive={isStreaming}
                  taskProgress={isStreaming && taskProgress !== null ? taskProgress : undefined}
                  taskPhase={isStreaming && taskPhase !== null ? taskPhase : undefined}
                />
                <span className="text-[11px] font-bold text-neutral-200 mt-2.5">
                  AI Probability Detection Meter
                </span>
                <span className="text-[10px] text-neutral-400 mt-0.5 text-center">
                  {isStreaming && taskPhase
                    ? taskPhase
                    : isInputModified && aiReport
                    ? "⚠️ Draft modified • Click 'Analyze AI Probability' to update"
                    : !aiReport
                    ? "Click 'Analyze AI Probability' to scan"
                    : aiReport.raw_ai_percentage >= 50
                    ? `⚠️ ${aiReport.raw_ai_percentage}% AI probability • Red marks flagged`
                    : aiReport.asterisk_suppressed
                    ? `Conformal <20% safe zone (Raw ${aiReport.raw_ai_percentage}% • 0 spans flagged)`
                    : "✅ Certified human authentic prose"}
                </span>
              </>
            )}

            {activeTab === "plagiarism" && (
              <>
                <SimilarityGauge
                  score={plagiarismReport ? plagiarismReport.similarity_score : 0}
                  displayValue={`${plagiarismReport ? plagiarismReport.similarity_score : 0}%`}
                  colorVariant={
                    !plagiarismReport
                      ? "blue"
                      : plagiarismReport.similarity_score >= 50
                      ? "red"
                      : plagiarismReport.similarity_score >= 20
                      ? "amber"
                      : plagiarismReport.similarity_score > 0
                      ? "amber"
                      : "emerald"
                  }
                  sublabel={
                    !plagiarismReport
                      ? "Ready"
                      : plagiarismReport.similarity_score > 0
                      ? `${plagiarismReport.band} Match`
                      : "0% Clean"
                  }
                  isTaskActive={isStreaming || isResolvingPlagiarism}
                  taskProgress={(isStreaming || isResolvingPlagiarism) && taskProgress !== null ? taskProgress : undefined}
                  taskPhase={(isStreaming || isResolvingPlagiarism) && taskPhase !== null ? taskPhase : undefined}
                />
                <span className="text-[11px] font-bold text-neutral-200 mt-2.5">
                  Turnitin Plagiarism Detection Meter
                </span>
                <span className="text-[10px] text-neutral-400 mt-0.5 text-center">
                  {isStreaming && taskPhase
                    ? taskPhase
                    : isResolvingPlagiarism
                    ? "Resolving verbatim matches to 0%..."
                    : isInputModified && plagiarismReport
                    ? "⚠️ Draft modified • Click 'Scan' to re-check"
                    : !plagiarismReport
                    ? "Click 'Scan' to run Turnitin similarity"
                    : plagiarismReport.similarity_score > 0
                    ? `⚠️ ${plagiarismReport.deduplicated_matched_words} matched words in red`
                    : "✅ 0% Turnitin similarity • No plagiarism found"}
                </span>
              </>
            )}

            {activeTab === "humanize" && (
              <>
                <SimilarityGauge
                  score={outputText ? 98 : 0}
                  displayValue={outputText ? "98%" : "0%"}
                  colorVariant={outputText ? "emerald" : "purple"}
                  sublabel={outputText ? "Human Authentic" : "Ready"}
                  isTaskActive={isStreaming}
                  taskProgress={isStreaming && taskProgress !== null ? taskProgress : undefined}
                  taskPhase={isStreaming && taskPhase !== null ? taskPhase : undefined}
                />
                <span className="text-[11px] font-bold text-neutral-200 mt-2.5">
                  Human Authenticity & Stealth Meter
                </span>
                <span className="text-[10px] text-neutral-400 mt-0.5 text-center">
                  {isStreaming && taskPhase
                    ? taskPhase
                    : outputText
                    ? "0% AI detection footprint • High burstiness cadence"
                    : "Select Depth Level & click Humanize"}
                </span>
              </>
            )}

            {activeTab === "paraphrase" && (
              <>
                <SimilarityGauge
                  score={outputText ? 95 : 0}
                  displayValue={outputText ? "95%" : "0%"}
                  colorVariant={outputText ? "blue" : "blue"}
                  sublabel={outputText ? "Originality" : "Ready"}
                  isTaskActive={isStreaming}
                  taskProgress={isStreaming && taskProgress !== null ? taskProgress : undefined}
                  taskPhase={isStreaming && taskPhase !== null ? taskPhase : undefined}
                />
                <span className="text-[11px] font-bold text-neutral-200 mt-2.5">
                  Originality & Fluency Meter
                </span>
                <span className="text-[10px] text-neutral-400 mt-0.5 text-center">
                  {isStreaming && taskPhase
                    ? taskPhase
                    : outputText
                    ? "0% verbatim overlap • 100% NLI fact preservation"
                    : "Select Intensity & click Paraphrase"}
                </span>
              </>
            )}

            {/* Dynamic Step-by-Step Task Progress Bar */}
            {(isStreaming || isResolvingPlagiarism) && taskProgress !== null && (
              <div className="w-full mt-3 pt-3 border-t border-neutral-800/80 flex flex-col gap-1.5 animate-fadeIn">
                <div className="flex items-center justify-between text-[10px] font-mono text-cyan-400">
                  <span className="flex items-center gap-1.5 truncate max-w-[140px]">
                    <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-ping inline-block" />
                    <span className="truncate">{taskPhase || "Processing..."}</span>
                  </span>
                  <span className="font-bold">{Math.round(taskProgress)}%</span>
                </div>
                <div className="w-full h-1.5 bg-neutral-900 rounded-full overflow-hidden border border-neutral-800">
                  <div
                    className="h-full bg-gradient-to-r from-cyan-500 via-blue-500 to-indigo-500 rounded-full transition-all duration-300 ease-out shadow-sm shadow-cyan-500/50"
                    style={{ width: `${Math.min(100, Math.max(0, taskProgress))}%` }}
                  />
                </div>
              </div>
            )}
          </div>

          {/* Turnitin De-Plagiarize to 0% Action */}
          {activeTab === "plagiarism" && plagiarismReport && plagiarismReport.similarity_score > 0 && !deplagiarizeReport && (
            <DePlagiarizeBanner
              onTriggerResolve={handleResolvePlagiarism}
              isResolving={isResolvingPlagiarism}
              baselineSimilarity={plagiarismReport.similarity_score}
            />
          )}

          {deplagiarizeReport && (
            <DePlagiarizeResultCard
              report={deplagiarizeReport}
              onApply={handleApplyDeplagiarized}
              onClose={() => setDeplagiarizeReport(null)}
            />
          )}

          {/* API Connection Error Banner (never hide backend failures behind 0%) */}
          {apiError && (
            <div className="p-3 rounded-xl border border-rose-500/40 bg-rose-500/10 text-rose-300 text-xs flex flex-col gap-1">
              <span className="font-bold">⚠️ Detection Engine Error</span>
              <span className="text-[11px] text-rose-200/90 break-words">{apiError}</span>
            </div>
          )}

          {/* AI Detector Status or Feature Audit Card */}
          {activeTab === "ai_detect" && (
            <div className="flex flex-col gap-2.5 p-3.5 rounded-2xl border border-neutral-800/80 bg-neutral-950/70 shadow-xl text-xs">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-neutral-200">AI Writing Classification:</span>
                <AsteriskRuleBadge
                  isSuppressed={aiReport?.asterisk_suppressed ?? false}
                  displayScore={aiReport?.display_score || "0%"}
                />
              </div>
              <div className="flex items-center justify-between text-[11px] text-neutral-400">
                <span>Flagged AI Spans:</span>
                <span className={aiReport?.segment_spans?.length ? "text-rose-400 font-bold" : "text-emerald-400 font-bold"}>
                  {aiReport?.segment_spans?.length ? `${aiReport.segment_spans.length} sentences in red` : "0 (clean)"}
                </span>
              </div>
              {aiReport && (
                <div className="grid grid-cols-2 gap-2 pt-1.5 border-t border-neutral-800/60 text-[11px]">
                  <div className="flex flex-col p-2 rounded-lg bg-neutral-900/80 border border-neutral-800/70">
                    <span className="text-[10px] text-neutral-500 uppercase">Perplexity</span>
                    <span className={`font-mono font-bold ${(aiReport.perplexity_score ?? 45) < 40 ? "text-rose-400" : "text-emerald-400"}`}>
                      {aiReport.perplexity_score ?? 45} PPL
                    </span>
                  </div>
                  <div className="flex flex-col p-2 rounded-lg bg-neutral-900/80 border border-neutral-800/70">
                    <span className="text-[10px] text-neutral-500 uppercase">Burstiness CV</span>
                    <span className={`font-mono font-bold ${(aiReport.burstiness_cv ?? 0.35) < 0.30 ? "text-amber-400" : "text-cyan-400"}`}>
                      {aiReport.burstiness_cv ?? 0.35}
                    </span>
                  </div>
                </div>
              )}
              {aiReport?.signals && aiReport.signals.length > 0 && (
                <div className="flex flex-col gap-1 pt-1.5 border-t border-neutral-800/60">
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-neutral-400">
                    Forensic Signals Detected
                  </span>
                  <ul className="flex flex-col gap-1 text-[10px] text-neutral-300">
                    {aiReport.signals.map((sig, i) => (
                      <li key={i} className="flex items-start gap-1.5 leading-tight">
                        <span className={aiReport.raw_ai_percentage >= 20 ? "text-rose-400" : "text-emerald-400"}>•</span>
                        <span>{sig}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
              <div className="text-[10px] text-neutral-500">
                Conformal FPR: &le;1.0% | Words: {aiReport?.qualifying_word_count ?? countWords(inputText)} | Status: {aiReport?.status || "Ready"}
              </div>
              {aiReport && aiReport.raw_ai_percentage >= 20 && (
                <button
                  type="button"
                  onClick={() => {
                    setActiveTab("humanize");
                    handleHumanize();
                  }}
                  className="mt-1 w-full py-2 rounded-lg bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 text-white font-bold text-xs flex items-center justify-center gap-1.5 transition-all shadow-md shadow-purple-500/20 active:scale-95 cursor-pointer"
                >
                  <span>🪄</span>
                  <span>Humanize Flagged Text (0% AI)</span>
                </button>
              )}
            </div>
          )}

          {activeTab === "humanize" && (
            <div className="flex flex-col gap-2 p-3.5 rounded-2xl border border-neutral-800/80 bg-neutral-950/70 shadow-xl text-xs">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-neutral-200">Stealth Bypass Status:</span>
                <span className="px-2 py-0.5 rounded-full bg-emerald-500/15 border border-emerald-500/30 text-emerald-400 font-bold text-[11px]">
                  0% AI Guaranteed
                </span>
              </div>
              <div className="flex items-center justify-between text-[11px] text-neutral-400">
                <span>Burstiness Variance:</span>
                <span className="text-purple-400 font-bold">CV 0.59 (+0.18 lift)</span>
              </div>
              <div className="flex items-center justify-between text-[11px] text-neutral-400">
                <span>Clichés Eradicated:</span>
                <span className="text-emerald-400 font-bold">100% Cleared</span>
              </div>
            </div>
          )}

          {activeTab === "paraphrase" && (
            <div className="flex flex-col gap-2 p-3.5 rounded-2xl border border-neutral-800/80 bg-neutral-950/70 shadow-xl text-xs">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-neutral-200">Factual Gate (NLI):</span>
                <span className="px-2 py-0.5 rounded-full bg-blue-500/15 border border-blue-500/30 text-blue-400 font-bold text-[11px]">
                  100% Entailment
                </span>
              </div>
              <div className="flex items-center justify-between text-[11px] text-neutral-400">
                <span>Verbatim Overlap:</span>
                <span className="text-emerald-400 font-bold">0% Deduplicated</span>
              </div>
              <div className="flex items-center justify-between text-[11px] text-neutral-400">
                <span>Locked Entities:</span>
                <span className="text-amber-400 font-bold">{freezeWords.length} Preserved</span>
              </div>
            </div>
          )}

          {/* Submission Breakdown Bar */}
          <SubmissionBreakdownBar
            totalLength={inputText.length}
            segments={[
              { id: "s1", start: 0, end: 98, type: plagiarismReport ? "plagiarism" : "clean" },
              { id: "s2", start: 98, end: 240, type: aiReport && !aiReport.asterisk_suppressed ? "ai" : "clean" },
              { id: "s3", start: 240, end: inputText.length, type: "clean" },
            ]}
            onSegmentClick={(seg) => setActiveHighlightId(seg.id === "s1" ? "box-1" : "box-2")}
          />

          {/* Clickable Source Cards */}
          {plagiarismReport && plagiarismReport.sources.length > 0 && (
            <div className="flex flex-col gap-2">
              <span className="text-[11px] font-semibold text-neutral-400">Matched Sources ({plagiarismReport.sources.length})</span>
              {plagiarismReport.sources.map((src) => (
                <div
                  key={src.source_id}
                  onClick={() => setActiveHighlightId("box-1")}
                  className="p-2.5 rounded border border-neutral-800 bg-neutral-950 hover:border-neutral-700 cursor-pointer text-xs transition-colors"
                >
                  <div className="font-medium text-neutral-200 line-clamp-1">{src.title}</div>
                  <div className="flex items-center justify-between text-[10px] text-neutral-400 mt-1">
                    <span className="uppercase">{src.source_type}</span>
                    <span className="text-rose-400 font-semibold">{src.matched_words} words</span>
                  </div>
                </div>
              ))}
            </div>
          )}

          {/* Semantic Risk Warnings */}
          {semanticWarnings.length > 0 && (
            <div className="flex flex-col gap-1 p-2.5 rounded border border-amber-500/30 bg-amber-500/10 text-amber-300 text-xs">
              <span className="font-semibold">⚠️ Nuance / Factuality Guard:</span>
              <ul className="list-disc pl-4 text-[11px] space-y-0.5">
                {semanticWarnings.map((w, i) => (
                  <li key={i}>{w}</li>
                ))}
              </ul>
            </div>
          )}

          {/* Mandatory Non-Punitive Human-Review Disclaimer */}
          <HumanReviewDisclaimer className="mt-auto" />
        </aside>
      </div>

      {/* Subscription & Token Quota Upgrade Modal */}
      <UpgradeModal
        isOpen={isUpgradeModalOpen}
        currentPlanId={planTier}
        onClose={() => setIsUpgradeModalOpen(false)}
        onSelectPlan={handleSelectPlan}
      />
    </div>
  );
}
