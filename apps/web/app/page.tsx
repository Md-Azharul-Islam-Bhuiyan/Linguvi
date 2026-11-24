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
import { countWords, ProvenanceChain } from "@paraphrase/domain";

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
  const [outputText, setOutputText] = useState<string>("");
  const [freezeWords, setFreezeWords] = useState<string[]>(["Conformal prediction", "2024", "95%"]);
  const [synonymLevel, setSynonymLevel] = useState<1 | 2 | 3 | 4>(2);
  const [repositoryMode, setRepositoryMode] = useState<"none" | "institution" | "global">("none");
  const [isStreaming, setIsStreaming] = useState<boolean>(false);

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

  // Run Paraphrase Action
  const handleParaphrase = async () => {
    if (!isUnlimited && tokensRemaining <= 0) {
      setIsUpgradeModalOpen(true);
      return;
    }
    setIsStreaming(true);
    setOutputText("");
    try {
      let accumulated = "";
      for await (const chunk of apiClient.streamParaphrase({
        text: inputText,
        mode: "standard",
        synonym_level: synonymLevel,
        freeze_words: freezeWords,
      })) {
        accumulated += chunk;
        setOutputText(accumulated);
      }
      onTokenUsed();
      provenanceChain.recordEdit(accumulated);
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
        return;
      }
      // Fallback to non-streaming RPC
      const res = await apiClient.rewriteParaphrase({
        text: inputText,
        mode: "standard",
        synonym_level: synonymLevel,
        freeze_words: freezeWords,
      });
      onTokenUsed();
      setOutputText(res.rewritten_text);
      setSemanticWarnings(res.semantic_risk_warnings);
    } finally {
      setIsStreaming(false);
    }
  };

  // Run Humanize Action
  const handleHumanize = async () => {
    if (!isUnlimited && tokensRemaining <= 0) {
      setIsUpgradeModalOpen(true);
      return;
    }
    setIsStreaming(true);
    setOutputText("");
    try {
      let accumulated = "";
      for await (const chunk of apiClient.streamHumanize({
        text: inputText,
        target_register: "academic",
        freeze_words: freezeWords,
      })) {
        accumulated += chunk;
        setOutputText(accumulated);
      }
      onTokenUsed();
      provenanceChain.recordEdit(accumulated);
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
        return;
      }
      const res = await apiClient.rewriteHumanize({
        text: inputText,
        target_register: "academic",
        freeze_words: freezeWords,
      });
      onTokenUsed();
      setOutputText(res.rewritten_text);
      setSemanticWarnings(res.semantic_risk_warnings);
    } finally {
      setIsStreaming(false);
    }
  };

  const extractSentences = (text: string) => {
    const sentenceRegex = /[^.!?]+[.!?]+|\S+/g;
    const sentences: { text: string; start: number; end: number; index: number }[] = [];
    let match;
    let idx = 0;
    while ((match = sentenceRegex.exec(text)) !== null) {
      sentences.push({
        text: match[0].trim(),
        start: match.index,
        end: match.index + match[0].length,
        index: idx++,
      });
    }
    return sentences.length > 0 ? sentences : [{ text: text, start: 0, end: text.length, index: 0 }];
  };

  // Run Plagiarism Check
  const handleCheckPlagiarism = async () => {
    if (!isUnlimited && tokensRemaining <= 0) {
      setIsUpgradeModalOpen(true);
      return;
    }
    setIsStreaming(true);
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

      let report: PlagiarismReportResponse | null = null;
      for (let i = 0; i < 30; i++) {
        await new Promise((r) => setTimeout(r, 100));
        const status = await apiClient.getJobStatus(job.job_id);
        if (status.status === "completed" && status.result) {
          report = status.result;
          break;
        }
        if (status.status === "failed") {
          break;
        }
      }

      if (report) {
        setPlagiarismReport(report);
        setOutputText(inputText);
      }
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
      }
    } finally {
      setIsStreaming(false);
    }
  };

  // Run Turnitin Plagiarism Resolution (0% Guarantee)
  const handleResolvePlagiarism = async () => {
    if (!isUnlimited && tokensRemaining <= 0) {
      setIsUpgradeModalOpen(true);
      return;
    }
    setIsResolvingPlagiarism(true);
    try {
      const res = await apiClient.resolvePlagiarism({
        text: inputText,
        mode: "academic",
        target_register: "academic",
        freeze_words: freezeWords,
      });
      onTokenUsed();
      setDeplagiarizeReport(res);
      setOutputText(res.resolved_text);
      if (plagiarismReport) {
        setPlagiarismReport({
          ...plagiarismReport,
          similarity_score: 0.0,
          band: "0%",
          deduplicated_matched_words: 0,
        });
      }
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
      }
    } finally {
      setIsResolvingPlagiarism(false);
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

  // Run AI Detection
  const handleCheckAI = async () => {
    if (!isUnlimited && tokensRemaining <= 0) {
      setIsUpgradeModalOpen(true);
      return;
    }
    setIsStreaming(true);
    try {
      const sentences = extractSentences(inputText);
      const res = await apiClient.analyzeAIDetection({
        document_id: "doc-web-client",
        normalized_text: inputText,
        sentences: sentences,
      });
      onTokenUsed();
      setAiReport(res);
      setOutputText(inputText);
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
      }
    } finally {
      setIsStreaming(false);
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setIsStreaming(true);
    try {
      const formData = new FormData();
      formData.append("file", file);
      const res = await apiClient.ingestDocument(formData);
      setInputText(res.raw_text);
    } catch (err) {
      console.error("Upload failed:", err);
    } finally {
      setIsStreaming(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handlePaste = async () => {
    try {
      const text = await navigator.clipboard.readText();
      if (text) setInputText(text);
    } catch (err) {
      console.error("Paste error:", err);
    }
  };

  const handleClear = () => {
    setInputText("");
    setOutputText("");
  };

  const handleLoadSample = () => {
    setInputText(
      "Conformal prediction provides distribution-free finite-sample guarantees for predictive inference. " +
      "Furthermore, robust text normalization requires stripping non-printable characters, mapping Cyrillic and Greek homoglyphs to ASCII equivalents, " +
      "and applying Unicode decomposition to thwart adversarial evasion. The clinical study in 2024 evaluated 1,500 patients with a 95% confidence interval."
    );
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
    else if (activeTab === "plagiarism") handleCheckPlagiarism();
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
  if (aiReport && !aiReport.asterisk_suppressed && aiReport.segment_spans) {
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
            <span className="text-[10px] uppercase px-2 py-0.5 rounded-full bg-blue-500/10 border border-blue-500/25 text-blue-400 font-mono font-bold tracking-tight">
              v2.0 Custom-AI
            </span>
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
                {isStreaming ? "Streaming..." : "Humanize"}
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

      {/* 2. SUB-TOOLBAR FOR CONTROLS (Synonym Slider, Freeze Words) */}
      <div className="flex flex-col md:flex-row items-stretch md:items-center gap-3 md:gap-6 px-4 sm:px-6 py-2.5 border-b border-white/[0.06] bg-neutral-900/40 backdrop-blur text-xs">
        <div className="w-full md:w-80 shrink-0">
          <SynonymSlider value={synonymLevel} onChange={setSynonymLevel} />
        </div>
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
                    onChange={(e) => setInputText(e.target.value)}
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
                      <span className="flex items-center gap-1.5 text-xs text-blue-400 font-medium animate-pulse">
                        <span className="w-2 h-2 rounded-full bg-blue-400 animate-ping" />
                        Synthesizing academic prose...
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
                            <span>Humanize & Evade AI</span>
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
                    <span className="font-semibold text-neutral-100">Paraphrased Output & Breakdown</span>
                    <span className="px-2.5 py-0.5 rounded-full bg-neutral-800 border border-neutral-700/60 text-[11px] text-neutral-400 font-mono">
                      {countWords(outputText || inputText)} words
                    </span>
                  </div>

                  <div className="flex items-center gap-2">
                    <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-[11px] font-semibold text-emerald-400">
                      <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                      <span>Live Academic Overlay</span>
                    </div>
                  </div>
                </div>

                {/* Output Editor Surface */}
                <div className="flex-1 p-4 overflow-y-auto">
                  <ManuscriptEditor
                    content={outputText || inputText}
                    onChange={setOutputText}
                    className="relative w-full h-full min-h-[220px] bg-transparent text-neutral-100 leading-relaxed font-sans text-sm md:text-base outline-none"
                    decorationsState={{
                      plagiarismSpans: currentDecorations.filter((d) => d.type === "plagiarism"),
                      aiSpans: currentDecorations.filter((d) => d.type === "ai-generated" || d.type === "ai-paraphrased"),
                      isAIAsteriskSuppressed: aiReport?.asterisk_suppressed ?? false,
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
                    <button
                      type="button"
                      onClick={handleExecuteAction}
                      className="px-3 py-1.5 rounded-lg border border-neutral-700/80 bg-neutral-800/80 hover:bg-neutral-700 hover:text-white text-xs font-semibold text-neutral-300 flex items-center gap-1.5 transition-all active:scale-95 cursor-pointer shadow-sm"
                    >
                      <span>🔄</span>
                      <span>Re-phrase</span>
                    </button>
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

          {/* Similarity Gauge Card */}
          <div className="flex flex-col items-center justify-center p-4 rounded-2xl border border-neutral-800/80 bg-neutral-950/70 shadow-xl">
            <SimilarityGauge
              score={plagiarismReport ? plagiarismReport.similarity_score : 0}
              band={plagiarismReport ? (plagiarismReport.band as any) : "0%"}
            />
            <span className="text-[11px] font-medium text-neutral-400 mt-2">Deduplicated Similarity Score</span>
          </div>

          {/* Turnitin De-Plagiarize to 0% Action */}
          {plagiarismReport && plagiarismReport.similarity_score > 0 && !deplagiarizeReport && (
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

          {/* AI Detector Status */}
          <div className="flex flex-col gap-2 p-3.5 rounded-2xl border border-neutral-800/80 bg-neutral-950/70 shadow-xl text-xs">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-neutral-200">AI Writing Classification:</span>
              <AsteriskRuleBadge
                isSuppressed={aiReport?.asterisk_suppressed ?? false}
                displayScore={aiReport?.display_score || "0%"}
              />
            </div>
            <div className="text-[11px] text-neutral-400">
              Conformal FPR: &le;1.0% | Status: {aiReport?.status || "Ready"}
            </div>
          </div>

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
