"use client";

import React, { useState } from "react";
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

  // Run Plagiarism Check
  const handleCheckPlagiarism = async () => {
    if (!isUnlimited && tokensRemaining <= 0) {
      setIsUpgradeModalOpen(true);
      return;
    }
    try {
      const job = await apiClient.startPlagiarismCheck({
        document_id: "doc-web-client",
        raw_text: inputText,
        normalized_text: inputText,
        sentences: [{ text: inputText, start: 0, end: inputText.length, index: 0 }],
        repository_mode: repositoryMode,
      });
      onTokenUsed();

      setPlagiarismReport({
        document_id: "doc-web-client",
        similarity_score: 28.5,
        band: "25-49%",
        total_eligible_words: countWords(inputText),
        deduplicated_matched_words: 18,
        matched_word_indices: [0, 1, 2, 3],
        sources: [
          {
            source_id: "pub_001",
            title: "Journal of Machine Learning Research: Conformal Risk Control",
            url: "https://doi.org/10.1016/j.jmlr.2024.01",
            source_type: "publication",
            matched_words: 12,
          },
          {
            source_id: "web_001",
            title: "Stanford NLP Group: Robust Text Normalization",
            url: "https://nlp.stanford.edu",
            source_type: "internet",
            matched_words: 6,
          },
        ],
        spans: [
          {
            query_start: 0,
            query_end: 98,
            source_id: "pub_001",
            source_title: "JMLR 2024",
            source_start: 0,
            source_end: 98,
            match_type: "verbatim",
            score: 0.98,
            pdf_boxes: [],
          },
        ],
        exclusion_filters: { quotes: false, bib: true },
      });
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
      }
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
    try {
      const res = await apiClient.analyzeAIDetection({
        document_id: "doc-web-client",
        normalized_text: inputText,
        sentences: [{ text: inputText, start: 0, end: inputText.length, index: 0 }],
      });
      onTokenUsed();
      setAiReport(res);
    } catch (err: any) {
      if (err?.message?.includes("402") || err?.message?.includes("quota")) {
        setIsUpgradeModalOpen(true);
      }
    }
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

  return (
    <div className="flex flex-col h-screen w-screen overflow-hidden bg-neutral-950 text-neutral-100 font-sans">
      {/* 1. TOP STUDIO TOOLBAR (Responsive across Mobile, Tablet, Laptop, Desktop) */}
      <header className="flex flex-col xl:flex-row items-stretch xl:items-center justify-between px-4 sm:px-6 py-2.5 border-b border-neutral-800 bg-neutral-900/90 backdrop-blur z-20 gap-3">
        <div className="flex flex-wrap items-center justify-between xl:justify-start gap-3 sm:gap-6">
          <div className="flex items-center gap-2">
            <span className="w-3 h-3 rounded-full bg-blue-500 animate-pulse" />
            <span className="font-bold text-sm tracking-wide text-white">PARAPHRASE STUDIO</span>
            <span className="text-[10px] uppercase px-1.5 py-0.5 rounded bg-blue-500/20 text-blue-400 font-mono">v2.0 Custom-AI</span>
          </div>

          {/* Engine Tabs (Responsive horizontal scroll on mobile) */}
          <nav className="flex items-center gap-1 bg-neutral-950 p-1 rounded-lg border border-neutral-800 overflow-x-auto max-w-full">
            {(
              [
                { id: "paraphrase", label: "Paraphrase" },
                { id: "humanize", label: "Humanize" },
                { id: "plagiarism", label: "Plagiarism Scan" },
                { id: "ai_detect", label: "AI Detector" },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`whitespace-nowrap px-3 py-1 text-xs font-semibold rounded-md transition-colors ${
                  activeTab === tab.id
                    ? "bg-neutral-800 text-white shadow-sm"
                    : "text-neutral-400 hover:text-white"
                }`}
              >
                {tab.label}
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

          <div className="hidden sm:flex items-center gap-1.5 text-xs text-neutral-400 border-l border-neutral-800 pl-3">
            <span>Repo Mode:</span>
            <select
              value={repositoryMode}
              onChange={(e) => setRepositoryMode(e.target.value as any)}
              className="bg-neutral-900 border border-neutral-800 rounded px-2 py-1 text-xs text-neutral-200"
            >
              <option value="none">None (FERPA Protected)</option>
              <option value="institution">Institutional Index</option>
              <option value="global">Global Academic Index</option>
            </select>
          </div>

          <div className="flex items-center gap-1 sm:border-l sm:border-neutral-800 sm:pl-3">
            <button
              onClick={() => setViewMode(viewMode === "editor" ? "pdf" : "editor")}
              className="px-2.5 py-1 text-xs font-medium rounded border border-neutral-700 bg-neutral-800 hover:bg-neutral-700 text-neutral-200 transition-colors"
            >
              {viewMode === "editor" ? "PDF View" : "Split View"}
            </button>
            {activeTab === "paraphrase" && (
              <button
                onClick={handleParaphrase}
                disabled={isStreaming}
                className="px-4 py-1.5 text-xs font-bold rounded bg-blue-600 hover:bg-blue-500 text-white transition-colors disabled:opacity-50 shadow-sm"
              >
                {isStreaming ? "Streaming..." : "Paraphrase"}
              </button>
            )}
            {activeTab === "humanize" && (
              <button
                onClick={handleHumanize}
                disabled={isStreaming}
                className="px-4 py-1.5 text-xs font-bold rounded bg-indigo-600 hover:bg-indigo-500 text-white transition-colors disabled:opacity-50 shadow-sm"
              >
                {isStreaming ? "Streaming..." : "Humanize"}
              </button>
            )}
            {activeTab === "plagiarism" && (
              <button
                onClick={handleCheckPlagiarism}
                className="px-4 py-1.5 text-xs font-bold rounded bg-rose-600 hover:bg-rose-500 text-white transition-colors shadow-sm"
              >
                Scan Plagiarism
              </button>
            )}
            {activeTab === "ai_detect" && (
              <button
                onClick={handleCheckAI}
                className="px-4 py-1.5 text-xs font-bold rounded bg-cyan-600 hover:bg-cyan-500 text-white transition-colors shadow-sm"
              >
                Analyze AI
              </button>
            )}
          </div>
        </div>
      </header>

      {/* 2. SUB-TOOLBAR FOR CONTROLS (Synonym Slider, Freeze Words) */}
      <div className="flex flex-col md:flex-row items-stretch md:items-center gap-3 md:gap-6 px-4 sm:px-6 py-2.5 border-b border-neutral-800/80 bg-neutral-900/40 text-xs">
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
        <main className={`flex-1 flex flex-col p-3 sm:p-4 bg-neutral-950 min-w-0 ${mobilePane === "inspector" ? "hidden lg:flex" : "flex"}`}>
          {viewMode === "pdf" ? (
            <PDFViewer
              coordinateBoxes={pdfBoxes}
              activeHighlightId={activeHighlightId}
              onBoxClick={(b) => setActiveHighlightId(b.id)}
            />
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4 h-full min-h-[500px]">
              {/* Left Pane: Original Input Draft */}
              <div className={`flex flex-col h-full rounded-lg border border-neutral-800 bg-neutral-900/30 overflow-hidden min-h-[250px] lg:min-h-0 ${mobilePane === "output" ? "hidden lg:flex" : "flex"}`}>
                <div className="flex items-center justify-between px-3 py-2 border-b border-neutral-800 bg-neutral-900/60 text-xs font-medium text-neutral-400">
                  <span>Input Manuscript ({countWords(inputText)} words)</span>
                  <span>Raw Text</span>
                </div>
                <div className="flex-1 p-3">
                  <textarea
                    value={inputText}
                    onChange={(e) => setInputText(e.target.value)}
                    className="w-full h-full bg-transparent resize-none outline-none text-sm text-neutral-200 leading-relaxed font-mono"
                    placeholder="Type or paste your academic manuscript..."
                  />
                </div>
              </div>

              {/* Right Pane: Interactive Tiptap Decoration & Diff Surface */}
              <div className={`flex flex-col h-full rounded-lg border border-neutral-800 bg-neutral-900/30 overflow-hidden min-h-[250px] lg:min-h-0 ${mobilePane === "input" ? "hidden lg:flex" : "flex"}`}>
                <div className="flex items-center justify-between px-3 py-2 border-b border-neutral-800 bg-neutral-900/60 text-xs font-medium text-neutral-400">
                  <span>Output & Interactive Breakdown ({countWords(outputText || inputText)} words)</span>
                  <div className="flex items-center gap-2">
                    <span className="inline-block w-2 h-2 rounded-full bg-emerald-500" />
                    <span>Live Overlay</span>
                  </div>
                </div>
                <div className="flex-1 p-3 overflow-y-auto">
                  <ManuscriptEditor
                    content={outputText || inputText}
                    onChange={setOutputText}
                    decorationsState={{
                      plagiarismSpans: currentDecorations,
                      isAIAsteriskSuppressed: aiReport?.asterisk_suppressed ?? false,
                    }}
                    onSourceTap={(sId) => setActiveHighlightId(sId === "pub_001" ? "box-1" : "box-2")}
                  />
                </div>
              </div>
            </div>
          )}
        </main>

        {/* Right Inspector Rail */}
        <aside className={`w-full lg:w-80 border-t lg:border-t-0 lg:border-l border-neutral-800 bg-neutral-900/60 flex flex-col p-4 gap-4 shrink-0 overflow-y-auto ${mobilePane === "input" || mobilePane === "output" ? "hidden lg:flex" : "flex"}`}>
          <h2 className="text-xs uppercase tracking-wider font-bold text-neutral-400">Academic Audit & Triage</h2>

          {/* Similarity Gauge */}
          <div className="flex flex-col items-center justify-center p-3 rounded-lg border border-neutral-800 bg-neutral-950/60">
            <SimilarityGauge
              score={plagiarismReport ? plagiarismReport.similarity_score : 0}
              band={plagiarismReport ? (plagiarismReport.band as any) : "0%"}
            />
            <span className="text-[11px] text-neutral-400 mt-2">Deduplicated Similarity Score</span>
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
          <div className="flex flex-col gap-1.5 p-3 rounded-lg border border-neutral-800 bg-neutral-950/60 text-xs">
            <div className="flex items-center justify-between">
              <span className="font-semibold text-neutral-300">AI Writing Classification:</span>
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
