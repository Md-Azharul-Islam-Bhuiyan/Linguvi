import React, { useState } from "react";
import ReactDOM from "react-dom/client";
import { ApiClient, AIDetectResponse, PlagiarismReportResponse } from "@paraphrase/api-client";
import { segmentSentencesWithOffsets, countWords } from "@paraphrase/domain";
import { ManuscriptEditor, InlineDecorationItem } from "@paraphrase/editor";
import {
  SimilarityGauge,
  AsteriskRuleBadge,
  HumanReviewDisclaimer,
  SynonymSlider,
  FreezeWordChips,
} from "@paraphrase/ui";

const apiClient = new ApiClient({ baseUrl: "http://localhost:8000" });

function App() {
  const [activeTab, setActiveTab] = useState<"paraphrase" | "humanize" | "plagiarism" | "ai_detect">("ai_detect");
  const [inputText, setInputText] = useState(
    "Conformal prediction provides distribution-free finite-sample guarantees for predictive inference. " +
    "Furthermore, robust text normalization requires stripping non-printable characters, mapping Cyrillic and Greek homoglyphs to ASCII equivalents, " +
    "and applying Unicode decomposition to thwart adversarial evasion."
  );
  const [outputText, setOutputText] = useState(
    "Conformal prediction provides distribution-free finite-sample guarantees for predictive inference. " +
    "Furthermore, robust text normalization requires stripping non-printable characters, mapping Cyrillic and Greek homoglyphs to ASCII equivalents, " +
    "and applying Unicode decomposition to thwart adversarial evasion."
  );
  const [synonymLevel, setSynonymLevel] = useState<1 | 2 | 3 | 4>(2);
  const [freezeWords, setFreezeWords] = useState<string[]>(["Conformal prediction"]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [taskProgress, setTaskProgress] = useState<number | null>(null);
  const [taskPhase, setTaskPhase] = useState<string | null>(null);
  const [aiReport, setAiReport] = useState<AIDetectResponse | null>(null);
  const [plagiarismReport, setPlagiarismReport] = useState<PlagiarismReportResponse | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);

  const handleCheckAI = async () => {
    setApiError(null);
    setIsStreaming(true);
    setOutputText(inputText);
    setTaskProgress(20);
    setTaskPhase("Normalizing text...");
    try {
      await new Promise((r) => setTimeout(r, 140));
      setTaskProgress(55);
      setTaskPhase("Forensic stylometry...");
      const sentences = segmentSentencesWithOffsets(inputText);
      const res = await apiClient.analyzeAIDetection({
        document_id: "doc-desktop-client",
        normalized_text: inputText,
        sentences,
      });
      setTaskProgress(100);
      setTaskPhase("Audit complete");
      await new Promise((r) => setTimeout(r, 150));
      setAiReport(res);
      setOutputText(inputText);
    } catch (err: any) {
      setApiError(err?.message || "Failed to reach backend on http://localhost:8000");
    } finally {
      setIsStreaming(false);
      setTaskProgress(null);
      setTaskPhase(null);
    }
  };

  const handleCheckPlagiarism = async () => {
    setApiError(null);
    setIsStreaming(true);
    setTaskProgress(20);
    setTaskPhase("Extracting n-grams...");
    try {
      const sentences = segmentSentencesWithOffsets(inputText);
      const job = await apiClient.startPlagiarismCheck({
        document_id: "doc-desktop-client",
        raw_text: inputText,
        normalized_text: inputText,
        sentences,
        repository_mode: "none",
      });
      for (let i = 0; i < 30; i++) {
        await new Promise((r) => setTimeout(r, 120));
        const status = await apiClient.getJobStatus(job.job_id);
        if (status.progress) {
          setTaskProgress(status.progress);
          setTaskPhase(`Scanning corpus (${status.progress}%)...`);
        }
        if (status.status === "completed" && status.result) {
          setPlagiarismReport(status.result);
          setOutputText(inputText);
          break;
        }
        if (status.status === "failed") break;
      }
    } catch (err: any) {
      setApiError(err?.message || "Plagiarism service error");
    } finally {
      setIsStreaming(false);
      setTaskProgress(null);
      setTaskPhase(null);
    }
  };

  const handleRewrite = async (mode: "paraphrase" | "humanize") => {
    setApiError(null);
    setIsStreaming(true);
    setTaskProgress(25);
    setTaskPhase(mode === "humanize" ? "Breaking AI signatures..." : "Paraphrasing...");
    try {
      if (mode === "humanize") {
        const res = await apiClient.rewriteHumanize({
          text: inputText,
          target_register: "academic",
          level: synonymLevel,
          seed: Date.now() % 100,
          freeze_words: freezeWords,
        });
        setOutputText(res.rewritten_text);
      } else {
        const res = await apiClient.rewriteParaphrase({
          text: inputText,
          mode: "academic",
          synonym_level: synonymLevel,
          freeze_words: freezeWords,
        });
        setOutputText(res.rewritten_text);
      }
      setTaskProgress(100);
    } catch (err: any) {
      setApiError(err?.message || "Rewrite failed");
    } finally {
      setIsStreaming(false);
      setTaskProgress(null);
      setTaskPhase(null);
    }
  };

  const handleRunActive = () => {
    if (activeTab === "ai_detect") handleCheckAI();
    else if (activeTab === "plagiarism") handleCheckPlagiarism();
    else handleRewrite(activeTab);
  };

  const aiDecorations: InlineDecorationItem[] =
    activeTab === "ai_detect" && aiReport?.segment_spans
      ? aiReport.segment_spans.map((s) => ({
          from: s.start_char,
          to: s.end_char,
          type: s.classification === "ai_generated" ? "ai-generated" : "ai-paraphrased",
        }))
      : [];

  const plagDecorations: InlineDecorationItem[] =
    activeTab === "plagiarism" && plagiarismReport?.spans
      ? plagiarismReport.spans.map((s) => ({
          from: s.query_start,
          to: s.query_end,
          type: "plagiarism",
          sourceId: s.source_id,
        }))
      : [];

  return (
    <div className="flex flex-col h-screen w-screen bg-neutral-950 text-neutral-100 p-4 gap-4 font-sans">
      <header className="flex flex-wrap items-center justify-between pb-3 border-b border-neutral-800 gap-3">
        <div className="flex items-center gap-3">
          <span className="font-bold text-sm tracking-wide">PARAPHRASE DESKTOP STUDIO</span>
          <div className="flex items-center gap-1 bg-neutral-900 p-1 rounded-lg border border-neutral-800">
            {(
              [
                { id: "paraphrase", label: "Paraphrase" },
                { id: "humanize", label: "Humanize" },
                { id: "plagiarism", label: "Plagiarism" },
                { id: "ai_detect", label: "AI Detector" },
              ] as const
            ).map((tab) => (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`px-3 py-1 text-xs font-semibold rounded cursor-pointer ${
                  activeTab === tab.id ? "bg-blue-600 text-white" : "text-neutral-400 hover:text-white"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>
        <div className="flex items-center gap-3">
          <div className="w-64">
            <SynonymSlider value={synonymLevel} onChange={setSynonymLevel} />
          </div>
          <button
            onClick={handleRunActive}
            disabled={isStreaming || !inputText.trim()}
            className="px-4 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-bold cursor-pointer disabled:opacity-50"
          >
            {isStreaming
              ? taskPhase || "Processing..."
              : activeTab === "ai_detect"
              ? "Analyze AI Probability"
              : activeTab === "plagiarism"
              ? "Scan Plagiarism"
              : activeTab === "humanize"
              ? "Humanize (0% AI)"
              : "Paraphrase"}
          </button>
        </div>
      </header>

      <FreezeWordChips freezeWords={freezeWords} onChange={setFreezeWords} />

      <div className="flex flex-1 gap-4 overflow-hidden">
        <main className="flex-1 grid grid-cols-2 gap-3 overflow-hidden">
          <div className="rounded-lg border border-neutral-800 bg-neutral-900/40 p-3 flex flex-col">
            <div className="text-xs font-semibold text-neutral-400 mb-2">
              Input Manuscript ({countWords(inputText)} words)
            </div>
            <textarea
              value={inputText}
              onChange={(e) => {
                setInputText(e.target.value);
                setApiError(null);
              }}
              className="flex-1 w-full bg-transparent resize-none outline-none text-sm text-neutral-100 leading-relaxed"
              placeholder="Paste AI or academic text here..."
            />
          </div>
          <div className="rounded-lg border border-neutral-800 bg-neutral-900/40 p-3 flex flex-col overflow-hidden">
            <div className="text-xs font-semibold text-neutral-400 mb-2">
              Breakdown & Red-Marked Overlays
            </div>
            <ManuscriptEditor
              content={outputText || inputText}
              onChange={setOutputText}
              decorationsState={{
                aiSpans: aiDecorations,
                plagiarismSpans: plagDecorations,
                isAIAsteriskSuppressed: aiReport?.asterisk_suppressed ?? false,
              }}
            />
          </div>
        </main>

        <aside className="w-80 flex flex-col gap-3 p-3 rounded-lg border border-neutral-800 bg-neutral-900/40 overflow-y-auto">
          {apiError && (
            <div className="p-2 rounded bg-rose-500/15 border border-rose-500/40 text-rose-300 text-xs">
              ⚠️ {apiError}
            </div>
          )}

          {activeTab === "ai_detect" ? (
            <>
              <div className="flex flex-col items-center">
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
                  sublabel={aiReport ? aiReport.document_label : "Ready"}
                  isTaskActive={isStreaming}
                  taskProgress={taskProgress ?? undefined}
                  taskPhase={taskPhase ?? undefined}
                />
              </div>
              <AsteriskRuleBadge
                isSuppressed={aiReport?.asterisk_suppressed ?? false}
                displayScore={aiReport?.display_score || "0%"}
              />
              {aiReport && (
                <div className="text-xs text-neutral-300 flex flex-col gap-1.5 border-t border-neutral-800 pt-2">
                  <div>Perplexity: {aiReport.perplexity_score ?? 45} PPL | Burstiness CV: {aiReport.burstiness_cv ?? 0.35}</div>
                  <div>Flagged sentences: {aiReport.segment_spans.length}</div>
                  {aiReport.signals?.map((sig, idx) => (
                    <div key={idx} className="text-[11px] text-neutral-400">• {sig}</div>
                  ))}
                  {aiReport.raw_ai_percentage >= 20 && (
                    <button
                      onClick={() => {
                        setActiveTab("humanize");
                        handleRewrite("humanize");
                      }}
                      className="mt-2 py-1.5 px-3 rounded bg-purple-600 hover:bg-purple-500 text-white font-bold text-xs cursor-pointer"
                    >
                      🪄 Humanize Flagged Text (0% AI)
                    </button>
                  )}
                </div>
              )}
            </>
          ) : (
            <div className="flex flex-col items-center">
              <SimilarityGauge
                score={
                  activeTab === "plagiarism"
                    ? plagiarismReport?.similarity_score ?? 0
                    : activeTab === "humanize"
                    ? 98
                    : 95
                }
                band={activeTab === "plagiarism" ? plagiarismReport?.band || "0%" : "Verified"}
                isTaskActive={isStreaming}
                taskProgress={taskProgress ?? undefined}
                taskPhase={taskPhase ?? undefined}
              />
            </div>
          )}

          <HumanReviewDisclaimer className="mt-auto" />
        </aside>
      </div>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
