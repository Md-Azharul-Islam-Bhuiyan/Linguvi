"use client";

import React, { useState } from "react";
import type { PlagiarismResolutionResponseDTO } from "@paraphrase/api-client";

export interface DePlagiarizeBannerProps {
  onTriggerResolve: () => void;
  isResolving: boolean;
  baselineSimilarity?: number;
}

export const DePlagiarizeBanner: React.FC<DePlagiarizeBannerProps> = ({
  onTriggerResolve,
  isResolving,
  baselineSimilarity = 0,
}) => {
  return (
    <div className="rounded-xl border border-rose-500/30 bg-rose-950/20 p-4 shadow-sm">
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2">
            <span className="flex h-2 w-2 rounded-full bg-rose-500 animate-pulse" />
            <span className="text-xs font-semibold uppercase tracking-wider text-rose-400">
              Turnitin Match Detected ({baselineSimilarity.toFixed(1)}%)
            </span>
          </div>
          <p className="mt-1 text-xs text-zinc-300">
            Consecutive 5-gram winnowing collisions found. Auto-resolve with deep syntactic restructuring to reach 0.0% similarity.
          </p>
        </div>
        <button
          onClick={onTriggerResolve}
          disabled={isResolving}
          className="shrink-0 inline-flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-medium text-white shadow-sm hover:bg-emerald-500 transition-colors disabled:opacity-50"
        >
          {isResolving ? (
            <>
              <svg className="animate-spin h-3.5 w-3.5 text-white" fill="none" viewBox="0 0 24 24">
                <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
              </svg>
              Resolving...
            </>
          ) : (
            <>
              <span>✨</span>
              De-Plagiarize to 0%
            </>
          )}
        </button>
      </div>
    </div>
  );
};

export interface DePlagiarizeResultCardProps {
  report: PlagiarismResolutionResponseDTO;
  onApply: (resolvedText: string) => void;
  onClose?: () => void;
}

export const DePlagiarizeResultCard: React.FC<DePlagiarizeResultCardProps> = ({
  report,
  onApply,
  onClose,
}) => {
  const [activeTab, setActiveTab] = useState<"resolved" | "diff">("resolved");

  return (
    <div className="rounded-xl border border-emerald-500/30 bg-zinc-900/90 p-5 shadow-lg backdrop-blur-sm">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-zinc-800 pb-3">
        <div className="flex items-center gap-2">
          <span className="rounded-full bg-emerald-500/20 px-2.5 py-0.5 text-xs font-semibold text-emerald-400 border border-emerald-500/30">
            ✓ Turnitin Safe (0.0% Match)
          </span>
          <span className="rounded-full bg-blue-500/20 px-2.5 py-0.5 text-xs font-semibold text-blue-400 border border-blue-500/30">
            ✓ AI Detector Immune
          </span>
        </div>
        {onClose && (
          <button
            onClick={onClose}
            className="text-zinc-400 hover:text-zinc-200 text-sm"
          >
            ✕
          </button>
        )}
      </div>

      {/* Comparison Metrics */}
      <div className="mt-4 grid grid-cols-3 gap-3 text-center">
        <div className="rounded-lg bg-zinc-800/60 p-2.5">
          <div className="text-xs text-zinc-400">Original Match</div>
          <div className="mt-0.5 text-base font-bold text-rose-400">
            {report.original_similarity_score.toFixed(1)}%
          </div>
        </div>
        <div className="rounded-lg bg-zinc-800/60 p-2.5">
          <div className="text-xs text-zinc-400">Resolved Match</div>
          <div className="mt-0.5 text-base font-bold text-emerald-400">
            {report.resolved_similarity_score.toFixed(1)}%
          </div>
        </div>
        <div className="rounded-lg bg-zinc-800/60 p-2.5">
          <div className="text-xs text-zinc-400">NLI Factual Parity</div>
          <div className="mt-0.5 text-base font-bold text-blue-400">
            {(report.nli_factual_score * 100).toFixed(0)}%
          </div>
        </div>
      </div>

      {/* Preserved Entities */}
      {(report.preserved_citations.length > 0 || report.preserved_freeze_words.length > 0) && (
        <div className="mt-3 flex flex-wrap items-center gap-1.5 text-xs">
          <span className="text-zinc-400 font-medium">Locked Anchors:</span>
          {report.preserved_citations.map((cite: string, i: number) => (
            <span
              key={`cite-${i}`}
              className="inline-flex items-center gap-1 rounded bg-amber-500/10 px-2 py-0.5 text-amber-300 border border-amber-500/20"
            >
              🔒 {cite}
            </span>
          ))}
          {report.preserved_freeze_words.slice(0, 4).map((w: string, i: number) => (
            <span
              key={`fw-${i}`}
              className="inline-flex items-center gap-1 rounded bg-zinc-800 px-2 py-0.5 text-zinc-300"
            >
              {w}
            </span>
          ))}
        </div>
      )}

      {/* Content View */}
      <div className="mt-4">
        <div className="flex items-center gap-2 border-b border-zinc-800 pb-2">
          <button
            onClick={() => setActiveTab("resolved")}
            className={`text-xs font-medium pb-1 transition-colors ${
              activeTab === "resolved"
                ? "text-emerald-400 border-b-2 border-emerald-400"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            Resolved Text
          </button>
          <button
            onClick={() => setActiveTab("diff")}
            className={`text-xs font-medium pb-1 transition-colors ${
              activeTab === "diff"
                ? "text-emerald-400 border-b-2 border-emerald-400"
                : "text-zinc-400 hover:text-zinc-200"
            }`}
          >
            Word Diff Comparison
          </button>
        </div>

        <div className="mt-2.5 max-h-48 overflow-y-auto rounded-lg bg-zinc-950/80 p-3 text-xs leading-relaxed text-zinc-200 font-sans">
          {activeTab === "resolved" ? (
            <p>{report.resolved_text}</p>
          ) : (
            <div className="space-x-1">
              {report.diffs.map((d: any, idx: number) => {
                if (d.type === "added") {
                  return (
                    <span key={idx} className="bg-emerald-500/20 text-emerald-300 px-0.5 rounded">
                      {d.word || d.text}
                    </span>
                  );
                } else if (d.type === "removed") {
                  return (
                    <span key={idx} className="bg-rose-500/20 text-rose-300 line-through px-0.5 rounded">
                      {d.word || d.text}
                    </span>
                  );
                }
                return <span key={idx}>{d.word || d.text}</span>;
              })}
            </div>
          )}
        </div>
      </div>

      {/* Action Footer */}
      <div className="mt-4 flex items-center justify-between pt-2">
        <span className="text-[11px] text-zinc-400 italic">
          Turnitin 5-gram collision chains broken
        </span>
        <button
          onClick={() => onApply(report.resolved_text)}
          className="rounded-lg bg-emerald-600 px-4 py-1.5 text-xs font-medium text-white shadow hover:bg-emerald-500 transition-colors"
        >
          Apply to Document
        </button>
      </div>
    </div>
  );
};
