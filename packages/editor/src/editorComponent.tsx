/**
 * Shared Manuscript Editor Component.
 * Pure React/Tiptap decoration rendering layer consumed by Next.js Web,
 * Tauri Desktop, and Expo 'use dom' Mobile surfaces.
 */

import React, { useState, useMemo } from "react";
import {
  buildActiveDecorations,
  getDecorationClass,
  InlineDecorationItem,
  DecorationRenderState,
} from "./decorations";
import { ThesaurusPopover } from "./thesaurusPopover";
import { SynonymCandidateDTO } from "@paraphrase/api-client";

export interface EditorProps {
  content: string;
  onChange?: (newText: string) => void;
  decorationsState?: Partial<DecorationRenderState>;
  onWordClick?: (word: string, offsetStart: number, offsetEnd: number, fullSentence: string) => void;
  onSourceTap?: (sourceId: string) => void;
  thesaurusCandidates?: SynonymCandidateDTO[];
  thesaurusLoading?: boolean;
  readOnly?: boolean;
  className?: string;
}

export const ManuscriptEditor: React.FC<EditorProps> = ({
  content,
  onChange,
  decorationsState,
  onWordClick,
  onSourceTap,
  thesaurusCandidates = [],
  thesaurusLoading = false,
  readOnly = false,
  className,
}) => {
  const [popoverPos, setPopoverPos] = useState<{ x: number; y: number } | null>(null);
  const [activeWord, setActiveWord] = useState<string>("");

  const activeDecorations = useMemo(() => {
    return buildActiveDecorations({
      plagiarismSpans: decorationsState?.plagiarismSpans || [],
      aiSpans: decorationsState?.aiSpans || [],
      isAIAsteriskSuppressed: decorationsState?.isAIAsteriskSuppressed ?? false,
      diffSpans: decorationsState?.diffSpans || [],
      freezeWords: decorationsState?.freezeWords || [],
      activeDiffTypes: decorationsState?.activeDiffTypes || new Set(["diff-changed", "diff-structural"]),
    });
  }, [decorationsState]);

  const handleWordClick = (e: React.MouseEvent<HTMLSpanElement>, text: string, start: number, end: number) => {
    e.stopPropagation();
    setActiveWord(text);
    setPopoverPos({ x: e.clientX, y: e.clientY });

    if (onWordClick) {
      onWordClick(text, start, end, content);
    }
  };

  const handleSynonymSelect = (synonym: string) => {
    if (activeWord && onChange) {
      const updated = content.replace(activeWord, synonym);
      onChange(updated);
    }
    setPopoverPos(null);
  };

  // Render text with inline decoration spans without modifying source content
  const renderedContent = useMemo(() => {
    if (activeDecorations.length === 0) {
      return <span>{content}</span>;
    }

    const segments: React.ReactNode[] = [];
    let cursor = 0;

    activeDecorations.forEach((dec, idx) => {
      const from = Math.max(0, Math.min(dec.from, content.length));
      const to = Math.max(from, Math.min(dec.to, content.length));

      if (from > cursor) {
        segments.push(<span key={`text-${cursor}`}>{content.slice(cursor, from)}</span>);
      }

      const decoratedText = content.slice(from, to);
      segments.push(
        <span
          key={`dec-${idx}-${from}`}
          className={getDecorationClass(dec)}
          onClick={(e) => {
            if (dec.type === "plagiarism" && dec.sourceId && onSourceTap) {
              onSourceTap(dec.sourceId);
            } else {
              handleWordClick(e, decoratedText, from, to);
            }
          }}
        >
          {decoratedText}
        </span>
      );
      cursor = to;
    });

    if (cursor < content.length) {
      segments.push(<span key={`text-${cursor}`}>{content.slice(cursor)}</span>);
    }

    return segments;
  }, [content, activeDecorations, onSourceTap]);

  return (
    <div
      className={
        className !== undefined
          ? className
          : "relative w-full h-full min-h-[300px] p-4 bg-background text-foreground rounded-lg border border-border overflow-y-auto leading-relaxed font-sans text-sm md:text-base"
      }
    >
      <div className="whitespace-pre-wrap">{renderedContent}</div>

      <ThesaurusPopover
        targetWord={activeWord}
        candidates={thesaurusCandidates}
        position={popoverPos}
        onSelectSynonym={handleSynonymSelect}
        onClose={() => setPopoverPos(null)}
        loading={thesaurusLoading}
      />
    </div>
  );
};
