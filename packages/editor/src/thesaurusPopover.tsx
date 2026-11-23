/**
 * Floating UI Contextual Thesaurus Popover.
 * Allows 1-click replacement with POS-valid synonyms in <50ms.
 */

import React from "react";
import { SynonymCandidateDTO } from "@paraphrase/api-client";

export interface ThesaurusPopoverProps {
  targetWord: string;
  candidates: SynonymCandidateDTO[];
  position: { x: number; y: number } | null;
  onSelectSynonym: (synonym: string) => void;
  onClose: () => void;
  loading?: boolean;
}

export const ThesaurusPopover: React.FC<ThesaurusPopoverProps> = ({
  targetWord,
  candidates,
  position,
  onSelectSynonym,
  onClose,
  loading = false,
}) => {
  if (!position) return null;

  return (
    <div
      style={{ top: position.y + 8, left: position.x }}
      className="fixed z-50 flex flex-col w-56 rounded-lg border border-border bg-popover p-2 text-popover-foreground shadow-xl animate-in fade-in-50 zoom-in-95"
    >
      <div className="flex items-center justify-between pb-1.5 mb-1.5 border-b border-border/60">
        <span className="text-xs font-semibold text-foreground">Synonyms for "{targetWord}"</span>
        <button
          onClick={onClose}
          className="text-xs text-muted-foreground hover:text-foreground"
        >
          ×
        </button>
      </div>

      {loading ? (
        <div className="py-3 text-center text-xs text-muted-foreground">Finding contextual synonyms...</div>
      ) : candidates.length === 0 ? (
        <div className="py-2 text-center text-xs text-muted-foreground">No matches found.</div>
      ) : (
        <div className="flex flex-col gap-0.5 max-h-48 overflow-y-auto">
          {candidates.map((cand) => (
            <button
              key={cand.word}
              type="button"
              onClick={() => onSelectSynonym(cand.word)}
              className="flex items-center justify-between px-2 py-1.5 text-xs rounded hover:bg-muted text-left transition-colors"
            >
              <span className="font-medium text-foreground">{cand.word}</span>
              <span className="text-[10px] text-muted-foreground uppercase">{cand.pos}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  );
};
