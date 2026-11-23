/**
 * Interactive Submission Breakdown Bar.
 * Visual page-level heatmap syncing clicks directly to Tiptap offsets or PDF bounding boxes.
 */

import React from "react";

export interface BreakdownSegment {
  id: string;
  start: number;
  end: number;
  type: "clean" | "plagiarism" | "ai" | "warning";
  score?: number;
}

export interface SubmissionBreakdownBarProps {
  totalLength: number;
  segments: BreakdownSegment[];
  onSegmentClick: (segment: BreakdownSegment) => void;
}

export const SubmissionBreakdownBar: React.FC<SubmissionBreakdownBarProps> = ({
  totalLength,
  segments,
  onSegmentClick,
}) => {
  if (totalLength <= 0) return null;

  return (
    <div className="flex flex-col gap-1 w-full">
      <div className="flex items-center justify-between text-[11px] text-muted-foreground">
        <span>Submission Document Map</span>
        <span>{totalLength} chars</span>
      </div>
      <div className="relative h-3 w-full bg-muted rounded-full overflow-hidden flex border border-border">
        {segments.map((seg) => {
          const widthPct = Math.max(1, ((seg.end - seg.start) / totalLength) * 100);
          const bgMap = {
            clean: "bg-emerald-500/20",
            plagiarism: "bg-rose-500 hover:bg-rose-600",
            ai: "bg-cyan-500 hover:bg-cyan-600",
            warning: "bg-amber-500 hover:bg-amber-600",
          };

          return (
            <div
              key={seg.id}
              onClick={() => onSegmentClick(seg)}
              style={{ width: `${widthPct}%` }}
              className={`h-full cursor-pointer transition-opacity hover:opacity-80 ${bgMap[seg.type]}`}
              title={`${seg.type.toUpperCase()}: ${seg.start}-${seg.end}`}
            />
          );
        })}
      </div>
    </div>
  );
};
