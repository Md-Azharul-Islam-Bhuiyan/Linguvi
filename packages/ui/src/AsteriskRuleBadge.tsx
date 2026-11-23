import React from "react";

export interface AsteriskRuleBadgeProps {
  isSuppressed: boolean;
  displayScore: string;
}

export const AsteriskRuleBadge: React.FC<AsteriskRuleBadgeProps> = ({ isSuppressed, displayScore }) => {
  if (!isSuppressed) {
    return (
      <span className="inline-flex items-center rounded-full px-2.5 py-0.5 text-xs font-semibold bg-primary/10 text-primary">
        {displayScore} AI
      </span>
    );
  }

  return (
    <div className="group relative inline-flex items-center">
      <span className="inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-semibold bg-amber-500/15 text-amber-600 border border-amber-500/30 cursor-help">
        <span className="text-sm font-bold leading-none">*</span>
        <span>Low Confidence (Suppressed)</span>
      </span>
      <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 hidden w-64 p-2 text-xs text-white bg-neutral-900 rounded shadow-lg group-hover:block z-50">
        Results between 1% and 19% have a higher likelihood of false positives on formal academic and ESL writing. Exact percentages and inline highlights are suppressed per strict Turnitin-grade reliability standards.
      </div>
    </div>
  );
};
