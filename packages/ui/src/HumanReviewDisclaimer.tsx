import React from "react";

export interface HumanReviewDisclaimerProps {
  className?: string;
}

export const HumanReviewDisclaimer: React.FC<HumanReviewDisclaimerProps> = ({ className = "" }) => {
  return (
    <div className={`flex items-start gap-3 p-3 rounded-lg border border-border/40 bg-muted/30 text-xs text-muted-foreground ${className}`}>
      <span className="text-base select-none">⚖️</span>
      <p>
        <strong className="text-foreground font-semibold">Mandatory Non-Punitive Notice:</strong> AI detection and similarity scores are probabilistic statistical signals and must not be used as sole proof of academic misconduct. Independent qualitative human review is required under FERPA, GDPR Art. 22, and the EU AI Act.
      </p>
    </div>
  );
};
