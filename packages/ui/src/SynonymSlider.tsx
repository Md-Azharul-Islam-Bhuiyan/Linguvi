import React from "react";

export interface SynonymSliderProps {
  value: 1 | 2 | 3 | 4;
  onChange: (value: 1 | 2 | 3 | 4) => void;
  disabled?: boolean;
}

const SLIDER_LABELS: Record<1 | 2 | 3 | 4, { label: string; desc: string }> = {
  1: { label: "L1: Minimal", desc: "≤20% lexical change; preserves clause structure" },
  2: { label: "L2: Standard", desc: "~35–45% balanced change; default clarity" },
  3: { label: "L3: Fluent", desc: "~55–65% syntactic reordering & idiom shift" },
  4: { label: "L4: Maximum", desc: "~70–80% structural transformation" },
};

export const SynonymSlider: React.FC<SynonymSliderProps> = ({ value, onChange, disabled = false }) => {
  const current = SLIDER_LABELS[value];

  return (
    <div className="flex flex-col gap-1.5 w-full">
      <div className="flex items-center justify-between text-xs font-medium">
        <span className="text-foreground">{current.label}</span>
        <span className="text-muted-foreground text-[11px]">{current.desc}</span>
      </div>
      <div className="grid grid-cols-4 gap-1 p-1 bg-muted/40 rounded-lg border border-border">
        {([1, 2, 3, 4] as const).map((level) => (
          <button
            key={level}
            type="button"
            disabled={disabled}
            onClick={() => onChange(level)}
            className={`py-1 text-xs font-semibold rounded transition-colors ${
              value === level
                ? "bg-primary text-primary-foreground shadow-sm"
                : "text-muted-foreground hover:text-foreground hover:bg-muted/60"
            }`}
          >
            Level {level}
          </button>
        ))}
      </div>
    </div>
  );
};
