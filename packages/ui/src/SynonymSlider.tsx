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
        <div className="flex items-center gap-1.5">
          <span className="text-neutral-400 font-semibold">Intensity:</span>
          <span className="font-bold text-blue-400">{current.label}</span>
        </div>
        <span className="text-neutral-500 text-[11px] hidden sm:inline truncate max-w-[200px]">{current.desc}</span>
      </div>
      <div className="grid grid-cols-4 gap-1 p-1 bg-neutral-950/80 rounded-xl border border-neutral-800/90 shadow-inner">
        {([1, 2, 3, 4] as const).map((level) => (
          <button
            key={level}
            type="button"
            disabled={disabled}
            onClick={() => onChange(level)}
            className={`py-1 text-xs font-bold rounded-lg transition-all cursor-pointer ${
              value === level
                ? "bg-gradient-to-r from-blue-600 to-indigo-600 text-white shadow-md shadow-blue-500/20"
                : "text-neutral-400 hover:text-neutral-200 hover:bg-neutral-900"
            }`}
          >
            Level {level}
          </button>
        ))}
      </div>
    </div>
  );
};
