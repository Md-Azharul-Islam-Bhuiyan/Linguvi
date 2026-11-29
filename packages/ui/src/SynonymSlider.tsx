import React from "react";

export interface SynonymSliderProps {
  value: 1 | 2 | 3 | 4;
  onChange: (value: 1 | 2 | 3 | 4) => void;
  disabled?: boolean;
  title?: string;
  customLabels?: Record<1 | 2 | 3 | 4, { label: string; desc: string }>;
  accentColor?: "blue" | "purple" | "emerald";
}

const DEFAULT_SLIDER_LABELS: Record<1 | 2 | 3 | 4, { label: string; desc: string }> = {
  1: { label: "L1: Minimal", desc: "≤20% lexical change; preserves clause structure" },
  2: { label: "L2: Standard", desc: "~35–45% balanced change; default clarity" },
  3: { label: "L3: Fluent", desc: "~55–65% syntactic reordering & idiom shift" },
  4: { label: "L4: Maximum", desc: "~70–80% structural transformation" },
};

export const SynonymSlider: React.FC<SynonymSliderProps> = ({
  value,
  onChange,
  disabled = false,
  title = "Intensity:",
  customLabels,
  accentColor = "blue",
}) => {
  const labels = customLabels || DEFAULT_SLIDER_LABELS;
  const current = labels[value];

  const getAccentGradient = () => {
    if (accentColor === "purple") return "bg-gradient-to-r from-purple-600 to-indigo-600 shadow-purple-500/20";
    if (accentColor === "emerald") return "bg-gradient-to-r from-emerald-600 to-teal-600 shadow-emerald-500/20";
    return "bg-gradient-to-r from-blue-600 to-indigo-600 shadow-blue-500/20";
  };

  const getTextColor = () => {
    if (accentColor === "purple") return "text-purple-400";
    if (accentColor === "emerald") return "text-emerald-400";
    return "text-blue-400";
  };

  return (
    <div className="flex flex-col gap-1.5 w-full">
      <div className="flex items-center justify-between text-xs font-medium">
        <div className="flex items-center gap-1.5">
          <span className="text-neutral-400 font-semibold">{title}</span>
          <span className={`font-bold ${getTextColor()}`}>{current.label}</span>
        </div>
        <span className="text-neutral-500 text-[11px] hidden sm:inline truncate max-w-[220px]">{current.desc}</span>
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
                ? `${getAccentGradient()} text-white shadow-md`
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
