import React from "react";

export interface SimilarityGaugeProps {
  score: number;
  band?: "0%" | "1-24%" | "25-49%" | "50-74%" | "75-100%" | string;
  displayValue?: string;
  label?: string;
  sublabel?: string;
  colorVariant?: "red" | "emerald" | "amber" | "blue" | "purple" | "cyan";
  size?: "sm" | "md" | "lg";
  isTaskActive?: boolean;
  taskProgress?: number;
  taskPhase?: string;
}

const VARIANT_STYLES: Record<string, { stroke: string; text: string; bg: string; glow: string }> = {
  red: {
    stroke: "stroke-rose-500",
    text: "text-rose-500",
    bg: "bg-rose-500/10",
    glow: "shadow-rose-500/20",
  },
  emerald: {
    stroke: "stroke-emerald-500",
    text: "text-emerald-400",
    bg: "bg-emerald-500/10",
    glow: "shadow-emerald-500/20",
  },
  amber: {
    stroke: "stroke-amber-500",
    text: "text-amber-400",
    bg: "bg-amber-500/10",
    glow: "shadow-amber-500/20",
  },
  blue: {
    stroke: "stroke-blue-500",
    text: "text-blue-400",
    bg: "bg-blue-500/10",
    glow: "shadow-blue-500/20",
  },
  purple: {
    stroke: "stroke-purple-500",
    text: "text-purple-400",
    bg: "bg-purple-500/10",
    glow: "shadow-purple-500/20",
  },
  cyan: {
    stroke: "stroke-cyan-400",
    text: "text-cyan-400",
    bg: "bg-cyan-500/15",
    glow: "shadow-cyan-500/30",
  },
};

export const SimilarityGauge: React.FC<SimilarityGaugeProps> = ({
  score,
  band = "0%",
  displayValue,
  label,
  sublabel,
  colorVariant,
  size = "md",
  isTaskActive = false,
  taskProgress,
  taskPhase,
}) => {
  // Determine variant automatically if not explicitly provided
  let variant = colorVariant;
  if (isTaskActive) {
    variant = colorVariant || "cyan";
  } else if (!variant) {
    if (score >= 50) variant = "red";
    else if (score >= 25) variant = "amber";
    else if (score > 0) variant = "amber";
    else variant = "blue";
  }

  const styles = VARIANT_STYLES[variant] || VARIANT_STYLES.blue!;
  const effectiveScore = isTaskActive && taskProgress !== undefined ? taskProgress : score;
  const clampedScore = Math.max(0, Math.min(100, effectiveScore));

  const dim = size === "sm" ? 72 : size === "lg" ? 148 : 120;
  const strokeWidth = size === "sm" ? 6 : size === "lg" ? 10 : 8;
  const radius = (dim - strokeWidth * 2) / 2;
  const circumference = 2 * Math.PI * radius;
  const strokeDashoffset = circumference - (clampedScore / 100) * circumference;

  const valueText =
    isTaskActive && taskProgress !== undefined
      ? `${Math.round(taskProgress)}%`
      : displayValue !== undefined
      ? displayValue
      : `${Math.round(score)}%`;

  const subText =
    isTaskActive && taskPhase
      ? taskPhase
      : sublabel || label || (band ? `${band} Match` : "");

  return (
    <div
      className={`relative flex flex-col items-center justify-center ${styles.bg} rounded-full p-2 shadow-xl ${
        styles.glow
      } ${
        isTaskActive ? "ring-2 ring-cyan-500/50 shadow-cyan-500/30 animate-pulse" : ""
      } transition-all duration-300`}
    >
      <svg
        width={dim}
        height={dim}
        className="transform -rotate-90 drop-shadow-md"
      >
        {/* Background Track */}
        <circle
          cx={dim / 2}
          cy={dim / 2}
          r={radius}
          className="stroke-neutral-800"
          strokeWidth={strokeWidth}
          fill="transparent"
        />
        {/* Dynamic Animated Progress Stroke */}
        <circle
          cx={dim / 2}
          cy={dim / 2}
          r={radius}
          className={`${styles.stroke} transition-all duration-300 ease-out`}
          strokeWidth={strokeWidth}
          strokeDasharray={circumference}
          strokeDashoffset={strokeDashoffset}
          strokeLinecap="round"
          fill="transparent"
        />
      </svg>

      {/* Center Score & Label Overlay */}
      <div className="absolute inset-0 flex flex-col items-center justify-center pointer-events-none text-center px-1">
        <span
          className={`font-black tracking-tight ${styles.text} ${
            size === "sm" ? "text-base" : size === "lg" ? "text-3xl" : "text-2xl"
          }`}
        >
          {valueText}
        </span>
        {subText && (
          <span className="text-[9px] uppercase tracking-wider text-neutral-400 font-mono font-semibold max-w-[85px] truncate leading-tight mt-0.5 flex items-center justify-center gap-1">
            {isTaskActive && (
              <span className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-ping inline-block" />
            )}
            <span className="truncate">{subText}</span>
          </span>
        )}
      </div>
    </div>
  );
};
