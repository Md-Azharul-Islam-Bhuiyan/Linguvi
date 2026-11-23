import React from "react";

export interface SimilarityGaugeProps {
  score: number;
  band: "0%" | "1-24%" | "25-49%" | "50-74%" | "75-100%";
  size?: "sm" | "md" | "lg";
}

const BAND_COLORS: Record<string, { bg: string; text: string; ring: string }> = {
  "0%": { bg: "bg-blue-500/10", text: "text-blue-500", ring: "border-blue-500" },
  "1-24%": { bg: "bg-emerald-500/10", text: "text-emerald-500", ring: "border-emerald-500" },
  "25-49%": { bg: "bg-amber-500/10", text: "text-amber-500", ring: "border-amber-500" },
  "50-74%": { bg: "bg-orange-500/10", text: "text-orange-500", ring: "border-orange-500" },
  "75-100%": { bg: "bg-rose-500/10", text: "text-rose-500", ring: "border-rose-500" },
};

export const SimilarityGauge: React.FC<SimilarityGaugeProps> = ({ score, band, size = "md" }) => {
  const colors = BAND_COLORS[band] || BAND_COLORS["0%"]!;
  const sizeClasses = {
    sm: "w-16 h-16 text-sm",
    md: "w-24 h-24 text-xl",
    lg: "w-32 h-32 text-2xl",
  }[size];

  return (
    <div className={`relative flex flex-col items-center justify-center rounded-full border-4 ${colors.ring} ${colors.bg} ${sizeClasses} font-bold`}>
      <span className={colors.text}>{score}%</span>
      <span className="text-[10px] uppercase tracking-wider text-muted-foreground">{band}</span>
    </div>
  );
};
