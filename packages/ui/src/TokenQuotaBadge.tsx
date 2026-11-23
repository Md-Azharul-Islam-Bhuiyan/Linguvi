import React from "react";

export interface TokenQuotaBadgeProps {
  tokensRemaining: number;
  tokensLimit: number;
  isUnlimited: boolean;
  planName?: string;
  onClickUpgrade?: () => void;
}

export const TokenQuotaBadge: React.FC<TokenQuotaBadgeProps> = ({
  tokensRemaining,
  tokensLimit,
  isUnlimited,
  planName = "Pro",
  onClickUpgrade,
}) => {
  if (isUnlimited) {
    return (
      <button
        type="button"
        onClick={onClickUpgrade}
        className="flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-emerald-500/15 text-emerald-400 border border-emerald-500/30 hover:bg-emerald-500/20 transition-all cursor-pointer shadow-sm"
        title="Yearly Plan: Unlimited Operations Active"
      >
        <span className="text-sm leading-none">♾️</span>
        <span>Unlimited Plan</span>
      </button>
    );
  }

  const isLow = tokensRemaining <= 5 && tokensRemaining > 0;
  const isExhausted = tokensRemaining <= 0;

  const colorStyles = isExhausted
    ? "bg-rose-500/20 text-rose-400 border-rose-500/40 hover:bg-rose-500/30 animate-pulse"
    : isLow
    ? "bg-amber-500/20 text-amber-300 border-amber-500/40 hover:bg-amber-500/30"
    : "bg-blue-500/15 text-blue-400 border-blue-500/30 hover:bg-blue-500/25";

  return (
    <button
      type="button"
      onClick={onClickUpgrade}
      className={`flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border transition-all cursor-pointer shadow-sm ${colorStyles}`}
      title={`${tokensRemaining} of ${tokensLimit} tokens remaining (1 token per operation). Click to upgrade.`}
    >
      <span className="text-xs">🪙</span>
      <span className="font-bold">
        {tokensRemaining} / {tokensLimit}
      </span>
      <span className="hidden sm:inline text-[11px] opacity-80">tokens</span>
      <span className="ml-1 text-[10px] uppercase font-bold underline">Upgrade</span>
    </button>
  );
};
