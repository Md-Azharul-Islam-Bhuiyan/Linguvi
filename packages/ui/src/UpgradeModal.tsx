import React from "react";
import { PlanPricingCards } from "./PlanPricingCards";

export interface UpgradeModalProps {
  isOpen: boolean;
  currentPlanId?: string;
  onClose: () => void;
  onSelectPlan: (planId: "free" | "monthly" | "yearly_unlimited") => void;
  loading?: boolean;
}

export const UpgradeModal: React.FC<UpgradeModalProps> = ({
  isOpen,
  currentPlanId = "free",
  onClose,
  onSelectPlan,
  loading = false,
}) => {
  if (!isOpen) return null;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-sm animate-in fade-in-50">
      <div className="relative w-full max-w-5xl rounded-3xl border border-neutral-800 bg-neutral-950 p-6 md:p-8 text-neutral-100 shadow-2xl overflow-y-auto max-h-[90vh]">
        {/* Close Button */}
        <button
          type="button"
          onClick={onClose}
          className="absolute top-6 right-6 text-neutral-400 hover:text-white text-xl font-bold p-1 rounded-lg hover:bg-neutral-900 transition-colors"
        >
          ×
        </button>

        {/* Modal Header */}
        <div className="text-center max-w-xl mx-auto mb-6">
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold bg-blue-500/10 text-blue-400 border border-blue-500/20 mb-3">
            <span>✨</span>
            <span>Simple, Transparent Pricing</span>
          </div>
          <h2 className="text-2xl md:text-3xl font-extrabold tracking-tight text-white">
            Choose the Perfect Plan for Your Writing
          </h2>
          <p className="mt-2 text-xs md:text-sm text-neutral-400">
            Per-operation token cuts (1 token = 1 operation). Unlock unlimited rewriting, plagiarism checks, and AI detection with the Yearly Plan.
          </p>
        </div>

        {/* Pricing Cards */}
        <PlanPricingCards
          currentPlanId={currentPlanId}
          onSelectPlan={(planId) => {
            onSelectPlan(planId);
          }}
          loading={loading}
        />

        <div className="mt-6 text-center text-xs text-neutral-500">
          FERPA & GDPR Article 17 Compliant. No user essays stored in shared model training archives without explicit consent.
        </div>
      </div>
    </div>
  );
};
