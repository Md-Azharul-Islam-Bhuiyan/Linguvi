import React from "react";
import { PlanDetailsDTO } from "@paraphrase/api-client";

export interface PlanPricingCardsProps {
  currentPlanId?: string;
  onSelectPlan: (planId: "free" | "monthly" | "yearly_unlimited") => void;
  loading?: boolean;
}

export const PlanPricingCards: React.FC<PlanPricingCardsProps> = ({
  currentPlanId = "monthly",
  onSelectPlan,
  loading = false,
}) => {
  const plans: PlanDetailsDTO[] = [
    {
      id: "free",
      name: "Basic Free",
      price_monthly: 0.0,
      billing_period: "free",
      annual_cost: 0.0,
      token_limit_monthly: 10,
      cost_per_operation_tokens: 1,
      is_unlimited: false,
      features: [
        "10 Free Trial Tokens",
        "1 Token cut per operation",
        "Standard Mode Paraphrasing",
        "Basic Plagiarism Scan",
        "AI Writing Check with Asterisk Suppression",
        "No Credit Card Required",
      ],
      badge: "Free Forever",
    },
    {
      id: "monthly",
      name: "Pro Monthly",
      price_monthly: 3.89,
      billing_period: "monthly",
      annual_cost: 46.68,
      token_limit_monthly: 50,
      cost_per_operation_tokens: 1,
      is_unlimited: false,
      features: [
        "50 Tokens per Month",
        "1 Token cut per operation",
        "All 10 Paraphraser & Rewriter Modes",
        "Turnitin-Grade Winnowing & Alignment",
        "Stylistic Humanizer & Positive Burstiness",
        "Contextual Drop-down Thesaurus (<50ms)",
        "Strict [[LOCK_XX]] Freeze Words",
      ],
      badge: "Most Flexible",
    },
    {
      id: "yearly_unlimited",
      name: "Unlimited Yearly",
      price_monthly: 2.0,
      billing_period: "yearly",
      annual_cost: 24.0,
      token_limit_monthly: -1,
      cost_per_operation_tokens: 0,
      is_unlimited: true,
      features: [
        "UNLIMITED EVERYTHING (Zero Token Limits)",
        "$2.00 / month (Billed $24 Annually)",
        "Save 48% Compared to Monthly",
        "Unlimited Plagiarism, AI & Rewriting Checks",
        "PDF Bounding Box Coordinate Overlays",
        "Priority Fast-Lane Inference Queue",
        "FERPA-Compliant Private Vault",
        "Full GDPR Article 17 Deletion Controls",
      ],
      badge: "Best Value (Save 48%)",
    },
  ];

  return (
    <div className="grid grid-cols-1 md:grid-cols-3 gap-6 w-full max-w-5xl mx-auto p-4">
      {plans.map((plan) => {
        const isCurrent = currentPlanId === plan.id;
        const isYearly = plan.id === "yearly_unlimited";

        return (
          <div
            key={plan.id}
            className={`relative flex flex-col justify-between rounded-2xl p-6 bg-neutral-900 border transition-all ${
              isYearly
                ? "border-blue-500 shadow-xl shadow-blue-500/10 ring-2 ring-blue-500/30"
                : isCurrent
                ? "border-neutral-600 bg-neutral-900/90"
                : "border-neutral-800 hover:border-neutral-700"
            }`}
          >
            {plan.badge && (
              <span
                className={`absolute -top-3 left-1/2 -translate-x-1/2 px-3 py-0.5 rounded-full text-[11px] font-bold tracking-wide uppercase ${
                  isYearly
                    ? "bg-gradient-to-r from-blue-600 to-indigo-600 text-white shadow-md"
                    : "bg-neutral-800 text-neutral-300 border border-neutral-700"
                }`}
              >
                {plan.badge}
              </span>
            )}

            <div>
              <div className="flex items-center justify-between mt-1">
                <h3 className="text-base font-bold text-white">{plan.name}</h3>
                {isCurrent && (
                  <span className="text-[10px] font-semibold uppercase tracking-wider text-emerald-400 bg-emerald-500/10 px-2 py-0.5 rounded border border-emerald-500/20">
                    Current
                  </span>
                )}
              </div>

              {/* Price display */}
              <div className="mt-4 flex items-baseline gap-1">
                <span className="text-3xl font-extrabold text-white">${plan.price_monthly.toFixed(2)}</span>
                <span className="text-xs text-neutral-400">/ month</span>
              </div>

              {plan.billing_period === "yearly" && (
                <p className="text-[11px] text-blue-400 font-medium mt-0.5">$24 billed upfront annually</p>
              )}
              {plan.billing_period === "free" && (
                <p className="text-[11px] text-neutral-400 font-medium mt-0.5">Free forever, no payment needed</p>
              )}
              {plan.billing_period === "monthly" && (
                <p className="text-[11px] text-neutral-400 font-medium mt-0.5">Billed monthly, cancel anytime</p>
              )}

              {/* Token Quota Info */}
              <div className="mt-4 p-2.5 rounded-lg bg-neutral-950/70 border border-neutral-800/80 text-xs">
                {plan.is_unlimited ? (
                  <div className="flex items-center gap-1.5 font-bold text-emerald-400">
                    <span>♾️</span>
                    <span>Unlimited Operations</span>
                  </div>
                ) : (
                  <div className="flex items-center justify-between text-neutral-300 font-medium">
                    <span>Token Quota:</span>
                    <span className="font-bold text-white">{plan.token_limit_monthly} tokens/mo</span>
                  </div>
                )}
                <div className="text-[10px] text-neutral-400 mt-1">
                  {plan.is_unlimited
                    ? "Never cut any tokens. Zero operation limits."
                    : "1 operation = 1 token (Plagiarism, AI, Paraphrase, Humanize)"}
                </div>
              </div>

              {/* Feature list */}
              <ul className="mt-5 space-y-2 text-xs text-neutral-300">
                {plan.features.map((feat: string, idx: number) => (
                  <li key={idx} className="flex items-start gap-2">
                    <span className="text-blue-400 font-bold">✓</span>
                    <span>{feat}</span>
                  </li>
                ))}
              </ul>
            </div>

            {/* Action button */}
            <div className="mt-6 pt-4 border-t border-neutral-800/80">
              <button
                type="button"
                disabled={isCurrent || loading}
                onClick={() => onSelectPlan(plan.id)}
                className={`w-full py-2.5 px-4 rounded-xl text-xs font-bold transition-all ${
                  isCurrent
                    ? "bg-neutral-800 text-neutral-400 cursor-default"
                    : isYearly
                    ? "bg-gradient-to-r from-blue-600 to-indigo-600 hover:from-blue-500 hover:to-indigo-500 text-white shadow-lg shadow-blue-500/25"
                    : "bg-neutral-800 hover:bg-neutral-700 text-white"
                }`}
              >
                {isCurrent ? "Active Plan" : isYearly ? "Upgrade to Unlimited ($2/mo)" : `Select ${plan.name}`}
              </button>
            </div>
          </div>
        );
      })}
    </div>
  );
};
