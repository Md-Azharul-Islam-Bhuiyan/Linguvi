"""Billing and Token Quota Models."""

from enum import Enum
from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field
import time


class PlanTier(str, Enum):
    FREE = "free"
    MONTHLY = "monthly"
    YEARLY_UNLIMITED = "yearly_unlimited"


class PlanDetails(BaseModel):
    id: PlanTier
    name: str
    price_monthly: float
    billing_period: str  # "free" | "monthly" | "yearly"
    annual_cost: float
    token_limit_monthly: int  # -1 for unlimited
    cost_per_operation_tokens: int = 1
    is_unlimited: bool
    features: List[str]
    badge: Optional[str] = None


AVAILABLE_PLANS: Dict[PlanTier, PlanDetails] = {
    PlanTier.FREE: PlanDetails(
        id=PlanTier.FREE,
        name="Basic Free",
        price_monthly=0.00,
        billing_period="free",
        annual_cost=0.00,
        token_limit_monthly=10,
        cost_per_operation_tokens=1,
        is_unlimited=False,
        features=[
            "10 Free Trial Tokens",
            "1 Token Deducted per Operation",
            "Standard Paraphrase Mode",
            "Basic Plagiarism Scan (Web only)",
            "AI Detector with Asterisk Rule",
        ],
        badge="Free Forever",
    ),
    PlanTier.MONTHLY: PlanDetails(
        id=PlanTier.MONTHLY,
        name="Pro Monthly",
        price_monthly=3.89,
        billing_period="monthly",
        annual_cost=46.68,
        token_limit_monthly=50,
        cost_per_operation_tokens=1,
        is_unlimited=False,
        features=[
            "50 Tokens per Month",
            "1 Token Deducted per Operation",
            "All 10 Paraphrase & Rewriter Modes",
            "Turnitin-Grade Hybrid Plagiarism Engine",
            "Stylistic Humanizer & Burstiness Tuning",
            "Interactive Contextual Thesaurus",
            "Sub-50ms Response Times",
        ],
        badge="Flexible",
    ),
    PlanTier.YEARLY_UNLIMITED: PlanDetails(
        id=PlanTier.YEARLY_UNLIMITED,
        name="Unlimited Yearly",
        price_monthly=2.00,
        billing_period="yearly",
        annual_cost=24.00,
        token_limit_monthly=-1,
        cost_per_operation_tokens=0,
        is_unlimited=True,
        features=[
            "Unlimited Everything (No Token Limits)",
            "$2.00/Month (Billed $24 Annually)",
            "Unlimited Plagiarism, AI & Rewriting Scans",
            "All 10 Modes + 4-Level Synonym Slider",
            "PDF Bounding Box Coordinate Overlays",
            "Priority Dedicated Inference Queue",
            "FERPA-Compliant Private Vault",
            "Save 48% Compared to Monthly",
        ],
        badge="Best Value (Save 48%)",
    ),
}


class UserSubscription(BaseModel):
    user_id: str
    plan_tier: PlanTier = PlanTier.FREE
    tokens_remaining: int = 10  # -1 for unlimited
    tokens_limit: int = 10
    total_operations_used: int = 0
    is_unlimited: bool = False
    status: str = "active"
    renews_at_epoch: int = Field(default_factory=lambda: int(time.time() + 30 * 86400))


class TokenConsumptionResult(BaseModel):
    allowed: bool
    tokens_remaining: int
    is_unlimited: bool
    plan_tier: PlanTier
    message: str
