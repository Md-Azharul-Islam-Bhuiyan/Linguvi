"""Billing and Token Quota Management Service."""

from typing import Dict, Optional, Tuple, List
from .models import (
    PlanTier,
    PlanDetails,
    UserSubscription,
    TokenConsumptionResult,
    AVAILABLE_PLANS,
)
import time


class BillingService:
    """Manages subscription tiers, token quota consumption, and plan upgrades."""

    _instance: Optional["BillingService"] = None

    def __init__(self):
        # In-memory store of user subscriptions (maps user_id -> UserSubscription)
        self.subscriptions: Dict[str, UserSubscription] = {}
        # Seed default test user
        self.subscriptions["default_user"] = UserSubscription(
            user_id="default_user",
            plan_tier=PlanTier.MONTHLY,
            tokens_remaining=50,
            tokens_limit=50,
            total_operations_used=0,
            is_unlimited=False,
        )

    @classmethod
    def get_instance(cls) -> "BillingService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def get_user_subscription(self, user_id: str = "default_user") -> UserSubscription:
        if user_id not in self.subscriptions:
            self.subscriptions[user_id] = UserSubscription(
                user_id=user_id,
                plan_tier=PlanTier.FREE,
                tokens_remaining=10,
                tokens_limit=10,
                is_unlimited=False,
            )
        return self.subscriptions[user_id]

    def consume_token(self, user_id: str = "default_user", cost: int = 1) -> TokenConsumptionResult:
        sub = self.get_user_subscription(user_id)

        # 1. Yearly Unlimited Plan: bypass all token deductions
        if sub.is_unlimited or sub.plan_tier == PlanTier.YEARLY_UNLIMITED:
            sub.total_operations_used += 1
            return TokenConsumptionResult(
                allowed=True,
                tokens_remaining=-1,
                is_unlimited=True,
                plan_tier=sub.plan_tier,
                message="Unlimited operations active.",
            )

        # 2. Check token balance for Free & Monthly plans
        if sub.tokens_remaining < cost:
            return TokenConsumptionResult(
                allowed=False,
                tokens_remaining=sub.tokens_remaining,
                is_unlimited=False,
                plan_tier=sub.plan_tier,
                message=f"Quota exceeded! You have {sub.tokens_remaining} tokens remaining. Please upgrade to Pro Monthly ($3.89/mo) or Unlimited Yearly ($2/mo) to continue.",
            )

        # 3. Deduct token
        sub.tokens_remaining -= cost
        sub.total_operations_used += 1

        return TokenConsumptionResult(
            allowed=True,
            tokens_remaining=sub.tokens_remaining,
            is_unlimited=False,
            plan_tier=sub.plan_tier,
            message=f"Operation successful. 1 token consumed ({sub.tokens_remaining} tokens remaining).",
        )

    def subscribe_plan(self, user_id: str = "default_user", plan_tier: PlanTier = PlanTier.MONTHLY) -> UserSubscription:
        plan_meta = AVAILABLE_PLANS[plan_tier]

        if plan_tier == PlanTier.YEARLY_UNLIMITED:
            tokens = -1
            is_unlimited = True
        elif plan_tier == PlanTier.MONTHLY:
            tokens = 50
            is_unlimited = False
        else:  # Free
            tokens = 10
            is_unlimited = False

        sub = UserSubscription(
            user_id=user_id,
            plan_tier=plan_tier,
            tokens_remaining=tokens,
            tokens_limit=tokens,
            is_unlimited=is_unlimited,
            total_operations_used=0,
            status="active",
            renews_at_epoch=int(time.time() + 30 * 86400 if plan_tier != PlanTier.YEARLY_UNLIMITED else time.time() + 365 * 86400),
        )
        self.subscriptions[user_id] = sub
        return sub

    def get_plans(self) -> List[PlanDetails]:
        return list(AVAILABLE_PLANS.values())
