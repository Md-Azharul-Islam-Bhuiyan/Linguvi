"""Test Suite for Billing, Token Quota Deduction, and Unlimited Plans."""

import pytest
from httpx import AsyncClient, ASGITransport
from services.gateway.main import app
from services.billing.service import BillingService
from services.billing.models import PlanTier, AVAILABLE_PLANS


def test_billing_plan_specifications():
    free_plan = AVAILABLE_PLANS[PlanTier.FREE]
    assert free_plan.price_monthly == 0.0
    assert free_plan.token_limit_monthly == 10
    assert free_plan.is_unlimited is False

    monthly_plan = AVAILABLE_PLANS[PlanTier.MONTHLY]
    assert monthly_plan.price_monthly == 3.89
    assert monthly_plan.token_limit_monthly == 50
    assert monthly_plan.cost_per_operation_tokens == 1
    assert monthly_plan.is_unlimited is False

    yearly_plan = AVAILABLE_PLANS[PlanTier.YEARLY_UNLIMITED]
    assert yearly_plan.price_monthly == 2.00
    assert yearly_plan.annual_cost == 24.00
    assert yearly_plan.is_unlimited is True
    assert yearly_plan.token_limit_monthly == -1


def test_monthly_plan_token_deduction_and_exhaustion():
    service = BillingService.get_instance()
    user_id = "test_user_monthly"
    service.subscribe_plan(user_id=user_id, plan_tier=PlanTier.MONTHLY)

    sub = service.get_user_subscription(user_id)
    assert sub.tokens_remaining == 50
    assert sub.is_unlimited is False

    # Deduct 1 token per operation
    res1 = service.consume_token(user_id=user_id, cost=1)
    assert res1.allowed is True
    assert res1.tokens_remaining == 49
    assert service.get_user_subscription(user_id).total_operations_used == 1

    # Simulate exhausting remaining 49 tokens
    for _ in range(49):
        res = service.consume_token(user_id=user_id, cost=1)
        assert res.allowed is True

    sub_after = service.get_user_subscription(user_id)
    assert sub_after.tokens_remaining == 0
    assert sub_after.total_operations_used == 50

    # 51st operation must be rejected
    res_rejected = service.consume_token(user_id=user_id, cost=1)
    assert res_rejected.allowed is False
    assert "Quota exceeded" in res_rejected.message


def test_yearly_unlimited_plan_never_exhausts():
    service = BillingService.get_instance()
    user_id = "test_user_yearly"
    service.subscribe_plan(user_id=user_id, plan_tier=PlanTier.YEARLY_UNLIMITED)

    sub = service.get_user_subscription(user_id)
    assert sub.is_unlimited is True
    assert sub.tokens_remaining == -1

    # Consume 100+ operations - all must succeed with no token deduction
    for _ in range(120):
        res = service.consume_token(user_id=user_id, cost=1)
        assert res.allowed is True
        assert res.is_unlimited is True
        assert res.tokens_remaining == -1

    sub_after = service.get_user_subscription(user_id)
    assert sub_after.total_operations_used == 120
    assert sub_after.tokens_remaining == -1


@pytest.mark.asyncio
async def test_gateway_billing_endpoints():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Get available plans
        plans_resp = await client.get("/v1/billing/plans")
        assert plans_resp.status_code == 200
        plans_data = plans_resp.json()["plans"]
        assert len(plans_data) == 3
        monthly = next(p for p in plans_data if p["id"] == "monthly")
        assert monthly["price_monthly"] == 3.89
        assert monthly["token_limit_monthly"] == 50

        yearly = next(p for p in plans_data if p["id"] == "yearly_unlimited")
        assert yearly["price_monthly"] == 2.00
        assert yearly["is_unlimited"] is True

        # 2. Get current usage
        usage_resp = await client.get("/v1/billing/usage?user_id=default_user")
        assert usage_resp.status_code == 200
        usage_data = usage_resp.json()
        assert "tokens_remaining" in usage_data

        # 3. Upgrade to Unlimited Yearly
        sub_resp = await client.post("/v1/billing/subscribe?user_id=default_user", json={"plan_tier": "yearly_unlimited"})
        assert sub_resp.status_code == 200
        sub_data = sub_resp.json()
        assert sub_data["plan_tier"] == "yearly_unlimited"
        assert sub_data["is_unlimited"] is True
        assert sub_data["tokens_remaining"] == -1
