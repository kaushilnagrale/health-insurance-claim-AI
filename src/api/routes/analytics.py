"""Analytics endpoint — dashboard metrics."""

from fastapi import APIRouter
from src.api.schemas import DashboardMetrics

router = APIRouter()


@router.get("/dashboard", response_model=DashboardMetrics)
async def dashboard():
    return DashboardMetrics(
        total_claims=10000, fraud_flagged=847, fraud_rate=0.085, high_priority=1250,
        members_at_risk=380, churn_rate=0.076,
        model_perf={"fraud_auc": 0.94, "risk_f1": 0.87, "churn_ci": 0.78})
