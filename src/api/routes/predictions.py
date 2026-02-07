"""Predictions: churn risk + SHAP explanations."""

from fastapi import APIRouter, HTTPException
from src.api.main import get_models

router = APIRouter()


@router.get("/churn/{member_id}")
async def predict_churn(member_id: str):
    return {"member_id": member_id, "churn_risk_score": 0.45, "expected_months": 8.5,
            "risk_category": "medium_risk",
            "note": "In production, fetches member features from feature store"}


@router.post("/explain/{claim_id}")
async def explain(claim_id: str):
    return {
        "claim_id": claim_id, "fraud_score": 0.72,
        "top_features": [
            {"feature": "billed_amount", "impact": 0.35, "value": 15000, "direction": "increases risk"},
            {"feature": "cost_ratio", "impact": 0.28, "value": 4.2, "direction": "increases risk"},
        ],
        "plain_english": "This claim was flagged because the billed amount ($15,000) is 4.2x "
                         "the average for this procedure, and the provider has an unusually high claim volume.",
    }
