"""Claims processing endpoint — full AI pipeline: fraud + risk + LLM summary."""

from datetime import datetime
import pandas as pd
from fastapi import APIRouter
from src.api.schemas import ClaimInput, ClaimResult, FraudScoreOut, RiskScoreOut
from src.api.main import get_models
from src.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/process", response_model=ClaimResult)
async def process_claim(claim: ClaimInput):
    """Process claim through: 1) Fraud scoring 2) Risk triage 3) LLM summary."""
    m = get_models()
    d = claim.model_dump()

    # Fraud
    fraud = FraudScoreOut(claim_id=claim.claim_id, fraud_score=0.0, fraud_flag=False, risk_level="low")
    if m.get("fraud"):
        try:
            r = m["fraud"].predict(pd.DataFrame([d])).iloc[0]
            fraud = FraudScoreOut(claim_id=claim.claim_id, fraud_score=float(r["fraud_score"]),
                                  fraud_flag=bool(r["fraud_flag"]), risk_level=str(r["risk_level"]))
        except Exception as e:
            logger.error("Fraud scoring failed", error=str(e))

    # Risk
    risk = RiskScoreOut(claim_id=claim.claim_id, priority_level="MEDIUM", confidence=0.5)
    if m.get("risk"):
        try:
            r = m["risk"].predict(pd.DataFrame([d])).iloc[0]
            risk = RiskScoreOut(claim_id=claim.claim_id, priority_level=r["priority_level"],
                                confidence=float(r["confidence"]))
        except Exception as e:
            logger.error("Risk triage failed", error=str(e))

    # LLM Summary
    summary = f"Claim {claim.claim_id} received. Fraud score: {fraud.fraud_score:.2f}. Priority: {risk.priority_level}."
    try:
        from src.llm_engine.claim_summarizer import ClaimSummarizer
        summary = ClaimSummarizer().summarize({**d, "fraud_score": fraud.fraud_score})
    except Exception as e:
        logger.warning("LLM summary fallback", error=str(e))

    return ClaimResult(claim_id=claim.claim_id, fraud=fraud, priority=risk,
                       summary=summary, processed_at=datetime.now())


@router.get("/{claim_id}/score")
async def get_scores(claim_id: str):
    return {"claim_id": claim_id, "note": "In production, queries feature store/database"}
