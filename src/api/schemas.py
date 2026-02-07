"""Pydantic request/response schemas for all API endpoints."""

from typing import Optional
from datetime import datetime
from enum import Enum
from pydantic import BaseModel, Field


class PriorityLevel(str, Enum):
    LOW = "LOW"; MEDIUM = "MEDIUM"; HIGH = "HIGH"

class RiskCategory(str, Enum):
    LOW = "low_risk"; MEDIUM = "medium_risk"; HIGH = "high_risk"

class ChatMode(str, Enum):
    AGENT = "agent"; MEMBER = "member"


class ClaimInput(BaseModel):
    claim_id: str
    member_id: str
    provider_id: str
    claim_date: str
    icd_code: str
    cpt_code: str
    billed_amount: float = Field(gt=0)
    allowed_amount: Optional[float] = None
    paid_amount: Optional[float] = None
    in_network: bool = True
    member_age: int = Field(ge=0, le=120)
    plan_type: str

class FraudScoreOut(BaseModel):
    claim_id: str
    fraud_score: float
    fraud_flag: bool
    risk_level: str

class RiskScoreOut(BaseModel):
    claim_id: str
    priority_level: str
    confidence: float

class ClaimResult(BaseModel):
    claim_id: str
    fraud: FraudScoreOut
    priority: RiskScoreOut
    summary: str
    sf_case_id: Optional[str] = None
    processed_at: datetime = Field(default_factory=datetime.now)

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    mode: ChatMode = ChatMode.AGENT
    claim_id: Optional[str] = None

class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = []
    tokens_used: int = 0
    mode: str

class ChurnOut(BaseModel):
    member_id: str
    churn_risk_score: float
    expected_months: float
    risk_category: str
    recommended_actions: Optional[str] = None

class DashboardMetrics(BaseModel):
    total_claims: int
    fraud_flagged: int
    fraud_rate: float
    high_priority: int
    members_at_risk: int
    churn_rate: float
    model_perf: dict

class HealthCheck(BaseModel):
    status: str = "healthy"
    version: str = "1.0.0"
    models_loaded: dict
    timestamp: datetime = Field(default_factory=datetime.now)
