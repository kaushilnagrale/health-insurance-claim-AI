"""Salesforce Service Cloud integration — case creation, routing, and updates."""

from typing import Optional
from src.utils.config import get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SalesforceClient:
    """Creates and manages Salesforce cases enriched with AI scores."""

    def __init__(self):
        self.settings = get_settings()
        self.sf = None
        self._connected = False

    def connect(self) -> bool:
        try:
            from simple_salesforce import Salesforce
            self.sf = Salesforce(username=self.settings.sf_username,
                password=self.settings.sf_password, security_token=self.settings.sf_security_token,
                domain=self.settings.sf_domain)
            self._connected = True
            return True
        except Exception as e:
            logger.warning("SF connection failed (expected in dev)", error=str(e))
            return False

    def create_case(self, claim_id: str, member_id: str, fraud_score: float,
                    priority: str, summary: str) -> Optional[str]:
        if not self._connected:
            logger.info("Simulating SF case", claim_id=claim_id)
            return f"CASE-SIM-{claim_id}"

        result = self.sf.Case.create({
            "Subject": f"Claim {claim_id}", "Description": summary,
            "Priority": {"LOW": "Low", "MEDIUM": "Medium", "HIGH": "High"}.get(priority, "Medium"),
            "Status": "New", "Origin": "AI Pipeline",
            "Claim_ID__c": claim_id, "Fraud_Score__c": fraud_score,
        })
        return result.get("id")

    def update_case(self, case_id: str, updates: dict) -> bool:
        if not self._connected: return True
        try:
            self.sf.Case.update(case_id, updates); return True
        except: return False
