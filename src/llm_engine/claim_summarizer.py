"""LLM Claim Summarization — turns 20+ field claims into 3-sentence summaries."""

from src.utils.config import get_settings, get_app_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


class ClaimSummarizer:
    def __init__(self):
        self.settings = get_settings()
        self.config = get_app_config()
        self._client = None

    def _get_client(self):
        if not self._client:
            from anthropic import Anthropic
            self._client = Anthropic(api_key=self.settings.anthropic_api_key)
        return self._client

    def summarize(self, claim: dict) -> str:
        """Generate 3-sentence agent-friendly claim summary."""
        prompt = f"""Summarize this health insurance claim in exactly 3 sentences for a claims agent.

Claim ID: {claim.get('claim_id')} | Member: {claim.get('member_id')}, Age {claim.get('member_age')}
Provider: {claim.get('provider_id')} ({claim.get('provider_specialty', 'N/A')})
Procedure: {claim.get('cpt_code')} — {claim.get('cpt_description', '')}
Diagnosis: {claim.get('icd_code')} — {claim.get('icd_description', '')}
Billed: ${claim.get('billed_amount', 0):,.2f} | Network: {'In' if claim.get('in_network') else 'Out'}
Status: {claim.get('claim_status')} | Fraud Score: {claim.get('fraud_score', 'N/A')}"""

        resp = self._get_client().messages.create(
            model=self.config["llm"]["model"], max_tokens=300, temperature=0.1,
            messages=[{"role": "user", "content": prompt}])
        return resp.content[0].text
