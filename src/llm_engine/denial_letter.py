"""LLM-powered denial letters, SHAP→English narration, and retention recommendations."""

from src.utils.config import get_settings, get_app_config
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _get_client():
    settings = get_settings()
    from anthropic import Anthropic
    return Anthropic(api_key=settings.anthropic_api_key)


def _call_llm(prompt: str, max_tokens: int = 600) -> str:
    config = get_app_config()
    client = _get_client()
    resp = client.messages.create(
        model=config["llm"]["model"], max_tokens=max_tokens, temperature=0.2,
        messages=[{"role": "user", "content": prompt}])
    return resp.content[0].text


class DenialLetterGenerator:
    """Generates compliant, empathetic denial letters citing policy clauses."""

    def generate(self, claim: dict, denial_reason: str) -> str:
        return _call_llm(f"""Write a professional health insurance denial letter.
Be empathetic, clear, include appeal instructions (180 days), and cite policy.

Claim {claim.get('claim_id')} | Service: {claim.get('cpt_description')}
Amount: ${claim.get('billed_amount', 0):,.2f} | Plan: {claim.get('plan_type')}
Denial Reason: {denial_reason}""", max_tokens=800)


class ExplainabilityNarrator:
    """Converts SHAP feature importances into plain English explanations."""

    def narrate(self, explanation: dict) -> str:
        features = "\n".join(
            f"- {f['feature']}: value={f['value']:.2f}, impact={f['impact']:.4f} ({f['direction']})"
            for f in explanation.get("top_features", []))

        return _call_llm(f"""Convert this fraud detection explanation into 2-3 plain English sentences
for a non-technical insurance agent. No jargon, no SHAP mentions.

Claim {explanation.get('claim_id')} | Fraud Score: {explanation.get('fraud_score', 0):.1%}
Contributing Factors:
{features}""", max_tokens=300)


class NextBestActionEngine:
    """LLM-powered retention action recommendations for at-risk members."""

    def suggest(self, member: dict, churn_pred: dict) -> dict:
        actions = _call_llm(f"""As a retention specialist, suggest 3 specific actions for this member.

Member: Age {member.get('age')}, Tenure {member.get('tenure_months')}mo, Plan {member.get('plan_type')}
Premium: ${member.get('premium_monthly', 0):,.2f}/mo | Satisfaction: {member.get('satisfaction_score')}/5
Complaints: {member.get('complaint_count', 0)} | Denial Rate: {member.get('denial_rate', 0):.1%}
Churn Risk: {churn_pred.get('churn_risk_score', 0):.1%} ({churn_pred.get('risk_category')})
Expected months: {churn_pred.get('expected_months')}

For each: action name, 1-2 sentence description, priority (immediate/this_week/this_month).""")

        return {"member_id": member.get("member_id"), "churn_risk": churn_pred.get("churn_risk_score"),
                "recommended_actions": actions}
