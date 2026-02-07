"""Data quality validation for claims pipeline."""

import pandas as pd
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataQualityChecker:
    """Validates data integrity before model training/inference."""

    def validate_claims(self, df: pd.DataFrame) -> dict:
        issues = []
        if df["billed_amount"].isna().any():
            issues.append("Missing billed_amount values")
        if (df["billed_amount"] < 0).any():
            issues.append("Negative billed_amount detected")
        if df["claim_id"].duplicated().any():
            issues.append(f"{df['claim_id'].duplicated().sum()} duplicate claim_ids")
        if df["is_fraud"].isna().any():
            issues.append("Missing fraud labels")

        fraud_rate = df["is_fraud"].mean()
        if fraud_rate < 0.01 or fraud_rate > 0.20:
            issues.append(f"Unusual fraud rate: {fraud_rate:.2%}")

        result = {"valid": len(issues) == 0, "issues": issues,
                  "rows": len(df), "fraud_rate": float(fraud_rate)}
        logger.info("Claims validation", **result)
        return result

    def validate_members(self, df: pd.DataFrame) -> dict:
        issues = []
        if df["member_id"].duplicated().any():
            issues.append("Duplicate member_ids")
        if (df["age"] < 0).any() or (df["age"] > 120).any():
            issues.append("Invalid age values")
        return {"valid": len(issues) == 0, "issues": issues, "rows": len(df)}
