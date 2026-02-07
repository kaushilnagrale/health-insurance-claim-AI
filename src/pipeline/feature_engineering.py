"""
Feature Engineering — computes ML-ready features for fraud, risk, and churn models.
Supports batch (training) and single-record (inference) computation.
"""

import numpy as np
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger(__name__)


class FeatureEngineer:

    def compute_fraud_features(self, claims: pd.DataFrame) -> pd.DataFrame:
        """Features for fraud detection: billing anomalies, provider patterns."""
        logger.info("Computing fraud features", rows=len(claims))
        df = claims.copy()

        # Provider-level stats
        prov = df.groupby("provider_id").agg(
            prov_avg=("billed_amount", "mean"), prov_std=("billed_amount", "std"),
            prov_count=("claim_id", "count"), prov_members=("member_id", "nunique"),
            prov_denial=("claim_status", lambda x: (x == "denied").mean()),
            prov_cpts=("cpt_code", "nunique"),
        ).reset_index()
        prov["prov_std"] = prov["prov_std"].fillna(0)
        df = df.merge(prov, on="provider_id", how="left")

        # Claim-level
        cpt_avg = df.groupby("cpt_code")["billed_amount"].transform("mean")
        df["cost_ratio"] = df["billed_amount"] / cpt_avg.clip(lower=1)
        df["amount_dev"] = (df["billed_amount"] - df["prov_avg"]) / df["prov_std"].clip(lower=1)
        df["paid_billed_ratio"] = df["paid_amount"] / df["billed_amount"].clip(lower=1)
        df["is_oon"] = (~df["in_network"]).astype(int)

        # Member-level
        mem = df.groupby("member_id").agg(
            mem_claims=("claim_id", "count"), mem_avg=("billed_amount", "mean"),
            mem_providers=("provider_id", "nunique"),
        ).reset_index()
        df = df.merge(mem, on="member_id", how="left")
        df["mem_freq"] = df["mem_claims"] / df["mem_claims"].max()

        feature_cols = [
            "billed_amount", "allowed_amount", "paid_amount", "member_responsibility",
            "cost_ratio", "amount_dev", "paid_billed_ratio", "is_oon",
            "prov_avg", "prov_count", "prov_members", "prov_denial", "prov_cpts",
            "mem_claims", "mem_avg", "mem_providers", "mem_freq", "member_age",
        ]
        result = df[["claim_id", "is_fraud"] + feature_cols].copy()
        result[feature_cols] = result[feature_cols].fillna(0)
        logger.info("Fraud features ready", features=len(feature_cols))
        return result

    def compute_risk_features(self, claims: pd.DataFrame) -> pd.DataFrame:
        """Features for risk triage: urgency, complexity, vulnerability."""
        logger.info("Computing risk features")
        df = claims.copy()

        df["claim_complexity"] = df["billed_amount"].rank(pct=True)
        df["member_vulnerability"] = (
            (df["member_age"] > 65).astype(float) * 0.4
            + (df["plan_type"] == "HDHP").astype(float) * 0.3
        )
        df["regulatory_urgency"] = 1 / np.random.randint(5, 90, len(df)).clip(min=1)
        denials = df.groupby("member_id")["claim_status"].transform(lambda x: (x == "denied").sum())
        df["prior_denials"] = denials
        df["is_oon"] = (~df["in_network"]).astype(int) if "in_network" in df else 0

        score = (df["claim_complexity"] * .3 + df["member_vulnerability"] * .3
                 + df["regulatory_urgency"] * .2 + df["billed_amount"].rank(pct=True) * .2)
        df["priority_label"] = pd.cut(score, bins=[-np.inf, .33, .66, np.inf],
                                       labels=["LOW", "MEDIUM", "HIGH"])

        cols = ["billed_amount", "claim_complexity", "member_vulnerability",
                "regulatory_urgency", "prior_denials", "member_age"]
        return df[["claim_id", "priority_label"] + cols].copy()

    def compute_churn_features(self, members: pd.DataFrame, claims: pd.DataFrame,
                                interactions: pd.DataFrame) -> pd.DataFrame:
        """Features for churn prediction: satisfaction, engagement, service quality."""
        logger.info("Computing churn features")

        cf = claims.groupby("member_id").agg(
            total_claims=("claim_id", "count"), avg_claim=("billed_amount", "mean"),
            denial_rate=("claim_status", lambda x: (x == "denied").mean()),
        ).reset_index()

        intf = interactions.groupby("member_id").agg(
            total_interactions=("interaction_id", "count"),
            complaint_count=("interaction_type", lambda x: (x == "complaint").sum()),
            avg_resolution=("resolution_time_hours", "mean"),
            neg_sentiment_rate=("sentiment", lambda x: x.isin(["negative", "very_negative"]).mean()),
        ).reset_index()

        result = members.merge(cf, on="member_id", how="left").merge(intf, on="member_id", how="left").fillna(0)

        feature_cols = [
            "age", "tenure_months", "premium_monthly", "num_dependents",
            "chronic_condition", "satisfaction_score", "total_claims",
            "avg_claim", "denial_rate", "total_interactions",
            "complaint_count", "avg_resolution", "neg_sentiment_rate",
        ]
        return result[["member_id"] + feature_cols + ["churned", "months_to_churn"]]
