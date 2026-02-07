"""
Synthetic Health Insurance Claims Data Generator.
Produces realistic claims, members, providers, interactions, and policy docs.
Embeds fraud patterns (upcoding, phantom billing, unbundling) for ML training.
"""

import os
import random
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from src.utils.logger import get_logger

logger = get_logger(__name__)

ICD_CODES = {
    "J06.9": "Acute upper respiratory infection", "M54.5": "Low back pain",
    "E11.9": "Type 2 diabetes", "I10": "Essential hypertension",
    "J18.9": "Pneumonia", "K21.0": "GERD", "S82.001A": "Tibia fracture",
    "Z23": "Immunization encounter", "G43.909": "Migraine", "N39.0": "UTI",
}

CPT_CODES = {
    "99213": ("Office visit, est. patient", 75, 200),
    "99214": ("Office visit, est. patient high", 100, 300),
    "99203": ("Office visit, new patient", 100, 250),
    "71046": ("Chest X-ray", 50, 150),
    "80053": ("Comprehensive metabolic panel", 30, 100),
    "85025": ("Complete blood count", 20, 60),
    "73721": ("MRI lower extremity", 500, 2000),
    "27447": ("Total knee replacement", 15000, 50000),
    "43239": ("Upper GI endoscopy", 1000, 5000),
    "99285": ("ER visit, high severity", 500, 2500),
}

PLAN_TYPES = ["HMO", "PPO", "EPO", "POS", "HDHP"]
STATES = ["CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI"]
SPECIALTIES = [
    "Family Medicine", "Internal Medicine", "Orthopedics", "Cardiology",
    "Gastroenterology", "Emergency Medicine", "Radiology", "General Surgery",
]


class SyntheticDataGenerator:
    """Generates all datasets needed for the claims processing system."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)
        random.seed(seed)
        self.members = self.providers = None

    def generate_members(self, n: int = 5000) -> pd.DataFrame:
        logger.info("Generating members", count=n)
        df = pd.DataFrame({
            "member_id": [f"M{i:06d}" for i in range(n)],
            "age": np.random.normal(45, 15, n).clip(18, 85).astype(int),
            "gender": np.random.choice(["M", "F"], n),
            "state": np.random.choice(STATES, n),
            "plan_type": np.random.choice(PLAN_TYPES, n, p=[.25, .35, .1, .1, .2]),
            "premium_monthly": np.random.normal(450, 150, n).clip(100, 1500).round(2),
            "tenure_months": np.random.exponential(36, n).clip(1, 240).astype(int),
            "num_dependents": np.random.choice([0, 1, 2, 3, 4], n, p=[.3, .25, .25, .15, .05]),
            "chronic_condition": np.random.choice([0, 1], n, p=[.65, .35]),
            "satisfaction_score": np.random.normal(3.5, 1.0, n).clip(1, 5).round(1),
        })
        # Churn targets — higher for low satisfaction, short tenure
        churn_prob = (0.05
            + 0.15 * (df["satisfaction_score"] < 2.5).astype(float)
            + 0.10 * (df["tenure_months"] < 12).astype(float)
            + 0.05 * (df["premium_monthly"] > 600).astype(float)
        ).clip(0, 0.6)
        df["churned"] = np.random.binomial(1, churn_prob)
        df["months_to_churn"] = np.where(
            df["churned"] == 1,
            np.random.exponential(6, n).clip(1, 36).astype(int),
            df["tenure_months"] + np.random.randint(1, 24, n),
        )
        self.members = df
        return df

    def generate_providers(self, n: int = 500) -> pd.DataFrame:
        logger.info("Generating providers", count=n)
        df = pd.DataFrame({
            "provider_id": [f"P{i:05d}" for i in range(n)],
            "specialty": np.random.choice(SPECIALTIES, n),
            "state": np.random.choice(STATES, n),
            "in_network": np.random.choice([True, False], n, p=[.75, .25]),
            "years_practice": np.random.normal(15, 8, n).clip(1, 45).astype(int),
            "is_fraud_provider": np.random.choice([0, 1], n, p=[.92, .08]),
        })
        self.providers = df
        return df

    def generate_claims(self, n: int = 10000) -> pd.DataFrame:
        """Generate claims with embedded fraud patterns."""
        if self.members is None: self.generate_members()
        if self.providers is None: self.generate_providers()
        logger.info("Generating claims", count=n)

        rows = []
        start = datetime(2023, 1, 1)
        for i in range(n):
            m = self.members.sample(1).iloc[0]
            p = self.providers.sample(1).iloc[0]
            cpt = random.choice(list(CPT_CODES.keys()))
            icd = random.choice(list(ICD_CODES.keys()))
            info = CPT_CODES[cpt]
            amt = np.random.uniform(info[1], info[2])

            is_fraud, fraud_type = 0, "none"
            if p["is_fraud_provider"]:
                r = random.random()
                if r < 0.4:
                    amt *= np.random.uniform(2, 5); is_fraud = 1; fraud_type = "upcoding"
                elif r < 0.65:
                    is_fraud = 1; fraud_type = "phantom_billing"
                elif r < 0.85:
                    amt *= np.random.uniform(1.5, 3); is_fraud = 1; fraud_type = "unbundling"

            dt = start + timedelta(days=random.randint(0, 730))
            status = np.random.choice(["approved", "denied", "pending"], p=[.65, .2, .15])
            denial = ""
            if status == "denied":
                denial = np.random.choice([
                    "Not covered under plan", "Prior auth required",
                    "Out-of-network", "Max benefit exceeded", "Duplicate claim",
                ])

            rows.append({
                "claim_id": f"CLM{i:08d}", "member_id": m["member_id"],
                "provider_id": p["provider_id"], "claim_date": dt.strftime("%Y-%m-%d"),
                "icd_code": icd, "icd_description": ICD_CODES[icd],
                "cpt_code": cpt, "cpt_description": info[0],
                "billed_amount": round(amt, 2),
                "allowed_amount": round(amt * np.random.uniform(0.5, 0.9), 2),
                "paid_amount": round(amt * np.random.uniform(0.3, 0.8), 2),
                "member_responsibility": round(amt * np.random.uniform(0.1, 0.3), 2),
                "provider_specialty": p["specialty"],
                "in_network": p["in_network"], "member_age": m["age"],
                "member_state": m["state"], "plan_type": m["plan_type"],
                "is_fraud": is_fraud, "fraud_type": fraud_type,
                "claim_status": status, "denial_reason": denial,
            })

        df = pd.DataFrame(rows)
        df = self._add_features(df)
        logger.info("Claims generated", fraud_rate=f"{df['is_fraud'].mean():.2%}")
        return df

    def _add_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add provider/member aggregation features."""
        prov = df.groupby("provider_id").agg(
            provider_avg_claim=("billed_amount", "mean"),
            provider_claim_count=("claim_id", "count"),
            provider_denial_rate=("claim_status", lambda x: (x == "denied").mean()),
        ).reset_index()
        df = df.merge(prov, on="provider_id", how="left")

        mem = df.groupby("member_id").agg(
            member_total_claims=("claim_id", "count"),
            member_avg_claim=("billed_amount", "mean"),
        ).reset_index()
        df = df.merge(mem, on="member_id", how="left")

        cpt_avg = df.groupby("cpt_code")["billed_amount"].transform("mean")
        df["procedure_cost_ratio"] = df["billed_amount"] / cpt_avg.clip(lower=1)
        return df

    def generate_interactions(self, claims: pd.DataFrame, n: int = 3000) -> pd.DataFrame:
        logger.info("Generating interactions", count=n)
        rows = []
        for i in range(n):
            mid = random.choice(claims["member_id"].unique())
            rows.append({
                "interaction_id": f"INT{i:07d}", "member_id": mid,
                "interaction_type": np.random.choice(
                    ["phone_call", "email", "chat", "complaint"], p=[.4, .25, .25, .1]),
                "sentiment": np.random.choice(
                    ["positive", "neutral", "negative", "very_negative"], p=[.2, .4, .3, .1]),
                "resolution_time_hours": round(max(0.5, np.random.exponential(8)), 1),
                "resolved": np.random.choice([True, False], p=[.8, .2]),
                "topic": np.random.choice([
                    "claim_status", "denial_appeal", "coverage_question",
                    "billing_dispute", "plan_change"]),
            })
        return pd.DataFrame(rows)

    def generate_policy_documents(self) -> list[dict]:
        """Generate policy docs for RAG vector database ingestion."""
        return [
            {"title": "HMO Plan Coverage",
             "content": """HMO Plan: PCP visits $25 copay. Specialist $50 copay, referral required.
ER $250 copay (waived if admitted). Preventive care 100% covered. Rx: Tier1 $10, Tier2 $35, Tier3 $60.
Mental health $25 copay, 30 sessions/year. PT $40 copay, 60 visits/year. MRI requires prior auth, $150 copay.
Deductible: $1,500 individual / $3,000 family. OOP Max: $6,000 / $12,000.
Out-of-network NOT covered except emergencies.""", "plan_type": "HMO"},

            {"title": "PPO Plan Coverage",
             "content": """PPO Plan: PCP $30 copay in-network, 40% coinsurance out-of-network.
Specialist $60 copay, no referral. ER $300 copay. Preventive 100% in-network.
Rx: Tier1 $15, Tier2 $45, Tier3 $80. Mental health $30 copay. PT $50 copay, 90 visits/year.
MRI prior auth for out-of-network, $200 copay. Deductible: $2,000 / $4,000.
OOP Max: $8,000 / $16,000. Out-of-network: 60% after deductible.""", "plan_type": "PPO"},

            {"title": "Claims Processing Policy",
             "content": """Clean claims processed within 30 days. Incomplete claims returned within 15 days.
Prior auth required for: MRI, CT, PET, surgeries, specialty meds, inpatient, out-of-network.
Emergency claims exempt from prior auth. Submit within 90 days of service.
Duplicate claims auto-flagged and denied. Appeals within 180 days of denial.
External review after internal appeal exhausted.""", "plan_type": "ALL"},

            {"title": "Denial & Appeals Policy",
             "content": """Common denial reasons: 1) Not covered under plan 2) No prior auth
3) Out-of-network (HMO/EPO) 4) Max benefit exceeded 5) Duplicate claim
6) Experimental treatment 7) Incorrect coding 8) Member not eligible.
Appeal Process: Level 1 internal (30 days), Level 2 external (60 days).
Expedited appeal for urgent cases (72 hours). Submit additional records with appeal.""", "plan_type": "ALL"},

            {"title": "Fraud Prevention Policy",
             "content": """All claims screened by automated fraud detection. Red flags: unusual billing,
excessive frequency, upcoding, unbundling, phantom billing, duplicate services.
High-score providers undergo manual review. Members review EOB statements.
Penalties: claim recovery, provider termination, legal action.
Special Investigation Unit handles complex fraud rings.""", "plan_type": "ALL"},
        ]

    def generate_all(self, num_members=5000, num_providers=500, num_claims=10000,
                     num_interactions=3000, output_dir="./data/raw") -> dict:
        """Generate all datasets and save to CSV."""
        os.makedirs(output_dir, exist_ok=True)
        members = self.generate_members(num_members)
        providers = self.generate_providers(num_providers)
        claims = self.generate_claims(num_claims)
        interactions = self.generate_interactions(claims, num_interactions)
        docs = self.generate_policy_documents()

        members.to_csv(f"{output_dir}/members.csv", index=False)
        providers.to_csv(f"{output_dir}/providers.csv", index=False)
        claims.to_csv(f"{output_dir}/claims.csv", index=False)
        interactions.to_csv(f"{output_dir}/interactions.csv", index=False)
        pd.DataFrame(docs).to_csv(f"{output_dir}/policy_documents.csv", index=False)

        logger.info("All data saved", path=output_dir)
        return {"members": members, "providers": providers, "claims": claims,
                "interactions": interactions, "policy_documents": docs}
