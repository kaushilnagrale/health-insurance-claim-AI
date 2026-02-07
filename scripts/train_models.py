#!/usr/bin/env python3
"""Train all ML models: fraud, risk triage, churn."""
import sys
sys.path.insert(0, ".")
from src.models.train_pipeline import TrainingPipeline

if __name__ == "__main__":
    metrics = TrainingPipeline().run()
    print(f"\n📊 Fraud AUC: {metrics['fraud_detection']['auc_roc']:.4f}")
    print(f"📊 Risk F1:  {metrics['risk_triage']['weighted_f1']:.4f}")
    print(f"📊 Churn CI: {metrics['churn_prediction']['c_index_test']:.4f}")
