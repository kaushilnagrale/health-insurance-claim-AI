"""
Streamlit Analytics Dashboard — fraud trends, churn heatmaps, model performance.
Run: streamlit run src/dashboard/app.py
"""

import json, os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


def main():
    st.set_page_config(page_title="Claims AI Dashboard", page_icon="🏥", layout="wide")
    st.title("🏥 Health Insurance Claims AI Dashboard")

    # Load data
    data = {}
    for name in ["claims", "members"]:
        p = f"./data/raw/{name}.csv"
        if os.path.exists(p): data[name] = pd.read_csv(p)

    metrics = None
    if os.path.exists("./models/training_metrics.json"):
        with open("./models/training_metrics.json") as f: metrics = json.load(f)

    # KPI row
    st.markdown("---")
    if "claims" in data:
        c = data["claims"]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Claims", f"{len(c):,}")
        c2.metric("Fraud Flagged", f"{c['is_fraud'].sum():,}")
        c3.metric("Fraud Rate", f"{c['is_fraud'].mean():.1%}")
        c4.metric("Denied", f"{(c['claim_status']=='denied').sum():,}")
        if "members" in data:
            c5.metric("Churn Rate", f"{data['members']['churned'].mean():.1%}")

    # Model performance
    if metrics:
        st.markdown("---")
        st.subheader("📊 Model Performance")
        m1, m2, m3 = st.columns(3)
        m1.metric("Fraud AUC-ROC", f"{metrics.get('fraud_detection',{}).get('auc_roc',0):.4f}")
        m2.metric("Risk F1", f"{metrics.get('risk_triage',{}).get('weighted_f1',0):.4f}")
        m3.metric("Churn C-Index", f"{metrics.get('churn_prediction',{}).get('c_index_test',0):.4f}")

    # Charts
    if "claims" in data:
        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("💰 Claim Amount Distribution")
            fig = px.histogram(c, x="billed_amount", color="is_fraud", nbins=50,
                barmode="overlay", color_discrete_map={0: "#3b82f6", 1: "#ef4444"})
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.subheader("📋 Claims by Status")
            fig = px.pie(values=c["claim_status"].value_counts().values,
                names=c["claim_status"].value_counts().index,
                color_discrete_sequence=["#10b981", "#ef4444", "#f59e0b"])
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.subheader("🔍 Fraud by Specialty")
            fraud = c[c["is_fraud"]==1].groupby("provider_specialty").size().sort_values()
            fig = px.bar(x=fraud.values, y=fraud.index, orientation="h", color=fraud.values,
                color_continuous_scale="Reds")
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True)

        with col4:
            st.subheader("🚪 Satisfaction vs Churn")
            if "members" in data:
                fig = px.histogram(data["members"], x="satisfaction_score", color="churned",
                    nbins=20, barmode="overlay", color_discrete_map={0: "#3b82f6", 1: "#ef4444"})
                fig.update_layout(template="plotly_dark", height=400)
                st.plotly_chart(fig, use_container_width=True)

    # Hazard ratios
    if metrics and "churn_prediction" in metrics:
        sig = metrics["churn_prediction"].get("significant_features", [])
        if sig:
            st.markdown("---")
            st.subheader("⚠️ Churn Risk Factors (Hazard Ratios)")
            df = pd.DataFrame(sig)
            fig = px.bar(df, x="hazard_ratio", y="feature", orientation="h",
                color="hazard_ratio", color_continuous_scale="RdYlGn_r")
            fig.add_vline(x=1.0, line_dash="dash", line_color="white")
            fig.update_layout(template="plotly_dark", height=400)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.caption("v1.0.0 | XGBoost + LightGBM + Cox PH + Claude RAG")


if __name__ == "__main__":
    main()
