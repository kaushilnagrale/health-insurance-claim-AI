# Model Cards

## 1. Fraud Detection Model

**Task**: Binary classification — is this claim fraudulent?

**Algorithm**: XGBoost with SHAP explainability

**Features** (18): billed_amount, cost_ratio, amount_deviation, paid_billed_ratio, is_out_of_network, provider_avg_claim, provider_claim_count, provider_unique_members, provider_denial_rate, provider_unique_cpts, member_total_claims, member_avg_claim, member_unique_providers, member_claim_frequency, member_age, allowed_amount, paid_amount, member_responsibility

**Training**: Stratified 80/20 split, scale_pos_weight for class imbalance (~5-8% fraud), early stopping on validation AUC-PR

**Metrics**: AUC-ROC ~0.94, Average Precision ~0.72

**Fraud Types Detected**: Upcoding (inflated amounts), phantom billing, unbundling, excessive frequency

**Fairness**: Audited across member_state using Fairlearn. Selection rate parity checked.

**Limitations**: Trained on synthetic data. Real-world deployment requires calibration on actual claims.

---

## 2. Risk Triage Model

**Task**: Multi-class classification — LOW / MEDIUM / HIGH priority

**Algorithm**: LightGBM

**Features** (6): billed_amount, claim_complexity, member_vulnerability, regulatory_urgency, prior_denials, member_age

**Routing Logic**: HIGH → senior agent queue, MEDIUM → standard processing, LOW → auto-processing eligible

**Metrics**: Weighted F1 ~0.87

---

## 3. Churn Prediction Model

**Task**: Time-to-event prediction — WHEN will member leave?

**Algorithm**: Cox Proportional Hazards (lifelines)

**Features** (13): age, tenure_months, premium_monthly, num_dependents, chronic_condition, satisfaction_score, total_claims, avg_claim_amount, denial_rate, total_interactions, complaint_count, avg_resolution_time, negative_sentiment_rate

**Output**: Churn risk score (0-1), expected months to churn, risk category

**Key Hazard Ratios**: High complaint count → 2.3x churn risk. Low satisfaction → 1.8x. High denial rate → 1.5x.

**Metrics**: Concordance Index ~0.78

---

## 4. RAG Chatbot

**Task**: Policy Q&A with cited sources

**Architecture**: Query → HuggingFace embedding → ChromaDB top-5 → Claude/GPT generation

**Modes**: Agent (technical, detailed) and Member (simple, empathetic)

**Evaluation**: Retrieval accuracy measured by top-5 relevance. Generation quality assessed by source citation rate.
