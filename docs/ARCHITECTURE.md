# Architecture Documentation

## System Overview

This system processes health insurance claims through a 7-layer architecture:

**Layer 1 — Data Sources**: Claims (ICD/CPT codes), member profiles, policy documents, provider networks. Ingested via Kafka (streaming) and Airflow (batch).

**Layer 2 — Data Pipeline**: Spark-based ETL computes features. Online features served from Redis, offline from S3/Parquet. Data quality validated before training.

**Layer 3 — ML/AI Models**: Three ML models (fraud XGBoost, risk LightGBM, churn Cox PH) plus six LLM components (RAG chatbot, summarizer, denial letters, SHAP narrator, next-best-action, guardrails).

**Layer 4 — API**: FastAPI serves model predictions via REST and WebSocket. LangChain orchestrates the RAG pipeline (embed → vector search → context → LLM).

**Layer 5 — CRM & UI**: Salesforce Service Cloud for case management. Streamlit dashboard for analytics. React chat interface for agent/member chatbot.

**Layer 6 — MLOps**: Docker containers, MLflow experiment tracking, Terraform IaC, GitHub Actions CI/CD.

**Layer 7 — Monitoring**: Evidently AI for drift detection, Fairlearn for bias auditing, Prometheus/Grafana for system health, custom guardrails for LLM output quality.

## Data Flow

1. Claim submitted → Kafka ingests → S3 data lake
2. Spark computes features → Redis (online) + S3 (offline)
3. Fraud model scores claim → Risk model assigns priority
4. LLM summarizes claim → generates SHAP narrative
5. FastAPI creates Salesforce case with all AI enrichments
6. Agent/member interacts via RAG chatbot
7. Feedback loop: agent actions retrain models

## Design Decisions

| Decision | Rationale |
|----------|-----------|
| XGBoost for fraud (not LLM) | Structured data, needs <10ms latency, deterministic |
| Cox PH for churn (not classification) | Captures WHEN not just IF — critical for retention timing |
| ChromaDB (not Pinecone) | Local-first, no API key needed for development |
| FastAPI (not Flask) | Async, auto-docs, Pydantic validation, WebSocket support |
| SHAP + LLM | ML explains features, LLM translates to plain English |
