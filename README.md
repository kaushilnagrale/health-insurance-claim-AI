# 🏥 AI-Powered Health Insurance Claims Processing System

> **Intelligent Claims Adjudication + Fraud Detection + RAG Chatbot + Churn Prediction**
>
> A production-grade, end-to-end ML platform that automates health insurance claims processing using XGBoost, GNNs, Survival Analysis, and LLM-powered RAG — integrated with Salesforce Service Cloud for CRM ticketing.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-green?logo=fastapi)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-red?logo=pytorch)
![Docker](https://img.shields.io/badge/Docker-Ready-blue?logo=docker)
![MLflow](https://img.shields.io/badge/MLflow-Tracked-teal?logo=mlflow)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 📋 Table of Contents

- [Problem Statement](#problem-statement)
- [Solution Architecture](#solution-architecture)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Setup & Installation](#setup--installation)
- [Running the Pipeline](#running-the-pipeline)
- [Module Documentation](#module-documentation)
- [API Reference](#api-reference)
- [ML Models](#ml-models)
- [LLM Integration](#llm-integration)
- [Testing](#testing)
- [Deployment](#deployment)
- [Results & Metrics](#results--metrics)

---

## Problem Statement

US health insurers process **millions of claims daily** with these challenges:

| Problem | Impact |
|---------|--------|
| Manual claim review | $5–15 per claim in labor costs |
| Undetected fraud | $300B+ annual industry losses |
| Slow customer service | 15–20 min per call, low satisfaction |
| Reactive churn detection | New member acquisition costs 5–7× retention |
| Poor ticket prioritization | Urgent cases buried in queue |

**This system solves all five** by combining traditional ML (fast, deterministic scoring) with LLMs (natural language understanding and generation) in a unified CRM workflow.

---

## Solution Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        DATA SOURCES (Layer 1)                       │
│  Claims (ICD/CPT) │ Member Profiles │ Policy Docs │ Provider Network│
└───────────────────────────┬─────────────────────────────────────────┘
                            │ Kafka / Batch ETL
┌───────────────────────────▼─────────────────────────────────────────┐
│                    DATA PIPELINE (Layer 2)                           │
│  Synthetic Data Gen → Feature Engineering → Feature Store (Redis)   │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────────┐
│                    ML / AI MODELS (Layer 3)                          │
│                                                                     │
│  ┌─────────────┐ ┌────────────┐ ┌─────────────┐ ┌───────────────┐  │
│  │ FRAUD DET.  │ │ RISK TRIAGE│ │ CHURN PRED. │ │ RAG CHATBOT   │  │
│  │ XGBoost+GNN │ │ LightGBM   │ │ Cox PH /    │ │ Claude + Chroma│  │
│  │ SHAP        │ │ Multi-class│ │ DeepSurv    │ │ LangChain     │  │
│  │    [ML]     │ │    [ML]    │ │    [ML]     │ │    [LLM]      │  │
│  └─────────────┘ └────────────┘ └─────────────┘ └───────────────┘  │
│                                                                     │
│  ┌──────────────────┐ ┌───────────────────┐ ┌───────────────────┐  │
│  │ CLAIM SUMMARIZER │ │ DENIAL LETTER GEN │ │ NEXT-BEST-ACTION  │  │
│  │     [LLM]        │ │      [LLM]        │ │   [ML + LLM]     │  │
│  └──────────────────┘ └───────────────────┘ └───────────────────┘  │
└───────────────────────────┬─────────────────────────────────────────┘
                            │ FastAPI + WebSocket
┌───────────────────────────▼─────────────────────────────────────────┐
│                    API & CRM LAYER (Layer 4–5)                      │
│  REST API │ Salesforce Integration │ Streamlit Dashboard            │
└───────────────────────────┬─────────────────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────────────────┐
│                    MLOPS & MONITORING (Layer 6–7)                    │
│  Docker │ MLflow │ Evidently AI │ Fairlearn │ GitHub Actions │ AWS  │
└─────────────────────────────────────────────────────────────────────┘
```

### Where LLMs Are Used (6 Places)

| # | Component | What LLM Does | Tech |
|---|-----------|---------------|------|
| 1 | **RAG Chatbot (Agent)** | Answers policy Q&A with cited sources | Claude + LangChain + ChromaDB |
| 2 | **RAG Chatbot (Member)** | Explains denials in plain English | Claude + LangChain + ChromaDB |
| 3 | **Claim Summarization** | 20+ fields → 3-sentence summary | Claude API |
| 4 | **Denial Letter Gen** | Compliant, empathetic letters | Claude API |
| 5 | **SHAP → English** | ML explanations → readable narrative | SHAP + Claude API |
| 6 | **Next-Best-Action** | Personalized retention suggestions | Churn Model + Claude API |

### Where Traditional ML Is Used (3 Models)

| Model | Algorithm | Why Not LLM? |
|-------|-----------|--------------|
| Fraud Detection | XGBoost + SHAP | Structured tabular data, needs <10ms latency, deterministic |
| Risk Triage | LightGBM | Numeric priority scoring, sub-ms inference needed |
| Churn Prediction | Cox PH (Survival Analysis) | Time-to-event modeling, statistical framework required |

---

## Project Structure

```
health-insurance-claims-ai/
├── README.md
├── pyproject.toml
├── Dockerfile
├── docker-compose.yml
├── Makefile
├── .env.example
├── .gitignore
│
├── configs/
│   ├── model_config.yaml          # ML hyperparameters
│   └── app_config.yaml            # App + LLM settings
│
├── src/
│   ├── pipeline/                  # Data Engineering
│   │   ├── synthetic_data.py      # Generates realistic claims data
│   │   ├── feature_engineering.py # Computes ML features
│   │   └── data_quality.py        # Validation checks
│   │
│   ├── models/                    # ML Models
│   │   ├── fraud_detection.py     # XGBoost fraud scorer
│   │   ├── risk_triage.py         # LightGBM priority model
│   │   ├── churn_prediction.py    # Cox PH survival analysis
│   │   ├── fairness.py            # Bias auditing
│   │   └── train_pipeline.py      # Orchestrates all training
│   │
│   ├── llm_engine/                # LLM Components
│   │   ├── rag_chatbot.py         # RAG pipeline (LangChain+ChromaDB)
│   │   ├── claim_summarizer.py    # LLM summarization
│   │   ├── denial_letter.py       # Denial letter generation
│   │   ├── explainability_narrator.py  # SHAP → plain English
│   │   └── next_best_action.py    # Retention recommendations
│   │
│   ├── api/                       # FastAPI Server
│   │   ├── main.py                # App entry point + lifespan
│   │   ├── schemas.py             # Pydantic models
│   │   └── routes/
│   │       ├── claims.py          # /claims/process endpoint
│   │       ├── predictions.py     # /churn, /explain endpoints
│   │       ├── chat.py            # /chat REST + WebSocket
│   │       └── analytics.py       # /dashboard data
│   │
│   ├── salesforce/
│   │   └── client.py              # Salesforce case management
│   │
│   ├── dashboard/
│   │   └── app.py                 # Streamlit analytics dashboard
│   │
│   └── utils/
│       ├── config.py              # Settings loader
│       └── logger.py              # Structured logging
│
├── scripts/
│   ├── generate_data.py           # CLI: generate synthetic data
│   ├── train_models.py            # CLI: train all models
│   └── setup_vector_db.py         # CLI: ingest docs into ChromaDB
│
├── tests/
│   ├── test_fraud_model.py
│   ├── test_churn_model.py
│   ├── test_rag_chatbot.py
│   └── test_api.py
│
├── docs/
│   ├── ARCHITECTURE.md
│   ├── MODEL_CARDS.md
│   └── API_REFERENCE.md
│
└── .github/workflows/ci.yml
```

---

## Tech Stack

| Category | Tools |
|----------|-------|
| **ML** | XGBoost, LightGBM, lifelines (Cox PH), scikit-learn, SHAP |
| **LLM/RAG** | Anthropic Claude API, LangChain, ChromaDB, HuggingFace Embeddings |
| **API** | FastAPI, WebSocket, Pydantic v2 |
| **Data** | Pandas, NumPy, PyArrow |
| **CRM** | Salesforce Service Cloud (simple-salesforce) |
| **Dashboard** | Streamlit, Plotly |
| **MLOps** | MLflow, Docker, GitHub Actions |
| **Monitoring** | Evidently AI, Fairlearn, Prometheus |
| **Cloud** | AWS SageMaker, S3, ECS (deployment-ready) |

---

## Setup & Installation

```bash
# 1. Clone
git clone https://github.com/yourusername/health-insurance-claims-ai.git
cd health-insurance-claims-ai

# 2. Environment
python -m venv venv && source venv/bin/activate

# 3. Install
pip install -e ".[dev]"

# 4. Configure
cp .env.example .env
# Edit .env → add ANTHROPIC_API_KEY

# 5. Generate data → Train models → Setup RAG → Launch API
make full-pipeline
```

---

## Running the Pipeline

```bash
# Individual steps:
make data          # Generate 10K synthetic claims
make train         # Train fraud + risk + churn models
make vector-db     # Ingest policy docs into ChromaDB
make api           # Start FastAPI on :8000
make dashboard     # Start Streamlit on :8501

# Or Docker:
docker-compose up --build
```

---

## Results & Metrics

| Model | Metric | Score |
|-------|--------|-------|
| Fraud Detection | AUC-ROC | ~0.94 |
| Fraud Detection | Avg Precision | ~0.72 |
| Risk Triage | Weighted F1 | ~0.87 |
| Churn Prediction | Concordance Index | ~0.78 |
| RAG Chatbot | Retrieval Accuracy | Top-5 relevance |

---

## License

MIT License
