"""
FastAPI Application — serves ML predictions, RAG chatbot, and analytics.
Loads all models at startup, provides REST + WebSocket endpoints.
"""

from contextlib import asynccontextmanager
from datetime import datetime
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.schemas import HealthCheck
from src.utils.logger import setup_logging, get_logger

logger = get_logger(__name__)
models = {}  # Global model registry


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("Starting API server")

    # Load ML models
    for name, loader in [
        ("fraud", lambda: _load_model("fraud")),
        ("risk", lambda: _load_model("risk")),
        ("churn", lambda: _load_model("churn")),
        ("chatbot", lambda: _load_chatbot()),
    ]:
        try:
            models[name] = loader()
            logger.info(f"{name} loaded")
        except Exception as e:
            logger.warning(f"{name} not loaded: {e}")
            models[name] = None

    yield
    models.clear()


def _load_model(name):
    if name == "fraud":
        from src.models.fraud_detection import FraudDetectionModel
        m = FraudDetectionModel(); m.load(); return m
    elif name == "risk":
        from src.models.risk_triage import RiskTriageModel
        m = RiskTriageModel(); m.load(); return m
    elif name == "churn":
        from src.models.churn_prediction import ChurnPredictionModel
        m = ChurnPredictionModel(); m.load(); return m


def _load_chatbot():
    from src.llm_engine.rag_chatbot import RAGChatbot
    c = RAGChatbot(); c.load_vectorstore(); return c


app = FastAPI(title="Health Insurance Claims AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# Import and register routes
from src.api.routes.claims import router as claims_r
from src.api.routes.predictions import router as pred_r
from src.api.routes.chat import router as chat_r
from src.api.routes.analytics import router as analytics_r

app.include_router(claims_r, prefix="/api/v1/claims", tags=["Claims"])
app.include_router(pred_r, prefix="/api/v1/predictions", tags=["Predictions"])
app.include_router(chat_r, prefix="/api/v1/chat", tags=["Chat"])
app.include_router(analytics_r, prefix="/api/v1/analytics", tags=["Analytics"])


@app.get("/")
async def root():
    return {"name": "Health Insurance Claims AI", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthCheck)
async def health():
    return HealthCheck(models_loaded={k: v is not None for k, v in models.items()})


def get_models():
    return models
