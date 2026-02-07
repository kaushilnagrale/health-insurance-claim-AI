"""Tests for Churn Model and API."""
import pytest
from src.pipeline.synthetic_data import SyntheticDataGenerator
from src.pipeline.feature_engineering import FeatureEngineer
from src.models.churn_prediction import ChurnPredictionModel


@pytest.fixture
def churn_data():
    gen = SyntheticDataGenerator(seed=42)
    ds = gen.generate_all(100, 20, 500, 100, "/tmp/test_churn")
    return FeatureEngineer().compute_churn_features(ds["members"], ds["claims"], ds["interactions"])


class TestChurnModel:
    def test_train(self, churn_data):
        m = ChurnPredictionModel("/tmp/test_churn_m")
        metrics = m.train(churn_data)
        assert 0.5 <= metrics["c_index_train"] <= 1.0

    def test_predict(self, churn_data):
        m = ChurnPredictionModel("/tmp/test_churn_m")
        m.train(churn_data)
        preds = m.predict(churn_data.head(10))
        assert len(preds) == 10
        assert all(0 <= s <= 1 for s in preds["churn_risk_score"])


class TestAPI:
    def test_health(self):
        from fastapi.testclient import TestClient
        from src.api.main import app
        client = TestClient(app)
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "healthy"

    def test_dashboard(self):
        from fastapi.testclient import TestClient
        from src.api.main import app
        client = TestClient(app)
        r = client.get("/api/v1/analytics/dashboard")
        assert r.status_code == 200
        assert "total_claims" in r.json()
