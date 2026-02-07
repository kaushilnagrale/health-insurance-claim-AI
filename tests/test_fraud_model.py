"""Tests for Fraud Detection Model."""
import pytest
import numpy as np
from src.pipeline.synthetic_data import SyntheticDataGenerator
from src.pipeline.feature_engineering import FeatureEngineer
from src.models.fraud_detection import FraudDetectionModel


@pytest.fixture
def fraud_data():
    gen = SyntheticDataGenerator(seed=42)
    ds = gen.generate_all(100, 20, 500, 100, "/tmp/test_data")
    return FeatureEngineer().compute_fraud_features(ds["claims"])


class TestFraudModel:
    def test_train(self, fraud_data):
        m = FraudDetectionModel("/tmp/test_models")
        metrics = m.train(fraud_data)
        assert 0 <= metrics["auc_roc"] <= 1

    def test_predict(self, fraud_data):
        m = FraudDetectionModel("/tmp/test_models")
        m.train(fraud_data)
        preds = m.predict(fraud_data.head(10))
        assert len(preds) == 10
        assert all(0 <= s <= 1 for s in preds["fraud_score"])

    def test_explain(self, fraud_data):
        m = FraudDetectionModel("/tmp/test_models")
        m.train(fraud_data)
        expl = m.explain(fraud_data.head(3), top_k=3)
        assert len(expl) == 3
        assert len(expl[0]["top_features"]) == 3

    def test_save_load(self, fraud_data):
        m = FraudDetectionModel("/tmp/test_models")
        m.train(fraud_data); m.save()
        m2 = FraudDetectionModel("/tmp/test_models"); m2.load()
        p1 = m.predict(fraud_data.head(5))["fraud_score"].values
        p2 = m2.predict(fraud_data.head(5))["fraud_score"].values
        np.testing.assert_array_almost_equal(p1, p2, decimal=4)
