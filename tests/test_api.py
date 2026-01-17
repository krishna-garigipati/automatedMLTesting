import pytest
from unittest.mock import patch, MagicMock
from fastapi.testclient import TestClient
from api.main import app
import os
import tempfile

# Mock models
mock_model = MagicMock()
mock_model.predict_proba.return_value = [[0.3, 0.7]]  # Mock predict_proba


@pytest.fixture
def client():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = os.path.join(tmpdir, "test.db")
        # Patch the database URL
        with patch("api.main.DATABASE_URL", f"sqlite:///{db_file}"):
            # Recreate engine and tables
            from api.main import Base, engine

            Base.metadata.create_all(bind=engine)
            yield TestClient(app)


@patch("api.main.models", {"A": mock_model, "B": mock_model})
def test_predict_endpoint(client):
    response = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})
    assert response.status_code == 200
    data = response.json()
    assert "request_id" in data
    assert "model_variant" in data
    assert data["model_variant"] in ["A", "B"]
    assert "prediction" in data
    assert isinstance(data["prediction"], float)
    assert "latency_ms" in data


@patch("api.main.models", {"A": mock_model, "B": mock_model})
def test_traffic_splitting_distribution(client):
    num_requests = 100
    variant_counts = {"A": 0, "B": 0}

    for _ in range(num_requests):
        response = client.post("/predict", json={"features": [1.0, 2.0, 3.0]})
        assert response.status_code == 200
        variant_counts[response.json()["model_variant"]] += 1

    # Check if distribution is roughly 50/50 (allow for deviation)
    total = variant_counts["A"] + variant_counts["B"]
    assert total == num_requests
    assert (
        abs(variant_counts["A"] - variant_counts["B"]) < num_requests * 0.3
    )  # Allow 30% deviation for small sample
