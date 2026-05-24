"""
API Integration Tests.

Tests the HTTP endpoints using FastAPI's TestClient.
These tests verify the API contract — request/response shapes.

Run with:
    cd backend
    pytest tests/ -v
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


# ─────────────────────────────────────────────
# Health Check Tests
# ─────────────────────────────────────────────

class TestHealthEndpoints:

    def test_basic_health_returns_200(self):
        """The /health endpoint must always return 200."""
        response = client.get("/health/")
        assert response.status_code == 200

    def test_basic_health_response_shape(self):
        """Health response must include required fields."""
        response = client.get("/health/")
        data = response.json()
        assert "status" in data
        assert "version" in data
        assert "ml_models_loaded" in data
        assert "llm_providers_available" in data

    def test_root_endpoint(self):
        """Root / endpoint should return API info."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "docs" in data


# ─────────────────────────────────────────────
# ML Prediction Tests
# ─────────────────────────────────────────────

SAMPLE_MACHINE_DATA = {
    "machine_id": "TEST-001",
    "machine_type": "M",
    "air_temperature": 298.5,
    "process_temperature": 309.0,
    "rotational_speed": 1500,
    "torque": 42.5,
    "tool_wear": 120,
}

SAMPLE_HIGH_RISK_DATA = {
    "machine_id": "TEST-002",
    "machine_type": "L",
    "air_temperature": 302.0,
    "process_temperature": 309.0,    # Low delta = cooling issue
    "rotational_speed": 1300,
    "torque": 68.0,                  # High torque
    "tool_wear": 240,                # High wear
}


class TestPredictionEndpoints:

    def test_failure_prediction_normal_machine(self):
        """Normal machine data should return a structured response."""
        response = client.post("/predict/failure", json=SAMPLE_MACHINE_DATA)
        # 200 if models loaded, 503 if not trained yet
        assert response.status_code in {200, 503}

        if response.status_code == 200:
            data = response.json()
            assert "failure_probability" in data
            assert "failure_predicted" in data
            assert "risk_level" in data
            assert 0.0 <= data["failure_probability"] <= 1.0
            assert data["risk_level"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}

    def test_failure_prediction_validates_input(self):
        """Invalid input should return 422 Unprocessable Entity."""
        bad_data = {
            "machine_id": "TEST-001",
            "air_temperature": 999.0,  # Way above max (400 K)
            "process_temperature": 309.0,
            "rotational_speed": 1500,
            "torque": 42.5,
            "tool_wear": 120,
        }
        response = client.post("/predict/failure", json=bad_data)
        assert response.status_code == 422

    def test_failure_prediction_requires_machine_id(self):
        """machine_id is required."""
        data = {k: v for k, v in SAMPLE_MACHINE_DATA.items() if k != "machine_id"}
        response = client.post("/predict/failure", json=data)
        assert response.status_code == 422

    def test_anomaly_detection_endpoint(self):
        """Anomaly detection endpoint should respond correctly."""
        response = client.post("/predict/anomaly", json=SAMPLE_MACHINE_DATA)
        assert response.status_code in {200, 503}

        if response.status_code == 200:
            data = response.json()
            assert "is_anomaly" in data
            assert "anomaly_score" in data
            assert "anomaly_severity" in data
            assert data["anomaly_severity"] in {"NORMAL", "MILD", "MODERATE", "SEVERE", "UNKNOWN"}

    def test_failure_type_endpoint(self):
        """Failure type classification endpoint should respond correctly."""
        response = client.post("/predict/failure-type", json=SAMPLE_MACHINE_DATA)
        assert response.status_code in {200, 503}

        if response.status_code == 200:
            data = response.json()
            assert "predicted_failure_type" in data
            assert "confidence" in data
            valid_types = {"TWF", "HDF", "PWF", "OSF", "RNF", "NONE", "UNKNOWN"}
            assert data["predicted_failure_type"] in valid_types

    def test_full_prediction_endpoint(self):
        """Full prediction should run all three models."""
        response = client.post("/predict/full", json=SAMPLE_MACHINE_DATA)
        assert response.status_code in {200, 503}

        if response.status_code == 200:
            data = response.json()
            assert "failure_prediction" in data
            assert "failure_type_prediction" in data
            assert "anomaly_detection" in data

    def test_machine_type_validation(self):
        """Machine type must be L, M, or H."""
        bad_data = {**SAMPLE_MACHINE_DATA, "machine_type": "X"}
        response = client.post("/predict/failure", json=bad_data)
        assert response.status_code == 422


# ─────────────────────────────────────────────
# Alerts Tests
# ─────────────────────────────────────────────

class TestAlertsEndpoints:

    def test_list_alerts_returns_200(self):
        """Alerts list should return 200 even if empty."""
        response = client.get("/alerts")
        assert response.status_code == 200

    def test_list_alerts_response_shape(self):
        """Alerts response must have pagination fields."""
        response = client.get("/alerts")
        data = response.json()
        assert "alerts" in data
        assert "total" in data
        assert "page" in data
        assert "page_size" in data

    def test_list_alerts_with_filter(self):
        """Filtering by severity should not error."""
        response = client.get("/alerts?severity=HIGH")
        assert response.status_code == 200

    def test_resolve_nonexistent_alert(self):
        """Resolving a non-existent alert ID should return 404."""
        fake_id = "00000000-0000-0000-0000-000000000000"
        response = client.patch(f"/alerts/{fake_id}/resolve?acknowledged_by=test_user")
        assert response.status_code == 404


# ─────────────────────────────────────────────
# Knowledge / RAG Tests
# ─────────────────────────────────────────────

class TestKnowledgeEndpoints:

    def test_knowledge_stats_returns_200(self):
        """Knowledge stats should always return 200."""
        response = client.get("/knowledge/stats")
        assert response.status_code == 200

    def test_rag_search_requires_query(self):
        """Search without query should return 422."""
        response = client.post("/knowledge/search", json={})
        assert response.status_code == 422

    def test_rag_search_returns_structure(self):
        """RAG search should return consistent structure."""
        response = client.post("/knowledge/search", json={
            "query": "tool wear failure prevention",
            "top_k": 3,
        })
        # 200 if Qdrant running, some error if not
        if response.status_code == 200:
            data = response.json()
            assert "query" in data
            assert "results" in data
            assert "total_found" in data
            assert isinstance(data["results"], list)

    def test_rag_search_top_k_validation(self):
        """top_k must be between 1 and 20."""
        response = client.post("/knowledge/search", json={
            "query": "test query",
            "top_k": 100,  # Exceeds max of 20
        })
        assert response.status_code == 422


# ─────────────────────────────────────────────
# Workflow Tests
# ─────────────────────────────────────────────

class TestWorkflowEndpoints:

    def test_workflow_run_validates_input(self):
        """Workflow with missing machine data should fail validation."""
        response = client.post("/workflow/run", json={
            "machine_data": {},  # Missing required fields
        })
        assert response.status_code == 422

    def test_workflow_nonexistent_id(self):
        """Getting a workflow that doesn't exist should return 404."""
        fake_id = "00000000-0000-0000-0000-000000000000"
        response = client.get(f"/workflow/{fake_id}")
        assert response.status_code == 404
