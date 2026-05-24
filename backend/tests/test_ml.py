"""
ML Inference Unit Tests.

Tests the feature engineering and prediction functions
without requiring trained models to be present.

Run with:
    cd backend
    pytest tests/test_ml.py -v
"""

import numpy as np
import pandas as pd
import pytest

from app.ml.inference import (
    build_feature_vector,
    ENGINEERED_FEATURES,
    _get_risk_level,
    _get_anomaly_severity,
)


class TestFeatureEngineering:
    """Test that feature vector construction is correct."""

    def test_feature_vector_shape(self):
        """Feature vector must have exactly the right number of features."""
        X = build_feature_vector(
            air_temperature=298.5,
            process_temperature=309.0,
            rotational_speed=1500,
            torque=42.5,
            tool_wear=120,
            machine_type="M",
        )
        assert X.shape == (1, len(ENGINEERED_FEATURES))

    def test_feature_vector_columns(self):
        """Feature vector must have exactly the right column names."""
        X = build_feature_vector(298.5, 309.0, 1500, 42.5, 120, "M")
        assert list(X.columns) == ENGINEERED_FEATURES

    def test_engineered_features_computed_correctly(self):
        """Derived features must be computed with the right formula."""
        X = build_feature_vector(
            air_temperature=298.0,
            process_temperature=310.0,
            rotational_speed=1500,
            torque=40.0,
            tool_wear=100,
            machine_type="M",
        )
        # temp_diff = process - air = 310 - 298 = 12
        assert X["temp_diff"].iloc[0] == pytest.approx(12.0)
        # power = torque * speed = 40 * 1500 = 60000
        assert X["power"].iloc[0] == pytest.approx(60000.0)
        # tool_wear_torque = 100 * 40 = 4000
        assert X["tool_wear_torque"].iloc[0] == pytest.approx(4000.0)

    def test_machine_type_encoding(self):
        """Machine types L, M, H must be encoded as 0, 1, 2."""
        X_L = build_feature_vector(298.5, 309.0, 1500, 42.5, 120, "L")
        X_M = build_feature_vector(298.5, 309.0, 1500, 42.5, 120, "M")
        X_H = build_feature_vector(298.5, 309.0, 1500, 42.5, 120, "H")

        assert X_L["machine_type_encoded"].iloc[0] == 0
        assert X_M["machine_type_encoded"].iloc[0] == 1
        assert X_H["machine_type_encoded"].iloc[0] == 2

    def test_unknown_machine_type_defaults_to_M(self):
        """Unknown machine type should default to M encoding (1)."""
        X = build_feature_vector(298.5, 309.0, 1500, 42.5, 120, "X")
        assert X["machine_type_encoded"].iloc[0] == 1

    def test_no_nan_values(self):
        """Feature vector must not contain NaN values."""
        X = build_feature_vector(298.5, 309.0, 1500, 42.5, 120, "M")
        assert not X.isnull().any().any()


class TestRiskLevelMapping:
    """Test probability → risk level mapping logic."""

    def test_low_risk(self):
        assert _get_risk_level(0.10) == "LOW"
        assert _get_risk_level(0.0) == "LOW"
        assert _get_risk_level(0.24) == "LOW"

    def test_medium_risk(self):
        assert _get_risk_level(0.25) == "MEDIUM"
        assert _get_risk_level(0.49) == "MEDIUM"

    def test_high_risk(self):
        assert _get_risk_level(0.50) == "HIGH"
        assert _get_risk_level(0.74) == "HIGH"

    def test_critical_risk(self):
        assert _get_risk_level(0.75) == "CRITICAL"
        assert _get_risk_level(1.0) == "CRITICAL"


class TestAnomalySeverityMapping:
    """Test anomaly score → severity label mapping logic."""

    def test_normal(self):
        assert _get_anomaly_severity(-0.05) == "NORMAL"
        assert _get_anomaly_severity(0.0) == "NORMAL"

    def test_mild(self):
        assert _get_anomaly_severity(-0.15) == "MILD"

    def test_moderate(self):
        assert _get_anomaly_severity(-0.35) == "MODERATE"

    def test_severe(self):
        assert _get_anomaly_severity(-0.6) == "SEVERE"
        assert _get_anomaly_severity(-1.0) == "SEVERE"


class TestInferenceWithoutModels:
    """
    Test that inference functions fail gracefully when models are not loaded.
    These tests must pass even before training is done.
    """

    def test_predict_failure_without_model(self):
        """predict_failure must return a safe fallback if model not loaded."""
        from app.ml.inference import predict_failure, registry

        # Temporarily unload the model
        original = registry.failure_predictor
        registry.failure_predictor = None

        result = predict_failure(298.5, 309.0, 1500, 42.5, 120, "M")

        assert "failure_probability" in result
        assert "failure_predicted" in result
        assert "risk_level" in result
        assert result["risk_level"] == "UNKNOWN"

        # Restore
        registry.failure_predictor = original

    def test_detect_anomaly_without_model(self):
        """detect_anomaly must return a safe fallback if model not loaded."""
        from app.ml.inference import detect_anomaly, registry

        original_detector = registry.anomaly_detector
        original_scaler = registry.scaler
        registry.anomaly_detector = None
        registry.scaler = None

        result = detect_anomaly(298.5, 309.0, 1500, 42.5, 120, "M")

        assert "is_anomaly" in result
        assert "anomaly_score" in result
        assert result["is_anomaly"] is False  # Safe default

        registry.anomaly_detector = original_detector
        registry.scaler = original_scaler
