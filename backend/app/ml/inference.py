"""
ML Inference Pipeline - Memory Optimized.

Models are loaded LAZILY - only when first prediction request comes in.
This keeps startup RAM low and prevents OOM during ingest operations.
"""

import gc
import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from app.core.config import settings

logger = logging.getLogger(__name__)

ENGINEERED_FEATURES = [
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
    "machine_type_encoded",
    "temp_diff",
    "power",
    "tool_wear_torque",
]

FAILURE_TYPE_DESCRIPTIONS = {
    "TWF": "Tool Wear Failure - Tool has exceeded its service life",
    "HDF": "Heat Dissipation Failure - Insufficient cooling causing overheating",
    "PWF": "Power Failure - Power consumption outside acceptable range",
    "OSF": "Overstrain Failure - Mechanical overstrain on machine components",
    "RNF": "Random Failure - Sporadic failure without clear cause",
    "NONE": "No specific failure type predicted",
}


def _load_pickle(path: str):
    p = Path(path)
    if not p.exists():
        return None
    try:
        with open(p, "rb") as f:
            return pickle.load(f)
    except Exception as e:
        logger.error(f"Failed to load {path}: {e}")
        return None


class ModelRegistry:
    """
    Lazy-loading model registry.
    Models are loaded from disk only when first prediction is requested.
    Startup cost: ~0MB. First prediction cost: ~800MB (loaded once, kept).
    """

    _instance: Optional["ModelRegistry"] = None

    def __init__(self) -> None:
        # None = not loaded yet. Load happens on first use.
        self._failure_predictor = None
        self._failure_type_model = None
        self._anomaly_detector = None
        self._scaler = None
        self._label_encoder = None
        self._feature_metadata = None
        self._loaded = False

    @classmethod
    def get_instance(cls) -> "ModelRegistry":
        if cls._instance is None:
            cls._instance = ModelRegistry()
        return cls._instance

    def load_all(self) -> Dict[str, bool]:
        """
        Load all models from disk.
        Called once on first prediction request, not at startup.
        """
        if self._loaded:
            return self.status()

        logger.info("Loading ML models from disk...")

        self._failure_predictor = _load_pickle(settings.failure_predictor_path)
        self._failure_type_model = _load_pickle(settings.failure_type_model_path)
        self._anomaly_detector = _load_pickle(settings.anomaly_detector_path)
        self._scaler = _load_pickle(settings.scaler_path)
        self._label_encoder = _load_pickle(settings.label_encoder_path)
        self._feature_metadata = _load_pickle("models/feature_metadata.pkl")

        loaded_count = sum(1 for v in self.status().values() if v)
        logger.info(f"ML models loaded: {loaded_count}/5")
        self._loaded = True

        gc.collect()
        return self.status()

    def status(self) -> Dict[str, bool]:
        return {
            "failure_predictor": self._failure_predictor is not None,
            "failure_type_model": self._failure_type_model is not None,
            "anomaly_detector": self._anomaly_detector is not None,
            "scaler": self._scaler is not None,
            "label_encoder": self._label_encoder is not None,
        }

    def status_for_startup(self) -> Dict[str, bool]:
        """
        Check if model FILES exist on disk without loading them.
        Used at startup to report status without using memory.
        """
        return {
            "failure_predictor": Path(settings.failure_predictor_path).exists(),
            "failure_type_model": Path(settings.failure_type_model_path).exists(),
            "anomaly_detector": Path(settings.anomaly_detector_path).exists(),
            "scaler": Path(settings.scaler_path).exists(),
            "label_encoder": Path(settings.label_encoder_path).exists(),
        }

    @property
    def is_ready(self) -> bool:
        return Path(settings.failure_predictor_path).exists()

    # Properties that auto-load on first access
    @property
    def failure_predictor(self):
        if not self._loaded:
            self.load_all()
        return self._failure_predictor

    @property
    def failure_type_model(self):
        if not self._loaded:
            self.load_all()
        return self._failure_type_model

    @property
    def anomaly_detector(self):
        if not self._loaded:
            self.load_all()
        return self._anomaly_detector

    @property
    def scaler(self):
        if not self._loaded:
            self.load_all()
        return self._scaler

    @property
    def label_encoder(self):
        if not self._loaded:
            self.load_all()
        return self._label_encoder


registry = ModelRegistry.get_instance()


def build_feature_vector(
    air_temperature: float,
    process_temperature: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
    machine_type: str = "M",
) -> pd.DataFrame:
    type_encoded = {"L": 0, "M": 1, "H": 2}.get(machine_type.upper(), 1)
    features = {
        "air_temperature": air_temperature,
        "process_temperature": process_temperature,
        "rotational_speed": rotational_speed,
        "torque": torque,
        "tool_wear": tool_wear,
        "machine_type_encoded": type_encoded,
        "temp_diff": process_temperature - air_temperature,
        "power": torque * rotational_speed,
        "tool_wear_torque": tool_wear * torque,
    }
    return pd.DataFrame([features])[ENGINEERED_FEATURES]


def _get_risk_level(probability: float) -> str:
    if probability >= 0.75:
        return "CRITICAL"
    elif probability >= 0.50:
        return "HIGH"
    elif probability >= 0.25:
        return "MEDIUM"
    return "LOW"


def _get_anomaly_severity(score: float) -> str:
    if score < -0.5:
        return "SEVERE"
    elif score < -0.3:
        return "MODERATE"
    elif score < -0.1:
        return "MILD"
    return "NORMAL"


def predict_failure(
    air_temperature: float,
    process_temperature: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
    machine_type: str = "M",
) -> Dict:
    if registry.failure_predictor is None:
        return {
            "failure_probability": 0.0,
            "failure_predicted": False,
            "risk_level": "UNKNOWN",
            "confidence": 0.0,
            "features_used": ENGINEERED_FEATURES,
            "predictor_version": "NOT_LOADED",
            "error": "Model not loaded. Run training script first.",
        }
    X = build_feature_vector(
        air_temperature, process_temperature,
        rotational_speed, torque, tool_wear, machine_type
    )
    prob = float(registry.failure_predictor.predict_proba(X)[0, 1])
    predicted = prob >= 0.5
    return {
        "failure_probability": round(prob, 4),
        "failure_predicted": bool(predicted),
        "risk_level": _get_risk_level(prob),
        "confidence": round(max(prob, 1 - prob), 4),
        "features_used": ENGINEERED_FEATURES,
        "predictor_version": "1.0.0",
    }


def predict_failure_type(
    air_temperature: float,
    process_temperature: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
    machine_type: str = "M",
) -> Dict:
    if registry.failure_type_model is None:
        return {
            "predicted_failure_type": "UNKNOWN",
            "confidence": 0.0,
            "all_probabilities": {},
            "failure_type_description": "Model not loaded.",
        }
    X = build_feature_vector(
        air_temperature, process_temperature,
        rotational_speed, torque, tool_wear, machine_type
    )
    classes = registry.failure_type_model.classes_
    probs = registry.failure_type_model.predict_proba(X)[0]
    pred_idx = int(np.argmax(probs))
    pred_type = classes[pred_idx]
    return {
        "predicted_failure_type": pred_type,
        "confidence": round(float(probs[pred_idx]), 4),
        "all_probabilities": {
            cls: round(float(p), 4) for cls, p in zip(classes, probs)
        },
        "failure_type_description": FAILURE_TYPE_DESCRIPTIONS.get(pred_type, ""),
    }


def detect_anomaly(
    air_temperature: float,
    process_temperature: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
    machine_type: str = "M",
) -> Dict:
    if registry.anomaly_detector is None or registry.scaler is None:
        return {
            "is_anomaly": False,
            "anomaly_score": 0.0,
            "anomaly_severity": "UNKNOWN",
            "contributing_features": [],
            "error": "Anomaly detector not loaded.",
        }
    X = build_feature_vector(
        air_temperature, process_temperature,
        rotational_speed, torque, tool_wear, machine_type
    )
    X_scaled = registry.scaler.transform(X)
    prediction = registry.anomaly_detector.predict(X_scaled)[0]
    score = float(registry.anomaly_detector.score_samples(X_scaled)[0])
    is_anomaly = prediction == -1
    deviations = np.abs(X_scaled[0])
    top_indices = np.argsort(deviations)[::-1][:3]
    contributing = [
        ENGINEERED_FEATURES[i] for i in top_indices if deviations[i] > 1.0
    ]
    return {
        "is_anomaly": bool(is_anomaly),
        "anomaly_score": round(score, 4),
        "anomaly_severity": _get_anomaly_severity(score),
        "contributing_features": contributing,
    }
