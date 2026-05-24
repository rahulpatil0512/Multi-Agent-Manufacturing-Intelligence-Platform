"""
ML Training Script: Machine Failure Prediction

This script trains:
1. XGBoost - Binary failure prediction (will it fail or not?)
2. LightGBM - Failure type classification (what kind of failure?)
3. Isolation Forest - Anomaly detection

Run this ONCE manually before starting the backend:
    cd backend
    python -m app.ml.train_models --data data/raw/ai4i2020.csv

The trained models are saved to the models/ folder.
The backend loads these saved models at startup (no retraining at runtime).
"""

import argparse
import logging
import os
import pickle
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

# ── Column names in the AI4I 2020 dataset ──────────────────────────────────────

FEATURE_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type",  # Machine type: L, M, H (will be encoded)
]

TARGET_FAILURE = "Machine failure"
FAILURE_TYPE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

# ── Feature engineering names (what we actually feed to models) ────────────────

ENGINEERED_FEATURES = [
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
    "machine_type_encoded",
    "temp_diff",          # process_temp - air_temp (important feature)
    "power",              # torque * rotational_speed (physics-based feature)
    "tool_wear_torque",   # tool_wear * torque (interaction feature)
]


def load_and_validate_data(data_path: str) -> pd.DataFrame:
    """Load the AI4I dataset and do basic validation."""
    logger.info(f"Loading dataset from: {data_path}")
    df = pd.read_csv(data_path)

    # The dataset has some naming variations — handle both
    column_aliases = {
        "Air temperature [K]": ["Air temperature [K]", "air temperature [K]"],
        "Process temperature [K]": ["Process temperature [K]", "process temperature [K]"],
        "Rotational speed [rpm]": ["Rotational speed [rpm]", "rotational speed [rpm]"],
        "Torque [Nm]": ["Torque [Nm]", "torque [Nm]"],
        "Tool wear [min]": ["Tool wear [min]", "tool wear [min]"],
        "Machine failure": ["Machine failure", "machine failure"],
    }
    for standard_name, aliases in column_aliases.items():
        for alias in aliases:
            if alias in df.columns and alias != standard_name:
                df.rename(columns={alias: standard_name}, inplace=True)

    required_cols = FEATURE_COLUMNS + [TARGET_FAILURE]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Dataset is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    logger.info(f"Dataset loaded: {len(df)} rows, {len(df.columns)} columns")
    logger.info(f"Failure rate: {df[TARGET_FAILURE].mean():.2%}")
    return df


def engineer_features(df: pd.DataFrame, label_encoder: LabelEncoder = None) -> Tuple[pd.DataFrame, LabelEncoder]:
    """
    Create engineered features from raw dataset columns.
    Returns the feature dataframe and the fitted label encoder.
    """
    features = pd.DataFrame()

    features["air_temperature"] = df["Air temperature [K]"]
    features["process_temperature"] = df["Process temperature [K]"]
    features["rotational_speed"] = df["Rotational speed [rpm]"]
    features["torque"] = df["Torque [Nm]"]
    features["tool_wear"] = df["Tool wear [min]"]

    # Encode machine type: L=0, M=1, H=2
    if label_encoder is None:
        label_encoder = LabelEncoder()
        features["machine_type_encoded"] = label_encoder.fit_transform(df["Type"])
    else:
        features["machine_type_encoded"] = label_encoder.transform(df["Type"])

    # Physics-based engineered features
    features["temp_diff"] = df["Process temperature [K]"] - df["Air temperature [K]"]
    features["power"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"]
    features["tool_wear_torque"] = df["Tool wear [min]"] * df["Torque [Nm]"]

    return features, label_encoder


def get_failure_type_label(row: pd.Series) -> str:
    """Convert the one-hot failure type columns to a single label string."""
    for col in FAILURE_TYPE_COLUMNS:
        if col in row and row[col] == 1:
            return col
    return "NONE"


def train_failure_predictor(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> XGBClassifier:
    """
    Train XGBoost binary classifier for machine failure prediction.
    Uses scale_pos_weight to handle class imbalance (failures are rare ~3%).
    """
    logger.info("Training XGBoost failure predictor...")

    # Calculate class weight for imbalanced data
    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    scale_pos_weight = negative_count / positive_count
    logger.info(f"Class imbalance ratio: {scale_pos_weight:.2f} (used as scale_pos_weight)")

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # Evaluation
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    f1 = f1_score(y_test, y_pred)

    logger.info(f"Failure Predictor Results:")
    logger.info(f"  ROC-AUC:  {auc:.4f}")
    logger.info(f"  F1 Score: {f1:.4f}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")

    # Feature importance
    importance = dict(zip(ENGINEERED_FEATURES, model.feature_importances_))
    sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    logger.info("Top feature importances:")
    for feat, imp in sorted_importance[:5]:
        logger.info(f"  {feat}: {imp:.4f}")

    return model


def train_failure_type_classifier(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> LGBMClassifier:
    """
    Train LightGBM multi-class classifier for failure type prediction.
    Only trained on samples that actually had a failure.
    """
    logger.info("Training LightGBM failure type classifier...")

    # Only use failure samples (type classifier is only meaningful for failed machines)
    train_failure_mask = y_train != "NONE"
    test_failure_mask = y_test != "NONE"

    X_train_f = X_train[train_failure_mask]
    y_train_f = y_train[train_failure_mask]
    X_test_f = X_test[test_failure_mask]
    y_test_f = y_test[test_failure_mask]

    if len(X_train_f) < 10:
        logger.warning("Not enough failure samples to train type classifier. Using all samples.")
        X_train_f, y_train_f = X_train, y_train
        X_test_f, y_test_f = X_test, y_test

    logger.info(f"Training on {len(X_train_f)} failure samples")

    model = LGBMClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbose=-1,  # Suppress LightGBM output
    )

    model.fit(X_train_f, y_train_f)

    y_pred = model.predict(X_test_f)
    f1 = f1_score(y_test_f, y_pred, average="weighted", zero_division=0)

    logger.info(f"Failure Type Classifier Results:")
    logger.info(f"  Weighted F1: {f1:.4f}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test_f, y_pred, zero_division=0)}")

    return model


def train_anomaly_detector(X_train: pd.DataFrame) -> Tuple[IsolationForest, StandardScaler]:
    """
    Train Isolation Forest for anomaly detection.
    Note: Isolation Forest is unsupervised — it does NOT use labels.
    It learns what 'normal' looks like and flags deviations.
    """
    logger.info("Training Isolation Forest anomaly detector...")

    # Scale features first (Isolation Forest works better with scaled data)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.03,  # Expected fraction of anomalies (~3% matches dataset)
        max_samples="auto",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_scaled)

    # Quick sanity check
    scores = model.score_samples(X_scaled)
    logger.info(f"Anomaly Detector fitted. Score range: [{scores.min():.3f}, {scores.max():.3f}]")

    return model, scaler


def save_model(model: object, path: str) -> None:
    """Save a model to disk using pickle."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    size_kb = os.path.getsize(path) / 1024
    logger.info(f"Saved: {path} ({size_kb:.1f} KB)")


def main(data_path: str, models_dir: str) -> None:
    """Main training pipeline."""

    logger.info("=" * 60)
    logger.info("Manufacturing AI - ML Training Pipeline")
    logger.info("=" * 60)

    # 1. Load data
    df = load_and_validate_data(data_path)

    # 2. Engineer features
    X, label_encoder = engineer_features(df)

    # 3. Prepare targets
    y_failure = df[TARGET_FAILURE]

    # For failure type: combine failure type columns into single label
    y_failure_type = df.apply(get_failure_type_label, axis=1)

    # 4. Train/test split (stratified to preserve failure ratio)
    X_train, X_test, y_fail_train, y_fail_test = train_test_split(
        X, y_failure, test_size=0.2, random_state=42, stratify=y_failure
    )
    _, _, y_type_train, y_type_test = train_test_split(
        X, y_failure_type, test_size=0.2, random_state=42, stratify=y_failure
    )

    logger.info(f"Train size: {len(X_train)} | Test size: {len(X_test)}")

    # 5. Train models
    failure_model = train_failure_predictor(X_train, X_test, y_fail_train, y_fail_test)
    type_model = train_failure_type_classifier(X_train, X_test, y_type_train, y_type_test)
    anomaly_model, scaler = train_anomaly_detector(X_train)

    # 6. Save everything
    logger.info("\nSaving trained models...")
    save_model(failure_model, os.path.join(models_dir, "failure_predictor.pkl"))
    save_model(type_model, os.path.join(models_dir, "failure_type_classifier.pkl"))
    save_model(anomaly_model, os.path.join(models_dir, "anomaly_detector.pkl"))
    save_model(scaler, os.path.join(models_dir, "feature_scaler.pkl"))
    save_model(label_encoder, os.path.join(models_dir, "label_encoder.pkl"))

    # 7. Save feature list for inference validation
    feature_metadata = {
        "feature_columns": ENGINEERED_FEATURES,
        "failure_types": FAILURE_TYPE_COLUMNS + ["NONE"],
        "machine_types": list(label_encoder.classes_),
    }
    save_model(feature_metadata, os.path.join(models_dir, "feature_metadata.pkl"))

    logger.info("\n✅ Training complete! All models saved to: " + models_dir)
    logger.info("You can now start the backend — models will be loaded automatically.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train ML models for the Manufacturing AI Platform"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/raw/ai4i2020.csv",
        help="Path to the AI4I 2020 dataset CSV file",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Directory to save trained models",
    )
    args = parser.parse_args()

    main(data_path=args.data, models_dir=args.models_dir)
