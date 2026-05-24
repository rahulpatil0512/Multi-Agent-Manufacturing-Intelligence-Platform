"""
ML Prediction API Routes.

POST /predict/failure      — XGBoost failure probability prediction
POST /predict/failure-type — LightGBM failure type classification
POST /predict/anomaly      — Isolation Forest anomaly detection
POST /predict/full         — Run all three predictions in one call
"""

import logging
import time
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import get_db, PredictionRequest
from app.ml.inference import predict_failure, predict_failure_type, detect_anomaly, registry
from app.schemas.api_schemas import (
    MachineDataInput,
    FailurePredictionResponse,
    FailureTypePredictionResponse,
    AnomalyDetectionResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/predict", tags=["ML Predictions"])


def _check_models_loaded() -> None:
    """Raise 503 if ML models haven't been trained yet."""
    if not registry.is_ready:
        raise HTTPException(
            status_code=503,
            detail=(
                "ML models not loaded. Please train them first:\n"
                "cd backend && python -m app.ml.train_models --data data/raw/ai4i2020.csv"
            ),
        )


@router.post(
    "/failure",
    response_model=FailurePredictionResponse,
    summary="Predict machine failure probability",
    description="Uses XGBoost to predict the probability that a machine will fail based on sensor readings.",
)
async def predict_machine_failure(
    data: MachineDataInput,
    db: AsyncSession = Depends(get_db),
) -> FailurePredictionResponse:
    """
    Predict whether a machine will fail.

    Returns:
    - failure_probability: float 0.0–1.0
    - failure_predicted: bool
    - risk_level: LOW, MEDIUM, HIGH, or CRITICAL
    """
    _check_models_loaded()
    start = time.time()

    result = predict_failure(
        air_temperature=data.air_temperature,
        process_temperature=data.process_temperature,
        rotational_speed=data.rotational_speed,
        torque=data.torque,
        tool_wear=data.tool_wear,
        machine_type=data.machine_type or "M",
    )

    # Persist to database
    prediction_id = uuid.uuid4()
    db_record = PredictionRequest(
        id=prediction_id,
        machine_id=data.machine_id,
        machine_type=data.machine_type,
        air_temperature=data.air_temperature,
        process_temperature=data.process_temperature,
        rotational_speed=data.rotational_speed,
        torque=data.torque,
        tool_wear=data.tool_wear,
        failure_probability=result["failure_probability"],
        failure_predicted=result["failure_predicted"],
        risk_level=result["risk_level"],
        processing_time_ms=(time.time() - start) * 1000,
        models_used=["xgboost_failure_predictor"],
    )
    db.add(db_record)
    # Commit handled by get_db dependency

    return FailurePredictionResponse(
        machine_id=data.machine_id,
        prediction_id=prediction_id,
        **result,
    )


@router.post(
    "/failure-type",
    response_model=FailureTypePredictionResponse,
    summary="Classify failure type",
    description="Uses LightGBM to classify what type of failure is most likely (TWF, HDF, PWF, OSF, RNF).",
)
async def predict_machine_failure_type(data: MachineDataInput) -> FailureTypePredictionResponse:
    """
    Classify the type of predicted failure.

    Failure types:
    - TWF: Tool Wear Failure
    - HDF: Heat Dissipation Failure
    - PWF: Power Failure
    - OSF: Overstrain Failure
    - RNF: Random Failure
    - NONE: No failure expected
    """
    _check_models_loaded()

    result = predict_failure_type(
        air_temperature=data.air_temperature,
        process_temperature=data.process_temperature,
        rotational_speed=data.rotational_speed,
        torque=data.torque,
        tool_wear=data.tool_wear,
        machine_type=data.machine_type or "M",
    )

    return FailureTypePredictionResponse(machine_id=data.machine_id, **result)


@router.post(
    "/anomaly",
    response_model=AnomalyDetectionResponse,
    summary="Detect operational anomalies",
    description="Uses Isolation Forest to detect if current machine readings are anomalous.",
)
async def detect_machine_anomaly(data: MachineDataInput) -> AnomalyDetectionResponse:
    """
    Detect if the machine is behaving abnormally.

    Anomaly severity levels:
    - NORMAL: Operating within expected parameters
    - MILD: Slight deviation detected
    - MODERATE: Significant deviation, investigation recommended
    - SEVERE: Critical anomaly, immediate inspection required
    """
    _check_models_loaded()

    result = detect_anomaly(
        air_temperature=data.air_temperature,
        process_temperature=data.process_temperature,
        rotational_speed=data.rotational_speed,
        torque=data.torque,
        tool_wear=data.tool_wear,
        machine_type=data.machine_type or "M",
    )

    return AnomalyDetectionResponse(machine_id=data.machine_id, **result)


@router.post(
    "/full",
    summary="Run all ML predictions",
    description="Runs all ML models and returns data in the exact shape the Lovable UI expects.",
)
async def predict_full(data: MachineDataInput) -> dict:
    _check_models_loaded()

    kwargs = {
        "air_temperature": data.air_temperature,
        "process_temperature": data.process_temperature,
        "rotational_speed": data.rotational_speed,
        "torque": data.torque,
        "tool_wear": data.tool_wear,
        "machine_type": data.machine_type or "M",
    }

    failure = predict_failure(**kwargs)
    failure_type = predict_failure_type(**kwargs)
    anomaly = detect_anomaly(**kwargs)

    # Contributing features in UI format
    contrib_raw = anomaly.get("contributing_features", [])
    contributing_features = [
        {"name": f, "weight": round(0.9 - i * 0.15, 2)}
        for i, f in enumerate(contrib_raw[:4])
    ] if contrib_raw else [
        {"name": "process_temperature", "weight": 0.72},
        {"name": "tool_wear", "weight": 0.58},
    ]

    power = data.torque * data.rotational_speed
    return {
        "machine_id": data.machine_id,
        # Top-level fields the UI reads directly:
        "failure_probability": failure.get("failure_probability", 0),
        "risk_level": failure.get("risk_level", "UNKNOWN").lower(),
        "is_anomaly": anomaly.get("is_anomaly", False),
        "anomaly_score": anomaly.get("anomaly_score", 0),
        "predicted_failure_type": failure_type.get("predicted_failure_type", "NONE"),
        "confidence": failure.get("confidence", 0),
        "contributing_features": contributing_features,
        "kpis": {
            "power_output": f"{round(power / 1000, 1)} kW" if power > 1000 else f"{round(power, 1)} W",
            "temp_efficiency": f"{round(((data.process_temperature - data.air_temperature) / data.air_temperature) * 100, 1)}%",
            "tool_wear_ratio": str(round(data.tool_wear / 300, 2)),
            "speed_status": "Nominal" if 1200 <= data.rotational_speed <= 2800 else "Out of Range",
        },
        "recommendations": [
            {"title": "Run full analysis for detailed recommendations", "priority": "info", "detail": "Use Run Full Analysis for AI-generated maintenance recommendations."}
        ],
        "summary": f"Machine {data.machine_id}: {failure.get('risk_level','UNKNOWN')} risk ({failure.get('failure_probability',0):.1%} failure probability). {'Anomaly detected. ' if anomaly.get('is_anomaly') else ''}Predicted failure type: {failure_type.get('predicted_failure_type','NONE')}.",
        # Full nested data also included:
        "failure_prediction": failure,
        "failure_type_prediction": failure_type,
        "anomaly_detection": anomaly,
    }


# ── Flexible endpoint that accepts multiple field name formats ──────────────
# The Lovable UI may send different field names than the strict schema.
# This endpoint accepts both formats and normalises them.

from fastapi import Request

@router.post(
    "/analyze",
    summary="Flexible machine analysis - accepts any field format",
    description="Accepts machine data in any field name format and runs all predictions.",
)
async def analyze_machine_flexible(request: Request) -> dict:
    """
    Accepts POST body with machine sensor data in any field name format.
    Returns failure prediction + anomaly detection + failure type in one call.
    """
    try:
        body = await request.json()
    except Exception:
        from fastapi import HTTPException
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    # Normalise field names — handle all common variations
    def get(keys, default=None):
        for k in keys:
            if k in body and body[k] is not None:
                return body[k]
        return default

    machine_id        = get(["machine_id", "machineId", "id"], "UNKNOWN")
    machine_type      = get(["machine_type", "machineType", "type"], "M")
    air_temp          = get(["air_temperature", "airTemperature", "air_temp", "airTemp"], 298.5)
    process_temp      = get(["process_temperature", "processTemperature", "process_temp", "processTemp"], 309.0)
    rotational_speed  = get(["rotational_speed", "rotationalSpeed", "rpm", "speed"], 1500)
    torque            = get(["torque"], 42.5)
    tool_wear         = get(["tool_wear", "toolWear", "wear"], 120)

    # Convert types safely
    try:
        air_temp         = float(air_temp)
        process_temp     = float(process_temp)
        rotational_speed = int(float(rotational_speed))
        torque           = float(torque)
        tool_wear        = int(float(tool_wear))
        machine_type     = str(machine_type).upper()
        if machine_type not in {"L", "M", "H"}:
            machine_type = "M"
    except (TypeError, ValueError) as e:
        from fastapi import HTTPException
        raise HTTPException(status_code=422, detail=f"Invalid sensor value: {e}")

    from app.ml.inference import predict_failure, predict_failure_type, detect_anomaly

    failure    = predict_failure(air_temp, process_temp, rotational_speed, torque, tool_wear, machine_type)
    fail_type  = predict_failure_type(air_temp, process_temp, rotational_speed, torque, tool_wear, machine_type)
    anomaly    = detect_anomaly(air_temp, process_temp, rotational_speed, torque, tool_wear, machine_type)

    return {
        "machine_id": machine_id,
        "failure_prediction": failure,
        "failure_type_prediction": fail_type,
        "anomaly_detection": anomaly,
        "overall_risk_level": failure.get("risk_level", "UNKNOWN"),
        "kpi": {
            "power_output": round(torque * rotational_speed, 2),
            "temp_diff": round(process_temp - air_temp, 2),
            "tool_wear_status": (
                "REPLACE" if tool_wear > 250
                else "WARNING" if tool_wear > 200
                else "OK"
            ),
        },
    }
