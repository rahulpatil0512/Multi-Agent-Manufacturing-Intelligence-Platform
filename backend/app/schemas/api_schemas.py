"""
Pydantic schemas - accept both snake_case and camelCase field names.
This handles the 422 errors from Lovable sending camelCase.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator


class MachineDataInput(BaseModel):
    """
    Accepts machine sensor data in ANY field name format.
    snake_case (machine_id) OR camelCase (machineId) - both work.
    """
    model_config = {"populate_by_name": True, "extra": "allow"}

    machine_id: str = Field(default="UNKNOWN", alias="machineId")
    machine_type: Optional[str] = Field(default="M", alias="machineType")
    air_temperature: float = Field(default=298.5, alias="airTemperature")
    process_temperature: float = Field(default=309.0, alias="processTemperature")
    rotational_speed: int = Field(default=1500, alias="rotationalSpeed")
    torque: float = Field(default=42.5)
    tool_wear: int = Field(default=120, alias="toolWear")

    @model_validator(mode="before")
    @classmethod
    def handle_all_formats(cls, data: Any) -> Any:
        """Accept snake_case, camelCase, and any variation."""
        if not isinstance(data, dict):
            return data

        # Build normalised dict from all possible field name formats
        def pick(*keys, default=None):
            for k in keys:
                if k in data and data[k] is not None:
                    return data[k]
            return default

        return {
            "machineId":          pick("machine_id", "machineId", "id", "machine", default="UNKNOWN"),
            "machineType":        pick("machine_type", "machineType", "type", default="M"),
            "airTemperature":     pick("air_temperature", "airTemperature", "airTemp", "air_temp", default=298.5),
            "processTemperature": pick("process_temperature", "processTemperature", "processTemp", "process_temp", default=309.0),
            "rotationalSpeed":    pick("rotational_speed", "rotationalSpeed", "rpm", "speed", default=1500),
            "torque":             pick("torque", default=42.5),
            "toolWear":           pick("tool_wear", "toolWear", "wear", default=120),
        }

    @model_validator(mode="after")
    def correct_multiplied_values(self) -> "MachineDataInput":
        """
        The Lovable UI sometimes sends values multiplied by 1000.
        Auto-detect and correct: e.g., 298000 -> 298, 1700000 -> 1700
        """
        # Air temperature: valid range 200-400 K. If > 10000, divide by 1000
        if self.air_temperature > 10000:
            self.air_temperature = round(self.air_temperature / 1000, 2)

        # Process temperature: same range
        if self.process_temperature > 10000:
            self.process_temperature = round(self.process_temperature / 1000, 2)

        # Rotational speed: valid range 0-5000 RPM. If > 50000, divide by 1000
        if self.rotational_speed > 50000:
            self.rotational_speed = int(self.rotational_speed / 1000)

        # Torque: valid range 0-200 Nm. If > 2000, divide by 1000
        if self.torque > 2000:
            self.torque = round(self.torque / 1000, 2)

        # Tool wear: valid range 0-500 min. If > 5000, divide by 1000
        if self.tool_wear > 5000:
            self.tool_wear = int(self.tool_wear / 1000)

        return self

    @field_validator("machine_type", mode="before")
    @classmethod
    def validate_type(cls, v):
        if v is None:
            return "M"
        v = str(v).upper().strip()
        return v if v in {"L", "M", "H"} else "M"

    @field_validator("air_temperature", "process_temperature", "torque", mode="before")
    @classmethod
    def to_float(cls, v):
        try:
            val = float(v)
            # Auto-correct if UI sends values multiplied by 1000
            # air_temp should be 200-400K, if >1000 divide by 1000
            # torque should be 0-200Nm, if >500 divide by 1000
            return val
        except (TypeError, ValueError):
            return 298.5

    @field_validator("rotational_speed", "tool_wear", mode="before")
    @classmethod
    def to_int(cls, v):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return 0


class WorkflowRequest(BaseModel):
    """Accepts both flat and nested machine data formats."""
    model_config = {"populate_by_name": True, "extra": "allow"}

    machine_data: Optional[MachineDataInput] = None
    include_rag: bool = True
    include_summary: bool = True

    @model_validator(mode="before")
    @classmethod
    def handle_flat_or_nested(cls, data: Any) -> Any:
        """If Lovable sends flat fields instead of nested machine_data, wrap them."""
        if not isinstance(data, dict):
            return data

        # If machine_data already present, use it
        if "machine_data" in data and data["machine_data"]:
            return data

        # Otherwise the whole body IS the machine data
        machine_keys = {
            "machine_id", "machineId", "machine_type", "machineType",
            "air_temperature", "airTemperature", "process_temperature", "processTemperature",
            "rotational_speed", "rotationalSpeed", "torque", "tool_wear", "toolWear",
            "rpm", "speed", "wear", "id",
        }
        if any(k in data for k in machine_keys):
            return {
                "machine_data": data,
                "include_rag": data.get("include_rag", True),
                "include_summary": data.get("include_summary", True),
            }

        return data


# ── Response Schemas ─────────────────────────────────────────────────────────

class FailurePredictionResponse(BaseModel):
    machine_id: str
    failure_probability: float
    failure_predicted: bool
    risk_level: str
    confidence: float
    features_used: List[str] = Field(default_factory=list)
    predictor_version: str = Field(default="1.0.0")
    prediction_id: Optional[UUID] = None


class FailureTypePredictionResponse(BaseModel):
    machine_id: str
    predicted_failure_type: str
    confidence: float
    all_probabilities: Dict[str, float] = Field(default_factory=dict)
    failure_type_description: str = Field(default="")


class AnomalyDetectionResponse(BaseModel):
    machine_id: str
    is_anomaly: bool
    anomaly_score: float
    anomaly_severity: str
    contributing_features: List[str] = Field(default_factory=list)


class WorkflowResponse(BaseModel):
    workflow_id: UUID
    machine_id: str
    status: str
    ticket_analysis: Optional[Dict[str, Any]] = None
    risk_prediction: Optional[Dict[str, Any]] = None
    anomaly_detection: Optional[Dict[str, Any]] = None
    knowledge_insights: Optional[Dict[str, Any]] = None
    kpi_analysis: Optional[Dict[str, Any]] = None
    recommendations: Optional[List[str]] = None
    executive_summary: Optional[str] = None
    agents_executed: List[str] = Field(default_factory=list)
    total_duration_ms: float = Field(default=0.0)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class RAGSearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)
    score_threshold: float = Field(default=0.3, ge=0.0, le=1.0)


class RAGSearchResult(BaseModel):
    document_id: str
    content: str
    score: float
    source: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)


class RAGSearchResponse(BaseModel):
    query: str
    results: List[RAGSearchResult]
    total_found: int
    llm_synthesis: Optional[str] = None


class AlertResponse(BaseModel):
    id: UUID
    machine_id: str
    alert_type: str
    severity: str
    title: str
    description: str
    recommended_action: Optional[str] = None
    is_resolved: bool = False
    created_at: datetime

    class Config:
        from_attributes = True


class AlertListResponse(BaseModel):
    alerts: List[AlertResponse]
    total: int
    page: int
    page_size: int


class HealthCheckResponse(BaseModel):
    status: str
    version: str = "1.0.0"
    services: Dict[str, str] = Field(default_factory=dict)
    ml_models_loaded: Dict[str, bool] = Field(default_factory=dict)
    llm_providers_available: List[str] = Field(default_factory=list)


class WSEvent(BaseModel):
    event_type: str
    workflow_id: Optional[str] = None
    agent_name: Optional[str] = None
    message: str
    data: Optional[Dict[str, Any]] = None
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class MaintenanceRecommendation(BaseModel):
    priority: str
    action: str
    reason: str
    estimated_duration_hours: Optional[float] = None
    parts_required: Optional[List[str]] = None


class MaintenanceRecommendationsResponse(BaseModel):
    machine_id: str
    overall_urgency: str
    recommendations: List[MaintenanceRecommendation]
    next_inspection_hours: Optional[int] = None
    generated_by: str = "workflow_optimization_agent"
