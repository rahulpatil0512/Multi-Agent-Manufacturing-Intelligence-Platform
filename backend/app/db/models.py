"""
Database setup using SQLAlchemy async engine with PostgreSQL.
Defines all ORM models (tables).
"""

import uuid
from datetime import datetime
from typing import AsyncGenerator

from sqlalchemy import (
    Boolean, Column, DateTime, Float, Integer,
    String, Text, JSON, ForeignKey, Enum as SAEnum
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, relationship
from sqlalchemy.sql import func

from app.core.config import settings


# ─────────────────────────────────────────────
# Engine & Session Factory
# ─────────────────────────────────────────────

engine = create_async_engine(
    settings.database_url,
    echo=False,          # Set True to log raw SQL (noisy in prod)
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,  # Reconnect if connection dropped
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,  # Don't expire objects after commit
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    FastAPI dependency that provides a database session per request.
    Automatically closes the session when the request is done.

    Usage in routes:
        async def my_route(db: AsyncSession = Depends(get_db)):
    """
    async with AsyncSessionLocal() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise


# ─────────────────────────────────────────────
# Base Model
# ─────────────────────────────────────────────

class Base(DeclarativeBase):
    """Base class for all database models."""
    pass


# ─────────────────────────────────────────────
# ORM Models (Tables)
# ─────────────────────────────────────────────

class PredictionRequest(Base):
    """
    Stores every machine failure prediction request and its result.
    This creates a complete audit trail of all predictions made.
    """
    __tablename__ = "prediction_requests"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    # Input machine data (raw values sent by client)
    machine_id = Column(String(50), nullable=False, index=True)
    machine_type = Column(String(10), nullable=True)
    air_temperature = Column(Float, nullable=False)
    process_temperature = Column(Float, nullable=False)
    rotational_speed = Column(Integer, nullable=False)
    torque = Column(Float, nullable=False)
    tool_wear = Column(Integer, nullable=False)

    # ML Prediction outputs
    failure_probability = Column(Float, nullable=True)
    failure_predicted = Column(Boolean, nullable=True)
    failure_type = Column(String(50), nullable=True)
    failure_type_confidence = Column(Float, nullable=True)
    anomaly_score = Column(Float, nullable=True)
    is_anomaly = Column(Boolean, nullable=True)

    # Agent analysis outputs
    risk_level = Column(String(20), nullable=True)  # LOW, MEDIUM, HIGH, CRITICAL
    recommendations = Column(JSON, nullable=True)   # List of recommendation strings
    agent_summary = Column(Text, nullable=True)

    # Processing metadata
    processing_time_ms = Column(Float, nullable=True)
    models_used = Column(JSON, nullable=True)


class WorkflowExecution(Base):
    """
    Tracks full multi-agent workflow runs.
    Each row = one full analysis pipeline execution.
    """
    __tablename__ = "workflow_executions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    completed_at = Column(DateTime(timezone=True), nullable=True)

    machine_id = Column(String(50), nullable=False, index=True)
    status = Column(String(20), default="running")  # running, completed, failed

    # Which agents ran and in what order
    agents_executed = Column(JSON, nullable=True)

    # Full combined output from all agents
    final_output = Column(JSON, nullable=True)

    # Error info if failed
    error_message = Column(Text, nullable=True)
    error_agent = Column(String(50), nullable=True)

    # Link to individual prediction
    prediction_id = Column(UUID(as_uuid=True), ForeignKey("prediction_requests.id"), nullable=True)


class OperationalAlert(Base):
    """
    Stores anomaly and failure alerts for machines.
    The frontend reads this table to show the alerts dashboard.
    """
    __tablename__ = "operational_alerts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at = Column(DateTime(timezone=True), server_default=func.now())
    resolved_at = Column(DateTime(timezone=True), nullable=True)

    machine_id = Column(String(50), nullable=False, index=True)
    alert_type = Column(String(50), nullable=False)   # ANOMALY, FAILURE_RISK, DEGRADATION
    severity = Column(String(20), nullable=False)     # LOW, MEDIUM, HIGH, CRITICAL
    title = Column(String(200), nullable=False)
    description = Column(Text, nullable=False)
    recommended_action = Column(Text, nullable=True)

    is_resolved = Column(Boolean, default=False)
    acknowledged_by = Column(String(100), nullable=True)

    # Raw data that triggered this alert
    trigger_data = Column(JSON, nullable=True)


class AgentLog(Base):
    """
    Detailed log of what each individual agent did during a workflow.
    Useful for debugging and showing agent reasoning in the frontend.
    """
    __tablename__ = "agent_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    workflow_id = Column(UUID(as_uuid=True), ForeignKey("workflow_executions.id"), nullable=True)
    agent_name = Column(String(100), nullable=False)
    step_name = Column(String(100), nullable=True)

    input_data = Column(JSON, nullable=True)
    output_data = Column(JSON, nullable=True)

    llm_provider = Column(String(50), nullable=True)
    llm_model = Column(String(100), nullable=True)
    tokens_used = Column(Integer, nullable=True)
    duration_ms = Column(Float, nullable=True)

    success = Column(Boolean, default=True)
    error_message = Column(Text, nullable=True)


async def create_all_tables() -> None:
    """Create all database tables. Called once at app startup."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
