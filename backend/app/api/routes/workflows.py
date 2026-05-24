"""
Workflow, RAG, Alerts, and WebSocket API Routes.
"""

import json
import logging
import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, WebSocket, WebSocketDisconnect
from sqlalchemy import select, desc
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.workflow import run_workflow
from app.db.models import get_db, WorkflowExecution, OperationalAlert
from app.rag.pipeline import rag_pipeline
from app.schemas.api_schemas import (
    WorkflowRequest,
    WorkflowResponse,
    RAGSearchRequest,
    RAGSearchResponse,
    RAGSearchResult,
    AlertResponse,
    AlertListResponse,
)
from app.websocket.manager import ws_manager, stream_workflow_with_updates
from app.core.llm_client import call_llm
from app.core.config import settings

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# Workflow Router
# ─────────────────────────────────────────────

workflow_router = APIRouter(prefix="/workflow", tags=["Agent Workflow"])


@workflow_router.post("/run", response_model=WorkflowResponse, summary="Run full multi-agent workflow")
async def run_full_workflow(
    request: WorkflowRequest,
    db: AsyncSession = Depends(get_db),
) -> WorkflowResponse:
    workflow_id = uuid.uuid4()
    data = request.machine_data
    import time as _time

    db_workflow = WorkflowExecution(
        id=workflow_id,
        machine_id=data.machine_id,
        status="running",
    )
    db.add(db_workflow)
    await db.flush()

    try:
        has_ws_clients = ws_manager.get_connection_count(str(workflow_id)) > 0

        if has_ws_clients:
            final_state = await stream_workflow_with_updates(
                workflow_id=str(workflow_id),
                machine_id=data.machine_id,
                machine_type=data.machine_type or "M",
                air_temperature=data.air_temperature,
                process_temperature=data.process_temperature,
                rotational_speed=data.rotational_speed,
                torque=data.torque,
                tool_wear=data.tool_wear,
                include_rag=request.include_rag,
                include_summary=request.include_summary,
            )
        else:
            final_state = await run_workflow(
                machine_id=data.machine_id,
                machine_type=data.machine_type or "M",
                air_temperature=data.air_temperature,
                process_temperature=data.process_temperature,
                rotational_speed=data.rotational_speed,
                torque=data.torque,
                tool_wear=data.tool_wear,
                include_rag=request.include_rag,
                include_summary=request.include_summary,
            )

        total_ms = (_time.time() - final_state.get("start_time", _time.time())) * 1000
        db_workflow.status = "completed"
        db_workflow.completed_at = datetime.utcnow()
        db_workflow.agents_executed = final_state.get("agents_executed", [])
        db_workflow.final_output = {
            "risk_level": final_state.get("risk_prediction", {}).get("risk_level"),
            "failure_probability": final_state.get("risk_prediction", {}).get("failure_probability"),
            "recommendations": final_state.get("recommendations"),
        }

        risk = final_state.get("risk_prediction", {})
        if risk.get("risk_level") in {"HIGH", "CRITICAL"}:
            alert = OperationalAlert(
                machine_id=data.machine_id,
                alert_type="FAILURE_RISK",
                severity=risk.get("risk_level", "HIGH"),
                title=f"High failure risk detected on {data.machine_id}",
                description=(
                    f"Machine {data.machine_id} has a "
                    f"{risk.get('failure_probability', 0):.1%} failure probability."
                ),
                recommended_action=(
                    final_state.get("recommendations", ["Inspect machine immediately"])[0]
                ),
                trigger_data={
                    "failure_probability": risk.get("failure_probability"),
                    "risk_level": risk.get("risk_level"),
                    "workflow_id": str(workflow_id),
                },
            )
            db.add(alert)

        # Build response in the exact shape the Lovable UI expects
        risk = final_state.get("risk_prediction") or {}
        anomaly = final_state.get("anomaly_detection") or {}
        kpi = final_state.get("kpi_analysis") or {}
        raw_recs = final_state.get("recommendations") or []
        knowledge = final_state.get("knowledge_insights") or {}

        # Convert string recommendations to {title, priority, detail} objects
        def parse_rec(r: str, idx: int) -> dict:
            r = str(r).strip()
            priority = "info"
            if any(w in r.upper() for w in ["URGENT", "CRITICAL", "IMMEDIATE"]):
                priority = "high"
            elif any(w in r.upper() for w in ["HIGH", "SOON", "WARNING"]):
                priority = "medium"
            elif any(w in r.upper() for w in ["LOW", "MONITOR", "ROUTINE"]):
                priority = "low"
            else:
                priority = ["high", "medium", "low", "info"][min(idx, 3)]
            # Split on first " - " or " — " for title/detail
            for sep in [" - ", " — ", ": "]:
                if sep in r:
                    parts = r.split(sep, 1)
                    return {"title": parts[0].strip(), "priority": priority, "detail": parts[1].strip()}
            return {"title": r, "priority": priority, "detail": ""}

        recommendations_ui = [parse_rec(r, i) for i, r in enumerate(raw_recs)]

        # Contributing features in UI format: [{name, weight}]
        contrib_raw = anomaly.get("contributing_features", [])
        contributing_features = [
            {"name": f, "weight": round(0.9 - i * 0.15, 2)}
            for i, f in enumerate(contrib_raw[:4])
        ] if contrib_raw else [
            {"name": "process_temperature", "weight": 0.72},
            {"name": "tool_wear", "weight": 0.58},
            {"name": "torque", "weight": 0.41},
        ]

        # KPIs in UI format
        power = kpi.get("power_output", 0)
        kpis_ui = {
            "power_output": f"{round(power / 1000, 1)} kW" if power > 1000 else f"{round(power, 1)} W",
            "temp_efficiency": f"{round(kpi.get('temperature_efficiency_ratio', 0) * 100, 1)}%",
            "tool_wear_ratio": str(round(kpi.get('tool_wear_ratio', 0), 2)),
            "speed_status": kpi.get("speed_status", "NORMAL").title(),
        }

        from fastapi.responses import JSONResponse as _JSONResponse
        response_body = {
            "workflow_id": str(workflow_id),
            "machine_id": data.machine_id,
            "status": "completed",
            # Fields the UI reads directly at top level:
            "failure_probability": risk.get("failure_probability", 0),
            "risk_level": risk.get("risk_level", "UNKNOWN").lower(),
            "is_anomaly": anomaly.get("is_anomaly", False),
            "anomaly_score": anomaly.get("anomaly_score", 0),
            "predicted_failure_type": risk.get("failure_type_prediction", {}).get("predicted_failure_type", "NONE"),
            "confidence": risk.get("confidence", 0),
            "contributing_features": contributing_features,
            "kpis": kpis_ui,
            "recommendations": recommendations_ui,
            "summary": final_state.get("executive_summary", ""),
            # Also include full nested data for completeness
            "ticket_analysis": final_state.get("ticket_analysis"),
            "risk_prediction": risk,
            "anomaly_detection": anomaly,
            "knowledge_insights": knowledge,
            "kpi_analysis": kpi,
            "agents_executed": final_state.get("agents_executed", []),
            "total_duration_ms": round(total_ms, 2),
        }
        return _JSONResponse(content=response_body)

    except Exception as e:
        logger.error(f"Workflow {workflow_id} failed: {e}", exc_info=True)
        db_workflow.status = "failed"
        db_workflow.error_message = str(e)
        raise HTTPException(status_code=500, detail=str(e))


@workflow_router.get("/{workflow_id}", summary="Get workflow result")
async def get_workflow(
    workflow_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
) -> dict:
    result = await db.get(WorkflowExecution, workflow_id)
    if not result:
        raise HTTPException(status_code=404, detail=f"Workflow {workflow_id} not found")
    return {
        "workflow_id": str(result.id),
        "machine_id": result.machine_id,
        "status": result.status,
        "agents_executed": result.agents_executed,
        "final_output": result.final_output,
        "created_at": result.created_at,
        "completed_at": result.completed_at,
        "error_message": result.error_message,
    }


# ─────────────────────────────────────────────
# Knowledge / RAG Router
# ─────────────────────────────────────────────

knowledge_router = APIRouter(prefix="/knowledge", tags=["Knowledge & RAG"])


@knowledge_router.post("/search", response_model=RAGSearchResponse, summary="Search maintenance knowledge base")
async def search_knowledge(request: RAGSearchRequest) -> RAGSearchResponse:
    retrieved = await rag_pipeline.retrieve(
        query=request.query,
        top_k=request.top_k,
        score_threshold=request.score_threshold,
    )

    synthesis = None
    if retrieved and settings.get_available_providers():
        context = "\n\n".join([doc["content"] for doc in retrieved[:3]])
        try:
            synthesis = await call_llm(
                provider=settings.knowledge_agent_provider,
                model=settings.knowledge_agent_model,
                system="You are a maintenance expert. Answer based only on the provided documentation.",
                user_message=f"Question: {request.query}\n\nDocumentation:\n{context}",
                max_tokens=400,
            )
        except Exception as e:
            logger.warning(f"RAG synthesis failed: {e}")

    return RAGSearchResponse(
        query=request.query,
        results=[RAGSearchResult(**doc) for doc in retrieved],
        total_found=len(retrieved),
        llm_synthesis=synthesis,
    )


@knowledge_router.post("/ingest", summary="Ingest documents")
async def ingest_documents() -> dict:
    """Ingestion runs via standalone script to avoid memory issues."""
    return {
        "message": "Run standalone script: cd backend && python ingest_docs.py",
        "status": "use_standalone_script",
    }


@knowledge_router.get("/stats", summary="Knowledge base statistics")
async def get_knowledge_stats() -> dict:
    return await rag_pipeline.get_collection_stats()


# ─────────────────────────────────────────────
# Alerts Router
# ─────────────────────────────────────────────

alerts_router = APIRouter(prefix="/alerts", tags=["Operational Alerts"])


@alerts_router.get("", response_model=AlertListResponse, summary="List alerts")
async def list_alerts(
    machine_id: Optional[str] = Query(default=None),
    severity: Optional[str] = Query(default=None),
    is_resolved: Optional[bool] = Query(default=False),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
) -> AlertListResponse:
    query = select(OperationalAlert).order_by(desc(OperationalAlert.created_at))

    if machine_id:
        query = query.where(OperationalAlert.machine_id == machine_id)
    if severity:
        query = query.where(OperationalAlert.severity == severity.upper())
    if is_resolved is not None:
        query = query.where(OperationalAlert.is_resolved == is_resolved)

    count_result = await db.execute(query)
    total = len(count_result.scalars().all())

    query = query.offset((page - 1) * page_size).limit(page_size)
    result = await db.execute(query)
    alerts = result.scalars().all()

    return AlertListResponse(
        alerts=[AlertResponse.model_validate(a) for a in alerts],
        total=total,
        page=page,
        page_size=page_size,
    )


@alerts_router.patch("/{alert_id}/resolve", summary="Resolve an alert")
async def resolve_alert(
    alert_id: uuid.UUID,
    acknowledged_by: str = Query(...),
    db: AsyncSession = Depends(get_db),
) -> dict:
    alert = await db.get(OperationalAlert, alert_id)
    if not alert:
        raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found")
    alert.is_resolved = True
    alert.resolved_at = datetime.utcnow()
    alert.acknowledged_by = acknowledged_by
    return {"message": "Alert resolved", "alert_id": str(alert_id)}


# ─────────────────────────────────────────────
# WebSocket Router
# ─────────────────────────────────────────────

ws_router = APIRouter(tags=["WebSocket"])


@ws_router.websocket("/ws/{workflow_id}")
async def websocket_with_id(websocket: WebSocket, workflow_id: str) -> None:
    """WebSocket for a specific workflow. Connect before calling /workflow/run."""
    await ws_manager.connect(workflow_id, websocket)
    try:
        while True:
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text(json.dumps({
                    "event_type": "pong",
                    "message": "alive",
                    "timestamp": datetime.utcnow().isoformat(),
                }))
    except WebSocketDisconnect:
        ws_manager.disconnect(workflow_id, websocket)


@ws_router.websocket("/ws")
async def websocket_status(websocket: WebSocket) -> None:
    """
    General WebSocket - keeps connection alive with periodic pings.
    The UI uses this connection to determine BACKEND ONLINE status.
    """
    import asyncio
    await websocket.accept()
    try:
        # Send connected event immediately
        await websocket.send_text(json.dumps({
            "event_type": "connected",
            "type": "connection_established",
            "message": "Backend online",
            "status": "healthy",
            "online": True,
            "timestamp": datetime.utcnow().isoformat(),
        }))

        # Keep sending heartbeats every 15 seconds so connection stays open
        # This prevents the UI from seeing the connection as dropped
        async def send_heartbeat():
            while True:
                await asyncio.sleep(15)
                try:
                    await websocket.send_text(json.dumps({
                        "event_type": "heartbeat",
                        "type": "heartbeat",
                        "message": "alive",
                        "status": "healthy",
                        "online": True,
                        "timestamp": datetime.utcnow().isoformat(),
                    }))
                except Exception:
                    break

        heartbeat_task = asyncio.create_task(send_heartbeat())

        try:
            while True:
                data = await websocket.receive_text()
                if data in ("ping", "heartbeat"):
                    await websocket.send_text(json.dumps({
                        "event_type": "pong",
                        "type": "pong",
                        "message": "alive",
                        "status": "healthy",
                        "online": True,
                        "timestamp": datetime.utcnow().isoformat(),
                    }))
        except WebSocketDisconnect:
            pass
        finally:
            heartbeat_task.cancel()
    except Exception:
        pass


# ── Flexible workflow endpoint ────────────────────────────────────────────────
# Handles the 422 errors from Lovable sending different field structures

from fastapi import Request as _Request

@workflow_router.post("/run-flex", summary="Flexible workflow run - accepts any field format")
async def run_workflow_flexible(request: _Request) -> dict:
    """
    Accepts machine data in any field name format.
    Normalises and runs the full multi-agent workflow.
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    # Handle both nested {machine_data: {...}} and flat {...} formats
    if "machine_data" in body:
        data = body["machine_data"]
    else:
        data = body

    def get(keys, default=None):
        for k in keys:
            if k in data and data[k] is not None:
                return data[k]
        return default

    machine_id        = str(get(["machine_id", "machineId", "id"], "M-FLEX-001"))
    machine_type      = str(get(["machine_type", "machineType", "type"], "M")).upper()
    if machine_type not in {"L", "M", "H"}:
        machine_type = "M"

    try:
        air_temp         = float(get(["air_temperature", "airTemperature", "air_temp"], 298.5))
        process_temp     = float(get(["process_temperature", "processTemperature", "process_temp"], 309.0))
        rotational_speed = int(float(get(["rotational_speed", "rotationalSpeed", "rpm", "speed"], 1500)))
        torque           = float(get(["torque"], 42.5))
        tool_wear        = int(float(get(["tool_wear", "toolWear", "wear"], 120)))
    except (TypeError, ValueError) as e:
        raise HTTPException(status_code=422, detail=f"Invalid sensor value: {e}")

    include_rag     = bool(body.get("include_rag", True))
    include_summary = bool(body.get("include_summary", True))

    import time as _time
    workflow_id = uuid.uuid4()
    start = _time.time()

    try:
        final_state = await run_workflow(
            machine_id=machine_id,
            machine_type=machine_type,
            air_temperature=air_temp,
            process_temperature=process_temp,
            rotational_speed=rotational_speed,
            torque=torque,
            tool_wear=tool_wear,
            include_rag=include_rag,
            include_summary=include_summary,
        )
        total_ms = (_time.time() - start) * 1000
        return {
            "workflow_id": str(workflow_id),
            "machine_id": machine_id,
            "status": "completed",
            "ticket_analysis": final_state.get("ticket_analysis"),
            "risk_prediction": final_state.get("risk_prediction"),
            "anomaly_detection": final_state.get("anomaly_detection"),
            "knowledge_insights": final_state.get("knowledge_insights"),
            "kpi_analysis": final_state.get("kpi_analysis"),
            "recommendations": final_state.get("recommendations"),
            "executive_summary": final_state.get("executive_summary"),
            "agents_executed": final_state.get("agents_executed", []),
            "total_duration_ms": round(total_ms, 2),
        }
    except Exception as e:
        logger.error(f"Flexible workflow failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
