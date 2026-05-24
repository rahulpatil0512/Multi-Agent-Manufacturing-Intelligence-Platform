"""
WebSocket connection manager and streaming utilities.

Allows the frontend to connect and receive live updates during workflow execution.
Each workflow run streams events as agents complete their steps.

WebSocket URL: ws://localhost:8000/ws/{workflow_id}
"""

import asyncio
import json
import logging
from datetime import datetime
from typing import Dict, Optional, Set
from uuid import UUID

from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)


class ConnectionManager:
    """
    Manages active WebSocket connections.

    Key design:
    - Multiple clients can connect to the same workflow_id
    - Sending to a disconnected client doesn't crash the server
    - Thread-safe enough for asyncio (single-threaded event loop)
    """

    def __init__(self) -> None:
        # Maps workflow_id → set of active websockets
        self._connections: Dict[str, Set[WebSocket]] = {}

    async def connect(self, workflow_id: str, websocket: WebSocket) -> None:
        """Accept and register a new WebSocket connection."""
        await websocket.accept()
        if workflow_id not in self._connections:
            self._connections[workflow_id] = set()
        self._connections[workflow_id].add(websocket)
        logger.info(f"WebSocket connected: workflow={workflow_id} | active={len(self._connections[workflow_id])}")

    def disconnect(self, workflow_id: str, websocket: WebSocket) -> None:
        """Remove a disconnected WebSocket."""
        if workflow_id in self._connections:
            self._connections[workflow_id].discard(websocket)
            if not self._connections[workflow_id]:
                del self._connections[workflow_id]
        logger.info(f"WebSocket disconnected: workflow={workflow_id}")

    async def broadcast(self, workflow_id: str, message: dict) -> None:
        """
        Send a message to all clients listening to this workflow_id.
        Silently removes clients that have disconnected.
        """
        if workflow_id not in self._connections:
            return

        dead_connections = set()
        message_json = json.dumps(message, default=str)

        for websocket in self._connections[workflow_id].copy():
            try:
                await websocket.send_text(message_json)
            except Exception:
                dead_connections.add(websocket)

        # Clean up dead connections
        for ws in dead_connections:
            self._connections[workflow_id].discard(ws)

    async def send_event(
        self,
        workflow_id: str,
        event_type: str,
        message: str,
        agent_name: Optional[str] = None,
        data: Optional[dict] = None,
    ) -> None:
        """
        Send a structured event to all clients watching this workflow.

        Event types:
            workflow_started   — workflow kicked off
            agent_step         — one agent completed
            workflow_complete  — all agents done
            alert              — an alert was triggered
            error              — something went wrong
        """
        event = {
            "event_type": event_type,
            "workflow_id": workflow_id,
            "agent_name": agent_name,
            "message": message,
            "data": data or {},
            "timestamp": datetime.utcnow().isoformat(),
        }
        await self.broadcast(workflow_id, event)

    def get_connection_count(self, workflow_id: str) -> int:
        """Return number of active connections for a workflow."""
        return len(self._connections.get(workflow_id, set()))

    def get_all_active_workflows(self) -> list:
        """Return list of workflow IDs with active connections."""
        return list(self._connections.keys())


# Module-level singleton — shared across all routes
ws_manager = ConnectionManager()


async def stream_workflow_with_updates(
    workflow_id: str,
    machine_id: str,
    machine_type: str,
    air_temperature: float,
    process_temperature: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
    include_rag: bool = True,
    include_summary: bool = True,
) -> dict:
    """
    Runs the full workflow while streaming step-by-step updates via WebSocket.

    This wraps the workflow execution and broadcasts events after each agent step.
    The frontend can subscribe to ws://localhost:8000/ws/{workflow_id} to get live updates.
    """
    from app.agents.workflow import (
        WorkflowState,
        ticket_agent,
        risk_agent,
        anomaly_agent,
        knowledge_agent,
        optimization_agent,
        communication_agent,
    )
    import time

    await ws_manager.send_event(
        workflow_id=workflow_id,
        event_type="workflow_started",
        message=f"Starting analysis for machine {machine_id}",
        data={"machine_id": machine_id},
    )

    # Initialize state
    state: WorkflowState = {
        "machine_id": machine_id,
        "machine_type": machine_type,
        "air_temperature": air_temperature,
        "process_temperature": process_temperature,
        "rotational_speed": rotational_speed,
        "torque": torque,
        "tool_wear": tool_wear,
        "include_rag": include_rag,
        "include_summary": include_summary,
        "ticket_analysis": None,
        "risk_prediction": None,
        "anomaly_detection": None,
        "knowledge_insights": None,
        "kpi_analysis": None,
        "recommendations": None,
        "executive_summary": None,
        "agents_executed": [],
        "errors": [],
        "start_time": time.time(),
    }

    # Run agents sequentially, broadcasting after each one
    agent_steps = [
        ("ticket_intelligence", ticket_agent, "Analyzing machine condition and severity"),
        ("risk_prediction", risk_agent, "Running ML failure prediction models"),
        ("anomaly_detection", anomaly_agent, "Detecting operational anomalies"),
        ("knowledge_intelligence", knowledge_agent, "Retrieving maintenance knowledge"),
        ("workflow_optimization", optimization_agent, "Generating maintenance recommendations"),
        ("communication", communication_agent, "Writing executive summary"),
    ]

    for agent_name, agent_fn, agent_message in agent_steps:
        await ws_manager.send_event(
            workflow_id=workflow_id,
            event_type="agent_step",
            message=agent_message,
            agent_name=agent_name,
            data={"status": "running"},
        )

        try:
            state = await agent_fn(state)
            await ws_manager.send_event(
                workflow_id=workflow_id,
                event_type="agent_step",
                message=f"{agent_name} completed",
                agent_name=agent_name,
                data={"status": "completed"},
            )
        except Exception as e:
            logger.error(f"Agent {agent_name} failed: {e}")
            state["errors"].append(f"{agent_name}: {str(e)}")
            await ws_manager.send_event(
                workflow_id=workflow_id,
                event_type="error",
                message=f"{agent_name} encountered an error",
                agent_name=agent_name,
                data={"error": str(e)},
            )

    total_time = (time.time() - state["start_time"]) * 1000

    await ws_manager.send_event(
        workflow_id=workflow_id,
        event_type="workflow_complete",
        message=f"Analysis complete for machine {machine_id}",
        data={
            "agents_executed": state["agents_executed"],
            "total_duration_ms": round(total_time, 2),
            "risk_level": state.get("risk_prediction", {}).get("risk_level", "UNKNOWN"),
            "failure_probability": state.get("risk_prediction", {}).get("failure_probability", 0),
        },
    )

    return state
