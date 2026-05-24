"""
Multi-Agent Orchestration using LangGraph.

This module defines:
1. WorkflowState — the shared data container passed between agents
2. All 6 agents as async functions
3. The LangGraph workflow graph

Each agent receives the state, does its work, and returns updated state fields.
The coordinator controls the flow based on each agent's output.

Agent execution order:
    ticket_agent → risk_agent → anomaly_agent → knowledge_agent → kpi_agent
    → optimization_agent → communication_agent
"""

import asyncio
import logging
import time
from typing import Any, Dict, List, Optional, TypedDict

from langgraph.graph import StateGraph, END

from app.core.config import settings
from app.core.llm_client import call_llm
from app.ml.inference import predict_failure, predict_failure_type, detect_anomaly
from app.rag.pipeline import rag_pipeline

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# Shared Workflow State
# ─────────────────────────────────────────────

class WorkflowState(TypedDict):
    """
    Shared state object passed between all agents.
    Each agent reads from it and writes its outputs back.
    LangGraph manages state immutability and flow.
    """

    # Input machine data
    machine_id: str
    machine_type: str
    air_temperature: float
    process_temperature: float
    rotational_speed: int
    torque: float
    tool_wear: int

    # Options
    include_rag: bool
    include_summary: bool

    # --- Agent outputs (filled in as workflow progresses) ---
    ticket_analysis: Optional[Dict[str, Any]]
    risk_prediction: Optional[Dict[str, Any]]
    anomaly_detection: Optional[Dict[str, Any]]
    knowledge_insights: Optional[Dict[str, Any]]
    kpi_analysis: Optional[Dict[str, Any]]
    recommendations: Optional[List[str]]
    executive_summary: Optional[str]

    # Workflow metadata
    agents_executed: List[str]
    errors: List[str]
    start_time: float


# ─────────────────────────────────────────────
# Agent 1: Ticket Intelligence Agent
# ─────────────────────────────────────────────

async def ticket_agent(state: WorkflowState) -> WorkflowState:
    """
    Analyzes raw machine data and classifies the operational condition.
    Creates a structured 'ticket' understanding of the machine's state.
    LLM: GPT-4.1-mini (fast, structured extraction)
    """
    start = time.time()
    logger.info(f"[TicketAgent] Analyzing machine {state['machine_id']}")

    system_prompt = """You are a manufacturing operations specialist.
Analyze machine sensor data and produce a structured operational assessment.
Respond ONLY with valid JSON matching this exact structure:
{
  "operational_condition": "NORMAL|DEGRADED|CRITICAL",
  "severity_score": 0-10,
  "primary_concern": "brief description",
  "sensor_observations": ["list", "of", "observations"],
  "requires_immediate_attention": true/false
}"""

    user_message = f"""Machine ID: {state['machine_id']} (Type: {state['machine_type']})
Sensor Readings:
- Air Temperature: {state['air_temperature']} K
- Process Temperature: {state['process_temperature']} K
- Temperature Delta: {state['process_temperature'] - state['air_temperature']:.1f} K
- Rotational Speed: {state['rotational_speed']} RPM
- Torque: {state['torque']} Nm
- Tool Wear: {state['tool_wear']} minutes
- Power (torque×speed): {state['torque'] * state['rotational_speed']:.0f}

Classify the operational condition and identify any concerns."""

    try:
        import json
        response = await call_llm(
            provider=settings.ticket_agent_provider,
            model=settings.ticket_agent_model,
            system=system_prompt,
            user_message=user_message,
            max_tokens=512,
        )

        # Parse JSON response
        # Strip markdown code blocks if present
        clean = response.strip().strip("```json").strip("```").strip()
        analysis = json.loads(clean)

    except Exception as e:
        logger.error(f"[TicketAgent] Error: {e}")
        # Fallback: rule-based assessment
        analysis = _rule_based_ticket_assessment(state)

    duration_ms = (time.time() - start) * 1000
    logger.info(f"[TicketAgent] Done in {duration_ms:.0f}ms — condition: {analysis.get('operational_condition')}")

    return {
        **state,
        "ticket_analysis": {**analysis, "agent": "ticket_intelligence", "duration_ms": duration_ms},
        "agents_executed": state["agents_executed"] + ["ticket_intelligence"],
    }


def _rule_based_ticket_assessment(state: WorkflowState) -> Dict:
    """Fallback rule-based assessment when LLM is unavailable."""
    severity = 0
    observations = []

    temp_delta = state["process_temperature"] - state["air_temperature"]
    if temp_delta < 8:
        severity += 3
        observations.append("Low temperature differential — possible cooling issue")
    if state["tool_wear"] > 200:
        severity += 2
        observations.append(f"High tool wear: {state['tool_wear']} minutes")
    if state["rotational_speed"] < 1200 or state["rotational_speed"] > 2800:
        severity += 2
        observations.append(f"Rotational speed out of normal range: {state['rotational_speed']} RPM")
    if state["torque"] > 60:
        severity += 2
        observations.append(f"High torque: {state['torque']} Nm")

    if severity >= 6:
        condition = "CRITICAL"
    elif severity >= 3:
        condition = "DEGRADED"
    else:
        condition = "NORMAL"
        observations.append("All sensors within expected ranges")

    return {
        "operational_condition": condition,
        "severity_score": min(severity, 10),
        "primary_concern": observations[0] if observations else "No immediate concerns",
        "sensor_observations": observations,
        "requires_immediate_attention": severity >= 6,
    }


# ─────────────────────────────────────────────
# Agent 2: Risk Prediction Agent (Real ML)
# ─────────────────────────────────────────────

async def risk_agent(state: WorkflowState) -> WorkflowState:
    """
    Runs REAL ML models for failure prediction and type classification.
    XGBoost for binary failure prediction.
    LightGBM for failure type classification.
    No LLM involved — pure ML inference.
    """
    start = time.time()
    logger.info(f"[RiskAgent] Running ML predictions for {state['machine_id']}")

    kwargs = {
        "air_temperature": state["air_temperature"],
        "process_temperature": state["process_temperature"],
        "rotational_speed": state["rotational_speed"],
        "torque": state["torque"],
        "tool_wear": state["tool_wear"],
        "machine_type": state["machine_type"],
    }

    # Run both predictions (they're sync functions, not async)
    failure_result = predict_failure(**kwargs)
    type_result = predict_failure_type(**kwargs)

    risk_data = {
        **failure_result,
        "failure_type_prediction": type_result,
        "agent": "risk_prediction",
        "duration_ms": (time.time() - start) * 1000,
    }

    logger.info(
        f"[RiskAgent] Failure prob: {failure_result['failure_probability']:.3f} "
        f"| Risk: {failure_result['risk_level']}"
    )

    return {**state, "risk_prediction": risk_data, "agents_executed": state["agents_executed"] + ["risk_prediction"]}


# ─────────────────────────────────────────────
# Agent 3: KPI & Anomaly Detection Agent
# ─────────────────────────────────────────────

async def anomaly_agent(state: WorkflowState) -> WorkflowState:
    """
    Runs Isolation Forest anomaly detection.
    Also computes KPI metrics like efficiency and wear ratio.
    """
    start = time.time()
    logger.info(f"[AnomalyAgent] Running anomaly detection for {state['machine_id']}")

    kwargs = {
        "air_temperature": state["air_temperature"],
        "process_temperature": state["process_temperature"],
        "rotational_speed": state["rotational_speed"],
        "torque": state["torque"],
        "tool_wear": state["tool_wear"],
        "machine_type": state["machine_type"],
    }

    anomaly_result = detect_anomaly(**kwargs)

    # Compute some KPI metrics
    power = state["torque"] * state["rotational_speed"]
    temp_efficiency = (state["process_temperature"] - state["air_temperature"]) / state["air_temperature"]
    tool_wear_ratio = state["tool_wear"] / 300  # Normalize to max expected wear

    kpi_data = {
        "power_output": round(power, 2),
        "temperature_efficiency_ratio": round(temp_efficiency, 4),
        "tool_wear_ratio": round(min(tool_wear_ratio, 1.0), 3),
        "tool_wear_status": (
            "REPLACE" if state["tool_wear"] > 250
            else "WARNING" if state["tool_wear"] > 200
            else "OK"
        ),
        "speed_status": (
            "OUT_OF_RANGE" if state["rotational_speed"] < 1200 or state["rotational_speed"] > 2800
            else "NORMAL"
        ),
    }

    duration_ms = (time.time() - start) * 1000
    logger.info(f"[AnomalyAgent] Anomaly: {anomaly_result['is_anomaly']} | Severity: {anomaly_result['anomaly_severity']}")

    return {
        **state,
        "anomaly_detection": {**anomaly_result, "agent": "anomaly_detection", "duration_ms": duration_ms},
        "kpi_analysis": {**kpi_data, "agent": "kpi_monitoring"},
        "agents_executed": state["agents_executed"] + ["anomaly_detection", "kpi_monitoring"],
    }


# ─────────────────────────────────────────────
# Agent 4: Knowledge Intelligence Agent (RAG)
# ─────────────────────────────────────────────

async def knowledge_agent(state: WorkflowState) -> WorkflowState:
    """
    Retrieves relevant maintenance knowledge from the vector database.
    Then uses Gemini Flash to synthesize retrieved documents into actionable insights.
    """
    if not state.get("include_rag", True):
        return {**state, "knowledge_insights": None}

    start = time.time()
    logger.info(f"[KnowledgeAgent] Retrieving maintenance knowledge for {state['machine_id']}")

    # Build a context-aware search query from the state
    risk = state.get("risk_prediction", {})
    anomaly = state.get("anomaly_detection", {})

    failure_type = risk.get("failure_type_prediction", {}).get("predicted_failure_type", "unknown")
    query = (
        f"machine failure prevention {failure_type} "
        f"tool wear {state['tool_wear']} maintenance "
        f"temperature {state['air_temperature']}K rotational speed {state['rotational_speed']} RPM"
    )

    # Retrieve from vector DB
    retrieved_docs = await rag_pipeline.retrieve(query=query, top_k=5, score_threshold=0.25)

    if not retrieved_docs:
        return {
            **state,
            "knowledge_insights": {
                "retrieved_documents": [],
                "synthesis": "No relevant maintenance documents found in knowledge base.",
                "agent": "knowledge_intelligence",
            },
            "agents_executed": state["agents_executed"] + ["knowledge_intelligence"],
        }

    # Build context string for LLM
    context = "\n\n".join([
        f"[Source: {doc['source']} | Relevance: {doc['score']:.2f}]\n{doc['content']}"
        for doc in retrieved_docs
    ])

    system_prompt = """You are a manufacturing maintenance expert.
Given retrieved maintenance documentation, provide specific actionable insights.
Be concise and practical. Focus on what a technician needs to do right now."""

    user_message = f"""Machine State:
- Machine: {state['machine_id']} (Type {state['machine_type']})
- Risk Level: {risk.get('risk_level', 'UNKNOWN')}
- Failure Probability: {risk.get('failure_probability', 0):.1%}
- Anomaly Detected: {anomaly.get('is_anomaly', False)}
- Tool Wear: {state['tool_wear']} min

Retrieved Maintenance Documentation:
{context}

Provide 3-5 specific maintenance insights relevant to this machine's current condition."""

    try:
        synthesis = await call_llm(
            provider=settings.knowledge_agent_provider,
            model=settings.knowledge_agent_model,
            system=system_prompt,
            user_message=user_message,
            max_tokens=600,
        )
    except Exception as e:
        logger.error(f"[KnowledgeAgent] LLM synthesis failed: {e}")
        synthesis = f"Retrieved {len(retrieved_docs)} relevant documents. LLM synthesis unavailable."

    duration_ms = (time.time() - start) * 1000
    logger.info(f"[KnowledgeAgent] Done in {duration_ms:.0f}ms | Retrieved: {len(retrieved_docs)} docs")

    return {
        **state,
        "knowledge_insights": {
            "retrieved_documents": retrieved_docs,
            "synthesis": synthesis,
            "query_used": query,
            "agent": "knowledge_intelligence",
            "duration_ms": duration_ms,
        },
        "agents_executed": state["agents_executed"] + ["knowledge_intelligence"],
    }


# ─────────────────────────────────────────────
# Agent 5: Workflow Optimization Agent
# ─────────────────────────────────────────────

async def optimization_agent(state: WorkflowState) -> WorkflowState:
    """
    Generates prioritized maintenance recommendations.
    Uses Groq (Llama 3) for fast inference — this is the "fast classification" use case.
    """
    start = time.time()
    logger.info(f"[OptimizationAgent] Generating recommendations for {state['machine_id']}")

    risk = state.get("risk_prediction", {})
    anomaly = state.get("anomaly_detection", {})
    ticket = state.get("ticket_analysis", {})
    kpi = state.get("kpi_analysis", {})

    system_prompt = """You are a manufacturing workflow optimization expert.
Generate a prioritized list of maintenance actions.
Respond ONLY with a JSON array of strings. Each string is one specific action.
Example: ["URGENT: Replace tool - wear at 250 min exceeds limit", "Check coolant flow rate immediately"]
Maximum 5 recommendations. Be specific, actionable, and start each with priority: URGENT/HIGH/MEDIUM/LOW."""

    user_message = f"""Machine {state['machine_id']} Analysis Summary:
- Condition: {ticket.get('operational_condition', 'UNKNOWN')}
- Failure Probability: {risk.get('failure_probability', 0):.1%}
- Risk Level: {risk.get('risk_level', 'UNKNOWN')}
- Predicted Failure Type: {risk.get('failure_type_prediction', {}).get('predicted_failure_type', 'NONE')}
- Anomaly Detected: {anomaly.get('is_anomaly', False)} (Severity: {anomaly.get('anomaly_severity', 'NORMAL')})
- Tool Wear: {state['tool_wear']} min (Status: {kpi.get('tool_wear_status', 'UNKNOWN')})
- Speed Status: {kpi.get('speed_status', 'NORMAL')}
- Severity Score: {ticket.get('severity_score', 0)}/10

Generate prioritized maintenance recommendations:"""

    try:
        import json
        response = await call_llm(
            provider=settings.fast_classification_provider,
            model=settings.fast_classification_model,
            system=system_prompt,
            user_message=user_message,
            max_tokens=400,
        )
        clean = response.strip().strip("```json").strip("```").strip()
        recommendations = json.loads(clean)
        if not isinstance(recommendations, list):
            recommendations = [str(recommendations)]
    except Exception as e:
        logger.error(f"[OptimizationAgent] Error: {e}")
        recommendations = _rule_based_recommendations(state)

    duration_ms = (time.time() - start) * 1000
    logger.info(f"[OptimizationAgent] Generated {len(recommendations)} recommendations in {duration_ms:.0f}ms")

    return {
        **state,
        "recommendations": recommendations,
        "agents_executed": state["agents_executed"] + ["workflow_optimization"],
    }


def _rule_based_recommendations(state: WorkflowState) -> List[str]:
    """Fallback recommendations when LLM is unavailable."""
    recs = []
    if state["tool_wear"] > 250:
        recs.append("URGENT: Replace tool immediately — wear exceeds 250 min critical threshold")
    elif state["tool_wear"] > 200:
        recs.append("Schedule tool replacement within next 8 hours — approaching wear limit")

    temp_delta = state["process_temperature"] - state["air_temperature"]
    if temp_delta < 8:
        recs.append("Inspect cooling system — temperature differential below 8K normal minimum")

    if state["rotational_speed"] < 1200:
        recs.append(f"Investigate low rotational speed — {state['rotational_speed']} RPM below safe minimum of 1200")
    elif state["rotational_speed"] > 2800:
        recs.append(f"Reduce rotational speed — {state['rotational_speed']} RPM exceeds safe maximum of 2800")

    if state["torque"] > 65:
        recs.append(f"Check for mechanical obstruction — torque at {state['torque']} Nm is above normal range")

    if not recs:
        recs.append("Continue standard monitoring — all parameters within normal range")
        recs.append("Schedule next routine inspection per maintenance calendar")

    return recs


# ─────────────────────────────────────────────
# Agent 6: Communication Agent
# ─────────────────────────────────────────────

async def communication_agent(state: WorkflowState) -> WorkflowState:
    """
    Generates a human-readable executive summary of the full analysis.
    Uses Claude Haiku (fast, good at summarization) or fallback.
    """
    if not state.get("include_summary", True):
        return {**state, "executive_summary": None}

    start = time.time()
    logger.info(f"[CommunicationAgent] Generating summary for {state['machine_id']}")

    risk = state.get("risk_prediction", {})
    anomaly = state.get("anomaly_detection", {})
    recs = state.get("recommendations", [])
    ticket = state.get("ticket_analysis", {})

    system_prompt = """You are a manufacturing operations communication specialist.
Write a concise, professional summary for a plant manager.
Use plain language. No technical jargon. 3-4 sentences maximum.
State: current condition, key risk, and top recommended action."""

    user_message = f"""Write an executive summary for this machine analysis:

Machine: {state['machine_id']} | Type: {state['machine_type']}
Condition: {ticket.get('operational_condition', 'UNKNOWN')}
Failure Probability: {risk.get('failure_probability', 0):.1%}
Risk Level: {risk.get('risk_level', 'UNKNOWN')}
Anomaly: {'YES — ' + anomaly.get('anomaly_severity', '') if anomaly.get('is_anomaly') else 'No'}
Top Recommendation: {recs[0] if recs else 'Continue monitoring'}
Primary Concern: {ticket.get('primary_concern', 'None identified')}"""

    try:
        summary = await call_llm(
            provider=settings.communication_agent_provider,
            model=settings.communication_agent_model,
            system=system_prompt,
            user_message=user_message,
            max_tokens=256,
        )
    except Exception as e:
        logger.error(f"[CommunicationAgent] Error: {e}")
        # Fallback template-based summary
        summary = (
            f"Machine {state['machine_id']} is currently in "
            f"{ticket.get('operational_condition', 'UNKNOWN')} condition with a "
            f"{risk.get('failure_probability', 0):.1%} failure probability "
            f"({risk.get('risk_level', 'UNKNOWN')} risk). "
            f"Recommended action: {recs[0] if recs else 'Continue standard monitoring'}."
        )

    duration_ms = (time.time() - start) * 1000
    logger.info(f"[CommunicationAgent] Summary generated in {duration_ms:.0f}ms")

    return {
        **state,
        "executive_summary": summary,
        "agents_executed": state["agents_executed"] + ["communication"],
    }


# ─────────────────────────────────────────────
# Coordinator: Build the LangGraph Workflow
# ─────────────────────────────────────────────

def build_workflow() -> StateGraph:
    """
    Builds and compiles the LangGraph multi-agent workflow.

    Graph structure:
        ticket_agent → risk_agent → anomaly_agent → knowledge_agent
        → optimization_agent → communication_agent → END
    """
    graph = StateGraph(WorkflowState)

    # Register all agents as nodes
    graph.add_node("ticket_agent", ticket_agent)
    graph.add_node("risk_agent", risk_agent)
    graph.add_node("anomaly_agent", anomaly_agent)
    graph.add_node("knowledge_agent", knowledge_agent)
    graph.add_node("optimization_agent", optimization_agent)
    graph.add_node("communication_agent", communication_agent)

    # Define execution order (linear pipeline)
    graph.set_entry_point("ticket_agent")
    graph.add_edge("ticket_agent", "risk_agent")
    graph.add_edge("risk_agent", "anomaly_agent")
    graph.add_edge("anomaly_agent", "knowledge_agent")
    graph.add_edge("knowledge_agent", "optimization_agent")
    graph.add_edge("optimization_agent", "communication_agent")
    graph.add_edge("communication_agent", END)

    return graph.compile()


# Lazy-loaded graph — built on first use, not at import time
# This prevents import crashes from killing the whole app
_workflow_graph = None

def get_workflow_graph():
    global _workflow_graph
    if _workflow_graph is None:
        _workflow_graph = build_workflow()
    return _workflow_graph


async def run_workflow(
    machine_id: str,
    machine_type: str,
    air_temperature: float,
    process_temperature: float,
    rotational_speed: int,
    torque: float,
    tool_wear: int,
    include_rag: bool = True,
    include_summary: bool = True,
) -> WorkflowState:
    """
    Run the full multi-agent workflow for a machine reading.

    This is the main entry point called by the API route.
    Returns the completed workflow state.
    """
    initial_state: WorkflowState = {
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

    logger.info(f"Starting workflow for machine {machine_id}")
    final_state = await get_workflow_graph().ainvoke(initial_state)
    total_time = (time.time() - initial_state["start_time"]) * 1000
    logger.info(
        f"Workflow complete for {machine_id} | "
        f"Agents: {len(final_state['agents_executed'])} | "
        f"Total: {total_time:.0f}ms"
    )

    return final_state
