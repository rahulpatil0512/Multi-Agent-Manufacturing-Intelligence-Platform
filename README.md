# Multi-Agent Manufacturing Operations Intelligence Platform

An AI backend that predicts machine failures, catches abnormal sensor behavior, retrieves maintenance knowledge, and writes plant-manager-ready reports — by running 6 coordinated AI agents on top of real trained ML models, not just LLM guesses.

**Live demo (frontend):** [multiagentmanufacturing.lovable.app](https://multiagentmanufacturing.lovable.app)

## What it does

A manufacturing plant generates a constant stream of sensor readings — temperature, torque, tool wear, rotational speed. This platform turns that stream into action:

- Predicts machine failure probability before it happens, using real trained ML models (not an LLM guessing)
- Flags abnormal operating patterns with unsupervised anomaly detection
- Retrieves relevant guidance from a maintenance-document knowledge base (RAG)
- Runs a 6-agent LangGraph pipeline that turns raw numbers into a prioritized action list and a plain-English executive summary
- Streams the whole analysis live over WebSocket so a frontend can show agents working in real time

It's built to production shape — typed async Python, Docker Compose, Postgres, a full REST + WebSocket API — while still running end-to-end on a single laptop.

## Why it's structured this way

Most "AI for manufacturing" demos either bolt an LLM onto a spreadsheet, or hide behind a black-box model with no explanation. This platform keeps the two separate on purpose: **quantitative ML models do the actual prediction** (XGBoost, LightGBM, Isolation Forest — the numbers you'd trust in a safety-critical setting), and **LLM agents handle everything language-shaped** — reading tickets, searching documents, writing summaries a plant manager can act on without a data science background. Four LLM providers (Claude, GPT-4.1-mini, Gemini Flash, Groq/Llama 3) are wired in with automatic fallback, so a single provider outage doesn't take the system down.

## Architecture

```
Frontend (Lovable/React) ── HTTP + WebSocket ──▶ FastAPI Backend
                                                      │
                        ┌────────────────────────────┼─────────────────────────────┐
                        │                              │                              │
                 REST API                       WebSocket /ws/{id}          LangGraph Workflow
            /predict /workflow                                              (6 agents, in order)
            /knowledge /alerts
                        │                                                            │
        ┌───────────────┼───────────────┬────────────────┐          ┌────────────────┴────────────────┐
        ▼               ▼               ▼                ▼          │ 1. Ticket Intelligence (LLM)      │
   PostgreSQL        Redis          Qdrant          ML Models        │ 2. Risk Prediction (XGBoost)      │
   predictions/      cache        vector DB      XGBoost/LightGBM/   │ 3. Anomaly Detection (IsoForest)  │
   workflows/alerts                (RAG)          Isolation Forest   │ 4. Knowledge / RAG (LLM)          │
                                                                      │ 5. Workflow Optimization (LLM)    │
                                                                      │ 6. Communication / summary (LLM)  │
                                                                      └───────────────────────────────────┘
```

Four backing services run in Docker: PostgreSQL, Redis, Qdrant, and the FastAPI backend itself.

## The 6 agents

| # | Agent | Backing model | Job |
|---|-------|---------------|-----|
| 1 | Ticket Intelligence | GPT-4.1-mini | Classifies machine condition (NORMAL / DEGRADED / CRITICAL) and assigns a 0–10 severity score |
| 2 | Risk Prediction | XGBoost (no LLM) | Predicts failure probability and failure type — the core technical result |
| 3 | Anomaly Detection | Isolation Forest (no LLM) | Unsupervised detection of sensor patterns that don't match learned "normal" behavior |
| 4 | Knowledge Intelligence | Gemini Flash | Searches a vector DB of maintenance docs and synthesizes relevant guidance |
| 5 | Workflow Optimization | Groq / Llama 3 | Turns all prior agent output into a prioritized maintenance action list |
| 6 | Communication | Claude Haiku | Writes a jargon-free executive summary for a plant manager |

## The ML models

Trained on the [AI4I 2020 Predictive Maintenance dataset](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) (10,000 machine readings, ~3% failure rate — a genuinely imbalanced classification problem).

| Model | Algorithm | Task | Result |
|-------|-----------|------|--------|
| Failure Predictor | XGBoost (`scale_pos_weight` tuned for class imbalance) | Binary: will this machine fail? | ROC-AUC 0.974, F1 0.852 |
| Failure Type Classifier | LightGBM | Multi-class: which failure type (tool wear / heat / power / overstrain / random)? | Trained only on failure records |
| Anomaly Detector | Isolation Forest (unsupervised) | Flags sensor patterns unlike anything seen in training — no failure labels used | — |

Nine engineered features feed the models, including two physics-based ones: `power = torque × rotational_speed` and `tool_wear_torque = tool_wear × torque`.

## Tech stack

`Python` · `FastAPI` · `LangGraph` · `XGBoost` · `LightGBM` · `scikit-learn` (Isolation Forest) · `PostgreSQL` · `Redis` · `Qdrant` · `Docker Compose` · `WebSockets` · Claude / GPT-4.1-mini / Gemini Flash / Groq Llama 3

## Quick start

```bash
git clone <this-repo>
cd manufacturing-ai-platform
cp .env.example .env          # add at least one LLM API key (Groq's free tier is enough)
docker compose up --build     # starts Postgres, Redis, Qdrant, and the backend

cd backend
pip install -r requirements/requirements.txt
python -m app.ml.train_models --data data/raw/ai4i2020.csv   # ~10s, trains all 3 models
```

Then check `http://localhost:8000/health` (all services + models should show up) and `http://localhost:8000/docs` for interactive Swagger docs.

<details>
<summary><b>Full setup guide</b> (dataset download, per-OS Docker install, env vars, ingesting documents, troubleshooting)</summary>

**1. Get the dataset.** Download [AI4I 2020 Predictive Maintenance](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) and place `ai4i2020.csv` at `backend/data/raw/ai4i2020.csv`.

**2. Configure environment.** `cp .env.example .env`, then add at least one LLM key — Groq and Gemini both have free tiers, so you can run the whole system without paying for anything. If you only have Groq, set every `*_PROVIDER` variable to `groq` and every `*_MODEL` to `llama3-8b-8192`.

**3. Install Docker Desktop** (Mac/Windows) or `docker.io`/`docker-compose` (Ubuntu). Windows users: enable WSL2 integration.

**4. Start services:** `docker compose up --build` — brings up Postgres, Redis, Qdrant, and the backend. Verify with `curl http://localhost:8000/health`.

**5. Train models:** `pip install -r requirements/requirements.txt && python -m app.ml.train_models --data data/raw/ai4i2020.csv`, then `docker compose restart backend` so it picks up the new model files.

**6. Ingest maintenance documents** (three examples are bundled): `curl -X POST "http://localhost:8000/knowledge/ingest?directory=docs/maintenance_docs"`.

**Run tests:** `pytest tests/test_ml.py -v` (no Docker needed) and `pytest tests/test_api.py -v` (needs the stack running).

**Common issues**
| Symptom | Fix |
|---|---|
| `ML models not loaded` | Training script hasn't been run yet, or backend wasn't restarted after training |
| Port already in use | Another process holds 8000/5432/6379/6333 — remap the port in `docker-compose.yml` |
| Qdrant not storing documents | `curl http://localhost:6333/healthz` should return OK; if not, `docker compose restart qdrant` |
| LLM calls failing | Check `.env` keys are valid and `docker compose up --build` was re-run after editing `.env` — the system falls back to rule-based logic either way |

</details>

## API at a glance

| Endpoint | What it does |
|----------|---------------|
| `POST /predict/failure` | Failure probability + risk level for one machine reading |
| `POST /predict/failure-type` | Which failure type, with per-class probabilities |
| `POST /predict/anomaly` | Anomaly score + severity |
| `POST /workflow/run` | Runs the full 6-agent pipeline, returns predictions, RAG insights, and an executive summary |
| `GET /ws/{workflow_id}` | WebSocket stream of each agent as it runs |
| `POST /knowledge/search` | Semantic search over the maintenance document store |
| `GET /alerts` / `PATCH /alerts/{id}/resolve` | Auto-generated alerts for high-risk predictions |

<details>
<summary><b>Full API reference</b> (request/response shapes, WebSocket events, frontend integration)</summary>

**`POST /predict/failure`**
```json
// request
{"machine_id": "M-001", "machine_type": "M", "air_temperature": 298.5,
 "process_temperature": 309.0, "rotational_speed": 1500, "torque": 42.5, "tool_wear": 120}
// response
{"machine_id": "M-001", "failure_probability": 0.0312, "failure_predicted": false,
 "risk_level": "LOW", "confidence": 0.9688, "model_version": "1.0.0"}
```
`risk_level`: `LOW | MEDIUM | HIGH | CRITICAL`

**`POST /workflow/run`** — runs all 6 agents and returns `ticket_analysis`, `risk_prediction`, `anomaly_detection`, `knowledge_insights`, `kpi_analysis`, `recommendations`, and `executive_summary` in one response (typically 5–30s depending on LLM latency).

**WebSocket `ws://localhost:8000/ws/{workflow_id}`** — connect first, then `POST /workflow/run` with the same `workflow_id` to stream live agent progress:
```json
{"event_type": "agent_step", "agent_name": "risk_prediction",
 "message": "Running ML failure prediction models", "data": {"status": "running"}}
```
Event types: `workflow_started` → `agent_step` (×6) → `workflow_complete` | `error`.

**Frontend integration** — CORS is preconfigured for `localhost:3000`/`5173`; the deployed frontend (Lovable/React) talks to this backend over `VITE_API_BASE_URL` / `VITE_WS_BASE_URL`. Recommended pages: an operations dashboard (machine cards colored by risk level, refreshed via `POST /predict/full` on an interval), a machine analysis view driving `POST /workflow/run` with live WebSocket progress, and an alerts table backed by `GET /alerts`.

</details>

## Future improvements

Honest list of what a production version would still need: Alembic migrations (tables are currently `CREATE IF NOT EXISTS`), MLflow-based model versioning, a Celery/Redis retraining pipeline as new data accumulates, JWT auth, Redis-cached predictions, and Prometheus/Grafana monitoring.

## Disclaimer

Built as a personal/portfolio project to demonstrate a production-shaped multi-agent architecture. Not deployed against real plant hardware.
