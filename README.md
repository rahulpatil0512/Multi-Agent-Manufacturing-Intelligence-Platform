# Multi-Agent Manufacturing Operations Intelligence Platform

> An enterprise-grade AI backend that predicts machine failures, detects anomalies, retrieves maintenance knowledge, and orchestrates multiple AI agents — all running on a student laptop.

---

## Table of Contents

1. [What This Project Does](#1-what-this-project-does)
2. [Architecture Overview](#2-architecture-overview)
3. [The 6 AI Agents Explained](#3-the-6-ai-agents-explained)
4. [The ML Models Explained](#4-the-ml-models-explained)
5. [Project Folder Structure](#5-project-folder-structure)
6. [Prerequisites — What You Need Installed](#6-prerequisites)
7. [Step 1 — Download the Dataset](#7-step-1--download-the-dataset)
8. [Step 2 — Set Up Your Environment Variables](#8-step-2--set-up-environment-variables)
9. [Step 3 — Install Docker](#9-step-3--install-docker)
10. [Step 4 — Start All Services](#10-step-4--start-all-services)
11. [Step 5 — Train the ML Models](#11-step-5--train-the-ml-models)
12. [Step 6 — Ingest Maintenance Documents](#12-step-6--ingest-maintenance-documents)
13. [Using the API](#13-using-the-api)
14. [Swagger API Documentation](#14-swagger-api-documentation)
15. [WebSocket Live Streaming](#15-websocket-live-streaming)
16. [Running Tests](#16-running-tests)
17. [How to Stop the Project](#17-how-to-stop-the-project)
18. [Troubleshooting](#18-troubleshooting)
19. [Common Beginner Mistakes](#19-common-beginner-mistakes)
20. [Demo Workflow — Full Example](#20-demo-workflow)
21. [Future Improvements](#21-future-improvements)
22. [Frontend Integration Guide](#22-frontend-integration-guide)

---

## 1. What This Project Does

This platform acts as an AI brain for a manufacturing plant. It:

- **Monitors** machine sensor data (temperature, speed, torque, tool wear)
- **Predicts** machine failures before they happen using real ML models
- **Detects** abnormal machine behavior using anomaly detection
- **Retrieves** relevant maintenance knowledge from a document database
- **Orchestrates** multiple AI agents that each do a specific job
- **Streams** live analysis updates to a frontend via WebSocket
- **Generates** human-readable maintenance recommendations

The backend is built to production standards: typed Python, async/await, Docker, PostgreSQL, proper error handling, and a complete REST API ready for a frontend to connect to.

---

## 2. Architecture Overview

```
                    ┌─────────────────────────────────────────┐
                    │           Frontend (future)              │
                    │     Built separately using Lovable       │
                    └──────────────┬──────────────────────────┘
                                   │ HTTP + WebSocket
                    ┌──────────────▼──────────────────────────┐
                    │         FastAPI Backend                  │
                    │    app/main.py — Entry Point             │
                    └───┬──────────┬──────────┬───────────────┘
                        │          │          │
           ┌────────────▼──┐  ┌────▼──────┐  ┌▼─────────────────┐
           │  REST API     │  │ WebSocket │  │  LangGraph        │
           │  /predict     │  │ /ws/{id}  │  │  Multi-Agent      │
           │  /workflow    │  └───────────┘  │  Workflow         │
           │  /knowledge   │                 └──────┬────────────┘
           │  /alerts      │                        │
           └────────────┬──┘         ┌──────────────▼────────────┐
                        │            │  6 Agents in sequence:    │
                        │            │  1. Ticket Intelligence   │
                        │            │  2. Risk Prediction (ML)  │
                        │            │  3. Anomaly Detection     │
                        │            │  4. Knowledge/RAG         │
                        │            │  5. Optimization          │
                        │            │  6. Communication         │
                        │            └──────────────────────────┘
                        │
        ┌───────────────┼────────────────────────────────────┐
        │               │                                    │
  ┌─────▼──────┐  ┌─────▼──────┐  ┌──────────┐  ┌─────────▼──────┐
  │ PostgreSQL │  │   Redis    │  │  Qdrant  │  │  ML Models     │
  │ Predictions│  │   Cache    │  │  Vector  │  │  XGBoost       │
  │ Workflows  │  │            │  │   DB     │  │  LightGBM      │
  │ Alerts     │  │            │  │          │  │  IsolForest    │
  └────────────┘  └────────────┘  └──────────┘  └────────────────┘
```

**Four backing services run in Docker:**
- **PostgreSQL** — stores predictions, workflow logs, alerts
- **Redis** — caching layer
- **Qdrant** — vector database for semantic document search (RAG)
- **FastAPI backend** — the main application

**Multiple LLM providers:**
- Claude (Anthropic) — coordinator and summary writing
- GPT-4.1-mini (OpenAI) — machine condition analysis
- Gemini Flash (Google) — knowledge synthesis
- Llama 3 via Groq (free) — fast recommendations

If any provider is unavailable, the system falls back automatically.

---

## 3. The 6 AI Agents Explained

Each "agent" is a function that receives machine data, does one specific job, and passes results to the next agent. They run in order using LangGraph as the orchestration framework.

### Agent 1: Ticket Intelligence Agent
**LLM:** GPT-4.1-mini  
**Job:** Reads raw sensor values and classifies the machine's operational condition as NORMAL, DEGRADED, or CRITICAL. Assigns a severity score 0–10.  
**Why this LLM:** Fast, cheap, good at structured JSON extraction.

### Agent 2: Risk Prediction Agent
**ML Models:** XGBoost + LightGBM (NO LLM)  
**Job:** Runs trained machine learning models to predict failure probability and failure type. This is the core technical demonstration.  
**Key point:** This is REAL ML inference, not an LLM guessing.

### Agent 3: KPI & Anomaly Detection Agent
**ML Model:** Isolation Forest (NO LLM)  
**Job:** Runs anomaly detection to find unusual patterns in sensor readings. Also computes operational KPIs like power output and tool wear ratio.  
**Key point:** Unsupervised ML — it learned what "normal" looks like and flags anything different.

### Agent 4: Knowledge Intelligence Agent
**LLM:** Gemini Flash  
**Job:** Searches a vector database of maintenance documents for relevant guidance. Synthesizes findings into specific recommendations.  
**Why this LLM:** Fast retrieval and summarization at low cost.

### Agent 5: Workflow Optimization Agent
**LLM:** Groq (Llama 3)  
**Job:** Takes all previous outputs and generates a prioritized list of maintenance actions.  
**Why this LLM:** Ultra-fast inference via Groq's optimized hardware. Free tier available.

### Agent 6: Communication Agent
**LLM:** Claude Haiku  
**Job:** Writes a plain-language executive summary for a plant manager. No technical jargon.  
**Why this LLM:** Claude excels at clear, professional writing.

---

## 4. The ML Models Explained

### What dataset is used?
**AI4I 2020 Predictive Maintenance Dataset** from Kaggle.  
10,000 rows. Each row = one machine operation reading.  
Fields: air temperature, process temperature, rotational speed, torque, tool wear, machine failure label, failure type.

### Model 1: Failure Predictor (XGBoost)
- **Type:** Binary classification (will this machine fail? yes/no)
- **Algorithm:** XGBoost — a gradient boosting tree algorithm, industry standard for tabular data
- **Output:** Probability 0.0–1.0 and risk level (LOW/MEDIUM/HIGH/CRITICAL)
- **Challenge handled:** The dataset is imbalanced — only ~3% of records are failures. XGBoost's `scale_pos_weight` parameter corrects for this.

### Model 2: Failure Type Classifier (LightGBM)
- **Type:** Multi-class classification (which type of failure?)
- **Algorithm:** LightGBM — similar to XGBoost but faster on large datasets
- **Output:** One of: TWF (tool wear), HDF (heat), PWF (power), OSF (overstrain), RNF (random), or NONE
- **Only trains on failure records** — because classifying failure type only makes sense when a failure occurred.

### Model 3: Anomaly Detector (Isolation Forest)
- **Type:** Unsupervised anomaly detection (no labels needed)
- **Algorithm:** Isolation Forest — randomly partitions data; anomalies are isolated faster than normal points
- **Output:** Anomaly score (more negative = more anomalous) and severity level
- **Key difference from Models 1 & 2:** This one does NOT use the failure labels during training. It learns what normal machine operation looks like, then flags anything different.

### Engineered Features
The raw sensor values are converted to these 9 features before feeding to models:
1. `air_temperature` — raw value
2. `process_temperature` — raw value
3. `rotational_speed` — raw value
4. `torque` — raw value
5. `tool_wear` — raw value
6. `machine_type_encoded` — L=0, M=1, H=2
7. `temp_diff` — process_temp minus air_temp (important failure indicator)
8. `power` — torque × rotational_speed (physics-based feature)
9. `tool_wear_torque` — tool_wear × torque (overstrain indicator)

---

## 5. Project Folder Structure

```
manufacturing-ai-platform/
│
├── .env.example              ← Copy this to .env and fill in your API keys
├── docker-compose.yml        ← Starts all 4 Docker services
│
├── docker/
│   └── Dockerfile            ← How to build the backend container
│
├── docs/
│   └── maintenance_docs/     ← Maintenance documents for RAG (add your own here)
│       ├── predictive_maintenance_guide.md
│       ├── failure_response_sops.md
│       └── machine_specifications.md
│
└── backend/
    ├── app/
    │   ├── main.py           ← FastAPI app — starts here
    │   ├── agents/
    │   │   └── workflow.py   ← All 6 agents + LangGraph orchestration
    │   ├── api/
    │   │   └── routes/
    │   │       ├── health.py        ← /health endpoints
    │   │       ├── predictions.py   ← /predict endpoints
    │   │       └── workflows.py     ← /workflow, /knowledge, /alerts, /ws
    │   ├── core/
    │   │   ├── config.py     ← All settings from .env
    │   │   ├── logging.py    ← Structured logging setup
    │   │   └── llm_client.py ← Unified LLM interface + fallback logic
    │   ├── db/
    │   │   └── models.py     ← PostgreSQL tables (SQLAlchemy)
    │   ├── ml/
    │   │   ├── train_models.py  ← Run this ONCE to train models
    │   │   └── inference.py     ← Load models + run predictions
    │   ├── rag/
    │   │   └── pipeline.py   ← Document ingestion + vector search
    │   ├── schemas/
    │   │   └── api_schemas.py ← All request/response types (Pydantic)
    │   └── websocket/
    │       └── manager.py    ← WebSocket connection + streaming
    │
    ├── data/
    │   └── raw/              ← Put ai4i2020.csv here
    ├── models/               ← Trained models saved here after training
    ├── tests/
    │   ├── test_api.py       ← API tests
    │   └── test_ml.py        ← ML inference tests
    └── requirements/
        └── requirements.txt
```

---

## 6. Prerequisites

Before you start, you need these installed on your laptop:

### Required
- **Docker Desktop** — runs all services (PostgreSQL, Redis, Qdrant, the backend)
  - Download: https://www.docker.com/products/docker-desktop
  - Windows users: enable WSL2 integration during install
- **Python 3.11+** — only needed for training ML models locally
  - Download: https://www.python.org/downloads/
- **Git** — to clone the project (you probably already have this)

### Recommended
- **DBeaver** or **TablePlus** — free GUI to see PostgreSQL data
- **Postman** or **Insomnia** — free GUI to test APIs (or just use the built-in Swagger UI at /docs)

### LLM API Keys (at least 1 required for agent workflows)
You need at least one of these. The cheapest/free option is Groq:

| Provider | Free Tier? | Get Key At |
|---|---|---|
| Groq | ✅ Yes — generous free tier | https://console.groq.com |
| Anthropic | ❌ Pay-per-use | https://console.anthropic.com |
| OpenAI | ❌ Pay-per-use | https://platform.openai.com |
| Google Gemini | ✅ Free tier available | https://aistudio.google.com |

**If you only have Groq:** Edit `.env` and set all `*_PROVIDER` variables to `groq` and all `*_MODEL` variables to `llama3-8b-8192`. The system will use Groq for everything.

---

## 7. Step 1 — Download the Dataset

1. Go to: https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020
2. Click **Download** (you need a free Kaggle account)
3. Unzip the downloaded file
4. Find the file named `ai4i2020.csv`
5. Copy it to: `backend/data/raw/ai4i2020.csv`

**Expected result:**
```
backend/data/raw/ai4i2020.csv   ← file must be here
```

To verify the file is correct, open it in Excel or a text editor.
You should see columns like:
```
UDI,Product ID,Type,Air temperature [K],Process temperature [K],...
```

---

## 8. Step 2 — Set Up Environment Variables

Environment variables are settings the app reads at startup — like API keys and database passwords. They live in a `.env` file.

**Step 1:** Copy the example file:
```bash
# On Mac/Linux:
cp .env.example .env

# On Windows (Command Prompt):
copy .env.example .env

# On Windows (PowerShell):
Copy-Item .env.example .env
```

**Step 2:** Open `.env` in any text editor (Notepad, VS Code, etc.)

**Step 3:** Fill in your API keys. Find these lines and replace the placeholder values:

```
# Replace with your actual Groq key (free at console.groq.com):
GROQ_API_KEY=gsk_your_actual_key_here

# If you have Anthropic:
ANTHROPIC_API_KEY=sk-ant-your_key_here

# If you have OpenAI:
OPENAI_API_KEY=sk-your_key_here

# If you have Google Gemini:
GEMINI_API_KEY=your_key_here
```

**Step 4:** If you ONLY have Groq, also change these lines so all agents use Groq:
```
COORDINATOR_PROVIDER=groq
COORDINATOR_MODEL=llama3-8b-8192

TICKET_AGENT_PROVIDER=groq
TICKET_AGENT_MODEL=llama3-8b-8192

KNOWLEDGE_AGENT_PROVIDER=groq
KNOWLEDGE_AGENT_MODEL=llama3-8b-8192

COMMUNICATION_AGENT_PROVIDER=groq
COMMUNICATION_AGENT_MODEL=llama3-8b-8192

FAST_CLASSIFICATION_PROVIDER=groq
FAST_CLASSIFICATION_MODEL=llama3-8b-8192
```

**Leave all database settings as they are** — the Docker setup handles those automatically.

---

## 9. Step 3 — Install Docker

### Mac
1. Download Docker Desktop from https://www.docker.com/products/docker-desktop
2. Open the downloaded `.dmg` file and drag Docker to Applications
3. Open Docker from Applications
4. Wait for the whale icon in your menu bar to stop animating (Docker is starting)
5. Open Terminal and run: `docker --version`
   - Expected output: `Docker version 24.x.x, build ...`

### Windows
1. Download Docker Desktop from https://www.docker.com/products/docker-desktop
2. Run the installer
3. During install, check "Use WSL 2 instead of Hyper-V" (recommended)
4. Restart your computer when prompted
5. Open Docker Desktop from the Start menu
6. Wait for it to say "Docker Desktop is running"
7. Open Command Prompt or PowerShell and run: `docker --version`

### Linux (Ubuntu)
```bash
sudo apt-get update
sudo apt-get install docker.io docker-compose
sudo usermod -aG docker $USER
# Log out and log back in
docker --version
```

**What is Docker?** Think of Docker as a way to run multiple mini-computers inside your laptop. Each service (PostgreSQL, Redis, etc.) runs in its own isolated container. You don't need to install PostgreSQL on your laptop — Docker runs it for you.

---

## 10. Step 4 — Start All Services

Open a terminal and navigate to the project root folder (where `docker-compose.yml` is):

```bash
cd manufacturing-ai-platform
```

Start everything:
```bash
docker compose up --build
```

**What this does:**
1. Downloads the base Docker images (first time only, takes 2-5 minutes)
2. Builds the backend application image
3. Starts PostgreSQL, Redis, Qdrant, and the FastAPI backend
4. Creates all database tables automatically
5. Loads ML models (if trained)
6. Ingests maintenance documents into Qdrant (if knowledge base is empty)

**Expected output (last few lines when ready):**
```
manufacturing_backend  | INFO | Manufacturing AI Platform is ready!
manufacturing_backend  | INFO | API docs: http://localhost:8000/docs
manufacturing_backend  | INFO | Health:   http://localhost:8000/health
```

**Verify it's working:**

Open your browser and go to: http://localhost:8000/health

You should see:
```json
{
  "status": "healthy",
  "version": "1.0.0",
  ...
}
```

Also open: http://localhost:8000/docs

You should see the Swagger API documentation page.

**Note:** Leave this terminal window open. The services run in the foreground.
To run in the background (detached mode): `docker compose up --build -d`

---

## 11. Step 5 — Train the ML Models

**Important:** The backend starts without ML models and returns a 503 error for predictions until you train them. This is by design — training happens once on your laptop, not at every startup.

Open a **second terminal** (keep the Docker terminal running).

Navigate to the backend folder:
```bash
cd manufacturing-ai-platform/backend
```

Install Python dependencies:
```bash
pip install -r requirements/requirements.txt
```

> **Note:** This installs XGBoost, LightGBM, scikit-learn, and other ML libraries. Takes 2-4 minutes.

Run the training script:
```bash
python -m app.ml.train_models --data data/raw/ai4i2020.csv
```

**Expected output:**
```
2024-01-01 12:00:00 | INFO | Loading dataset from: data/raw/ai4i2020.csv
2024-01-01 12:00:01 | INFO | Dataset loaded: 10000 rows, 14 columns
2024-01-01 12:00:01 | INFO | Failure rate: 3.39%
2024-01-01 12:00:01 | INFO | Training XGBoost failure predictor...
2024-01-01 12:00:05 | INFO | Failure Predictor Results:
2024-01-01 12:00:05 | INFO |   ROC-AUC:  0.9743
2024-01-01 12:00:05 | INFO |   F1 Score: 0.8521
2024-01-01 12:00:06 | INFO | Training LightGBM failure type classifier...
2024-01-01 12:00:07 | INFO | Training Isolation Forest anomaly detector...
2024-01-01 12:00:10 | INFO | ✅ Training complete! All models saved to: models/
```

**After training, verify models were saved:**
```bash
ls models/
```
Expected:
```
anomaly_detector.pkl
failure_predictor.pkl
failure_type_classifier.pkl
feature_metadata.pkl
feature_scaler.pkl
label_encoder.pkl
```

**Restart the backend to load the new models:**
```bash
# In the Docker terminal, press Ctrl+C to stop, then:
docker compose up --build
```

Or if running in detached mode:
```bash
docker compose restart backend
```

**Verify models loaded:**
```
GET http://localhost:8000/health
```
Look for:
```json
"ml_models_loaded": {
  "failure_predictor": true,
  "failure_type_model": true,
  "anomaly_detector": true
}
```

---

## 12. Step 6 — Ingest Maintenance Documents

The RAG (knowledge retrieval) system needs documents to search through. Three example documents are already included in `docs/maintenance_docs/`. They get ingested automatically when the backend starts if the knowledge base is empty.

To **manually trigger** ingestion (or to ingest after adding new documents):

```bash
curl -X POST "http://localhost:8000/knowledge/ingest?directory=docs/maintenance_docs"
```

Expected response:
```json
{
  "message": "Ingestion complete. Stored 87 chunks from 3 documents.",
  "documents": {
    "predictive_maintenance_guide.md": 31,
    "failure_response_sops.md": 28,
    "machine_specifications.md": 28
  },
  "total_chunks": 87
}
```

**To add your own documents:**
1. Copy `.txt`, `.md`, or `.pdf` files to `docs/maintenance_docs/`
2. Run the ingest command above
3. They'll be embedded and stored in Qdrant automatically

**Check knowledge base stats:**
```bash
curl http://localhost:8000/knowledge/stats
```

---

## 13. Using the API

The base URL for all requests is: `http://localhost:8000`

All API endpoints and their documentation are available at: http://localhost:8000/docs

### Quick Test — Is ML Working?

```bash
curl -X POST "http://localhost:8000/predict/failure" \
  -H "Content-Type: application/json" \
  -d '{
    "machine_id": "M-001",
    "machine_type": "M",
    "air_temperature": 298.5,
    "process_temperature": 309.0,
    "rotational_speed": 1500,
    "torque": 42.5,
    "tool_wear": 120
  }'
```

Expected response:
```json
{
  "machine_id": "M-001",
  "failure_probability": 0.0312,
  "failure_predicted": false,
  "risk_level": "LOW",
  "confidence": 0.9688,
  "features_used": ["air_temperature", "process_temperature", ...],
  "model_version": "1.0.0"
}
```

### High-Risk Machine Test

```bash
curl -X POST "http://localhost:8000/predict/failure" \
  -H "Content-Type: application/json" \
  -d '{
    "machine_id": "M-002",
    "machine_type": "L",
    "air_temperature": 302.0,
    "process_temperature": 309.0,
    "rotational_speed": 1300,
    "torque": 68.0,
    "tool_wear": 240
  }'
```

This should return HIGH or CRITICAL risk.

### Run Full Agent Workflow

```bash
curl -X POST "http://localhost:8000/workflow/run" \
  -H "Content-Type: application/json" \
  -d '{
    "machine_data": {
      "machine_id": "M-003",
      "machine_type": "M",
      "air_temperature": 301.0,
      "process_temperature": 308.5,
      "rotational_speed": 1400,
      "torque": 55.0,
      "tool_wear": 195
    },
    "include_rag": true,
    "include_summary": true
  }'
```

This runs all 6 agents and returns the complete analysis. Takes 5-30 seconds depending on LLM response times.

### Search Maintenance Knowledge

```bash
curl -X POST "http://localhost:8000/knowledge/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What causes heat dissipation failure?",
    "top_k": 3
  }'
```

---

## 14. Swagger API Documentation

FastAPI automatically generates interactive API documentation.

Open your browser: **http://localhost:8000/docs**

From here you can:
- See every API endpoint with its description
- See the exact request and response format
- Click "Try it out" to run real API calls directly in the browser — no Postman needed

There's also an alternative docs style at: http://localhost:8000/redoc

---

## 15. WebSocket Live Streaming

The WebSocket endpoint allows you to receive live updates as each agent runs.

**WebSocket URL:** `ws://localhost:8000/ws/{workflow_id}`

**How to use:**
1. Choose a workflow ID (any UUID string)
2. Connect to the WebSocket FIRST
3. Then call POST /workflow/run with the same workflow_id

**Test with browser JavaScript (paste in browser console):**
```javascript
const workflowId = "demo-workflow-001";
const ws = new WebSocket(`ws://localhost:8000/ws/${workflowId}`);

ws.onopen = () => {
  console.log("Connected! Starting workflow...");

  // Start the workflow after connecting
  fetch("http://localhost:8000/workflow/run", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({
      machine_data: {
        machine_id: "M-001",
        machine_type: "M",
        air_temperature: 298.5,
        process_temperature: 309.0,
        rotational_speed: 1500,
        torque: 42.5,
        tool_wear: 120
      },
      include_rag: true,
      include_summary: true
    })
  });
};

ws.onmessage = (event) => {
  const data = JSON.parse(event.data);
  console.log(`[${data.event_type}] ${data.message}`);
  if (data.data) console.log("Data:", data.data);
};

ws.onclose = () => console.log("WebSocket closed");
```

**Events you will receive:**
```
[workflow_started] Starting analysis for machine M-001
[agent_step] Analyzing machine condition and severity        ← ticket_agent running
[agent_step] ticket_intelligence completed
[agent_step] Running ML failure prediction models            ← risk_agent running
[agent_step] risk_prediction completed
[agent_step] Detecting operational anomalies
[agent_step] anomaly_detection completed
[agent_step] Retrieving maintenance knowledge
[agent_step] knowledge_intelligence completed
[agent_step] Generating maintenance recommendations
[agent_step] workflow_optimization completed
[agent_step] Writing executive summary
[agent_step] communication completed
[workflow_complete] Analysis complete for machine M-001
```

**WebSocket event structure:**
```json
{
  "event_type": "agent_step",
  "workflow_id": "demo-workflow-001",
  "agent_name": "risk_prediction",
  "message": "Running ML failure prediction models",
  "data": {"status": "running"},
  "timestamp": "2024-01-01T12:00:00"
}
```

---

## 16. Running Tests

```bash
cd backend

# Run all tests
pytest tests/ -v

# Run only API tests
pytest tests/test_api.py -v

# Run only ML tests (no Docker required)
pytest tests/test_ml.py -v

# Run with output shown
pytest tests/ -v -s
```

**Note:** API tests require the Docker services to be running. ML unit tests work without Docker.

---

## 17. How to Stop the Project

**Stop but keep all data:**
```bash
docker compose down
```
Data in PostgreSQL and Qdrant is preserved. Next `docker compose up` continues where you left off.

**Stop and delete all data (full reset):**
```bash
docker compose down -v
```
The `-v` flag removes the Docker volumes (all database data). Use this if you want a completely fresh start.

**Stop a single service:**
```bash
docker compose stop backend
docker compose stop postgres
```

**Restart a single service:**
```bash
docker compose restart backend
```

---

## 18. Troubleshooting

### "Port already in use" error
Another application is using port 8000, 5432, 6379, or 6333.

**Find and stop it:**
```bash
# Find what's using port 8000
lsof -i :8000        # Mac/Linux
netstat -ano | findstr :8000   # Windows

# Or just change the port in docker-compose.yml:
ports:
  - "8001:8000"   # Use 8001 instead of 8000
```

### Backend shows "ML models not loaded"
You haven't run the training script yet, or the models directory isn't mounted correctly.

1. Check models exist: `ls backend/models/`
2. If empty: run `python -m app.ml.train_models --data data/raw/ai4i2020.csv`
3. Restart backend: `docker compose restart backend`

### "Connection refused" to PostgreSQL
PostgreSQL container isn't ready yet. Wait 30 seconds and retry. Check with:
```bash
docker compose ps
```
All services should show `healthy` or `running`.

### Docker "no space left on device"
Clean up old Docker images:
```bash
docker system prune -a
```
**Warning:** This removes all unused images. Run `docker compose pull` before `docker compose up` to re-download.

### Training script fails with "Missing columns"
Your CSV file has different column names. Open the CSV and check what the columns are called. Common variation: some versions use lowercase column names.

The training script handles most variations automatically, but if it still fails, open `backend/app/ml/train_models.py` and check the `column_aliases` dictionary at the top of `load_and_validate_data()`.

### LLM calls failing / No API key errors
- Check your `.env` file has valid API keys
- Make sure you ran `docker compose up --build` AFTER editing `.env`
- The system works without LLM keys — agents fall back to rule-based logic
- Check which providers are available: `GET /health/detailed`

### Qdrant not storing documents
Check Qdrant is running:
```bash
curl http://localhost:6333/healthz
```
Should return `{"title":"qdrant - vector search engine"}`.

If it's down: `docker compose restart qdrant`

### Backend won't start — import errors
This usually means a Python package is missing. Since the backend runs in Docker, rebuild it:
```bash
docker compose up --build
```
The `--build` flag forces Docker to reinstall Python packages.

---

## 19. Common Beginner Mistakes

**Mistake 1: Editing `.env.example` instead of `.env`**
The `.env.example` file is a template — the app doesn't read it. Always copy it to `.env` first.

**Mistake 2: Running `docker compose` without being in the right folder**
`docker-compose.yml` must be in the current directory. Check with `ls` or `dir` to confirm.

**Mistake 3: Not rebuilding after code changes**
If you edit Python files, Docker doesn't automatically reload them. Run:
```bash
docker compose up --build
```

**Mistake 4: Training models and forgetting to restart the backend**
Models are loaded at startup. After training, restart: `docker compose restart backend`

**Mistake 5: Using `localhost` for database host inside Docker**
Inside Docker, services talk to each other by service name, not `localhost`. The `docker-compose.yml` already overrides this — don't change it.

**Mistake 6: Trying to run the backend outside Docker without dependencies**
The training script runs locally, but the backend itself runs inside Docker. You don't need to install FastAPI, PostgreSQL, etc. on your laptop.

**Mistake 7: Wrong dataset file name**
The training script expects `data/raw/ai4i2020.csv`. If your Kaggle download has a different name, rename it or pass the correct path with `--data`.

---

## 20. Demo Workflow

Here's a complete end-to-end demo you can run to show the system working.

**Step 1: Health check**
```bash
curl http://localhost:8000/health
```

**Step 2: Predict failure for a normal machine**
```bash
curl -X POST http://localhost:8000/predict/failure \
  -H "Content-Type: application/json" \
  -d '{"machine_id":"DEMO-001","machine_type":"M","air_temperature":298.5,"process_temperature":309.0,"rotational_speed":1500,"torque":42.5,"tool_wear":120}'
```
Expected: LOW risk, ~3% failure probability

**Step 3: Predict failure for a high-risk machine**
```bash
curl -X POST http://localhost:8000/predict/failure \
  -H "Content-Type: application/json" \
  -d '{"machine_id":"DEMO-002","machine_type":"L","air_temperature":302.0,"process_temperature":309.5,"rotational_speed":1280,"torque":67.0,"tool_wear":245}'
```
Expected: HIGH or CRITICAL risk, >50% failure probability

**Step 4: Detect anomaly**
```bash
curl -X POST http://localhost:8000/predict/anomaly \
  -H "Content-Type: application/json" \
  -d '{"machine_id":"DEMO-003","machine_type":"M","air_temperature":312.0,"process_temperature":309.0,"rotational_speed":3200,"torque":10.0,"tool_wear":5}'
```
Expected: Anomaly detected (very unusual temperature + speed combination)

**Step 5: Search maintenance knowledge**
```bash
curl -X POST http://localhost:8000/knowledge/search \
  -H "Content-Type: application/json" \
  -d '{"query":"tool wear failure prevention maintenance","top_k":3}'
```

**Step 6: Run full multi-agent workflow**
```bash
curl -X POST http://localhost:8000/workflow/run \
  -H "Content-Type: application/json" \
  -d '{"machine_data":{"machine_id":"DEMO-004","machine_type":"M","air_temperature":300.0,"process_temperature":308.0,"rotational_speed":1420,"torque":52.0,"tool_wear":185},"include_rag":true,"include_summary":true}'
```
This runs all 6 agents and returns the complete analysis.

**Step 7: Check alerts generated**
```bash
curl http://localhost:8000/alerts
```
High-risk predictions automatically create alerts.

**Step 8: Open Swagger**
Go to http://localhost:8000/docs and explore all endpoints interactively.

---

## 21. Future Improvements

These are genuine technical improvements for future development:

1. **Alembic database migrations** — currently tables are created with `CREATE IF NOT EXISTS`. Alembic would track schema changes properly.
2. **Model versioning** — track which model version made each prediction. MLflow is the standard tool.
3. **Retraining pipeline** — as new machine data accumulates, automatically trigger model retraining using Celery + Redis.
4. **Authentication** — add JWT-based auth to protect the API (use FastAPI Users library).
5. **Caching layer** — cache ML predictions in Redis to avoid re-running expensive inference for identical inputs.
6. **Monitoring** — add Prometheus metrics endpoints and Grafana dashboards for model performance.
7. **Streaming LLM responses** — stream tokens from LLM responses through WebSocket for a more responsive UI.
8. **Historical trend analysis** — analyze prediction history per machine to identify degradation trends.
9. **Email/Slack alerts** — automatically notify engineers when CRITICAL alerts are generated.

---

## 22. Frontend Integration Guide

> This section is written for the frontend developer who will build the Lovable UI.
> You do not need to read backend code. Everything you need is here.

### A. Base URL and CORS

The API base URL is:
```
http://localhost:8000
```

For production deployment, replace with your server URL.

CORS is configured to allow requests from:
- `http://localhost:3000`
- `http://localhost:5173`

To add your Lovable dev URL, update `ALLOWED_ORIGINS` in `.env`.

---

### B. Complete API Reference

#### GET `/health`
Returns system status.

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "services": {"backend": "up", "postgres": "up", "redis": "up", "qdrant": "up"},
  "ml_models_loaded": {
    "failure_predictor": true,
    "failure_type_model": true,
    "anomaly_detector": true
  },
  "llm_providers_available": ["anthropic", "groq"]
}
```

---

#### POST `/predict/failure`
Predict failure probability for a machine.

**Request body:**
```json
{
  "machine_id": "M-001",
  "machine_type": "M",
  "air_temperature": 298.5,
  "process_temperature": 309.0,
  "rotational_speed": 1500,
  "torque": 42.5,
  "tool_wear": 120
}
```

**Validation rules:**
- `machine_id`: required string
- `machine_type`: optional, must be "L", "M", or "H". Defaults to "M"
- `air_temperature`: 200.0 to 400.0 (Kelvin)
- `process_temperature`: 200.0 to 400.0 (Kelvin)
- `rotational_speed`: 0 to 5000 (RPM)
- `torque`: 0.0 to 200.0 (Nm)
- `tool_wear`: 0 to 500 (minutes)

**Response:**
```json
{
  "machine_id": "M-001",
  "failure_probability": 0.0312,
  "failure_predicted": false,
  "risk_level": "LOW",
  "confidence": 0.9688,
  "features_used": ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear", "machine_type_encoded", "temp_diff", "power", "tool_wear_torque"],
  "model_version": "1.0.0",
  "prediction_id": "uuid-string"
}
```

**risk_level values:** `"LOW"` | `"MEDIUM"` | `"HIGH"` | `"CRITICAL"`

**Error responses:**
```json
// 422 - validation failed
{
  "detail": [{"loc": ["body", "air_temperature"], "msg": "ensure this value is less than or equal to 400", "type": "value_error.number.not_le"}]
}
// 503 - models not trained yet
{
  "detail": "ML models not loaded. Please train them first..."
}
```

---

#### POST `/predict/failure-type`
Classify the type of failure.

Same request body as `/predict/failure`.

**Response:**
```json
{
  "machine_id": "M-001",
  "predicted_failure_type": "TWF",
  "confidence": 0.72,
  "all_probabilities": {
    "TWF": 0.72,
    "HDF": 0.12,
    "PWF": 0.08,
    "OSF": 0.05,
    "RNF": 0.02,
    "NONE": 0.01
  },
  "failure_type_description": "Tool Wear Failure - Tool has exceeded its service life"
}
```

---

#### POST `/predict/anomaly`
Detect anomalous machine behavior.

Same request body as `/predict/failure`.

**Response:**
```json
{
  "machine_id": "M-001",
  "is_anomaly": false,
  "anomaly_score": -0.08,
  "anomaly_severity": "NORMAL",
  "contributing_features": []
}
```

**anomaly_severity values:** `"NORMAL"` | `"MILD"` | `"MODERATE"` | `"SEVERE"`

---

#### POST `/predict/full`
Run all three ML predictions in one call.

Same request body as `/predict/failure`.

**Response:**
```json
{
  "machine_id": "M-001",
  "failure_prediction": { ...same as /predict/failure... },
  "failure_type_prediction": { ...same as /predict/failure-type... },
  "anomaly_detection": { ...same as /predict/anomaly... },
  "overall_risk_level": "LOW"
}
```

---

#### POST `/workflow/run`
Run the full 6-agent AI workflow. This is the main intelligence endpoint.

**Request body:**
```json
{
  "machine_data": {
    "machine_id": "M-001",
    "machine_type": "M",
    "air_temperature": 298.5,
    "process_temperature": 309.0,
    "rotational_speed": 1500,
    "torque": 42.5,
    "tool_wear": 120
  },
  "include_rag": true,
  "include_summary": true
}
```

**Response:**
```json
{
  "workflow_id": "uuid-string",
  "machine_id": "M-001",
  "status": "completed",
  "ticket_analysis": {
    "operational_condition": "NORMAL",
    "severity_score": 2,
    "primary_concern": "All sensors within expected ranges",
    "sensor_observations": ["Temperature differential normal at 10.5K"],
    "requires_immediate_attention": false,
    "agent": "ticket_intelligence",
    "duration_ms": 850
  },
  "risk_prediction": {
    "failure_probability": 0.031,
    "failure_predicted": false,
    "risk_level": "LOW",
    "confidence": 0.969,
    "failure_type_prediction": {
      "predicted_failure_type": "NONE",
      "confidence": 0.89,
      "all_probabilities": { "TWF": 0.03, "HDF": 0.04, "NONE": 0.89, ... }
    }
  },
  "anomaly_detection": {
    "is_anomaly": false,
    "anomaly_score": -0.07,
    "anomaly_severity": "NORMAL",
    "contributing_features": []
  },
  "knowledge_insights": {
    "retrieved_documents": [
      {
        "document_id": "uuid",
        "content": "Tool wear should be monitored...",
        "score": 0.78,
        "source": "predictive_maintenance_guide.md"
      }
    ],
    "synthesis": "Based on maintenance documentation, this machine is operating normally...",
    "query_used": "machine failure prevention NONE tool wear 120..."
  },
  "kpi_analysis": {
    "power_output": 63750,
    "temperature_efficiency_ratio": 0.035,
    "tool_wear_ratio": 0.4,
    "tool_wear_status": "OK",
    "speed_status": "NORMAL"
  },
  "recommendations": [
    "Continue standard monitoring — no immediate maintenance required",
    "Schedule routine inspection as per maintenance calendar"
  ],
  "executive_summary": "Machine M-001 is operating within normal parameters with a 3% failure probability...",
  "agents_executed": ["ticket_intelligence", "risk_prediction", "anomaly_detection", "knowledge_intelligence", "kpi_monitoring", "workflow_optimization", "communication"],
  "total_duration_ms": 4250,
  "created_at": "2024-01-01T12:00:00"
}
```

---

#### GET `/workflow/{workflow_id}`
Retrieve a previous workflow result.

**Response:** Same structure as POST /workflow/run response, but retrieved from the database.

---

#### POST `/knowledge/search`
Search the maintenance knowledge base.

**Request body:**
```json
{
  "query": "How to prevent heat dissipation failure?",
  "top_k": 5,
  "score_threshold": 0.3
}
```

**Response:**
```json
{
  "query": "How to prevent heat dissipation failure?",
  "results": [
    {
      "document_id": "uuid",
      "content": "Heat Dissipation Failure occurs when...",
      "score": 0.87,
      "source": "predictive_maintenance_guide.md",
      "metadata": {"chunk_index": 3, "total_chunks": 15}
    }
  ],
  "total_found": 3,
  "llm_synthesis": "Based on the maintenance documentation, heat dissipation failures can be prevented by..."
}
```

---

#### GET `/alerts`
List operational alerts.

**Query parameters:**
- `machine_id` (optional): filter by machine
- `severity` (optional): `LOW` | `MEDIUM` | `HIGH` | `CRITICAL`
- `is_resolved` (optional, default false): include resolved alerts
- `page` (default 1)
- `page_size` (default 20)

**Response:**
```json
{
  "alerts": [
    {
      "id": "uuid",
      "machine_id": "M-002",
      "alert_type": "FAILURE_RISK",
      "severity": "HIGH",
      "title": "High failure risk detected on M-002",
      "description": "Machine M-002 has a 72% failure probability...",
      "recommended_action": "Inspect machine within 4 hours",
      "is_resolved": false,
      "created_at": "2024-01-01T12:00:00"
    }
  ],
  "total": 1,
  "page": 1,
  "page_size": 20
}
```

---

#### PATCH `/alerts/{alert_id}/resolve`
Resolve an alert.

**Query parameters:**
- `acknowledged_by` (required): name of person resolving

**Response:**
```json
{
  "message": "Alert resolved",
  "alert_id": "uuid"
}
```

---

### C. WebSocket Integration

**URL:** `ws://localhost:8000/ws/{workflow_id}`

**Event types:**

| event_type | When it fires | Key data fields |
|---|---|---|
| `workflow_started` | Workflow just kicked off | `machine_id` |
| `agent_step` | One agent starts or finishes | `agent_name`, `data.status` ("running"/"completed") |
| `workflow_complete` | All agents finished | `risk_level`, `failure_probability`, `total_duration_ms` |
| `error` | Agent encountered error | `error` (error message) |

**Full event shape:**
```typescript
interface WSEvent {
  event_type: "workflow_started" | "agent_step" | "workflow_complete" | "error";
  workflow_id: string;
  agent_name?: string;
  message: string;
  data: Record<string, any>;
  timestamp: string; // ISO 8601
}
```

**Agent names in order:** `ticket_intelligence` → `risk_prediction` → `anomaly_detection` → `knowledge_intelligence` → `kpi_monitoring` → `workflow_optimization` → `communication`

---

### D. TypeScript Interfaces

```typescript
// Machine input
interface MachineDataInput {
  machine_id: string;
  machine_type?: "L" | "M" | "H";
  air_temperature: number;    // Kelvin, 200-400
  process_temperature: number; // Kelvin, 200-400
  rotational_speed: number;   // RPM, 0-5000
  torque: number;             // Nm, 0-200
  tool_wear: number;          // minutes, 0-500
}

// Failure prediction
interface FailurePrediction {
  machine_id: string;
  failure_probability: number;  // 0.0 to 1.0
  failure_predicted: boolean;
  risk_level: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  confidence: number;
  prediction_id?: string;
}

// Anomaly detection
interface AnomalyDetection {
  machine_id: string;
  is_anomaly: boolean;
  anomaly_score: number;
  anomaly_severity: "NORMAL" | "MILD" | "MODERATE" | "SEVERE";
  contributing_features: string[];
}

// Operational alert
interface Alert {
  id: string;
  machine_id: string;
  alert_type: "FAILURE_RISK" | "ANOMALY" | "DEGRADATION";
  severity: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  title: string;
  description: string;
  recommended_action?: string;
  is_resolved: boolean;
  created_at: string;
}

// Workflow response
interface WorkflowResponse {
  workflow_id: string;
  machine_id: string;
  status: "completed" | "failed" | "running";
  ticket_analysis?: TicketAnalysis;
  risk_prediction?: FailurePrediction & { failure_type_prediction: FailureTypePrediction };
  anomaly_detection?: AnomalyDetection;
  knowledge_insights?: KnowledgeInsights;
  kpi_analysis?: KPIAnalysis;
  recommendations?: string[];
  executive_summary?: string;
  agents_executed: string[];
  total_duration_ms: number;
  created_at: string;
}

interface TicketAnalysis {
  operational_condition: "NORMAL" | "DEGRADED" | "CRITICAL";
  severity_score: number;       // 0-10
  primary_concern: string;
  sensor_observations: string[];
  requires_immediate_attention: boolean;
}

interface KPIAnalysis {
  power_output: number;
  temperature_efficiency_ratio: number;
  tool_wear_ratio: number;      // 0.0 to 1.0
  tool_wear_status: "OK" | "WARNING" | "REPLACE";
  speed_status: "NORMAL" | "OUT_OF_RANGE";
}
```

---

### E. Recommended Frontend Pages

#### Page 1: Operations Dashboard
- Shows real-time machine status grid
- Each machine card shows: risk level badge, failure probability bar, anomaly status
- Color code: green (LOW), yellow (MEDIUM), orange (HIGH), red (CRITICAL)
- API calls: `POST /predict/full` per machine on an interval (every 60 seconds)

#### Page 2: Machine Analysis
- Input form for sensor readings (all 5 numeric fields + machine_type)
- Run Analysis button → calls `POST /workflow/run`
- While running: show agent progress list with checkmarks (use WebSocket)
- After complete: show all agent outputs in collapsible panels

#### Page 3: Alerts Dashboard
- Table of operational alerts, sorted by severity then time
- Filter by machine, severity, resolved/unresolved
- "Resolve" button per alert
- API calls: `GET /alerts`, `PATCH /alerts/{id}/resolve`
- Auto-refresh every 30 seconds

#### Page 4: Knowledge Search
- Search bar for natural language queries
- Shows top 5 retrieved document chunks with relevance scores
- LLM synthesis shown at top
- API call: `POST /knowledge/search`

#### Page 5: Historical Analysis
- Table of past workflow executions
- Click a row to see full workflow details
- API calls: `GET /workflow/{id}` (requires storing workflow IDs from previous runs)

---

### F. Frontend Integration Checklist

Before connecting the frontend:

- [ ] Backend is running: `curl http://localhost:8000/health` returns 200
- [ ] ML models are trained: health response shows `ml_models_loaded` all `true`
- [ ] Qdrant has documents: `GET /knowledge/stats` shows `total_documents > 0`
- [ ] At least one LLM key is set: health shows `llm_providers_available` not empty
- [ ] CORS: your frontend URL is in `ALLOWED_ORIGINS` in `.env`

**Environment variable for frontend:**
```
VITE_API_BASE_URL=http://localhost:8000
VITE_WS_BASE_URL=ws://localhost:8000
```

**Standard API call pattern (React + fetch):**
```typescript
const API_BASE = import.meta.env.VITE_API_BASE_URL;

async function predictFailure(data: MachineDataInput): Promise<FailurePrediction> {
  const response = await fetch(`${API_BASE}/predict/failure`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });

  if (!response.ok) {
    const error = await response.json();
    throw new Error(error.detail || "Prediction failed");
  }

  return response.json();
}
```

**WebSocket pattern:**
```typescript
const WS_BASE = import.meta.env.VITE_WS_BASE_URL;

function connectToWorkflow(workflowId: string, onEvent: (event: WSEvent) => void) {
  const ws = new WebSocket(`${WS_BASE}/ws/${workflowId}`);

  ws.onmessage = (e) => onEvent(JSON.parse(e.data));
  ws.onerror = (e) => console.error("WebSocket error:", e);

  // Keep-alive ping every 30 seconds
  const ping = setInterval(() => {
    if (ws.readyState === WebSocket.OPEN) ws.send("ping");
  }, 30000);

  return () => {
    clearInterval(ping);
    ws.close();
  };
}
```
