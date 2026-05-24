"""
FastAPI Application Entry Point - Memory Optimized.
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.core.logging import setup_logging, get_logger
from app.db.models import create_all_tables
from app.ml.inference import registry as model_registry
from app.rag.pipeline import rag_pipeline


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    setup_logging()
    logger = get_logger(__name__)

    logger.info("=" * 60)
    logger.info("Manufacturing AI Platform — Starting Up")
    logger.info(f"Environment: {settings.app_env}")
    logger.info("=" * 60)

    # 1. Database
    try:
        logger.info("Initializing database tables...")
        await create_all_tables()
        logger.info("Database tables ready")
    except Exception as e:
        logger.error(f"Database initialization failed: {e}")

    # 2. Check ML model files exist (no loading = no RAM cost at startup)
    model_file_status = model_registry.status_for_startup()
    for name, exists in model_file_status.items():
        icon = "[OK]" if exists else "[MISSING]"
        logger.info(f"  {icon} {name}")

    if not any(model_file_status.values()):
        logger.warning("No ML model files found. Run training script first.")
    else:
        logger.info("ML models found on disk. Load on first prediction request.")

    # 3. RAG — connect to Qdrant only
    try:
        logger.info("Connecting to Qdrant...")
        await rag_pipeline.initialize()
        stats = await rag_pipeline.get_collection_stats()
        doc_count = stats.get("total_documents", 0)
        logger.info(f"Qdrant ready — {doc_count} documents in knowledge base")
        if doc_count == 0:
            logger.info("Knowledge base empty. After server starts: POST /knowledge/ingest")
    except Exception as e:
        logger.error(f"Qdrant connection failed: {e}")

    # 4. LLM providers
    providers = settings.get_available_providers()
    if providers:
        logger.info(f"LLM providers configured: {', '.join(providers)}")
    else:
        logger.warning("No LLM API keys found in .env")

    logger.info("Manufacturing AI Platform is ready!")
    logger.info(f"  API docs: http://localhost:{settings.app_port}/docs")
    logger.info(f"  Health:   http://localhost:{settings.app_port}/health")

    yield

    logger.info("Shutting down...")


app = FastAPI(
    title="Multi-Agent Manufacturing Operations Intelligence Platform",
    description="AI-powered operational intelligence for manufacturing workflows.",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS - allow all origins so Lovable can connect
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Add ngrok bypass headers to ALL responses
@app.middleware("http")
async def add_ngrok_header(request: Request, call_next):
    response = await call_next(request)
    response.headers["ngrok-skip-browser-warning"] = "true"
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "*"
    response.headers["Access-Control-Expose-Headers"] = "*"
    return response


@app.options("/{path:path}")
async def options_handler(path: str):
    """Handle all OPTIONS preflight requests explicitly."""
    from fastapi.responses import Response as _Resp
    r = _Resp()
    r.headers["Access-Control-Allow-Origin"] = "*"
    r.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, PATCH, DELETE, OPTIONS"
    r.headers["Access-Control-Allow-Headers"] = "*"
    r.headers["ngrok-skip-browser-warning"] = "true"
    return r


from app.api.routes.health import router as health_router
from app.api.routes.debug import router as debug_router
from app.api.routes.predictions import router as predictions_router
from app.api.routes.workflows import (
    workflow_router,
    knowledge_router,
    alerts_router,
    ws_router,
)

app.include_router(debug_router)
app.include_router(health_router)
app.include_router(predictions_router)
app.include_router(workflow_router)
app.include_router(knowledge_router)
app.include_router(alerts_router)
app.include_router(ws_router)


@app.get("/", include_in_schema=False)
async def root() -> dict:
    return {
        "message": "Manufacturing AI Platform API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }
