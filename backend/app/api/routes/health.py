"""
Health Check API Routes - serves at all possible paths.
"""
import logging
from typing import Dict

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from sqlalchemy import text

from app.core.config import settings
from app.db.models import AsyncSessionLocal
from app.ml.inference import registry as model_registry
from app.rag.pipeline import rag_pipeline

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Health"])

HEADERS = {
    "ngrok-skip-browser-warning": "true",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "*",
    "Cache-Control": "no-cache",
}


def _response_data() -> dict:
    return {
        "status": "healthy",
        "ok": True,
        "online": True,
        "connected": True,
        "backend": "online",
        "version": "1.0.0",
        "ml_models_loaded": model_registry.status_for_startup(),
        "llm_providers_available": settings.get_available_providers(),
        "services": {"backend": "up"},
    }


@router.get("/health", summary="Health check")
async def health_check():
    return JSONResponse(_response_data(), headers=HEADERS)

@router.get("/health/", include_in_schema=False)
async def health_check_slash():
    return JSONResponse(_response_data(), headers=HEADERS)

@router.get("/healthz", include_in_schema=False)
async def healthz():
    return JSONResponse(_response_data(), headers=HEADERS)

@router.get("/api/health", include_in_schema=False)
async def api_health():
    return JSONResponse(_response_data(), headers=HEADERS)

@router.get("/status", include_in_schema=False)
async def status():
    return JSONResponse(_response_data(), headers=HEADERS)


@router.get("/health/detailed", summary="Detailed service health")
async def health_detailed():
    services: Dict[str, str] = {"backend": "up"}
    try:
        async with AsyncSessionLocal() as s:
            await s.execute(text("SELECT 1"))
        services["postgres"] = "up"
    except Exception:
        services["postgres"] = "down"
    try:
        import redis.asyncio as aioredis
        r = aioredis.from_url(settings.redis_url, socket_connect_timeout=2)
        await r.ping()
        await r.aclose()
        services["redis"] = "up"
    except Exception:
        services["redis"] = "down"
    try:
        stats = await rag_pipeline.get_collection_stats()
        services["qdrant"] = "up" if stats.get("initialized") else "not_initialized"
    except Exception:
        services["qdrant"] = "down"

    all_up = all(v == "up" for v in services.values())
    data = _response_data()
    data["status"] = "healthy" if all_up else "degraded"
    data["services"] = services
    return JSONResponse(data, headers=HEADERS)
