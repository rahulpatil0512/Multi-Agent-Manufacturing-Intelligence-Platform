"""
Debug route - logs exactly what Lovable sends so we can fix the 422s.
Remove this after debugging.
"""
import logging
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Debug"])

NGROK_HEADERS = {"ngrok-skip-browser-warning": "true", "Access-Control-Allow-Origin": "*"}


@router.get("/ping", include_in_schema=False)
@router.get("/ping/", include_in_schema=False)
async def ping():
    """Simplest possible health check - returns online status."""
    return JSONResponse({"status": "online", "backend": "healthy"}, headers=NGROK_HEADERS)


@router.post("/debug/request", include_in_schema=False)
async def debug_request(request: Request):
    """Log the raw request body so we can see what Lovable sends."""
    body = await request.body()
    headers = dict(request.headers)
    try:
        import json
        parsed = json.loads(body)
    except Exception:
        parsed = body.decode("utf-8", errors="ignore")

    logger.info(f"DEBUG REQUEST: {parsed}")
    logger.info(f"DEBUG HEADERS: {headers}")
    print(f"\n=== DEBUG REQUEST ===\n{parsed}\n====================\n")

    return JSONResponse(
        {"received": parsed, "headers": headers},
        headers=NGROK_HEADERS
    )
