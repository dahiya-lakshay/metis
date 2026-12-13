"""
System health check endpoint.
"""
from fastapi import APIRouter
from app.services.observability import get_system_health

router = APIRouter(prefix="/health", tags=["health"])


@router.get("")
async def health_check():
    """Full system health check."""
    return get_system_health()


@router.get("/ping")
async def ping():
    """Simple liveness probe."""
    return {"status": "ok", "service": "metis-api"}
