"""
Analytics and evaluation endpoints.
"""
from fastapi import APIRouter, Query
from app.services.observability import (
    get_metrics, get_traces, get_latency_timeseries, get_query_volume_timeseries
)

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/metrics")
async def system_metrics():
    """Get aggregated system metrics."""
    return await get_metrics()


@router.get("/traces")
async def request_traces(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    """Get recent request traces."""
    traces = await get_traces(limit=limit, offset=offset)
    return {"traces": traces, "count": len(traces)}


@router.get("/latency")
async def latency_timeseries(hours: int = Query(24, ge=1, le=168)):
    """Get response latency time series."""
    data = await get_latency_timeseries(hours=hours)
    return {"data": data, "hours": hours}


@router.get("/volume")
async def query_volume(days: int = Query(7, ge=1, le=30)):
    """Get daily query volume."""
    data = await get_query_volume_timeseries(days=days)
    return {"data": data, "days": days}
