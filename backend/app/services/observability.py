"""
Observability service:
- Request/response trace logging
- Retrieval trace storage
- Performance metrics aggregation
- System health checks
"""
import time
import uuid
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
from sqlalchemy import select, func, and_

from app.core.database import RequestTrace, EvaluationResult, DocumentRecord, MessageRecord, ConversationRecord, async_session_maker
from app.core.logging import logger
from app.core.config import settings

# Track system start time
_start_time = time.time()


async def log_request_trace(
    query: str,
    conversation_id: Optional[str],
    retrieved_chunks: int,
    reranked_chunks: int,
    latency_total_ms: float,
    latency_retrieval_ms: float,
    latency_generation_ms: float,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
    model: Optional[str],
    success: bool,
    error_message: Optional[str] = None,
    guardrail_triggered: bool = False,
) -> str:
    """Log a request trace to the database."""
    trace_id = str(uuid.uuid4())
    async with async_session_maker() as session:
        trace = RequestTrace(
            id=trace_id,
            conversation_id=conversation_id,
            query=query[:500],  # Truncate for storage
            retrieved_chunks=retrieved_chunks,
            reranked_chunks=reranked_chunks,
            latency_total_ms=latency_total_ms,
            latency_retrieval_ms=latency_retrieval_ms,
            latency_generation_ms=latency_generation_ms,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model=model,
            success=success,
            error_message=error_message,
            guardrail_triggered=guardrail_triggered,
        )
        session.add(trace)
        await session.commit()
    return trace_id


async def get_metrics() -> Dict[str, Any]:
    """Aggregate system metrics from the database."""
    async with async_session_maker() as session:
        # Total documents
        doc_count = await session.execute(select(func.count(DocumentRecord.id)))
        total_docs = doc_count.scalar() or 0

        # Total indexed chunks (sum of chunk_count from indexed docs)
        chunk_sum = await session.execute(
            select(func.sum(DocumentRecord.chunk_count))
            .where(DocumentRecord.status == "indexed")
        )
        total_chunks = chunk_sum.scalar() or 0

        # Total conversations
        conv_count = await session.execute(select(func.count(ConversationRecord.id)))
        total_conversations = conv_count.scalar() or 0

        # Total queries (from traces)
        trace_count = await session.execute(select(func.count(RequestTrace.id)))
        total_queries = trace_count.scalar() or 0

        # Average latency
        avg_latency = await session.execute(
            select(func.avg(RequestTrace.latency_total_ms))
            .where(RequestTrace.success == True)
        )
        avg_latency_ms = round(avg_latency.scalar() or 0, 2)

        # Error rate
        error_count = await session.execute(
            select(func.count(RequestTrace.id))
            .where(RequestTrace.success == False)
        )
        errors = error_count.scalar() or 0
        error_rate = round(errors / max(total_queries, 1), 4)

        # Queries last 24h
        since_24h = datetime.utcnow() - timedelta(hours=24)
        queries_24h = await session.execute(
            select(func.count(RequestTrace.id))
            .where(RequestTrace.created_at >= since_24h)
        )
        queries_last_24h = queries_24h.scalar() or 0

        # Documents last 7 days
        since_7d = datetime.utcnow() - timedelta(days=7)
        docs_7d = await session.execute(
            select(func.count(DocumentRecord.id))
            .where(DocumentRecord.upload_timestamp >= since_7d)
        )
        documents_last_7d = docs_7d.scalar() or 0

        # Average evaluation metrics
        avg_faith_raw = (await session.execute(select(func.avg(EvaluationResult.faithfulness)))).scalar()
        avg_faithfulness = round(avg_faith_raw, 4) if avg_faith_raw is not None else None

        avg_rel_raw = (await session.execute(select(func.avg(EvaluationResult.answer_relevancy)))).scalar()
        avg_relevancy = round(avg_rel_raw, 4) if avg_rel_raw is not None else None

        return {
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "total_conversations": total_conversations,
            "total_queries": total_queries,
            "avg_latency_ms": avg_latency_ms,
            "avg_faithfulness": avg_faithfulness,
            "avg_relevancy": avg_relevancy,
            "error_rate": error_rate,
            "queries_last_24h": queries_last_24h,
            "documents_last_7d": documents_last_7d,
        }


async def get_traces(limit: int = 50, offset: int = 0) -> List[Dict[str, Any]]:
    """Get recent request traces."""
    async with async_session_maker() as session:
        result = await session.execute(
            select(RequestTrace)
            .order_by(RequestTrace.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        traces = result.scalars().all()
        return [
            {
                "id": t.id,
                "conversation_id": t.conversation_id,
                "query": t.query,
                "retrieved_chunks": t.retrieved_chunks,
                "reranked_chunks": t.reranked_chunks,
                "latency_total_ms": t.latency_total_ms,
                "latency_retrieval_ms": t.latency_retrieval_ms,
                "latency_generation_ms": t.latency_generation_ms,
                "input_tokens": t.input_tokens,
                "output_tokens": t.output_tokens,
                "model": t.model,
                "success": t.success,
                "error_message": t.error_message,
                "guardrail_triggered": t.guardrail_triggered,
                "created_at": t.created_at.isoformat() if t.created_at else None,
            }
            for t in traces
        ]


async def get_latency_timeseries(hours: int = 24) -> List[Dict[str, Any]]:
    """Get latency data points for charting."""
    async with async_session_maker() as session:
        since = datetime.utcnow() - timedelta(hours=hours)
        result = await session.execute(
            select(RequestTrace.created_at, RequestTrace.latency_total_ms)
            .where(and_(
                RequestTrace.created_at >= since,
                RequestTrace.success == True,
                RequestTrace.latency_total_ms != None,
            ))
            .order_by(RequestTrace.created_at.asc())
        )
        rows = result.all()
        return [
            {
                "timestamp": r[0].isoformat() if r[0] else None,
                "latency_ms": r[1],
            }
            for r in rows
        ]


async def get_query_volume_timeseries(days: int = 7) -> List[Dict[str, Any]]:
    """Get daily query volume for charting."""
    async with async_session_maker() as session:
        since = datetime.utcnow() - timedelta(days=days)
        result = await session.execute(
            select(RequestTrace.created_at)
            .where(RequestTrace.created_at >= since)
            .order_by(RequestTrace.created_at.asc())
        )
        rows = result.scalars().all()

        # Group by day
        daily_counts: Dict[str, int] = {}
        for dt in rows:
            day = dt.strftime("%Y-%m-%d")
            daily_counts[day] = daily_counts.get(day, 0) + 1

        # Fill in missing days
        output = []
        current = since.date()
        end = datetime.utcnow().date()
        while current <= end:
            day_str = current.strftime("%Y-%m-%d")
            output.append({"date": day_str, "count": daily_counts.get(day_str, 0)})
            current += timedelta(days=1)

        return output


def get_system_health() -> Dict[str, Any]:
    """Check health of all system components."""
    from app.core.database import get_chroma_collection
    components = {}
    overall = "healthy"

    # ChromaDB
    try:
        collection = get_chroma_collection()
        count = collection.count()
        components["vector_store"] = {
            "status": "healthy",
            "message": f"ChromaDB operational — {count} chunks indexed",
            "details": {"chunk_count": count},
        }
    except Exception as e:
        components["vector_store"] = {
            "status": "unhealthy",
            "message": str(e),
        }
        overall = "degraded"

    # Embedding model
    try:
        from app.services.ingestion import get_embedding_model
        model = get_embedding_model()
        components["embedding_model"] = {
            "status": "healthy",
            "message": f"Model loaded: {settings.local_embedding_model}",
        }
    except Exception as e:
        components["embedding_model"] = {
            "status": "degraded",
            "message": f"Embedding model unavailable: {e}",
        }
        overall = "degraded"

    # LLM
    from app.services.generation import _select_provider
    provider = _select_provider()
    if provider is not None and provider.strict:
        components["llm"] = {
            "status": "healthy",
            "message": f"{provider.provider} configured: {provider.model}",
        }
    elif provider is not None:
        components["llm"] = {
            "status": "degraded",
            "message": f"No API key set — trying local {provider.provider} ({provider.model}), mock responses if unreachable",
        }
    else:
        components["llm"] = {
            "status": "degraded",
            "message": "No LLM provider configured — using mock responses",
        }
        if overall == "healthy":
            overall = "degraded"

    return {
        "status": overall,
        "components": components,
        "uptime_seconds": round(time.time() - _start_time, 1),
        "version": "1.0.0",
    }
