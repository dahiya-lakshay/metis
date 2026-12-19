"""
Chat / RAG query endpoint with streaming SSE support.
"""
import asyncio
import re
import uuid
import json
import time
from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy import select, update

from app.core.database import ConversationRecord, MessageRecord, async_session_maker
from app.models.schemas import QueryRequest, FeedbackRequest
from app.services.retrieval import retrieve_for_conversation
from app.services.generation import generate_completion, stream_completion, build_context_and_citations, get_active_provider_name
from app.services.guardrails import check_input_guardrails, check_output_guardrails
from app.services.observability import log_request_trace
from app.services.evaluation import record_evaluation

router = APIRouter(prefix="/chat", tags=["chat"])


async def get_conversation_history(conversation_id: str, limit: int = 6):
    """Retrieve recent conversation history."""
    async with async_session_maker() as session:
        result = await session.execute(
            select(MessageRecord)
            .where(MessageRecord.conversation_id == conversation_id)
            .order_by(MessageRecord.created_at.desc())
            .limit(limit)
        )
        messages = result.scalars().all()
        return [{"role": m.role, "content": m.content} for m in reversed(messages)]


_CITATION_MARKER = re.compile(r"\[\d+\]")


def _previous_question(history) -> str | None:
    """Context for a follow-up: the most recent earlier user question whose
    answer cited sources (the last question that found something), or else the
    most recent earlier user question. A chain of vague follow-ups therefore
    keeps pointing at the topic that was actually answered."""
    latest = None
    for i in range(len(history) - 1, -1, -1):
        message = history[i]
        if message["role"] != "user" or not message["content"]:
            continue
        latest = latest or message["content"]
        reply = history[i + 1] if i + 1 < len(history) else None
        if reply and reply["role"] == "assistant" and _CITATION_MARKER.search(reply["content"] or ""):
            return message["content"]
    return latest


async def save_messages(
    conversation_id: str,
    user_query: str,
    assistant_response: str,
    citations: list,
    metadata: dict,
):
    """Save user and assistant messages to DB."""
    async with async_session_maker() as session:
        user_msg = MessageRecord(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            role="user",
            content=user_query,
            created_at=datetime.utcnow(),
        )
        assist_msg = MessageRecord(
            id=str(uuid.uuid4()),
            conversation_id=conversation_id,
            role="assistant",
            content=assistant_response,
            citations=[c.model_dump() for c in citations],
            metadata_json=metadata,
            created_at=datetime.utcnow(),
            latency_ms=metadata.get("latency_ms"),
        )
        session.add(user_msg)
        session.add(assist_msg)

        # Update conversation
        await session.execute(
            update(ConversationRecord)
            .where(ConversationRecord.id == conversation_id)
            .values(
                updated_at=datetime.utcnow(),
                message_count=ConversationRecord.message_count + 2,
            )
        )
        await session.commit()

    await record_evaluation(
        message_id=assist_msg.id,
        query=user_query,
        answer=assistant_response,
        citations=citations,
    )


@router.post("/query")
async def query_knowledge_base(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    RAG query endpoint. Returns full response (non-streaming).
    """
    total_start = time.time()

    # Guardrail check
    guard_result = check_input_guardrails(request.query)
    if not guard_result.allowed:
        raise HTTPException(status_code=400, detail=guard_result.reason)

    # Ensure conversation exists
    conversation_id = request.conversation_id or str(uuid.uuid4())
    async with async_session_maker() as session:
        existing = await session.get(ConversationRecord, conversation_id)
        if not existing:
            title = request.query[:60] + ("..." if len(request.query) > 60 else "")
            conv = ConversationRecord(
                id=conversation_id,
                title=title,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )
            session.add(conv)
            await session.commit()

    # Conversation history (also gives follow-up questions their context)
    history = await get_conversation_history(conversation_id)

    # Retrieve
    retrieval_start = time.time()
    # Embedding and reranking are CPU-bound: run them off the event loop.
    chunks, retrieval_timings = await asyncio.to_thread(
        retrieve_for_conversation, request.query, _previous_question(history), top_k_rerank=request.top_k
    )
    latency_retrieval_ms = round((time.time() - retrieval_start) * 1000, 2)

    # Generate
    gen_start = time.time()
    answer, citations, gen_meta = await generate_completion(
        request.query, chunks, history, model=request.model
    )
    latency_generation_ms = round((time.time() - gen_start) * 1000, 2)

    # Output guardrails
    out_guard = check_output_guardrails(answer)
    if not out_guard.allowed:
        answer = "The response was filtered by content safety guardrails. Please rephrase your query."

    total_ms = round((time.time() - total_start) * 1000, 2)

    # Persist
    background_tasks.add_task(
        save_messages,
        conversation_id, request.query, answer, citations,
        {"latency_ms": total_ms, "model": gen_meta.get("model", "mock"), **gen_meta.get("tokens", {})}
    )
    background_tasks.add_task(
        log_request_trace,
        query=request.query,
        conversation_id=conversation_id,
        retrieved_chunks=len(chunks),
        reranked_chunks=len(chunks),
        latency_total_ms=total_ms,
        latency_retrieval_ms=latency_retrieval_ms,
        latency_generation_ms=latency_generation_ms,
        input_tokens=gen_meta.get("tokens", {}).get("input_tokens"),
        output_tokens=gen_meta.get("tokens", {}).get("output_tokens"),
        model=gen_meta.get("model"),
        success=True,
        guardrail_triggered=not out_guard.allowed,
    )

    return {
        "id": str(uuid.uuid4()),
        "conversation_id": conversation_id,
        "answer": answer,
        "citations": [c.model_dump() for c in citations],
        "metadata": {
            "latency_ms": total_ms,
            "model": gen_meta.get("model", "mock"),
            "chunks_retrieved": len(chunks),
            **gen_meta.get("tokens", {}),
        },
        "latency_ms": total_ms,
        "model": gen_meta.get("model", "mock"),
    }


@router.post("/stream")
async def stream_query(request: QueryRequest, background_tasks: BackgroundTasks):
    """
    Streaming RAG query via Server-Sent Events.
    """
    total_start = time.time()

    # Guardrail check
    guard_result = check_input_guardrails(request.query)
    if not guard_result.allowed:
        raise HTTPException(status_code=400, detail=guard_result.reason)

    # Ensure conversation
    conversation_id = request.conversation_id or str(uuid.uuid4())
    async with async_session_maker() as session:
        existing = await session.get(ConversationRecord, conversation_id)
        if not existing:
            title = request.query[:60] + ("..." if len(request.query) > 60 else "")
            conv = ConversationRecord(
                id=conversation_id,
                title=title,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )
            session.add(conv)
            await session.commit()

    # History (also gives follow-up questions their context)
    history = await get_conversation_history(conversation_id)

    # Retrieve
    # Embedding and reranking are CPU-bound: run them off the event loop.
    chunks, retrieval_timings = await asyncio.to_thread(
        retrieve_for_conversation, request.query, _previous_question(history), top_k_rerank=request.top_k
    )
    latency_retrieval_ms = round((time.time() - total_start) * 1000, 2)

    # Build citations from chunks
    _, citations = build_context_and_citations(chunks)

    async def event_generator():
        full_response = []

        # Send citations first
        citations_data = json.dumps({
            "type": "citations",
            "citations": [c.model_dump() for c in citations],
            "conversation_id": conversation_id,
        })
        yield f"data: {citations_data}\n\n"

        # Stream tokens
        gen_start = time.time()
        async for token in stream_completion(request.query, chunks, history, model=request.model):
            full_response.append(token)
            token_data = json.dumps({"type": "token", "content": token})
            yield f"data: {token_data}\n\n"

        latency_gen_ms = round((time.time() - gen_start) * 1000, 2)
        total_ms = round((time.time() - total_start) * 1000, 2)
        full_text = "".join(full_response)

        # Send done event
        done_data = json.dumps({
            "type": "done",
            "latency_ms": total_ms,
            "model": get_active_provider_name(),
        })
        yield f"data: {done_data}\n\n"

        # Save in background
        background_tasks.add_task(
            save_messages,
            conversation_id, request.query, full_text, citations, {"latency_ms": total_ms}
        )
        background_tasks.add_task(
            log_request_trace,
            query=request.query,
            conversation_id=conversation_id,
            retrieved_chunks=len(chunks),
            reranked_chunks=len(chunks),
            latency_total_ms=total_ms,
            latency_retrieval_ms=latency_retrieval_ms,
            latency_generation_ms=latency_gen_ms,
            input_tokens=None,
            output_tokens=None,
            model=request.model,
            success=True,
            guardrail_triggered=False,
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Access-Control-Allow-Origin": "*",
        },
    )


@router.get("/conversations")
async def list_conversations(limit: int = 20, offset: int = 0):
    """List all conversations."""
    async with async_session_maker() as session:
        result = await session.execute(
            select(ConversationRecord)
            .order_by(ConversationRecord.updated_at.desc())
            .limit(limit)
            .offset(offset)
        )
        convs = result.scalars().all()
        return {
            "conversations": [
                {
                    "id": c.id,
                    "title": c.title,
                    "created_at": c.created_at.isoformat() if c.created_at else None,
                    "updated_at": c.updated_at.isoformat() if c.updated_at else None,
                    "message_count": c.message_count,
                }
                for c in convs
            ],
            "total": len(convs),
        }


@router.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    """Get a specific conversation with messages."""
    async with async_session_maker() as session:
        conv = await session.get(ConversationRecord, conversation_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")

        result = await session.execute(
            select(MessageRecord)
            .where(MessageRecord.conversation_id == conversation_id)
            .order_by(MessageRecord.created_at.asc())
        )
        messages = result.scalars().all()

        return {
            "id": conv.id,
            "title": conv.title,
            "created_at": conv.created_at.isoformat() if conv.created_at else None,
            "updated_at": conv.updated_at.isoformat() if conv.updated_at else None,
            "messages": [
                {
                    "id": m.id,
                    "role": m.role,
                    "content": m.content,
                    "citations": m.citations or [],
                    "created_at": m.created_at.isoformat() if m.created_at else None,
                    "latency_ms": m.latency_ms,
                    "feedback": m.feedback,
                }
                for m in messages
            ],
        }


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """Delete a conversation and its messages."""
    from sqlalchemy import delete as sql_delete
    async with async_session_maker() as session:
        await session.execute(
            sql_delete(MessageRecord).where(MessageRecord.conversation_id == conversation_id)
        )
        await session.execute(
            sql_delete(ConversationRecord).where(ConversationRecord.id == conversation_id)
        )
        await session.commit()

    return {"message": "Conversation deleted"}


@router.post("/feedback")
async def submit_feedback(request: FeedbackRequest):
    """Submit feedback for a message."""
    async with async_session_maker() as session:
        await session.execute(
            update(MessageRecord)
            .where(MessageRecord.id == request.message_id)
            .values(feedback=request.feedback)
        )
        await session.commit()

    return {"message": "Feedback recorded"}
