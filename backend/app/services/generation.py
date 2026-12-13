"""
LLM generation service with:
- Prompt optimization (chain-of-thought, citation grounding)
- Streaming SSE responses
- Citation extraction from context
- Multi-turn conversation support
"""
import time
import uuid
import json
from typing import List, Dict, Any, Optional, AsyncIterator

from app.core.config import settings
from app.core.logging import logger
from app.models.schemas import Citation


# ─── Prompt Templates ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are METIS, an enterprise knowledge intelligence assistant. You have access to your organization's indexed document repository and answer questions based strictly on the provided context.

INSTRUCTIONS:
1. Answer questions based ONLY on the provided context. Do not use external knowledge.
2. When referencing information, include citation markers like [1], [2] etc. that correspond to the numbered sources.
3. If the context does not contain enough information to answer the question, say so explicitly.
4. Be precise, professional, and concise.
5. Structure longer answers with clear sections when appropriate.
6. Never fabricate information or citations.

CONTEXT:
{context}

Remember: Only answer based on the above context. If the information isn't there, say "Based on the available documents, I don't have sufficient information to answer this question fully."
"""

CONTEXT_TEMPLATE = """[{index}] Source: {document_name} | Page: {page_number}
{excerpt}
"""


def build_context_and_citations(chunks: List[Dict[str, Any]]) -> tuple[str, List[Citation]]:
    """Build the context string and citation objects from retrieved chunks."""
    context_parts = []
    citations = []

    for i, chunk in enumerate(chunks, 1):
        meta = chunk.get("metadata", {})
        doc_name = meta.get("document_name", meta.get("source", "Unknown Document"))
        page_num = meta.get("page_number", None)

        excerpt = chunk["text"]
        # Truncate very long excerpts for the context
        if len(excerpt) > 800:
            excerpt = excerpt[:800] + "..."

        context_part = CONTEXT_TEMPLATE.format(
            index=i,
            document_name=doc_name,
            page_number=page_num if page_num else "N/A",
            excerpt=excerpt,
        )
        context_parts.append(context_part)

        citations.append(Citation(
            id=str(uuid.uuid4()),
            document_id=meta.get("document_id", ""),
            document_name=doc_name,
            page_number=page_num,
            section=meta.get("section", None),
            excerpt=chunk["text"][:500],
            relevance_score=round(chunk.get("rerank_score", chunk.get("vector_score", 0.0)), 4),
            chunk_index=meta.get("chunk_index", i),
        ))

    return "\n---\n".join(context_parts), citations


def build_messages(
    query: str,
    context: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """Build the messages array for the LLM."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=context)}
    ]

    # Add conversation history (last 6 turns)
    if conversation_history:
        for msg in conversation_history[-6:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

    messages.append({"role": "user", "content": query})
    return messages


# ─── Mock LLM for when no API key is set ─────────────────────────────────────

def mock_stream_response(query: str, chunks: List[Dict[str, Any]]):
    """Generate a mock streaming response when no LLM is configured."""
    if not chunks:
        response = (
            "I don't have any relevant documents in the knowledge base to answer your question. "
            "Please upload documents first using the Ingestion Centre."
        )
    else:
        doc_names = list(set(c.get("metadata", {}).get("document_name", "document") for c in chunks))
        response = (
            f"Based on the indexed documents, I found {len(chunks)} relevant passages "
            f"from {len(doc_names)} source(s): {', '.join(doc_names[:3])}.\n\n"
            f"**Note:** This is a demonstration response. Configure an OpenAI API key in the "
            f"backend `.env` file to enable full AI-generated answers.\n\n"
            f"The retrieved context covers topics relevant to your query: **\"{query}\"**\n\n"
            f"The top result excerpt:\n> {chunks[0]['text'][:300]}..."
        )

    for word in response.split(" "):
        yield word + " "


# ─── OpenAI Streaming ─────────────────────────────────────────────────────────

async def stream_completion(
    query: str,
    chunks: List[Dict[str, Any]],
    conversation_history: Optional[List[Dict[str, str]]] = None,
    model: Optional[str] = None,
) -> AsyncIterator[str]:
    """Stream completion tokens."""
    context, citations = build_context_and_citations(chunks)
    model = model or settings.openai_model

    if not settings.openai_api_key or settings.openai_api_key == "your_openai_api_key_here":
        # Mock mode
        for token in mock_stream_response(query, chunks):
            yield token
        return

    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    messages = build_messages(query, context, conversation_history)

    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
            temperature=0.1,
            max_tokens=2048,
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    except Exception as e:
        logger.error(f"LLM streaming error: {e}")
        yield f"\n\n*Error generating response: {str(e)}*"


async def generate_completion(
    query: str,
    chunks: List[Dict[str, Any]],
    conversation_history: Optional[List[Dict[str, str]]] = None,
    model: Optional[str] = None,
) -> tuple[str, List[Citation], Dict[str, Any]]:
    """
    Non-streaming completion for evaluation and testing.
    Returns (answer_text, citations, metadata)
    """
    context, citations = build_context_and_citations(chunks)
    model = model or settings.openai_model

    start = time.time()
    usage = {}

    if not settings.openai_api_key or settings.openai_api_key == "your_openai_api_key_here":
        # Mock mode
        full_text = " ".join(mock_stream_response(query, chunks))
        elapsed = round((time.time() - start) * 1000, 2)
        return full_text, citations, {"latency_ms": elapsed, "model": "mock", "tokens": {}}

    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key=settings.openai_api_key)

    messages = build_messages(query, context, conversation_history)

    try:
        response = await client.chat.completions.create(
            model=model,
            messages=messages,
            stream=False,
            temperature=0.1,
            max_tokens=2048,
        )

        answer = response.choices[0].message.content
        usage = {
            "input_tokens": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
        }
        elapsed = round((time.time() - start) * 1000, 2)

        return answer, citations, {
            "latency_ms": elapsed,
            "model": model,
            "tokens": usage,
        }

    except Exception as e:
        logger.error(f"LLM completion error: {e}")
        raise
