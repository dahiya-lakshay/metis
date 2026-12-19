"""
LLM generation service with:
- Prompt optimization (chain-of-thought, citation grounding)
- Streaming SSE responses
- Citation extraction from context
- Multi-turn conversation support
"""
import re
import time
import uuid
from typing import List, Dict, Any, Optional, AsyncIterator

from app.core.config import settings
from app.core.logging import logger
from app.models.schemas import Citation


# ─── Prompt Templates ─────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are METIS, an enterprise knowledge intelligence assistant. You have access to your organization's indexed document repository and answer questions based strictly on the provided context.

INSTRUCTIONS:
1. Answer questions based ONLY on the provided context. Do not use external knowledge.
2. Cite every statement taken from the sources with its marker, [1], [2] etc., matching the numbered sources: in prose, lists and table rows alike. An answer drawn from the sources without markers is incomplete.
3. If the context does not contain enough information to answer the question, say so explicitly.
4. Be precise, professional, and concise.
5. Structure longer answers with clear sections when appropriate.
6. Never fabricate information or citations.
7. Report what the sources say with its status: present planned work, limitations or "next steps" as planned, never as existing features.
8. Format the answer in Markdown. Do not use LaTeX: write formulas as plain text or inline code, for example `1 / (k + rank)`.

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


HISTORY_MESSAGES = 4
HISTORY_ANSWER_CHARS = 700


def build_messages(
    query: str,
    context: str,
    conversation_history: Optional[List[Dict[str, str]]] = None,
) -> List[Dict[str, str]]:
    """Build the messages array for the LLM."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(context=context)}
    ]

    # Recent conversation, so follow-ups are understood. Earlier answers are
    # trimmed: a follow-up needs their gist, not every table and list, and the
    # whole prompt counts against the provider's tokens-per-minute limit.
    if conversation_history:
        for msg in conversation_history[-HISTORY_MESSAGES:]:
            content = msg["content"] or ""
            if msg["role"] == "assistant" and len(content) > HISTORY_ANSWER_CHARS:
                content = content[:HISTORY_ANSWER_CHARS].rstrip() + " …"
            messages.append({"role": msg["role"], "content": content})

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
        # Citation indices below are guaranteed to line up with build_context_and_citations(),
        # which numbers citations in the same order as `chunks` — so [N] always refers to chunks[N-1].
        doc_names = list(dict.fromkeys(
            c.get("metadata", {}).get("document_name", "document") for c in chunks
        ))
        per_chunk_refs = " ".join(f"[{i}]" for i in range(1, len(chunks) + 1))
        response = (
            f"Based on the indexed documents, I found {len(chunks)} relevant passage(s) "
            f"from {len(doc_names)} source(s) {per_chunk_refs}.\n\n"
            f"**Note:** This is a demonstration response. Set `GROQ_API_KEY` or `OPENAI_API_KEY` "
            f"in the backend environment to enable full AI-generated answers.\n\n"
            f"The retrieved context covers topics relevant to your query: **\"{query}\"**\n\n"
            f"The top result excerpt [1]:\n> {chunks[0]['text'][:300]}..."
        )

    for word in response.split(" "):
        yield word + " "


def _is_rate_limited(error: Exception) -> bool:
    """True for a provider's rate-limit or quota response (HTTP 429)."""
    from openai import RateLimitError
    return isinstance(error, RateLimitError) or getattr(error, "status_code", None) == 429


def rate_limited_response(chunks: List[Dict[str, Any]]) -> str:
    """What the user sees when the hosted model's quota is used up: a plain
    notice and the best retrieved passages, cited, instead of a raw error.
    Retrieval runs locally, so the sources are still real."""
    notice = (
        "**The AI model's free usage limit is reached for the moment**, so a written answer "
        "is not available. Please try again in a minute."
    )
    if not chunks:
        return notice
    passages = []
    for i, chunk in enumerate(chunks[:3], start=1):
        meta = chunk.get("metadata", {})
        excerpt = " ".join(chunk["text"].split())[:280]
        passages.append(
            f"- **{meta.get('document_name', 'document')}**, page {meta.get('page_number', '?')} [{i}]: {excerpt}…"
        )
    return notice + "\n\nThe most relevant passages from your documents:\n\n" + "\n".join(passages)


# ─── Provider Resolution ──────────────────────────────────────────────────────
# Priority: OpenAI (paid, explicit) > Groq (free tier, explicit) > Ollama (free,
# local, opportunistic) > mock. OpenAI/Groq are "strict" — a configured provider
# that fails surfaces the error, since the user deliberately set it up. Ollama is
# opportunistic — most users won't have it running, so failures fall back to the
# mock response instead of breaking the app out of the box.

class _ProviderInfo:
    def __init__(self, provider: str, base_url: Optional[str], api_key: str, model: str, strict: bool):
        self.provider = provider
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.strict = strict


def _select_provider(model_override: Optional[str] = None) -> Optional[_ProviderInfo]:
    if settings.openai_api_key and settings.openai_api_key != "your_openai_api_key_here":
        return _ProviderInfo("openai", None, settings.openai_api_key, model_override or settings.openai_model, True)
    if settings.groq_api_key:
        return _ProviderInfo("groq", "https://api.groq.com/openai/v1", settings.groq_api_key, model_override or settings.groq_model, True)
    if settings.enable_ollama:
        return _ProviderInfo("ollama", settings.ollama_base_url, "ollama", model_override or settings.ollama_model, False)
    return None


def get_active_provider_name() -> str:
    """Name of the provider that would be used right now, without opening a connection."""
    info = _select_provider()
    return info.provider if info else "mock"


HOSTED_MAX_RETRIES = 4


def _request_options(provider: "_ProviderInfo") -> Dict[str, Any]:
    """Provider-specific request fields, sent through the OpenAI client's extra_body."""
    if provider.provider == "groq" and provider.model.startswith("openai/gpt-oss"):
        # Reasoning models: keep reasoning short so the answer fits max_tokens,
        # and leave the reasoning text out of the response (only `content` is
        # shown to users and stored).
        return {"extra_body": {"reasoning_effort": settings.groq_reasoning_effort, "include_reasoning": False}}
    return {}


def _build_client(provider: "_ProviderInfo"):
    from openai import AsyncOpenAI
    if provider.strict:
        # Hosted free tiers return 429 with a retry-after of a few seconds when
        # the per-minute token budget is spent; the client waits as told.
        return AsyncOpenAI(api_key=provider.api_key, base_url=provider.base_url, max_retries=HOSTED_MAX_RETRIES)
    # Opportunistic (Ollama): connect fails fast (nothing listening -> instant
    # refusal) so an unavailable server falls back to mock in milliseconds, but
    # the read timeout stays generous — CPU-only local inference genuinely
    # takes tens of seconds, and that's not a failure worth bailing out of.
    import httpx
    timeout = httpx.Timeout(connect=2.0, read=90.0, write=10.0, pool=5.0)
    return AsyncOpenAI(api_key=provider.api_key, base_url=provider.base_url, timeout=timeout, max_retries=0)


# ─── Citation markers ─────────────────────────────────────────────────────────
# The UI and the evaluator recognise citations as [n]. Some models (notably the
# gpt-oss family) cite with full-width brackets instead: 【1】, 【1†L3-L5】 or
# 【1, 2】. Normalise those to [1] / [1][2] so every provider produces the same
# answer text.

_FULLWIDTH_CITATION = re.compile(r"【\s*(\d+(?:\s*[,，、]\s*\d+)*)\s*(?:†[^】]*)?】")
# A marker longer than this is not a citation; stop holding text back.
_MAX_MARKER_LEN = 48


def normalize_citations(text: str) -> str:
    """Rewrite full-width citation markers as [n]."""
    def to_brackets(match: "re.Match[str]") -> str:
        numbers = re.split(r"\s*[,，、]\s*", match.group(1))
        return "".join(f"[{n}]" for n in numbers)
    return _FULLWIDTH_CITATION.sub(to_brackets, text)


class CitationStreamNormalizer:
    """Applies normalize_citations to a token stream.

    A marker can arrive split across tokens ("【1", "†L3】"), so text from an
    opening 【 is held back until its closing 】 (or until it is clearly not a
    citation) and then released in normalised form.
    """

    def __init__(self) -> None:
        self._pending = ""

    def feed(self, token: str) -> str:
        self._pending += token
        out = []
        while self._pending:
            start = self._pending.find("【")
            if start == -1:
                out.append(self._pending)
                self._pending = ""
                break
            out.append(self._pending[:start])
            self._pending = self._pending[start:]
            end = self._pending.find("】")
            if end == -1:
                if len(self._pending) > _MAX_MARKER_LEN:
                    # Not a citation after all: release the bracket and continue.
                    out.append(self._pending[0])
                    self._pending = self._pending[1:]
                    continue
                break  # wait for more tokens
            out.append(normalize_citations(self._pending[:end + 1]))
            self._pending = self._pending[end + 1:]
        return "".join(out)

    def flush(self) -> str:
        rest, self._pending = self._pending, ""
        return normalize_citations(rest)


# ─── LLM Completion (OpenAI, Groq, or Ollama — all OpenAI-compatible) ─────────

async def stream_completion(
    query: str,
    chunks: List[Dict[str, Any]],
    conversation_history: Optional[List[Dict[str, str]]] = None,
    model: Optional[str] = None,
) -> AsyncIterator[str]:
    """Stream completion tokens."""
    context, citations = build_context_and_citations(chunks)
    provider = _select_provider(model)

    if provider is None:
        for token in mock_stream_response(query, chunks):
            yield token
        return

    client = _build_client(provider)
    messages = build_messages(query, context, conversation_history)

    try:
        stream = await client.chat.completions.create(
            model=provider.model,
            messages=messages,
            stream=True,
            temperature=0.1,
            max_tokens=2048,
            **_request_options(provider),
        )

        normalizer = CitationStreamNormalizer()
        async for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                text = normalizer.feed(delta.content)
                if text:
                    yield text
        tail = normalizer.flush()
        if tail:
            yield tail

    except Exception as e:
        if _is_rate_limited(e):
            logger.warning(f"{provider.provider} rate limit reached; returning retrieved passages instead")
            for token in rate_limited_response(chunks).split(" "):
                yield token + " "
        elif provider.strict:
            logger.error(f"{provider.provider} streaming error: {e}")
            yield "\n\n*The answer could not be generated because the AI model returned an error. Please try again.*"
        else:
            logger.warning(f"{provider.provider} unavailable ({e}), falling back to demo mode")
            for token in mock_stream_response(query, chunks):
                yield token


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
    provider = _select_provider(model)

    start = time.time()

    if provider is None:
        full_text = "".join(mock_stream_response(query, chunks))
        elapsed = round((time.time() - start) * 1000, 2)
        return full_text, citations, {"latency_ms": elapsed, "model": "mock", "tokens": {}}

    client = _build_client(provider)
    messages = build_messages(query, context, conversation_history)

    try:
        response = await client.chat.completions.create(
            model=provider.model,
            messages=messages,
            stream=False,
            temperature=0.1,
            max_tokens=2048,
            **_request_options(provider),
        )

        answer = normalize_citations(response.choices[0].message.content or "")
        usage = {
            "input_tokens": response.usage.prompt_tokens if response.usage else None,
            "output_tokens": response.usage.completion_tokens if response.usage else None,
        }
        elapsed = round((time.time() - start) * 1000, 2)

        return answer, citations, {
            "latency_ms": elapsed,
            "model": f"{provider.provider}:{provider.model}",
            "tokens": usage,
        }

    except Exception as e:
        if _is_rate_limited(e):
            logger.warning(f"{provider.provider} rate limit reached; returning retrieved passages instead")
            elapsed = round((time.time() - start) * 1000, 2)
            return rate_limited_response(chunks), citations, {
                "latency_ms": elapsed, "model": f"{provider.provider}:rate_limited", "tokens": {},
            }
        if provider.strict:
            logger.error(f"{provider.provider} completion error: {e}")
            raise
        logger.warning(f"{provider.provider} unavailable ({e}), falling back to demo mode")
        full_text = "".join(mock_stream_response(query, chunks))
        elapsed = round((time.time() - start) * 1000, 2)
        return full_text, citations, {"latency_ms": elapsed, "model": "mock", "tokens": {}}
