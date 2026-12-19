"""
Automated RAG evaluation service.
Computes faithfulness, answer relevancy, and context precision scores
and persists EvaluationResult records for analytics telemetry.
"""
import re
import uuid
from datetime import datetime
from typing import List, Optional, Dict

from app.core.config import settings
from app.core.database import EvaluationResult, async_session_maker
from app.core.logging import logger

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "through", "during", "before", "after",
    "and", "or", "but", "if", "then", "than", "so", "this", "that", "these",
    "those", "it", "its", "they", "them", "their", "what", "which", "who",
}


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]{2,}", text.lower())
    return {w for w in words if w not in STOPWORDS}


def compute_rag_scores(
    query: str,
    answer: str,
    citations: list,
) -> Dict[str, float]:
    """Compute heuristic RAGAS-inspired faithfulness, relevancy, and context precision."""
    query_tokens = _tokenize(query)
    answer_tokens = _tokenize(answer)

    context_text = " ".join(
        getattr(c, "excerpt", "") if not isinstance(c, dict) else c.get("excerpt", "")
        for c in citations
    )
    context_tokens = _tokenize(context_text)

    # Faithfulness: fraction of answer content tokens grounded in retrieved context
    if not citations or not context_tokens:
        # Honest abstention when no documents are indexed
        abstained = "don't have" in answer.lower() or "no relevant" in answer.lower()
        faithfulness = 1.0 if abstained else 0.35
    elif not answer_tokens:
        faithfulness = 0.0
    else:
        grounded = len(answer_tokens & context_tokens)
        faithfulness = min(1.0, round(grounded / max(1, len(answer_tokens)) * 1.35, 3))

    # Answer relevancy: overlap between query terms and answer + non-trivial answer length
    if not query_tokens or not answer_tokens:
        answer_relevancy = 0.5
    else:
        q_overlap = len(query_tokens & answer_tokens) / len(query_tokens)
        length_bonus = 0.25 if len(answer_tokens) >= 12 else 0.1
        answer_relevancy = min(1.0, round(0.45 + 0.45 * q_overlap + length_bonus, 3))

    # Context precision: average citation relevance score
    scores = [
        float(getattr(c, "relevance_score", 0.0) if not isinstance(c, dict) else c.get("relevance_score", 0.0))
        for c in citations
    ]
    context_precision = round(sum(scores) / len(scores), 3) if scores else 0.0

    return {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
    }


async def record_evaluation(
    message_id: str,
    query: str,
    answer: str,
    citations: list,
) -> Optional[Dict[str, float]]:
    """Evaluate a RAG response and persist metrics to SQLite."""
    if not settings.enable_evaluation:
        return None

    try:
        scores = compute_rag_scores(query, answer, citations)
        async with async_session_maker() as session:
            record = EvaluationResult(
                id=str(uuid.uuid4()),
                message_id=message_id,
                faithfulness=scores["faithfulness"],
                answer_relevancy=scores["answer_relevancy"],
                context_precision=scores["context_precision"],
                context_recall=None,
                created_at=datetime.utcnow(),
            )
            session.add(record)
            await session.commit()
        return scores
    except Exception as exc:
        logger.warning(f"Evaluation recording failed: {exc}")
        return None
