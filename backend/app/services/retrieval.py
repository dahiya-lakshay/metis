"""
Hybrid retrieval service:
1. Dense vector search (ChromaDB)
2. BM25 sparse search
3. Reciprocal Rank Fusion (RRF)
4. Cross-encoder reranking
"""
import time
import math
import threading
from typing import List, Dict, Any, Tuple, Optional

from app.core.config import settings
from app.core.database import get_chroma_collection
from app.core.logging import logger
from app.services.ingestion import embed_texts, inference_lock


# ─── BM25 Sparse Search ───────────────────────────────────────────────────────

class BM25Retriever:
    """In-memory BM25 over ChromaDB documents."""

    def __init__(self, documents: List[str], k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi
        tokenized = [doc.lower().split() for doc in documents]
        self.bm25 = BM25Okapi(tokenized, k1=k1, b=b)
        self.documents = documents

    def get_scores(self, query: str) -> List[float]:
        return self.bm25.get_scores(query.lower().split()).tolist()


# ─── Reciprocal Rank Fusion ───────────────────────────────────────────────────

def reciprocal_rank_fusion(
    rankings: List[List[str]],
    k: int = 60,
) -> Dict[str, float]:
    """Fuse multiple ranked lists using RRF."""
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (rank + k)
    return scores


# ─── Cross-Encoder Reranker ────────────────────────────────────────────────────

RERANKER_MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"

# Candidates passed on when none is confidently relevant.
LOW_CONFIDENCE_FALLBACK_K = 3
# Fused candidates the cross-encoder reads. It is the slowest stage on a small
# CPU, so it reads the best of the fused list rather than everything retrieved.
RERANK_CANDIDATES = 12
# A passage the cross-encoder scores at least this high counts as relevant
# even when its vector similarity is under SIMILARITY_THRESHOLD.
RERANK_CONFIDENT_SCORE = 0.05
_reranker_model = None
_reranker_lock = threading.Lock()


def get_reranker():
    global _reranker_model
    if _reranker_model is None:
        # Requests call this from worker threads; load only once.
        with _reranker_lock:
            if _reranker_model is None:
                try:
                    # ONNX export of cross-encoder/ms-marco-MiniLM-L-6-v2; same logits.
                    from fastembed.rerank.cross_encoder import TextCrossEncoder
                    _reranker_model = TextCrossEncoder(RERANKER_MODEL, threads=settings.inference_threads or None)
                    logger.info("Cross-encoder reranker loaded")
                except Exception as e:
                    logger.warning(f"Cross-encoder not available: {e}. Skipping reranking.")
                    _reranker_model = None
    return _reranker_model


def rerank_chunks(
    query: str,
    chunks: List[Dict[str, Any]],
    top_k: int = None,
) -> List[Dict[str, Any]]:
    """Rerank chunks using cross-encoder."""
    top_k = top_k or settings.top_k_rerank
    reranker = get_reranker()

    if reranker is None or not chunks:
        return chunks[:top_k]

    with inference_lock:
        raw_scores = [
            float(s)
            for s in reranker.rerank(query, [chunk["text"] for chunk in chunks], batch_size=settings.inference_batch_size)
        ]
    # ms-marco-MiniLM cross-encoders output unbounded logits; normalize to a
    # 0-1 relevance probability so downstream display/eval math is meaningful.
    scores = [1 / (1 + math.exp(-s)) for s in raw_scores]

    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = score

    reranked = sorted(chunks, key=lambda x: x.get("rerank_score", 0), reverse=True)
    return reranked[:top_k]


# ─── Main Retrieval Function ───────────────────────────────────────────────────

def retrieve_chunks(
    query: str,
    top_k_retrieve: int = None,
    top_k_rerank: int = None,
    document_filter: Optional[List[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """
    Full hybrid retrieval pipeline.
    Returns (chunks, timing_dict)

    Dense candidates are fused with BM25 by RRF, the best RERANK_CANDIDATES are
    reranked by the cross-encoder, and the top `top_k_rerank` are returned. If
    no candidate is relevant by vector similarity (SIMILARITY_THRESHOLD) or by
    the cross-encoder (RERANK_CONFIDENT_SCORE), the top dense candidates are
    returned instead, flagged `low_confidence`.
    """
    top_k_retrieve = top_k_retrieve or settings.top_k_retrieval
    top_k_rerank = top_k_rerank or settings.top_k_rerank

    timings = {}
    collection = get_chroma_collection()

    # Check if collection has any documents
    total_docs = collection.count()
    if total_docs == 0:
        return [], timings

    # ── 1. Dense Vector Search ────────────────────────────────────────────────
    t0 = time.time()
    query_embedding = embed_texts([query])[0]

    where_filter = None
    if document_filter:
        where_filter = {"document_id": {"$in": document_filter}}

    n_results = min(top_k_retrieve, total_docs)
    vector_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    timings["vector_search_ms"] = round((time.time() - t0) * 1000, 2)

    # Parse vector results
    ids = vector_results["ids"][0]
    documents = vector_results["documents"][0]
    metadatas = vector_results["metadatas"][0]
    distances = vector_results["distances"][0]

    candidates = []
    for i, (doc_id, text, meta, dist) in enumerate(zip(ids, documents, metadatas, distances)):
        # Convert cosine distance to similarity (ChromaDB returns distance, not similarity)
        similarity = 1 - dist  # cosine similarity
        candidates.append({
            "id": doc_id,
            "text": text,
            "metadata": meta,
            "vector_score": similarity,
            "vector_rank": i,
        })

    # ── 2. BM25 Sparse Search over the same candidates ────────────────────────
    t1 = time.time()
    bm25_scores = BM25Retriever([c["text"] for c in candidates]).get_scores(query) if candidates else []
    for chunk, score in zip(candidates, bm25_scores):
        chunk["bm25_score"] = score
    timings["bm25_ms"] = round((time.time() - t1) * 1000, 2)

    # ── 3. RRF Fusion ─────────────────────────────────────────────────────────
    vector_ranking = [c["id"] for c in candidates]
    bm25_ranking = [c["id"] for c in sorted(candidates, key=lambda c: c["bm25_score"], reverse=True)]
    rrf_scores = reciprocal_rank_fusion([vector_ranking, bm25_ranking])
    for chunk in candidates:
        chunk["rrf_score"] = rrf_scores.get(chunk["id"], 0.0)
    fused = sorted(candidates, key=lambda c: c["rrf_score"], reverse=True)

    # ── 4. Cross-Encoder Reranking ─────────────────────────────────────────────
    t2 = time.time()
    reranked = rerank_chunks(query, fused[:RERANK_CANDIDATES], top_k=RERANK_CANDIDATES)
    timings["rerank_ms"] = round((time.time() - t2) * 1000, 2)

    # ── 5. Confidence ─────────────────────────────────────────────────────────
    # The similarity threshold is not used as a hard gate: a passage that
    # answers the question can still score low against it ("How is ingestion
    # made robust?" matches its answer at 0.24). A passage counts as relevant
    # when either the vector similarity or the cross-encoder vouches for it.
    def relevant(chunk: Dict[str, Any]) -> bool:
        return (chunk["vector_score"] >= settings.similarity_threshold
                or chunk.get("rerank_score", 0.0) >= RERANK_CONFIDENT_SCORE)

    if any(relevant(c) for c in reranked):
        results = reranked[:top_k_rerank]
    else:
        # Nothing vouched for: short or meta questions ("what is this project
        # called?") score low against long chunks even when one holds the
        # answer, and dense order is the better guess for those. The grounded
        # prompt lets the model decline when the passages do not help.
        results = candidates[:LOW_CONFIDENCE_FALLBACK_K]
        for chunk in results:
            chunk["low_confidence"] = True

    logger.info(
        "Retrieval complete",
        extra={
            "query_len": len(query),
            "candidates": len(candidates),
            "returned": len(results),
            "low_confidence": is_low_confidence(results),
            "timings": timings,
        }
    )

    return results, timings


def is_low_confidence(chunks: List[Dict[str, Any]]) -> bool:
    """True when retrieval found nothing confidently relevant."""
    return not chunks or all(c.get("low_confidence") for c in chunks)


def retrieve_for_conversation(
    query: str,
    previous_question: Optional[str] = None,
    top_k_rerank: int = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    """
    Retrieval for a chat turn. A follow-up such as "why not other approaches?"
    means nothing on its own, so when the question alone finds nothing
    confident and the conversation has an earlier question, search again with
    that question prepended and keep the result if it is confident.
    Searching with the question alone first keeps a change of topic clean.
    """
    chunks, timings = retrieve_chunks(query, top_k_rerank=top_k_rerank)
    if not previous_question or not is_low_confidence(chunks):
        return chunks, timings

    contextual, more = retrieve_chunks(f"{previous_question} {query}", top_k_rerank=top_k_rerank)
    for key, value in more.items():
        timings[key] = round(timings.get(key, 0.0) + value, 2)
    if not is_low_confidence(contextual):
        logger.info("Follow-up resolved with the previous question as context")
        return contextual, timings
    return chunks, timings
