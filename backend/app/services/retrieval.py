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
from app.services.ingestion import embed_texts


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
                    _reranker_model = TextCrossEncoder(RERANKER_MODEL)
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

    raw_scores = [float(s) for s in reranker.rerank(query, [chunk["text"] for chunk in chunks])]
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

    vector_chunks = []
    for i, (doc_id, text, meta, dist) in enumerate(zip(ids, documents, metadatas, distances)):
        # Convert cosine distance to similarity (ChromaDB returns distance, not similarity)
        similarity = 1 - dist  # cosine similarity
        if similarity >= settings.similarity_threshold:
            vector_chunks.append({
                "id": doc_id,
                "text": text,
                "metadata": meta,
                "vector_score": similarity,
                "vector_rank": i,
            })

    # ── 2. BM25 Sparse Search ─────────────────────────────────────────────────
    t1 = time.time()

    # Get all documents for BM25 (use the retrieved pool as candidates)
    bm25_chunks = {}
    if vector_chunks:
        bm25_texts = [c["text"] for c in vector_chunks]
        bm25_retriever = BM25Retriever(bm25_texts)
        bm25_scores = bm25_retriever.get_scores(query)

        for chunk, score in zip(vector_chunks, bm25_scores):
            chunk["bm25_score"] = score
            bm25_chunks[chunk["id"]] = score

    timings["bm25_ms"] = round((time.time() - t1) * 1000, 2)

    # ── 3. RRF Fusion ─────────────────────────────────────────────────────────
    if vector_chunks:
        vector_ranking = [c["id"] for c in vector_chunks]
        bm25_ranking = sorted(bm25_chunks.keys(), key=lambda k: bm25_chunks[k], reverse=True)

        rrf_scores = reciprocal_rank_fusion([vector_ranking, bm25_ranking])

        for chunk in vector_chunks:
            chunk["rrf_score"] = rrf_scores.get(chunk["id"], 0.0)

        fused_chunks = sorted(vector_chunks, key=lambda x: x.get("rrf_score", 0), reverse=True)
    else:
        fused_chunks = []

    # ── 4. Cross-Encoder Reranking ─────────────────────────────────────────────
    t2 = time.time()
    reranked = rerank_chunks(query, fused_chunks[:top_k_retrieve], top_k=top_k_rerank)
    timings["rerank_ms"] = round((time.time() - t2) * 1000, 2)

    logger.info(
        "Retrieval complete",
        extra={
            "query_len": len(query),
            "vector_hits": len(vector_chunks),
            "reranked": len(reranked),
            "timings": timings,
        }
    )

    return reranked, timings
