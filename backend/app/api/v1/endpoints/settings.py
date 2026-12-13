"""
Settings and configuration management endpoints.
"""
from fastapi import APIRouter, HTTPException
from app.core.config import settings

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("")
async def get_settings():
    """Get current system configuration."""
    return {
        "llm": {
            "model": settings.openai_model,
            "has_api_key": bool(settings.openai_api_key and settings.openai_api_key != "your_openai_api_key_here"),
            "mode": "openai" if (settings.openai_api_key and settings.openai_api_key != "your_openai_api_key_here") else "mock",
        },
        "embeddings": {
            "use_local": settings.use_local_embeddings,
            "model": settings.local_embedding_model if settings.use_local_embeddings else settings.openai_embedding_model,
        },
        "chunking": {
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
        },
        "retrieval": {
            "top_k_retrieval": settings.top_k_retrieval,
            "top_k_rerank": settings.top_k_rerank,
            "similarity_threshold": settings.similarity_threshold,
        },
        "guardrails": {
            "enabled": settings.enable_guardrails,
            "max_query_length": settings.max_query_length,
        },
        "evaluation": {
            "enabled": settings.enable_evaluation,
            "sample_rate": settings.eval_sample_rate,
        },
        "storage": {
            "upload_dir": settings.upload_dir,
            "chroma_persist_dir": settings.chroma_persist_dir,
            "max_file_size_mb": settings.max_file_size_mb,
        },
        "supported_formats": ["pdf", "docx", "doc", "txt", "md"],
    }
