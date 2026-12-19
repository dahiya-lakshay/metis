"""
Settings and configuration management endpoints.
"""
from fastapi import APIRouter
from app.core.config import settings
from app.services.generation import get_active_provider_name

router = APIRouter(prefix="/settings", tags=["settings"])

_PROVIDER_MODELS = {
    "openai": lambda: settings.openai_model,
    "groq": lambda: settings.groq_model,
    "ollama": lambda: settings.ollama_model,
    "mock": lambda: "mock",
}


@router.get("")
async def get_settings():
    """Get current system configuration."""
    active_provider = get_active_provider_name()
    return {
        "llm": {
            "model": _PROVIDER_MODELS[active_provider](),
            "has_api_key": bool(
                (settings.openai_api_key and settings.openai_api_key != "your_openai_api_key_here")
                or settings.groq_api_key
            ),
            "mode": active_provider,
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
        },
        "storage": {
            "upload_dir": settings.upload_dir,
            "chroma_persist_dir": settings.chroma_persist_dir,
            "max_file_size_mb": settings.max_file_size_mb,
            "max_chunks_per_document": settings.max_chunks_per_document,
        },
        "supported_formats": ["pdf", "docx", "doc", "txt", "md"],
    }
