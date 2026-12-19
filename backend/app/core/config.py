from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import List


class Settings(BaseSettings):
    # LLM
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    # Groq (free-tier, OpenAI-compatible hosted inference)
    groq_api_key: str = ""
    # llama-3.3-70b-versatile was retired on 2026-08-16; this is Groq's named replacement.
    groq_model: str = "openai/gpt-oss-120b"
    # gpt-oss models reason before answering, and those tokens count against the
    # answer budget. Low effort keeps grounded answers fast and complete.
    groq_reasoning_effort: str = "low"

    # Ollama (free, local inference — opportunistic fallback when no keys are set)
    enable_ollama: bool = True
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str = "llama3.2:3b"

    # Embeddings
    use_local_embeddings: bool = True
    local_embedding_model: str = "all-MiniLM-L6-v2"

    # Metadata database (SQLAlchemy async URL)
    database_url: str = "sqlite+aiosqlite:///./data/metis.db"

    # ChromaDB
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection_name: str = "metis_knowledge"

    # Storage
    upload_dir: str = "./data/uploads"
    max_file_size_mb: int = 50
    # Longest document accepted, in chunks; 0 means no limit. Indexing time
    # scales with text length, not file size, so this is what bounds the work
    # a single upload can cause on a small instance.
    max_chunks_per_document: int = 0

    # Chunking
    # ONNX inference. Smaller batches keep peak memory low (activations grow
    # with batch size and the runtime keeps the high-water mark). 0 threads
    # lets the runtime decide; set 1 on a fractional-CPU host.
    inference_batch_size: int = 8
    inference_threads: int = 0
    # In embedding-model tokens. 230 + 2 special tokens fits all-MiniLM-L6-v2's
    # 256-token input, so no part of a chunk is truncated when embedded.
    chunk_size: int = 230
    chunk_overlap: int = 40

    # Retrieval
    top_k_retrieval: int = 20
    top_k_rerank: int = 5
    similarity_threshold: float = 0.3

    # Server
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://localhost:3000"

    # Evaluation
    enable_evaluation: bool = True

    # Guardrails
    enable_guardrails: bool = True
    max_query_length: int = 2000

    # Observability
    log_level: str = "INFO"

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",")]

    # extra="ignore": keys left in an older .env must not stop the server from starting.
    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")


settings = Settings()
