import chromadb
from chromadb.config import Settings as ChromaSettings
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from sqlalchemy import Column, String, Integer, Float, DateTime, Text, JSON, Boolean
from datetime import datetime
import os
from app.core.config import settings
from app.core.logging import logger


# SQLAlchemy Base
class Base(DeclarativeBase):
    pass


# Document metadata table (SQLite for structured metadata)
class DocumentRecord(Base):
    __tablename__ = "documents"
    id = Column(String, primary_key=True)
    filename = Column(String, nullable=False)
    original_filename = Column(String, nullable=False)
    file_type = Column(String, nullable=False)
    file_size = Column(Integer, nullable=False)
    status = Column(String, default="uploaded")  # uploaded|processing|chunking|embedding|indexed|failed
    error_message = Column(Text, nullable=True)
    chunk_count = Column(Integer, default=0)
    page_count = Column(Integer, default=0)
    upload_timestamp = Column(DateTime, default=datetime.utcnow)
    indexed_timestamp = Column(DateTime, nullable=True)
    metadata_json = Column(JSON, default={})


# Conversation table
class ConversationRecord(Base):
    __tablename__ = "conversations"
    id = Column(String, primary_key=True)
    title = Column(String, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)
    message_count = Column(Integer, default=0)


# Message table
class MessageRecord(Base):
    __tablename__ = "messages"
    id = Column(String, primary_key=True)
    conversation_id = Column(String, nullable=False)
    role = Column(String, nullable=False)  # user|assistant
    content = Column(Text, nullable=False)
    citations = Column(JSON, default=[])
    metadata_json = Column(JSON, default={})
    created_at = Column(DateTime, default=datetime.utcnow)
    latency_ms = Column(Float, nullable=True)
    token_count = Column(Integer, nullable=True)
    feedback = Column(String, nullable=True)  # positive|negative|null


# Request trace table
class RequestTrace(Base):
    __tablename__ = "request_traces"
    id = Column(String, primary_key=True)
    conversation_id = Column(String, nullable=True)
    query = Column(Text, nullable=False)
    retrieved_chunks = Column(Integer, default=0)
    reranked_chunks = Column(Integer, default=0)
    latency_total_ms = Column(Float, nullable=True)
    latency_retrieval_ms = Column(Float, nullable=True)
    latency_generation_ms = Column(Float, nullable=True)
    input_tokens = Column(Integer, nullable=True)
    output_tokens = Column(Integer, nullable=True)
    model = Column(String, nullable=True)
    success = Column(Boolean, default=True)
    error_message = Column(Text, nullable=True)
    guardrail_triggered = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)


# Evaluation results table
class EvaluationResult(Base):
    __tablename__ = "evaluation_results"
    id = Column(String, primary_key=True)
    message_id = Column(String, nullable=False)
    faithfulness = Column(Float, nullable=True)
    answer_relevancy = Column(Float, nullable=True)
    context_precision = Column(Float, nullable=True)
    context_recall = Column(Float, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)


# Database setup
DATABASE_URL = settings.database_url

engine = create_async_engine(DATABASE_URL, echo=False)
async_session_maker = async_sessionmaker(engine, expire_on_commit=False)


async def init_db():
    """Initialize the database, creating all tables."""
    db_path = engine.url.database
    if engine.url.get_backend_name() == "sqlite" and db_path and db_path != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database initialized")


async def get_session() -> AsyncSession:
    async with async_session_maker() as session:
        yield session


# ChromaDB setup
_chroma_client = None
_chroma_collection = None


def get_chroma_client() -> chromadb.PersistentClient:
    global _chroma_client
    if _chroma_client is None:
        os.makedirs(settings.chroma_persist_dir, exist_ok=True)
        _chroma_client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        logger.info("ChromaDB client initialized", extra={"path": settings.chroma_persist_dir})
    return _chroma_client


def get_chroma_collection() -> chromadb.Collection:
    global _chroma_collection
    if _chroma_collection is None:
        client = get_chroma_client()
        _chroma_collection = client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("ChromaDB collection ready", extra={"collection": settings.chroma_collection_name})
    return _chroma_collection
