from pydantic import BaseModel, ConfigDict, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
from enum import Enum


class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    INDEXED = "indexed"
    FAILED = "failed"


class DocumentResponse(BaseModel):
    id: str
    filename: str
    original_filename: str
    file_type: str
    file_size: int
    status: DocumentStatus
    error_message: Optional[str] = None
    chunk_count: int = 0
    page_count: int = 0
    upload_timestamp: datetime
    indexed_timestamp: Optional[datetime] = None
    metadata: Dict[str, Any] = {}

    model_config = ConfigDict(from_attributes=True)


class DocumentListResponse(BaseModel):
    documents: List[DocumentResponse]
    total: int
    page: int
    page_size: int


class Citation(BaseModel):
    id: str
    document_id: str
    document_name: str
    page_number: Optional[int] = None
    section: Optional[str] = None
    excerpt: str
    relevance_score: float
    chunk_index: int


class ChatMessage(BaseModel):
    role: str  # user | assistant
    content: str
    citations: Optional[List[Citation]] = None
    metadata: Optional[Dict[str, Any]] = None


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="User question")
    conversation_id: Optional[str] = Field(None, description="Conversation ID for multi-turn chat")
    top_k: int = Field(5, ge=1, le=20, description="Number of context chunks")
    stream: bool = Field(True, description="Whether to stream the response")
    model: Optional[str] = Field(None, description="Override model selection")


class QueryResponse(BaseModel):
    id: str
    conversation_id: str
    answer: str
    citations: List[Citation]
    metadata: Dict[str, Any]
    latency_ms: float
    model: str


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int


class ConversationDetail(BaseModel):
    id: str
    title: str
    created_at: datetime
    updated_at: datetime
    messages: List[ChatMessage]


class UploadResponse(BaseModel):
    id: str
    filename: str
    file_size: int
    status: DocumentStatus
    message: str


class IngestionStatus(BaseModel):
    document_id: str
    status: DocumentStatus
    progress: float  # 0.0 - 1.0
    message: str
    error: Optional[str] = None


class MetricsResponse(BaseModel):
    total_documents: int
    total_chunks: int
    total_conversations: int
    total_queries: int
    avg_latency_ms: float
    avg_faithfulness: Optional[float]
    avg_relevancy: Optional[float]
    error_rate: float
    queries_last_24h: int
    documents_last_7d: int


class SystemHealth(BaseModel):
    status: str  # healthy | degraded | unhealthy
    components: Dict[str, Dict[str, Any]]
    uptime_seconds: float
    version: str


class FeedbackRequest(BaseModel):
    message_id: str
    feedback: str  # positive | negative
    comment: Optional[str] = None


class SettingsRequest(BaseModel):
    openai_model: Optional[str] = None
    use_local_embeddings: Optional[bool] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    top_k_retrieval: Optional[int] = None
    top_k_rerank: Optional[int] = None
    enable_guardrails: Optional[bool] = None
    enable_evaluation: Optional[bool] = None


class TraceRecord(BaseModel):
    id: str
    conversation_id: Optional[str]
    query: str
    retrieved_chunks: int
    reranked_chunks: int
    latency_total_ms: Optional[float]
    latency_retrieval_ms: Optional[float]
    latency_generation_ms: Optional[float]
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    model: Optional[str]
    success: bool
    error_message: Optional[str]
    guardrail_triggered: bool
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class EvaluationRecord(BaseModel):
    id: str
    message_id: str
    faithfulness: Optional[float]
    answer_relevancy: Optional[float]
    context_precision: Optional[float]
    context_recall: Optional[float]
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)
